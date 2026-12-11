// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// W8A8 FP8 GEMM/GEMV for gfx906 (Vega20 / Hygon Z100), emulated on the fp16
// datapath.
//
// Why this kernel exists
// ----------------------
// gfx906 has no fp8 support at all: `v_cvt_f32_fp8`, `v_cvt_pk_fp8_f32`,
// `v_cvt_pk_f32_fp8` and `v_cvt_f32_bf8` do not assemble for `-mcpu=gfx906`,
// there is no fp8 MFMA, and `torch._scaled_mm`'s FP8 path is unavailable.  As
// a result every FP8 kernel candidate in vLLM refuses to run on this target
// (`ROCmFP8ScaledMMLinearKernel`: "wvSplitKQ is not built on gfx906 (no MFMA)",
// the torch FP8 kernels: "requires a platform with torch FP8 scaled-MM
// support"), and the only FP8 path that does run (block-scaled, pure Triton)
// falls back to scalar `v_fmac_f32` emulation, measured ~36x slower than fp16
// (docs/result/z100-08b-gating-and-requirements-result.md).
//
// Emulation strategy
// ------------------
//   * fp8 -> fp16 through a 256-entry table in LDS (`ds_read_u16`).  For both
//     float8_e4m3fn and float8_e5m2 every finite code is exactly representable
//     in fp16 (e4m3 keeps 3 mantissa bits and peaks at 448; e5m2 keeps 2 and
//     peaks at 57344 < 65504, its 2^-16 subnormals landing on fp16
//     subnormals), so the widening is lossless -- unlike the packed bit-trick
//     route, which cannot represent e4m3 subnormals (< 2^-6, very common in
//     per-channel scaled weights) without per-lane fix-ups.
//   * `v_dot2_f32_f16`: two fp16 MACs per instruction with an fp32
//     accumulator, which is exactly the accumulation contract FP8 wants.
//   * Weights stay fp8 in HBM.  They are widened inside the kernel (in
//     registers on the way to LDS); no fp16 copy is ever materialized, so the
//     resident footprint is the checkpoint's (a 27B FP8 model is ~27 GiB;
//     an fp16 copy would be 54 GiB and does not fit this platform).
//
// Layout contract (native compressed-tensors / Fp8LinearMethod):
//   * `w` is [N, K] fp8, contiguous, K-major (the layer weight as loaded; the
//     FP8 scaled-MM path hands over a zero-copy [K, N] *view* of it).
//   * `a` is [M, K] fp8, contiguous, per-token (dynamic) or per-tensor scaled.
//   * `a_s` is [M] (per-token) or [1] (per-tensor); `w_s` is [N]
//     (per-channel) or [1] (per-tensor), both float32.
//   * Epilogue order is `(acc * a_s) * w_s`, then cast to `out_dtype`, then
//     bias in `out_dtype` -- the same order as `w8a8_sdot4_*` and as
//     `triton_scaled_mm`, so results are comparable across backends.
//
// Provenance: the tiling/double-buffering skeleton is adapted from
// `csrc/rocm/w8a8_sdot4.cu` (same project, Apache-2.0), which validated this
// shape on the same hardware; the datapath (fp8 LUT widening + `v_dot2_f32_f16`
// + fp32 accumulation) and the LDS tile element size (fp16 pairs instead of
// int32 words) are new.

#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <c10/util/Float8_e4m3fn.h>

#include <cstdint>
#include <cstdlib>
#include <initializer_list>

#include "rocm/fp8_emu_gemm.h"
#include "rocm/fp8_dequant.cuh"
#include "rocm/gfx906_emu_common.cuh"

// S103 ABI marker: the shape-adapted decode GEMV build (IMPL-20261117).  The
// .s103/build.sh symbol gate greps this string; bump the number on every
// decode GEMV ABI change so an unrelinked TU can never ship in the wrong .so.
__attribute__((used)) const char kVllmGemvShapeAbi[] = "VLLM_GEMV_SHAPE_ABI=4";
#ifdef VLLM_GEMV_W_ALU
// S124 P2: which W-widen arm this .so carries, so a test (and the build gate)
// can assert the matching numeric contract instead of guessing from behaviour.
__attribute__((used)) const char kVllmGemvWArm[] = "VLLM_GEMV_W_ARM=alu";
#else
__attribute__((used)) const char kVllmGemvWArm[] = "VLLM_GEMV_W_ARM=lut";
#endif

namespace {

using vllm::gfx906_emu::dot2;
using vllm::gfx906_emu::fp8_lut_stage;
using vllm::gfx906_emu::fp8_lut_u16;
using vllm::gfx906_emu::fp8x4_to_f16x2x2;
using vllm::gfx906_emu::fp8x4_to_f16x2x2_alu;

// S124 P2: W-side widen primitive.  `fp8x4_to_f16x2x2_w` is the table path by
// default (bit-identical to the shipped arm); a build with
// `-DVLLM_GEMV_W_ALU` swaps it for the table-free e4m3fn bit map
// (`fp8x4_to_f16x2x2_alu`, S108 P2) so one .so can A/B the de-LUT lever per
// kernel without touching arithmetic or geometry.  e4m3fn ONLY: the ALU map is
// the exact e4m3fn bit pattern and has no e5m2 (exponent-5) form, so the host
// gate in `run()`/`run_block()` must refuse the ALU arm for e5m2 weights.
// A-side widening keeps the table: `a` and `w` share one dtype, so a per-site
// swap would otherwise change both operands of every dot2 at once.
__device__ __forceinline__ void fp8x4_to_f16x2x2_w(
    const __half* __restrict__ lut, uint32_t four, uint32_t& lo,
    uint32_t& hi) {
#ifdef VLLM_GEMV_W_ALU
  (void)lut;
  fp8x4_to_f16x2x2_alu(four, lo, hi);
#else
  fp8x4_to_f16x2x2(lut, four, lo, hi);
#endif
}
using vllm::gfx906_emu::gemv_scale_block_idx;

constexpr int kMsMax = 8;    // GEMV covers M <= 8 (decode)
constexpr int kNtMax = 512;  // max GEMV threads per block (power of two)

// S124 P2: the W-side table-free widening (`fp8x4_to_f16x2x2_w` under
// `-DVLLM_GEMV_W_ALU`) is the exact e4m3fn bit map, so it is only defined for
// e4m3fn weights.  e5m2 has a 5-bit exponent and needs its own map
// (arena §"后续可选项"), so a build that swaps the primitive must reject e5m2
// at the entry point instead of converting it with the wrong bit layout.
// Keeping this a TORCH_CHECK (not a silent fallback) is deliberate: the whole
// point of the S124 gate is that a wrong widen can never ship unnoticed.
void check_w_alu_dtype(const torch::Tensor& w) {
#ifdef VLLM_GEMV_W_ALU
  TORCH_CHECK(w.scalar_type() == at::kFloat8_e4m3fn,
              "fp8_emu: this build widens W through the e4m3fn ALU map and "
              "cannot convert e5m2 weights (got ", w.scalar_type(), ")");
#else
  (void)w;
#endif
}

// ---------------------------------------------------------------------------
// decode path: M <= 8
// ---------------------------------------------------------------------------
// One block per output column n (one row of W).  `nt` threads split K/4 dwords;
// each dword is 4 fp8 codes widened to two fp16 pairs and consumed by two
// `v_dot2_f32_f16`s per row of A.  W is read once per row, so the traffic does
// not depend on M.
//
// The A widening is hoisted out of the per-column loop for M >= 2: every block
// re-reads the same A row, so widening it inside the loop costs M LDS reads per
// A element *per block* (measured: at M = 8 the LUT traffic is 9x the dot2
// traffic and the kernel falls behind rocBLAS).  `fp8_emu_widen_a_kernel`
// converts A once per launch into an fp16 scratch (M*K*2 bytes, ~80 KiB at
// M=8/K=5120) and the GEMV then reads fp16 pairs directly.

__global__ void fp8_emu_widen_a_kernel(const uint8_t* __restrict__ a,
                                       const __half* __restrict__ lut,
                                       uint32_t* __restrict__ out,
                                       const int64_t n_dwords) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_dwords) return;
  uint32_t lo, hi;
  fp8x4_to_f16x2x2(lut, reinterpret_cast<const uint32_t*>(a)[i], lo, hi);
  out[2 * i] = lo;
  out[2 * i + 1] = hi;
}

template <int MS, typename T, bool PRECONV>
__global__ void fp8_emu_gemv_kernel(const uint8_t* __restrict__ a,  // [M, K]
                                    const uint8_t* __restrict__ w,  // [N, K]
                                    const uint32_t* __restrict__ a_h2,  // | null
                                    const float* __restrict__ a_s,
                                    const float* __restrict__ w_s,
                                    const __half* __restrict__ lut,  // [256]
                                    const T* __restrict__ bias,      // [N] | null
                                    T* __restrict__ out,             // [M, N]
                                    const int M, const int N, const int K4,
                                    const int a_s_stride,
                                    const int w_s_stride) {
  extern __shared__ float red[];  // [MS][nt]
  __shared__ __half sl[256];

  const int n = blockIdx.x;
  const int t = threadIdx.x;
  const int nt = blockDim.x;

  fp8_lut_stage(sl, lut, nt);
  __syncthreads();

  const uint32_t* __restrict__ wp =
      reinterpret_cast<const uint32_t*>(w) + (int64_t)n * K4;
  const uint32_t* __restrict__ ap = reinterpret_cast<const uint32_t*>(a);

  float acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0.0f;

  // Consecutive dwords across threads -> coalesced loads.  The first
  // __syncthreads() above also orders the LUT store.
  for (int i = t; i < K4; i += nt) {
    const uint32_t wa = wp[i];
    uint32_t w0, w1;
    fp8x4_to_f16x2x2(sl, wa, w0, w1);
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        uint32_t x0, x1;
        if (PRECONV) {
          const uint32_t* __restrict__ arow = a_h2 + (int64_t)m * (K4 * 2);
          x0 = arow[2 * i];
          x1 = arow[2 * i + 1];
        } else {
          fp8x4_to_f16x2x2(sl, ap[(int64_t)m * K4 + i], x0, x1);
        }
        acc[m] = dot2(w0, x0, acc[m]);
        acc[m] = dot2(w1, x1, acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MS; ++m) {
    if (m < M) red[m * nt + t] = acc[m];
  }
  __syncthreads();
  for (int off = nt >> 1; off > 0; off >>= 1) {
    if (t < off) {
#pragma unroll
      for (int m = 0; m < MS; ++m) {
        if (m < M) red[m * nt + t] += red[m * nt + t + off];
      }
    }
    __syncthreads();
  }

  if (t < M) {
    const float v =
        red[t * nt] * a_s[t * a_s_stride] * w_s[(int64_t)n * w_s_stride];
    T o = static_cast<T>(v);
    if (bias != nullptr) o += static_cast<T>(bias[n]);
    out[t * (int64_t)N + n] = o;
  }
}

template <typename T>
void launch_gemv(int M, int N, int K4, int nt, int a_s_stride, int w_s_stride,
                 const uint8_t* a, const uint8_t* w,
                 const uint32_t* a_h2, const float* a_s, const float* w_s,
                 const __half* lut, const T* bias, T* out, hipStream_t stream) {
  const size_t smem = [&]() {
    if (M <= 1) return (size_t)1 * nt * sizeof(float);
    if (M <= 4) return (size_t)4 * nt * sizeof(float);
    return (size_t)kMsMax * nt * sizeof(float);
  }();
  dim3 grid(N), block(nt);
#define VLLM_FP8_EMU_GEMV_CASE(MS)                                          \
  do {                                                                      \
    if (a_h2 != nullptr) {                                                  \
      fp8_emu_gemv_kernel<MS, T, true><<<grid, block, smem, stream>>>(      \
          a, w, a_h2, a_s, w_s, lut, bias, out, M, N, K4, a_s_stride,       \
          w_s_stride);                                                      \
    } else {                                                                \
      fp8_emu_gemv_kernel<MS, T, false><<<grid, block, smem, stream>>>(     \
          a, w, nullptr, a_s, w_s, lut, bias, out, M, N, K4, a_s_stride,    \
          w_s_stride);                                                      \
    }                                                                       \
    return;                                                                 \
  } while (0)
  if (M <= 1) VLLM_FP8_EMU_GEMV_CASE(1);
  if (M <= 4) VLLM_FP8_EMU_GEMV_CASE(4);
  VLLM_FP8_EMU_GEMV_CASE(kMsMax);
#undef VLLM_FP8_EMU_GEMV_CASE
}

// ---------------------------------------------------------------------------
// prefill path: M > 8
// ---------------------------------------------------------------------------
// Each block computes a BM x BN tile of C[m, n] = sum_k A[m, k] * W[n, k] with
// both operands fp8 and K-contiguous.  K is walked in BK = 32 element chunks;
// A/W go global -> registers -> (LUT widen) -> LDS with double buffering, so
// the global load of chunk s+1 overlaps the dot2 work on chunk s.  Each LDS
// dword holds two fp16 lanes, i.e. exactly one `v_dot2_f32_f16` operand.

constexpr int kFBk = 32;             // elements per K chunk
constexpr int kFKw4 = kFBk / 4;      // 8 fp8 dwords per row per chunk
constexpr int kFKw = kFBk / 2;       // 16 fp16 dwords per row per chunk
constexpr int kFKp = kFKw + 1;       // 17 (padded LDS stride, bank spread)
constexpr int kFLogKw4 = 3;          // log2(kFKw4)

template <int BM, int BN, int TM, int TN>
struct FConf {
  static constexpr int MG = BM / TM;  // threads along M
  static constexpr int NG = BN / TN;  // threads along N
  static constexpr int NT = MG * NG;
  // fp8 dwords staged per thread.  Ceil, because a decode tile can have
  // BM * kFKw4 < NT (BM = 8 at 128 threads): the surplus threads stage a
  // zeroed dword behind the `idx < BM * kFKw4` guard instead of moving the
  // tile geometry.
  static constexpr int A4 = (BM * kFKw4 + NT - 1) / NT;
  static constexpr int B4 = (BN * kFKw4 + NT - 1) / NT;
};

// Stage one K slice of A/W from global into registers (zero-filled for
// out-of-range M/N/K).  The W row pitch is passed explicitly rather than
// assumed to be K: `process_fp8_weight_block_strategy` pads the last
// dimension by VLLM_ROCM_FP8_PADDING, so `w.stride(0)` is K + pad.
template <int BM, int BN, int TM, int TN>
__device__ __forceinline__ void fp8_gemm_load(const uint8_t* __restrict__ A,
                                              const uint8_t* __restrict__ W,
                                              int64_t w_stride, int m0, int n0,
                                              int M, int N, int K, int K4,
                                              int k0, int tid,
                                              uint32_t* __restrict__ dst) {
  using C = FConf<BM, BN, TM, TN>;
  const uint32_t* __restrict__ ap =
      reinterpret_cast<const uint32_t*>(A + (int64_t)m0 * K + k0);
  const uint32_t* __restrict__ wp =
      reinterpret_cast<const uint32_t*>(W + (int64_t)n0 * w_stride + k0);
  const int w4 = (int)(w_stride >> 2);
  const bool kfull = (k0 + kFBk) <= K;
  // The `idx < BM * kFKw4` guards are not redundant with the M/N bounds: A4/B4
  // are rounded up, so a tile whose dword count is not a multiple of NT would
  // otherwise have the surplus threads scan rows outside the tile (in bounds of
  // the tensor, but up to 8x the intended A traffic).
#pragma unroll
  for (int u = 0; u < C::A4; ++u) {
    const int idx = tid + u * C::NT;
    const int r = idx >> kFLogKw4;
    const int jd = idx & (kFKw4 - 1);
    uint32_t v = 0;
    if (idx < BM * kFKw4 && m0 + r < M &&
        (kfull || (k0 + (jd + 1) * 4) <= K))
      v = ap[(int64_t)r * K4 + jd];
    dst[u] = v;
  }
#pragma unroll
  for (int u = 0; u < C::B4; ++u) {
    const int idx = tid + u * C::NT;
    const int r = idx >> kFLogKw4;
    const int jd = idx & (kFKw4 - 1);
    uint32_t v = 0;
    if (idx < BN * kFKw4 && n0 + r < N &&
        (kfull || (k0 + (jd + 1) * 4) <= K))
      v = wp[(int64_t)r * w4 + jd];
    dst[C::A4 + u] = v;
  }
}

// Registers -> one LDS stage, widening fp8 to fp16 pairs on the way.  The
// stage is passed as a pointer (not as a compile-time subscript) so the
// multi-stage pipeline below can rotate `chunk % stages` at run time without
// unrolling by the least common multiple of the register and stage counts.
template <int BM, int BN, int TM, int TN>
__device__ __forceinline__ void fp8_gemm_store(int tid,
                                               const uint32_t* __restrict__ src,
                                               const __half* __restrict__ lut,
                                               uint32_t* __restrict__ As,
                                               uint32_t* __restrict__ Bs) {
  using C = FConf<BM, BN, TM, TN>;
#pragma unroll
  for (int u = 0; u < C::A4; ++u) {
    const int idx = tid + u * C::NT;
    if (idx >= BM * kFKw4) continue;
    const int r = idx >> kFLogKw4;
    const int jd = idx & (kFKw4 - 1);
    uint32_t lo, hi;
    fp8x4_to_f16x2x2(lut, src[u], lo, hi);
    As[r * kFKp + 2 * jd] = lo;
    As[r * kFKp + 2 * jd + 1] = hi;
  }
#pragma unroll
  for (int u = 0; u < C::B4; ++u) {
    const int idx = tid + u * C::NT;
    if (idx >= BN * kFKw4) continue;
    const int r = idx >> kFLogKw4;
    const int jd = idx & (kFKw4 - 1);
    uint32_t lo, hi;
    fp8x4_to_f16x2x2_w(lut, src[C::A4 + u], lo, hi);
    Bs[r * kFKp + 2 * jd] = lo;
    Bs[r * kFKp + 2 * jd + 1] = hi;
  }
}

// One LDS stage -> TM x TN fp32 accumulators (one dot2 = 2 fp16 MACs).
template <int BM, int BN, int TM, int TN>
__device__ __forceinline__ void fp8_gemm_compute(
    int tx, int ty, const uint32_t* __restrict__ as,
    const uint32_t* __restrict__ bs, float (&acc)[TM][TN]) {
  using C = FConf<BM, BN, TM, TN>;
#pragma unroll
  for (int u = 0; u < kFKw; ++u) {
    uint32_t a[TM], b[TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) a[i] = as[(ty + C::MG * i) * kFKp + u];
#pragma unroll
    for (int j = 0; j < TN; ++j) b[j] = bs[(tx + C::NG * j) * kFKp + u];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        acc[i][j] = dot2(a[i], b[j], acc[i][j]);
      }
    }
  }
}

template <int BM, int BN, int TM, int TN, typename T>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    fp8_emu_gemm_kernel(const uint8_t* __restrict__ A,
                        const uint8_t* __restrict__ W,
                        const float* __restrict__ a_s,
                        const float* __restrict__ w_s,
                        const __half* __restrict__ lut,
                        const T* __restrict__ bias, T* __restrict__ C, int M,
                        int N, int K, int a_s_stride, int w_s_stride) {
  using C_ = FConf<BM, BN, TM, TN>;
  constexpr int NT = C_::NT;
  constexpr int FRAGS = C_::A4 + C_::B4;
  static_assert(C_::MG * TM == BM && C_::NG * TN == BN, "tile/thread mismatch");

  __shared__ uint32_t As[2][BM * kFKp];
  __shared__ uint32_t Bs[2][BN * kFKp];
  __shared__ __half sl[256];

  const int tid = threadIdx.x;
  const int tx = tid % C_::NG;  // along N
  const int ty = tid / C_::NG;  // along M
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int K4 = K >> 2;
  const int NK = (K + kFBk - 1) / kFBk;

  fp8_lut_stage(sl, lut, NT);
  __syncthreads();

  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
  }

  uint32_t f0[FRAGS], f1[FRAGS];
  // This path requires a contiguous W, so its row pitch is K.
  fp8_gemm_load<BM, BN, TM, TN>(A, W, /*w_stride=*/K, m0, n0, M, N, K, K4, 0,
                                tid, f0);

  // Per iteration: store LDS(S) -> syncthreads -> issue the next global load ->
  // compute from LDS(S).  One syncthreads suffices: it also guarantees the
  // slice consumed by the previous compute is free to reuse.
  int kb = 0;
  for (; kb + 1 < NK; kb += 2) {
    fp8_gemm_store<BM, BN, TM, TN>(tid, f0, sl, As[0], Bs[0]);
    __syncthreads();
    fp8_gemm_load<BM, BN, TM, TN>(A, W, /*w_stride=*/K, m0, n0, M, N, K, K4,
                                  (kb + 1) * kFBk, tid, f1);
    fp8_gemm_compute<BM, BN, TM, TN>(tx, ty, As[0], Bs[0], acc);

    fp8_gemm_store<BM, BN, TM, TN>(tid, f1, sl, As[1], Bs[1]);
    __syncthreads();
    fp8_gemm_load<BM, BN, TM, TN>(A, W, /*w_stride=*/K, m0, n0, M, N, K, K4,
                                  (kb + 2) * kFBk, tid, f0);
    fp8_gemm_compute<BM, BN, TM, TN>(tx, ty, As[1], Bs[1], acc);
  }
  if (kb < NK) {  // odd NK: the leftover slice is number 0 (kb is even here)
    fp8_gemm_store<BM, BN, TM, TN>(tid, f0, sl, As[0], Bs[0]);
    __syncthreads();
    fp8_gemm_compute<BM, BN, TM, TN>(tx, ty, As[0], Bs[0], acc);
  }

  // Epilogue: (acc * a_s) * w_s, cast, then bias -- same order as
  // w8a8_sdot4_* and triton_scaled_mm.
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + C_::MG * i;
    if (row >= M) continue;
    const float sa = a_s[row * a_s_stride];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = n0 + tx + C_::NG * j;
      if (col >= N) continue;
      const float v = acc[i][j] * sa * w_s[(int64_t)col * w_s_stride];
      T o = static_cast<T>(v);
      if (bias != nullptr) o += static_cast<T>(bias[col]);
      C[(int64_t)row * N + col] = o;
    }
  }
}

template <int BM, int BN, int TM, int TN, typename T>
void launch_gemm(int M, int N, int K, int a_s_stride, int w_s_stride,
                 const uint8_t* A, const uint8_t* W, const float* a_s,
                 const float* w_s, const __half* lut, const T* bias, T* C,
                 hipStream_t stream) {
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 block((BM / TM) * (BN / TN));
  fp8_emu_gemm_kernel<BM, BN, TM, TN, T><<<grid, block, 0, stream>>>(
      A, W, a_s, w_s, lut, bias, C, M, N, K, a_s_stride, w_s_stride);
}

// ---------------------------------------------------------------------------
// block-scaled variants (weight_scale_inv is [cdiv(N, block_n), cdiv(K, block_k)])
// ---------------------------------------------------------------------------
// The quantization contract of an FP8 block-scaled checkpoint is
//
//   W[m, n] = W_q[m, n] * w_s[n / block_n, k / block_k]
//
// so the accumulation becomes
//
//   out[m, n] = sum_kb ( sum_{k in kb} a[m,k] * w[n,k] ) * a_s[m, kb] * w_s[nb, kb]
//
// Scaling is linear, so a per-thread partial sum may be scaled *before* the
// cross-thread reduction:
//
//   sum_t sum_kb p[t,kb] * s[kb]  ==  sum_kb s[kb] * sum_t p[t,kb]
//
// which is what lets both kernels below keep exactly one reduction per launch
// (GEMV) and one register tile (GEMM): only the accumulator that belongs to the
// *current* K block is scaled, at the block boundary.
//
// This differs from the per-tensor / per-channel path only in where the scales
// are indexed from; the widening (LDS LUT) and MAC (`v_dot2_f32_f16`) datapath
// is shared.

// GEMV, block scaled.  Each thread owns whole K blocks (kb = t, t + nt, ...)
// instead of strided dwords, so it touches one cache line per block (block_k
// bytes at one byte per fp8 element) and pays the scale lookup once per block_k
// elements rather than once per dword.
//
// `HAS_A_S` is false on the W8A16 route: A is already fp16 (read through the
// PRECONV path) and there is no activation scale, so the per-block factor
// degenerates to the weight scale.
template <int MS, typename T, bool PRECONV, bool HAS_A_S = true>
__global__ void fp8_emu_gemv_block_kernel(
    const uint8_t* __restrict__ a,      // [M, K]
    const uint8_t* __restrict__ w,      // [N, K], row stride w_stride
    const uint32_t* __restrict__ a_h2,  // | null
    const float* __restrict__ a_s,      // [M, nkb]
    const float* __restrict__ w_s,      // [cdiv(N, block_n), nkb]
    const __half* __restrict__ lut,     // [256]
    const T* __restrict__ bias,         // [N] | null
    T* __restrict__ out,                // [M, N]
    const int M, const int N, const int K4, const int64_t w_stride,
    const int nkb, const int dpb, const int block_n) {
  extern __shared__ float red[];  // [MS][nt]
  __shared__ __half sl[256];

  const int n = blockIdx.x;
  const int t = threadIdx.x;
  const int nt = blockDim.x;

  fp8_lut_stage(sl, lut, nt);
  __syncthreads();

  const uint32_t* __restrict__ wp =
      reinterpret_cast<const uint32_t*>(w + (int64_t)n * w_stride);
  const uint32_t* __restrict__ ap = reinterpret_cast<const uint32_t*>(a);
  const float* __restrict__ wsr = w_s + (int64_t)(n / block_n) * nkb;

  float acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0.0f;

  if (nkb == 1) {
    // S124 P2: one scale for the whole row (FastLLM's per-channel layout,
    // i.e. block_k == K).  The generic loop below hands each thread one `kb`,
    // so with nkb == 1 only thread 0 streams K and the other nt-1 threads idle
    // for the whole call -- probe `tools/dcu/gemv-attrib/fp8_perchannel_nkb1.cpp`
    // measures 10.5 GB (GB/s) against 341.8 for the spread-K loop, 29-34x.
    // Production does not reach this today (the per-channel adapter stops at
    // block-scaling), so this is insurance, structurally the same patch the
    // vendored FastLLM twin carries (third_party/gfx906-kernels .../fp8_emu_gemm.hip).
    float loc[MS];
#pragma unroll
    for (int m = 0; m < MS; ++m) loc[m] = 0.0f;
    for (int i = t; i < K4; i += nt) {
      const uint32_t wa = wp[i];
      uint32_t w0, w1;
      fp8x4_to_f16x2x2_w(sl, wa, w0, w1);
#pragma unroll
      for (int m = 0; m < MS; ++m) {
        if (m < M) {
          uint32_t x0, x1;
          if (PRECONV) {
            const uint32_t* __restrict__ arow = a_h2 + (int64_t)m * (K4 * 2);
            x0 = arow[2 * i];
            x1 = arow[2 * i + 1];
          } else {
            fp8x4_to_f16x2x2(sl, ap[(int64_t)m * K4 + i], x0, x1);
          }
          loc[m] = dot2(w0, x0, loc[m]);
          loc[m] = dot2(w1, x1, loc[m]);
        }
      }
    }
    const float wsv = wsr[0];
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) acc[m] = loc[m] * (HAS_A_S ? a_s[m] * wsv : wsv);
    }
  } else {
    for (int kb = t; kb < nkb; kb += nt) {
      const float wsv = wsr[kb];
      float s[MS];
#pragma unroll
      for (int m = 0; m < MS; ++m) {
        s[m] = (m < M) ? (HAS_A_S ? a_s[m * nkb + kb] * wsv : wsv) : 0.0f;
      }
      float loc[MS];
#pragma unroll
      for (int m = 0; m < MS; ++m) loc[m] = 0.0f;

      const int i0 = kb * dpb;
      const int i1 = min(i0 + dpb, K4);
      for (int i = i0; i < i1; ++i) {
        const uint32_t wa = wp[i];
        uint32_t w0, w1;
        fp8x4_to_f16x2x2_w(sl, wa, w0, w1);
#pragma unroll
        for (int m = 0; m < MS; ++m) {
          if (m < M) {
            uint32_t x0, x1;
            if (PRECONV) {
              const uint32_t* __restrict__ arow = a_h2 + (int64_t)m * (K4 * 2);
              x0 = arow[2 * i];
              x1 = arow[2 * i + 1];
            } else {
              fp8x4_to_f16x2x2(sl, ap[(int64_t)m * K4 + i], x0, x1);
            }
            loc[m] = dot2(w0, x0, loc[m]);
            loc[m] = dot2(w1, x1, loc[m]);
          }
        }
      }
#pragma unroll
      for (int m = 0; m < MS; ++m) acc[m] += loc[m] * s[m];
    }
  }

#pragma unroll
  for (int m = 0; m < MS; ++m) {
    if (m < M) red[m * nt + t] = acc[m];
  }
  __syncthreads();
  for (int off = nt >> 1; off > 0; off >>= 1) {
    if (t < off) {
#pragma unroll
      for (int m = 0; m < MS; ++m) {
        if (m < M) red[m * nt + t] += red[m * nt + t + off];
      }
    }
    __syncthreads();
  }

  if (t < M) {
    T o = static_cast<T>(red[t * nt]);
    if (bias != nullptr) o += static_cast<T>(bias[n]);
    out[t * (int64_t)N + n] = o;
  }
}

template <typename T>
void launch_gemv_block(int M, int N, int K4, int nt, int64_t w_stride, int nkb,
                       int dpb, int block_n, bool has_a_s, const uint8_t* a,
                       const uint8_t* w, const uint32_t* a_h2,
                       const float* a_s, const float* w_s, const __half* lut,
                       const T* bias, T* out, hipStream_t stream) {
  const size_t smem = [&]() {
    if (M <= 1) return (size_t)1 * nt * sizeof(float);
    if (M <= 4) return (size_t)4 * nt * sizeof(float);
    return (size_t)kMsMax * nt * sizeof(float);
  }();
  dim3 grid(N), block(nt);
  // Three variants: A pre-widened (W8A8, M >= 2), A widened inline (W8A8,
  // M == 1) and A already fp16 (W8A16, HAS_A_S == false).
#define VLLM_FP8_EMU_GEMV_BLOCK_LAUNCH(MS, PRE, AS)                          \
  fp8_emu_gemv_block_kernel<MS, T, PRE, AS><<<grid, block, smem, stream>>>(  \
      a, w, (PRE) ? a_h2 : nullptr, a_s, w_s, lut, bias, out, M, N, K4,       \
      w_stride, nkb, dpb, block_n)
#define VLLM_FP8_EMU_GEMV_BLOCK_CASE(MS)                                     \
  do {                                                                       \
    if (a_h2 != nullptr) {                                                   \
      if (has_a_s) {                                                         \
        VLLM_FP8_EMU_GEMV_BLOCK_LAUNCH(MS, true, true);                      \
      } else {                                                               \
        VLLM_FP8_EMU_GEMV_BLOCK_LAUNCH(MS, true, false);                     \
      }                                                                      \
    } else {                                                                 \
      VLLM_FP8_EMU_GEMV_BLOCK_LAUNCH(MS, false, true);                       \
    }                                                                        \
    return;                                                                  \
  } while (0)
  if (M <= 1) VLLM_FP8_EMU_GEMV_BLOCK_CASE(1);
  if (M <= 4) VLLM_FP8_EMU_GEMV_BLOCK_CASE(4);
  VLLM_FP8_EMU_GEMV_BLOCK_CASE(kMsMax);
#undef VLLM_FP8_EMU_GEMV_BLOCK_CASE
#undef VLLM_FP8_EMU_GEMV_BLOCK_LAUNCH
}

// ---------------------------------------------------------------------------
// streaming decode kernel, block-scaled: M <= 8
// ---------------------------------------------------------------------------
// The tiled GEMM above costs 375 us for N=4352/K=5120 regardless of M, i.e.
// 63 GB/s = 9% of the 670 GB/s this card reaches on a flat stream.  The
// standalone roofline probe (pmc/gemv_probe.cpp) shows why: the double-buffered
// 32-element K loop is an on-chip pipeline with a serial dependency per chunk
// and only 68 blocks x 128 threads live, and deleting *all* of its global
// loads makes it slower (341.6 vs 320.4 us), so the exposed latency is LDS /
// barrier, not DRAM.
//
// This kernel is shaped like the probe's `k_stream_rows`, which did reach
// 621.7 GB/s at exactly this geometry (grid = N/64, 512 threads/block), and
// since GEMV-OPT-20261025.md P0 like the probe's `gemv_lds` (451 GB/s at
// M=8 with A in LDS slices):
//
//   * one block per `rows` rows of W, one warp per row at a time;
//   * 64 lanes stride K in uint4 (16 fp8 byte) steps, so every W load is a
//     single fully-coalesced 1 KiB request per warp;
//   * no K-carried dependency: each row restarts the accumulator chain, and
//     the K walk is sliced so the W chunk a lane loads next is independent of
//     the chunk it is dotting (the old per-row PREF pipeline retired with the
//     slice structure -- the probe's lds_* geometry ran without one);
//   * `rows` divides `block_n`, so every row of the block reads the same
//     `w_s[nb, :]` row and the per-block_k scales can be folded once per block
//     into LDS as `a_s[m, kb] * w_s[nb, kb]` (identical arithmetic to
//     `fp8_emu_gemv_block_kernel`: `acc[m] += loc[m] * s[m]`);
//   * A is widened into LDS in K-slices (`kStreamSlice` fp16 per row, staged
//     once per slice and reused by every row of the block), so the M*K LUT
//     lookups are paid once per block instead of once per row of W while the
//     staging buffer stays a fixed ~16 KiB instead of growing with M*K -- the
//     old whole-A tile (82 KiB at M=8/K=5120) exceeded the 44 KiB gate and
//     pushed M >= 5 onto the tiled GEMM, which is what
//     docs/perf/GEMV-OPT-20261025.md P0 fixes.
constexpr int kStreamChunk = 16;  // fp8 elements owned by one lane per step
// A slice length in fp8 elements: 1024 = 64 uint4 = exactly one W chunk per
// lane per (slice, row), i.e. 1 KiB of W per row per slice -- the geometry the
// `gemv_probe` lds_* sweep measured 451 GB/s with at M=8 (fp16 stand-in
// weights, docs/perf/GEMV-OPT-20261025.md §1.2).
constexpr int kStreamSlice = 1024;
// Upper bound for the streaming path's dynamic LDS: the A slice
// (MS * kStreamSlice fp16) + folded scales.  The real gate is min(this, device
// LDS per block - 1 KiB), queried once from the device, so a smaller-LDS part
// degrades to the tiled GEMM instead of failing the launch.
constexpr size_t kStreamSmemCap = (size_t)56 * 1024;  // S104 P1: 56 KiB budget

// The gate itself: the device's LDS per block minus the 256-entry LUT and its
// slack, capped at kStreamSmemCap.  Queried once per process for the current
// device (single-device deployment; a second device would reuse the first
// device's limit).
size_t stream_smem_limit() {
  static const size_t lim = []() -> size_t {
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) != hipSuccess ||
        hipGetDeviceProperties(&prop, dev) != hipSuccess ||
        prop.sharedMemPerBlock <= 2 * 1024) {
      return kStreamSmemCap;
    }
    const size_t d = (size_t)prop.sharedMemPerBlock - 1024;  // LUT + slack
    return d < kStreamSmemCap ? d : kStreamSmemCap;
  }();
  return lim;
}

// S40 A1: deepen the W prefetch ring of the streaming GEMV kernels from
// pf[2] to pf[4] (4 slices in flight per lane instead of 2).  Probe evidence
// (ceiling-probe K-E): deep4 vs 1-deep = +20% window at the gate_up shape;
// the ring registers cost +8 per thread at RW=1.  Gate:
// VLLM_DCU_FP8_GEMV_PF4 (default 0 = the pf[2] production pipeline, whose
// code the PF=2 instantiation reproduces verbatim).  Only the RW <= 2
// instantiations take the ring; RW >= 4 doubles the ring registers for no
// probe headroom and stays on pf[2].
static bool gemv_pf4_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_PF4");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

// S103 WP-E: in-process A/B arm override (bound as `set_gemv_arm`).  -1 =
// auto (env/default geometry); positive values pin the selector, so one .so
// can sweep rows/nt/cpl/chains/pk without rebuilds.  Never read before the
// op is called: all consumers treat -1 as "no override".
struct GemvArmOverride {
  int rows = -1, nt = -1, cpl = -1, chains = -1, pk = -1;
};
inline GemvArmOverride& gemv_arm_override() {
  static GemvArmOverride o;
  return o;
}
// S103 WP-B: W lane width in uint4 (16 fp8 = 16 B) per (row, slice step).
// CPL = 1 is the shipped geometry; CPL = 2/4 widens the lane to 32/64 B
// (the READ-CEILING peak band, 32-64 B/lane).  Applied only where the
// scale-group stride divides evenly (cpb % CPL == 0, no group straddle)
// and the LDS gate passes; default 1 = bit-identical dispatch.
static int gemv_cpl() {
  const int ov = gemv_arm_override().cpl;
  if (ov > 0) {
    switch (ov) {
      case 2:
      case 4:
        return ov;
      default:
        return 1;
    }
  }
  static const int cpl = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_CPL");
    const int v = e != nullptr ? std::atoi(e) : 1;
    switch (v) {
      case 2:
      case 4:
        return v;
      default:
        return 1;
    }
  }();
  return cpl;
}

// S103 WP-C: dot2 chain count (1 = shipped 8-deep single accumulator, 4 = four
// chains of two) and the fp16-pair MAC arm for M >= 2.  Both default to the
// shipped behaviour; set_gemv_arm / the two envs pin them for A/B sweeps.
static int gemv_chains() {
  const int ov = gemv_arm_override().chains;
  if (ov > 0) return ov >= 4 ? 4 : 1;
  static const int ch = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_CHAINS");
    const int v = e != nullptr ? std::atoi(e) : 1;
    return v >= 4 ? 4 : 1;
  }();
  return ch;
}

// S115 WP-A: select the cpb == 8 shift specialisation of the GEMV hot paths.
// 0 = today's dispatch (default, byte-identical); 1 = shift-3 instances when
// cpb == 8 (production block_k = 128 / chunk = 16).  Rollback = unset the env.
int gemv_cpb_shift_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_CPB_SHIFT");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

static bool gemv_pk_enabled() {
  const int ov = gemv_arm_override().pk;
  if (ov >= 0 && ov != 1) return false;
  if (ov == 1) return true;
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_PK");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

// ---------------------------------------------------------------------------
// S103 WP-A kill switches (probe builds only; IMPL-20261117 §3).  Each macro's
// default spelling is textually equivalent to the pre-S103 slice body, so a
// build without the defines is bit-identical.  A probe build passes exactly
// one of -DVLLM_GEMV_KILL_A / -DVLLM_GEMV_KILL_LUT / -DVLLM_GEMV_KILL_MAC to
// remove one cost component of the (chunk, m) MAC for M-penalty attribution:
//   KILL_A    : the two A LDS reads (xa/xb take the W chunk in registers, a
//               runtime value the compiler cannot fold, dot2 count unchanged)
//   KILL_LUT  : the 4x 256-entry fp8->fp16 table lookups (raw bit pattern)
//   KILL_MAC  : the 8-deep dot2 chain (cheap fp32 adds that still consume
//               xa/xb and p[], so the A reads and LUT stay in the build)
// The production arm never passes them (.s103/build.sh ships EXTRA_DEFINES
// empty), and the kill paths live in this file only.
// ---------------------------------------------------------------------------
#ifdef VLLM_GEMV_KILL_A
#define VLLM_GEMV_A_READ(ap_, vv_, xa_, xb_) \
  (void)(ap_);                               \
  const uint4 xa_ = (vv_), xb_ = (vv_)
#else
#define VLLM_GEMV_A_READ(ap_, vv_, xa_, xb_) \
  const uint4 xa_ = (ap_)[0], xb_ = (ap_)[1]
#endif

#ifdef VLLM_GEMV_KILL_LUT
#define VLLM_GEMV_LUT_WIDEN(sl_, vv_, p_)                \
  (void)(sl_);                                           \
  (p_)[0] = (vv_).x;                                     \
  (p_)[1] = (vv_).y;                                     \
  (p_)[2] = (vv_).z;                                     \
  (p_)[3] = (vv_).w;                                     \
  (p_)[4] = (vv_).x;                                     \
  (p_)[5] = (vv_).y;                                     \
  (p_)[6] = (vv_).z;                                     \
  (p_)[7] = (vv_).w
#else
#define VLLM_GEMV_LUT_WIDEN(sl_, vv_, p_)                              \
  fp8x4_to_f16x2x2_w((sl_), (vv_).x, (p_)[0], (p_)[1]);                \
  fp8x4_to_f16x2x2_w((sl_), (vv_).y, (p_)[2], (p_)[3]);                \
  fp8x4_to_f16x2x2_w((sl_), (vv_).z, (p_)[4], (p_)[5]);                \
  fp8x4_to_f16x2x2_w((sl_), (vv_).w, (p_)[6], (p_)[7])
#endif

// WP-A3 M3FAST (PK): the 8 pair MACs of one (chunk, m) chain in fp16 via
// v_pk_fma_f16 (full rate) and fold once to fp32; the fp32 dot2 chain is
// issue-bound at M >= 2 (half rate), which is exactly the wall the
// gemv_m3_probe measured (366 GB/s at M=3 vs 645 at M=1).  EXACT (MS == M,
// dispatch-guaranteed) drops the runtime m < M guards so the unroll carries
// no dead slot.  The 16 MACs are split into two fp16 chains (xa, xb) that
// are summed in fp32: fp8 codes peak at 448, so a single product can reach
// 2e5 and a 16-deep fp16 chain saturates at 65504.  Two 8-deep chains
// double the headroom; the path is still NOT bit-identical to the dot2
// route (fp16 rounding, 2^-11 per step), so the gate is max|delta| + an
// inf/NaN scan, not equality (same convention as fp16_gemv_stream_m1).
#ifdef VLLM_GEMV_KILL_MAC
#define VLLM_GEMV_MAC(p_, xa_, xb_, loc_, PK_)                        \
  loc_ = __half2float(*reinterpret_cast<const __half*>(&(p_)[0])) +   \
         __half2float(*reinterpret_cast<const __half*>(&(p_)[4])) +   \
         __half2float(*reinterpret_cast<const __half*>(&(xa_).x)) +   \
         __half2float(*reinterpret_cast<const __half*>(&(xb_).x))
#else
#define VLLM_GEMV_MAC(p_, xa_, xb_, loc_, PK_)                     \
  do {                                                             \
    loc_ = 0.0f;                                                   \
    if constexpr (PK_) {                                           \
      __half2 h0 = __float2half2_rn(0.0f);                         \
      __half2 h1 = __float2half2_rn(0.0f);                         \
      const __half2* wp =                                          \
          reinterpret_cast<const __half2*>((p_));                  \
      const __half2* xap =                                         \
          reinterpret_cast<const __half2*>(&(xa_));                \
      const __half2* xbp =                                         \
          reinterpret_cast<const __half2*>(&(xb_));                \
      _Pragma("unroll")                                            \
      for (int q = 0; q < 4; ++q)                                  \
        h0 = __hfma2(wp[q], xap[q], h0);                           \
      _Pragma("unroll")                                            \
      for (int q = 0; q < 4; ++q)                                  \
        h1 = __hfma2(wp[4 + q], xbp[q], h1);                       \
      loc_ = (__half2float(h0.x) + __half2float(h0.y)) +           \
             (__half2float(h1.x) + __half2float(h1.y));            \
    } else {                                                       \
      loc_ = dot2((p_)[0], (xa_).x, loc_);                         \
      loc_ = dot2((p_)[1], (xa_).y, loc_);                         \
      loc_ = dot2((p_)[2], (xa_).z, loc_);                         \
      loc_ = dot2((p_)[3], (xa_).w, loc_);                         \
      loc_ = dot2((p_)[4], (xb_).x, loc_);                         \
      loc_ = dot2((p_)[5], (xb_).y, loc_);                         \
      loc_ = dot2((p_)[6], (xb_).z, loc_);                         \
      loc_ = dot2((p_)[7], (xb_).w, loc_);                         \
    }                                                              \
  } while (0)
#endif

// S103 WP-C: the same 8 MACs as VLLM_GEMV_MAC, but the fp32 dot2 chain is
// split into CH independent accumulators (CH = 4) and summed pairwise.  The
// 8-deep single-accumulator chain is issue/latency bound at M >= 2 -- WP-A's
// kill_mac arm measured 19% of the M=4 step time sitting in it -- so breaking
// it into 4 chains of 2 cuts the fetch wait from 8 deep to 2 deep for 4 extra
// VGPRs.  NOT bit-identical to CH = 1 (different accumulation order): the
// numeric gate is max|delta| against the CH = 1 arm (same convention as PK).
// PK keeps its own two-chain fp16 form (CH only shapes the fp32 route).
#define VLLM_GEMV_MAC_CH(p_, xa_, xb_, loc_, PK_, CH_)                       \
  do {                                                                       \
    if constexpr ((CH_) >= 4 && !(PK_)) {                                    \
      float l0_ = 0.0f, l1_ = 0.0f, l2_ = 0.0f, l3_ = 0.0f;                  \
      l0_ = dot2((p_)[0], (xa_).x, l0_);                                     \
      l0_ = dot2((p_)[4], (xb_).x, l0_);                                     \
      l1_ = dot2((p_)[1], (xa_).y, l1_);                                     \
      l1_ = dot2((p_)[5], (xb_).y, l1_);                                     \
      l2_ = dot2((p_)[2], (xa_).z, l2_);                                     \
      l2_ = dot2((p_)[6], (xb_).z, l2_);                                     \
      l3_ = dot2((p_)[3], (xa_).w, l3_);                                     \
      l3_ = dot2((p_)[7], (xb_).w, l3_);                                     \
      loc_ = (l0_ + l1_) + (l2_ + l3_);                                      \
    } else {                                                                 \
      VLLM_GEMV_MAC(p_, xa_, xb_, loc_, PK_);                                \
    }                                                                        \
  } while (0)

template <int PF, int MS, int RW, typename T, bool PK = false,
          bool EXACT = false, int CPL = 1, int CH = 1, int kCpbShift = -1>
__global__ void fp8_emu_gemv_stream_block_kernel(
    const uint8_t* __restrict__ a,      // [M, K] fp8 (a16 == 0) or fp16 (a16)
    const uint8_t* __restrict__ w,      // [N, K], row stride w_stride
    const float* __restrict__ a_s,      // [M, nkb]
    const float* __restrict__ w_s,      // [cdiv(N, block_n), nkb]
    const __half* __restrict__ lut,     // [256]
    const T* __restrict__ bias,         // [N] | null
    T* __restrict__ out,                // [M, N]
    const int M, const int N, const int K, const int64_t w_stride,
    const int rows, const int nkb, const int block_n, const int cpb,
    const int a16) {
  // Dynamic LDS layout: the [MS][kStreamSlice] fp16 A slice first (on the
  // __align__(16) dynamic base, so both the uint4 staging and the uint4 MAC
  // reads stay 16 B aligned), then the [M][nkb] folded scales.  The scales are
  // staged once per block: M*nkb*4 bytes (1.3 KiB at the production
  // block_k = 128), independent of the slice loop.
  extern __shared__ __align__(16) uint32_t dyn[];
  // S103 WP-C: the slice (and so the staged A window) is CPL-wide; the scales
  // follow it at the same offset rule.
  constexpr int kSlice = CPL * kStreamSlice;
  __half* sA = reinterpret_cast<__half*>(dyn);  // [MS][kSlice]
  float* sscale =
      reinterpret_cast<float*>(sA + (int64_t)MS * kSlice);  // [M][nkb]
  __shared__ __half sl[256];

  constexpr int kSliceChunks = kSlice / (CPL * kStreamChunk);  // W uint4/lane
  constexpr int kSliceDw = kSlice / 4;   // fp8 dwords per slice row
  constexpr int kSliceV8 = kSlice / 8;   // fp16 uint4 per slice row (a16)
  static_assert(kSliceChunks == 64,
                "one W uint4 per lane per (row, slice): the prefetch pipeline "
                "below relies on it");

  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;
  const int K4 = K >> 2;

  fp8_lut_stage(sl, lut, nt);
  __syncthreads();  // also orders the LUT store above

  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);

  // One accumulator bank per owned row: the slice-outer walk keeps all RW
  // rows of the warp in flight simultaneously, so their partial sums cannot
  // share registers (the row-outer old kernel restarted acc[] per row).
  float acc[RW][MS];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
#pragma unroll
    for (int m = 0; m < MS; ++m) acc[rr][m] = 0.0f;
  }

  {  // Folded per-block_k scales: rows divides block_n, so one w_s row.
    const int nb = (int)(((int64_t)n0) / block_n);
    const float* __restrict__ wsr = w_s + (int64_t)nb * nkb;
    const int tot = (EXACT ? MS : M) * nkb;
    for (int i = t; i < tot; i += nt) {
      const int m = i / nkb;
      const int kb = i - m * nkb;
      sscale[i] = (a16 != 0) ? wsr[kb] : a_s[(int64_t)m * nkb + kb] * wsr[kb];
    }
  }

  const uint32_t* __restrict__ a32 = reinterpret_cast<const uint32_t*>(a);
  // W chunk pipeline: the chunk a lane will dot in slice s is loaded two
  // slices ahead into rotating registers.  The slice loop cannot hoist the
  // global loads across its __syncthreads() on its own, so without this the
  // ~600-cycle DRAM latency sits exposed behind the staging barrier of every
  // slice (M=1 gateup: 441 -> 494 GB/s with the pipeline).  The slice loop is
  // peeled by two below so the buffer subscript is a literal -- a runtime
  // `pf[pre & 1]` spills to scratch and measured ~2x slower than no pipeline
  // at all (M=1: 241 GB/s).  kSliceChunks == 64 makes the (row, chunk) ->
  // lane mapping 1:1, so one uint4 per register slot per row is exact.
  uint4 pf[PF][RW][CPL];
#pragma unroll
  for (int pre = 0; pre < PF; ++pre) {
    const int sp = pre * kSlice;
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
#pragma unroll
      for (int c = 0; c < CPL; ++c) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row < N && sp + (c * 64 + lane) * kStreamChunk < K) {
          v = wv[(((int64_t)row * w_stride) >> 4) + (sp >> 4) + c * 64 + lane];
        }
        pf[pre][rr][c] = v;
      }
    }
  }

  // One slice body: stage A[s0..], consume pf[B] (slice s0's chunks), refill
  // pf[B] with slice REFILL's chunks.  Both __syncthreads() sit at slice
  // granularity, outside every warp-divergent branch, so the out-of-range
  // rows of the last block only skip compute.
// S103 verification probe: compile-time so the staging loop disappears from
// the probe arm entirely.
#ifdef VLLM_GEMV_KILL_ASTAGE
  constexpr bool kKillAstage = true;
#else
  constexpr bool kKillAstage = false;
#endif

#define VLLM_FP8_STREAM_SLICE(S0, B, REFILL, FULL)                           \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int sl_el_ = min(kSlice, K - s0_);                                 \
    const int totc_ = sl_el_ >> 4;                                           \
    const int chunks_ = min(kSliceChunks, totc_ / CPL);                      \
    /* S103 verification: VLLM_GEMV_KILL_ASTAGE removes the per-slice A */   \
    /* staging (the copy into LDS) while keeping the barriers and the MAC */ \
    /* untouched, so a probe build can tell "paying to move A" from */       \
    /* "paying to compute with A".  Probe-only; never in a shipped arm. */    \
    if (kKillAstage) {                                                       \
      /* probe arm: stage nothing, keep the barriers */                      \
    } else if (a16 != 0) {                                                   \
      const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);      \
      uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);                 \
      const int full_ = sl_el_ >> 3;                                         \
      const int mrows_ = EXACT ? MS : M;                                     \
      for (int i = t; i < mrows_ * kSliceV8; i += nt) {                      \
        const int m = i / kSliceV8;                                          \
        const int v = i - m * kSliceV8;                                      \
        uint4 val = make_uint4(0u, 0u, 0u, 0u);                              \
        if (v < full_) val = av[m * (K >> 3) + (s0_ >> 3) + v];              \
        sv[m * kSliceV8 + v] = val;                                          \
      }                                                                      \
    } else {  /* each fp8 dword widens once per block, as before. */         \
      const int full_ = sl_el_ >> 2;                                         \
      uint32_t* __restrict__ sv = reinterpret_cast<uint32_t*>(sA);           \
      for (int i = t; i < M * kSliceDw; i += nt) {                           \
        const int m = i / kSliceDw;                                          \
        const int d = i - m * kSliceDw;                                      \
        uint32_t lo = 0, hi = 0;                                             \
        if (d < full_) {                                                     \
          fp8x4_to_f16x2x2(sl, a32[(int64_t)m * K4 + (s0_ >> 2) + d], lo, hi); \
        }                                                                    \
        uint32_t* dst = sv + m * (kSlice >> 1) + 2 * d;                      \
        dst[0] = lo;                                                         \
        dst[1] = hi;                                                         \
      }                                                                      \
    }                                                                        \
    __syncthreads();                                                         \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row = n0 + warp + rr * nwarp;                                \
      uint4 vvc[CPL];                                                        \
      _Pragma("unroll")                                                      \
      for (int c = 0; c < CPL; ++c) vvc[c] = pf[B][rr][c];                   \
      /* Refill this buffer for slice REFILL (its next use).  The loads */   \
      /* are independent of sA, so they issue before this slice's */         \
      /* compute. */                                                          \
      const int s2_ = (REFILL);                                              \
      _Pragma("unroll")                                                      \
      for (int c = 0; c < CPL; ++c) {                                        \
        uint4 vn = make_uint4(0u, 0u, 0u, 0u);                               \
        if (s2_ < K && row < N &&                                            \
            s2_ + (c * 64 + lane) * kStreamChunk < K) {                     \
          vn = wv[(((int64_t)row * w_stride) >> 4) + (s2_ >> 4) +            \
                  c * 64 + lane];                                           \
        }                                                                    \
        pf[B][rr][c] = vn;                                                   \
      }                                                                      \
      if (row < N) {  /* per-pass lane bound below; no barrier behind it */  \
        /* P1: the widened chunk feeds the rows in groups of four, so one */ \
        /* chunk's 8 W registers cover the whole M range instead of one */   \
        /* accumulator group per pass (the M >= 5 instantiation runs the */  \
        /* two groups back to back on the same p[]).  Pass c covers chunks */ \
        /* [c*64, c*64+64) of the slice, so every pass stays contiguous */   \
        /* across the wave -- exactly the CPL = 1 map at c = 0.  The MAC */  \
        /* is VLLM_GEMV_MAC_CH: the fp32 dot2 chain (CH = 1, or four */      \
        /* independent chains at CH = 4), the M3FAST PK fp16-pair chain */   \
        /* when PK, and the S103 WP-A kill arms. */                          \
        _Pragma("unroll")                                                    \
        for (int c = 0; c < CPL; ++c) {                                      \
          /* Pass c owns chunks [c*64, c*64+64); a partial slice bounds it. */\
          if (!(FULL) && lane >= min(64, totc_ - c * 64)) continue;          \
          const int kbc = gemv_scale_block_idx(                              \
              (s0_ >> 4) + c * 64 + lane, cpb, kCpbShift);                   \
          uint32_t p[8];                                                     \
          VLLM_GEMV_LUT_WIDEN(sl, vvc[c], p);                                \
          _Pragma("unroll")                                                  \
          for (int g = 0; g < (MS + 3) / 4; ++g) {                           \
            _Pragma("unroll")                                                \
            for (int m = 4 * g; m < (4 * g + 4 < MS ? 4 * g + 4 : MS); ++m) {\
              if (EXACT || m < M) {                                          \
                const uint4* __restrict__ ap =                               \
                    reinterpret_cast<const uint4*>(                          \
                        sA + (int64_t)m * kSlice +                           \
                        (c * 64 + lane) * kStreamChunk);                     \
                VLLM_GEMV_A_READ(ap, vvc[c], xa, xb);                        \
                float l;                                                     \
                VLLM_GEMV_MAC_CH(p, xa, xb, l, PK, CH);                      \
                acc[rr][m] += l * sscale[m * nkb + kbc];                     \
              }                                                              \
            }                                                                \
          }                                                                  \
        }                                                                    \
      }                                                                      \
    }                                                                        \
    __syncthreads();                                                         \
  } while (0)

  // K walk, peeled by two slices so pf's buffer index is a literal.  Invariant
  // on entry to a body: pf[B] holds slice (S0) iff (S0 / kSlice) % 2 == B.
  // S40 A1: PF == 4 runs the same body peeled by four (buffers 0..3 literal,
  // invariant pf[B] holds slice S0 iff (S0 / kSlice) % 4 == B); the
  // PF == 2 path below is the original production text, unchanged.
  int s0 = 0;
  if (PF >= 4) {
    for (; s0 + 4 * kSlice <= K; s0 += 4 * kSlice) {
      VLLM_FP8_STREAM_SLICE(s0, 0, s0 + 4 * kSlice, true);
      VLLM_FP8_STREAM_SLICE(s0 + kSlice, 1, s0 + 5 * kSlice, true);
      VLLM_FP8_STREAM_SLICE(s0 + 2 * kSlice, 2, s0 + 6 * kSlice, true);
      VLLM_FP8_STREAM_SLICE(s0 + 3 * kSlice, 3, s0 + 7 * kSlice, true);
    }
    if (s0 < K) {
      VLLM_FP8_STREAM_SLICE(s0, 0, s0 + 4 * kSlice, false);
      s0 += kSlice;
      if (s0 < K) {
        VLLM_FP8_STREAM_SLICE(s0, 1, s0 + 4 * kSlice, false);
        s0 += kSlice;
        if (s0 < K) {
          VLLM_FP8_STREAM_SLICE(s0, 2, s0 + 4 * kSlice, false);
          s0 += kSlice;
          if (s0 < K) VLLM_FP8_STREAM_SLICE(s0, 3, s0 + 4 * kSlice, false);
        }
      }
    }
  } else {
    for (; s0 + 2 * kSlice <= K; s0 += 2 * kSlice) {
      VLLM_FP8_STREAM_SLICE(s0, 0, s0 + 2 * kSlice, true);
      VLLM_FP8_STREAM_SLICE(s0 + kSlice, 1, s0 + 3 * kSlice, true);
    }
    if (s0 < K) {
      VLLM_FP8_STREAM_SLICE(s0, 0, s0 + 2 * kSlice, false);
      s0 += kSlice;
      if (s0 < K) VLLM_FP8_STREAM_SLICE(s0, 1, s0 + 2 * kSlice, false);
    }
  }
#undef VLLM_FP8_STREAM_SLICE

  // Cross-lane reduction; lane 0 owns the row.  The K walk reconverged above,
  // and `row >= N` is warp-uniform.
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (EXACT || m < M) {
        float v = acc[rr][m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) {
          T o = static_cast<T>(v);
          if (bias != nullptr) o += static_cast<T>(bias[row]);
          out[(int64_t)m * N + row] = o;
        }
      }
    }
  }
}

// Highest MS instantiation `dispatch_gemv_stream` will use for this M.  The
// slice buffer is sized by the template parameter, so the host-side LDS gate
// has to match it.
int gemv_m3fast_enabled();  // defined next to dispatch_gemv_stream

int stream_ms_for(int M) {
  if (M <= 1) return 1;
  if (M <= 2) return 2;
  if (M <= 4) return (M == 3 && gemv_m3fast_enabled()) ? 3 : 4;
  return kMsMax;
}

// ---------------------------------------------------------------------------
// S30c WP2-N level 2: M == 1 specialization of the streaming decode kernel.
// ---------------------------------------------------------------------------
// Same slice/pipeline geometry as `fp8_emu_gemv_stream_block_kernel`, with the
// M dimension stripped: A is one row (the W8A16 route's fp16 activation), the
// folded-scale table is [nkb] (no [M][nkb] 2-D staging or a_s multiply), the
// MAC loop carries one accumulator per owned row (no [MS] bank, no `m < M`
// predication, no per-M register groups), and the A-stage loop copies a
// single 2 KiB fp16 slice.  Frees the registers the [RW][MS] accumulator bank
// used and removes the M-dim LDS indexing from the inner dot loop.
// Gate: VLLM_DCU_FP8_GEMV_M1 (default 0; W8A16 dispatch, M == 1 only).
// S40 A1: PF selects the W prefetch ring depth (2 = production text, 4 =
// VLLM_DCU_FP8_GEMV_PF4=1); see gemv_pf4_enabled above.
template <int PF, int RW, int CPL, typename T, int kCpbShift = -1>
__global__ void fp8_emu_gemv_stream_m1_kernel(
    const uint8_t* __restrict__ a,      // [1, K] fp16 (W8A16 route)
    const uint8_t* __restrict__ w,      // [N, K], row stride w_stride
    const float* __restrict__ w_s,      // [cdiv(N, block_n), nkb]
    const __half* __restrict__ lut,     // [256]
    const T* __restrict__ bias,         // [N] | null
    T* __restrict__ out,                // [1, N]
    const int N, const int K, const int64_t w_stride, const int rows,
    const int nkb, const int block_n, const int cpb, const int seg_len,
    float* __restrict__ partial) {
  // S37 A3 split-K: with partial != nullptr the grid is (blocks, S) and
  // block (x, y) scans only its segment [y*seg_len, ...) of K; the
  // warp-reduced fp32 result lands in partial[y * N + row] (no bias, no
  // T cast -- the reduce kernel does both).  The plain path passes
  // seg_len = K with grid.y = 1 and partial = nullptr, which reproduces
  // the pre-splitk kernel bit-for-bit.  All slice/chunk/scale indexing
  // below stays in ABSOLUTE k, so the folded-scale kb and the W/A offsets
  // are unchanged.
  const int seg = (int)blockIdx.y;
  const int k0 = seg * seg_len;
  const int k1 = (seg == (int)gridDim.y - 1) ? K : k0 + seg_len;
  const int Kend = k1;
  extern __shared__ __align__(16) uint32_t dyn[];
  __half* sA = reinterpret_cast<__half*>(dyn);  // [kStreamSlice]
  __shared__ __half sl[256];

  // S103 WP-B: CPL widens the lane to CPL uint4 (16 B) of W per (row, slice
  // step); the slice grows with it so the (row, chunk) -> lane map stays 1:1
  // and the peel/pipeline construction is unchanged in slice units.
  constexpr int kSlice = CPL * kStreamSlice;
  constexpr int kSliceChunks = kSlice / (CPL * kStreamChunk);  // W uint4/lane
  constexpr int kSliceV8 = kSlice / 8;  // fp16 uint4 per A slice
  static_assert(kSliceChunks == 64,
                "one W uint4 per lane per (row, slice): the prefetch pipeline "
                "below relies on it");

  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;

  fp8_lut_stage(sl, lut, nt);
  __syncthreads();

  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);

  float acc[RW];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) acc[rr] = 0.0f;

  {  // Folded per-block_k scales: rows divides block_n, so one w_s row.
    const int nb = (int)(((int64_t)n0) / block_n);
    const float* __restrict__ wsr = w_s + (int64_t)nb * nkb;
    float* sscale = reinterpret_cast<float*>(sA + kSlice);  // [nkb]
    for (int kb = t; kb < nkb; kb += nt) sscale[kb] = wsr[kb];
  }

  const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
  uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);

  // W chunk pipeline, identical to variant 1 (two slices ahead, literal
  // buffer subscript via the peel-by-two slice loop); CPL uint4 per lane.
  uint4 pf[PF][RW][CPL];
#pragma unroll
  for (int pre = 0; pre < PF; ++pre) {
    const int sp = k0 + pre * kSlice;
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
#pragma unroll
      for (int c = 0; c < CPL; ++c) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row < N && sp + (c * 64 + lane) * kStreamChunk < Kend) {
          v = wv[(((int64_t)row * w_stride) >> 4) + (sp >> 4) + c * 64 + lane];
        }
        pf[pre][rr][c] = v;
      }
    }
  }

#define VLLM_FP8_STREAM_M1_SLICE(S0, B, REFILL, FULL)                        \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int sl_el_ = min(kSlice, Kend - s0_);                              \
    const int totc_ = sl_el_ >> 4;                                           \
    const int chunks_ = min(kSliceChunks, totc_ / CPL);                      \
    /* A is one fp16 row: copy this slice's uint4s, no M loop. */            \
    const int full_ = sl_el_ >> 3;                                           \
    for (int v = t; v < kSliceV8; v += nt) {                                 \
      uint4 val = make_uint4(0u, 0u, 0u, 0u);                                \
      if (v < full_) val = av[(s0_ >> 3) + v];                               \
      sv[v] = val;                                                           \
    }                                                                        \
    __syncthreads();                                                         \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row = n0 + warp + rr * nwarp;                                \
      uint4 vvc[CPL];                                                        \
      _Pragma("unroll")                                                      \
      for (int c = 0; c < CPL; ++c) vvc[c] = pf[B][rr][c];                   \
      const int s2_ = (REFILL);                                              \
      _Pragma("unroll")                                                      \
      for (int c = 0; c < CPL; ++c) {                                        \
        uint4 vn = make_uint4(0u, 0u, 0u, 0u);                               \
        if (s2_ < Kend && row < N &&                                          \
            s2_ + (c * 64 + lane) * kStreamChunk < Kend) {                  \
          vn = wv[(((int64_t)row * w_stride) >> 4) + (s2_ >> 4) +            \
                  c * 64 + lane];                                           \
        }                                                                    \
        pf[B][rr][c] = vn;                                                   \
      }                                                                      \
      if (row < N) {                                                       \
        /* One uint4 pair of A per c pass (b128 LDS); pass c covers the     \
         * slice's chunk range [c*64, c*64+64), so each pass stays           \
         * contiguous across the wave. */                                    \
        float loc = 0.0f;                                                    \
        _Pragma("unroll")                                                    \
        for (int c = 0; c < CPL; ++c) {                                      \
          /* Pass c owns chunks [c*64, c*64+64); a partial slice bounds it. */\
          if (!(FULL) && lane >= min(64, totc_ - c * 64)) continue;          \
          uint32_t p[8];                                                     \
          VLLM_GEMV_LUT_WIDEN(sl, vvc[c], p);                                \
          const uint4* __restrict__ ap = reinterpret_cast<const uint4*>(     \
              sA + (c * 64 + lane) * kStreamChunk);                          \
          VLLM_GEMV_A_READ(ap, vvc[c], xa, xb);                              \
          float lc = 0.0f;                                                   \
          VLLM_GEMV_MAC(p, xa, xb, lc, false);                               \
          const int kbc = gemv_scale_block_idx(                              \
              (s0_ >> 4) + c * 64 + lane, cpb, kCpbShift);                   \
          loc += lc * reinterpret_cast<const float*>(sA + kSlice)[kbc];      \
        }                                                                    \
        acc[rr] += loc;                                                      \
      }                                                                      \
    }                                                                        \
    __syncthreads();                                                         \
  } while (0)

  int s0 = k0;
  if (PF >= 4) {
    // Peel-by-4: buffer B holds slice S0 iff (S0 - k0) / kSlice % 4 == B
    // (buffers fill k0-relative, so the tail below keeps literal subscripts
    // for every split-K segment offset too).
    for (; s0 + 4 * kSlice <= Kend; s0 += 4 * kSlice) {
      VLLM_FP8_STREAM_M1_SLICE(s0, 0, s0 + 4 * kSlice, true);
      VLLM_FP8_STREAM_M1_SLICE(s0 + kSlice, 1, s0 + 5 * kSlice, true);
      VLLM_FP8_STREAM_M1_SLICE(s0 + 2 * kSlice, 2, s0 + 6 * kSlice, true);
      VLLM_FP8_STREAM_M1_SLICE(s0 + 3 * kSlice, 3, s0 + 7 * kSlice, true);
    }
    if (s0 < Kend) {
      VLLM_FP8_STREAM_M1_SLICE(s0, 0, s0 + 4 * kSlice, false);
      s0 += kSlice;
      if (s0 < Kend) {
        VLLM_FP8_STREAM_M1_SLICE(s0, 1, s0 + 4 * kSlice, false);
        s0 += kSlice;
        if (s0 < Kend) {
          VLLM_FP8_STREAM_M1_SLICE(s0, 2, s0 + 4 * kSlice, false);
          s0 += kSlice;
          if (s0 < Kend) VLLM_FP8_STREAM_M1_SLICE(s0, 3, s0 + 4 * kSlice, false);
        }
      }
    }
  } else {
    for (; s0 + 2 * kSlice <= Kend; s0 += 2 * kSlice) {
      VLLM_FP8_STREAM_M1_SLICE(s0, 0, s0 + 2 * kSlice, true);
      VLLM_FP8_STREAM_M1_SLICE(s0 + kSlice, 1, s0 + 3 * kSlice, true);
    }
    if (s0 < Kend) {
      VLLM_FP8_STREAM_M1_SLICE(s0, 0, s0 + 2 * kSlice, false);
      s0 += kSlice;
      if (s0 < Kend) VLLM_FP8_STREAM_M1_SLICE(s0, 1, s0 + 2 * kSlice, false);
    }
  }
#undef VLLM_FP8_STREAM_M1_SLICE

#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
    float v = acc[rr];
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
    if (lane == 0) {
      if (partial != nullptr) {
        // S37 A3 split-K: fp32 segment partial, no bias, no T cast.
        partial[(size_t)seg * N + row] = v;
      } else {
        T o = static_cast<T>(v);
        if (bias != nullptr) o += static_cast<T>(bias[row]);
        out[row] = o;
      }
    }
  }
}

// S37 A3: fixed-order segment reduce for the split-K GEMV.  Sums the fp32
// partials in segment order s = 0..S-1 (the same order the slices would
// have arrived in the unsplit kernel), then bias + T cast.
template <typename T>
__global__ void reduce_splitk_m1_kernel(const float* __restrict__ partial,
                                        const T* __restrict__ bias,
                                        T* __restrict__ out, const int N,
                                        const int S) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  float v = 0.0f;
  for (int s = 0; s < S; ++s) v += partial[(size_t)s * N + n];
  if (bias != nullptr) v += static_cast<float>(bias[n]);
  out[n] = static_cast<T>(v);
}

template <int PF, int RW, int CPL, typename T, int kCpbShift = -1>
void launch_gemv_stream_m1(int N, int K, int64_t w_stride, int rows, int nt,
                           int nkb, int block_n, int cpb, const uint8_t* A,
                           const uint8_t* W, const float* w_s,
                           const __half* lut, const T* bias, T* C,
                           hipStream_t stream) {
  // One A slice (fp16, CPL-wide) + the [nkb] folded scales.
  const size_t smem = (size_t)CPL * kStreamSlice * sizeof(__half) +
                      (size_t)nkb * sizeof(float);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
  fp8_emu_gemv_stream_m1_kernel<PF, RW, CPL, T, kCpbShift>
      <<<grid, block, smem, stream>>>(
          A, W, w_s, lut, bias, C, N, K, w_stride, rows, nkb, block_n, cpb, K,
          nullptr);
}

// M == 1 dispatch of the m1 kernel; rows/nt come from `stream_block_select`
// (the P2 rows override keeps working), so RW mirrors dispatch_gemv_stream.

// S37 A3 split-K gate (construction §3.3): VLLM_DCU_FP8_GEMV_SPLITK holds
// the segment count S (2 or 3) when non-zero; default 0 = the unsplit
// production path, bit-identical.  Shape gate inside the dispatch: M == 1
// (the m1 route), N <= 2048, 4096 <= K <= 8192 and K % S == 0: o
// (6144x1280) and qkv (5120x2048) are in; gateup (N=8704) and down
// (K=17408) stay on the production path per the design's shape table.
static int splitk_segments() {
  static const int s = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_SPLITK");
    if (e == nullptr) return 0;
    const int v = std::atoi(e);
    return (v == 2 || v == 3) ? v : 0;
  }();
  return s;
}

// Workspace: (S, N) fp32 partials.  Decode runs single-stream per device;
// concurrent multi-stream use of the same (S, N) would race -- recorded as
// a known limitation in the S37 ledger (design §3.3).  The pointer is cached
// for the lifetime of the process, so it also assumes one device per process
// (the first one to reach this function).
static float* splitk_workspace() {
  static float* ws = []() {
    float* p = nullptr;
    if (hipMalloc(&p, 3 * 2048 * sizeof(float)) != hipSuccess) return (float*)nullptr;
    return p;
  }();
  return ws;
}

// Rows per warp of the streaming GEMV family: a block's `rows` rows are split
// over `nt / 64` warps, so the quotient must be exactly one of the compiled RW
// instantiations (1, 2, 4, 8).  A geometry that does not divide would leave the
// surplus rows of every block unwritten (or, for the `rows`-strided variant,
// spill them into the next w_s window) -- reject it, never clamp.
int gemv_rw(int rows, int nt) {
  TORCH_CHECK(nt >= 64 && (nt % 64) == 0 && rows > 0,
              "fp8_emu: streaming GEMV needs rows > 0 and a block size that is "
              "a multiple of 64, got rows=",
              rows, " nt=", nt);
  const int nwarp = nt >> 6;
  const int rw = rows / nwarp;
  TORCH_CHECK(rows % nwarp == 0 && (rw == 1 || rw == 2 || rw == 4 || rw == 8),
              "fp8_emu: streaming GEMV needs rows to be a whole number of "
              "compiled rows-per-warp (1/2/4/8) times the warp count, got "
              "rows=",
              rows, " nt=", nt, " (RW=", rw, ")");
  return rw;
}

template <typename T>
void dispatch_gemv_stream_m1(int N, int K, int64_t w_stride, int rows, int nt,
                             int nkb, int block_n, int cpb, int cpl,
                             const uint8_t* A,
                             const uint8_t* W, const float* w_s,
                             const __half* lut, const T* bias, T* C,
                             hipStream_t stream) {
  const int rw = gemv_rw(rows, nt);
  // S115 WP-A: cpb == 8 shift arm (see dispatch_gemv_stream).
  const bool sh8 = gemv_cpb_shift_enabled() && cpb == 8;
  // S103 WP-B: CPL gate.  The scale-group stride (cpb chunks) must divide the
  // lane width (no group straddle); only the RW <= 2 geometries carry CPL > 1
  // (instantiation budget); the LDS gate keeps the CPL-wide A slice inside
  // the same budget as the shipped slice.  Any miss falls back to CPL = 1,
  // i.e. the shipped, bit-identical arm.
  if (cpl > 1) {
    const size_t smem = (size_t)cpl * kStreamSlice * sizeof(__half) +
                        (size_t)nkb * sizeof(float);
    if ((cpb % cpl) != 0 || rw > 2 || cpl > 4 ||
        smem > stream_smem_limit())
      cpl = 1;
  }
  if (cpl > 1) {
    // CPL arm: no split-K (S37's segment offsets align to the shipped slice
    // only).  PF follows the shipped rule (PF=4 for rw <= 2).
// S115 WP-A: one generic marcro body, `SHIFTv` picked by the caller.
#define S103_M1_LAUNCH(PFv, RWv, CPLv, SHIFTv)                               \
  launch_gemv_stream_m1<PFv, RWv, CPLv, T, SHIFTv>(                          \
      N, K, w_stride, rows, nt, nkb, block_n, cpb, A, W, w_s, lut, bias, C,   \
      stream)
#define S103_M1_CPL_CASE(CPLv, SHIFTv)                                       \
  do {                                                                       \
    if (gemv_pf4_enabled()) {                                                \
      if (rw == 1)                                                           \
        S103_M1_LAUNCH(4, 1, CPLv, SHIFTv);                                   \
      else                                                                   \
        S103_M1_LAUNCH(4, 2, CPLv, SHIFTv);                                   \
    } else {                                                                 \
      if (rw == 1)                                                           \
        S103_M1_LAUNCH(2, 1, CPLv, SHIFTv);                                   \
      else                                                                   \
        S103_M1_LAUNCH(2, 2, CPLv, SHIFTv);                                   \
    }                                                                        \
  } while (0)
    switch (cpl) {
      case 2:
        if (sh8) S103_M1_CPL_CASE(2, 3);
        S103_M1_CPL_CASE(2, -1);
        break;
      case 4:
        if (sh8) S103_M1_CPL_CASE(4, 3);
        S103_M1_CPL_CASE(4, -1);
        break;
      default: cpl = 1; break;
    }
    if (cpl > 1) return;
#undef S103_M1_CPL_CASE
#undef S103_M1_LAUNCH
  }
  const int S = splitk_segments();
  // A split-K segment must start on a kStreamChunk boundary: every W chunk /
  // A slice index below is derived from the absolute K offset with a shift.
  const bool splitk_ok = S > 1 && N <= 2048 && K >= 4096 && K <= 8192 &&
                         K % S == 0 && ((K / S) % kStreamChunk) == 0;
  // S40 A1: PF=4 ring only for the RW <= 2 geometries (rw > 2 keeps pf[2]).
#define VLLM_M1_DISPATCH(PFv)                                                \
  do {                                                                       \
    if (splitk_ok) {                                                         \
      const size_t smem = (size_t)kStreamSlice * sizeof(__half) +            \
                          (size_t)nkb * sizeof(float);                       \
      float* ws = splitk_workspace();                                        \
      if (ws != nullptr) {                                                   \
        const int seg_len = K / S;                                           \
        dim3 grid((N + rows - 1) / rows, S);                                 \
        dim3 block(nt);                                                      \
        switch (rw) {                                                        \
          case 1:                                                            \
            fp8_emu_gemv_stream_m1_kernel<PFv, 1, 1, T>                         \
                <<<grid, block, smem, stream>>>(                             \
                    A, W, w_s, lut, nullptr, C, N, K, w_stride, rows, nkb,   \
                    block_n, cpb, seg_len, ws);                              \
            break;                                                           \
          case 2:                                                            \
            fp8_emu_gemv_stream_m1_kernel<PFv, 2, 1, T>                         \
                <<<grid, block, smem, stream>>>(                             \
                    A, W, w_s, lut, nullptr, C, N, K, w_stride, rows, nkb,   \
                    block_n, cpb, seg_len, ws);                              \
            break;                                                           \
          case 4:                                                            \
            /* PF=4 is only ever dispatched at rw <= 2 (see the gate below) */\
            fp8_emu_gemv_stream_m1_kernel<2, 4, 1, T>                           \
                <<<grid, block, smem, stream>>>(                             \
                    A, W, w_s, lut, nullptr, C, N, K, w_stride, rows, nkb,   \
                    block_n, cpb, seg_len, ws);                              \
            break;                                                           \
          default:  /* rw == 8; PF=4 never dispatched at rw > 2 */            \
            fp8_emu_gemv_stream_m1_kernel<2, 8, 1, T>                           \
                <<<grid, block, smem, stream>>>(                             \
                    A, W, w_s, lut, nullptr, C, N, K, w_stride, rows, nkb,   \
                    block_n, cpb, seg_len, ws);                              \
            break;                                                           \
        }                                                                    \
        /* grid.y = S: every segment ran in one launch (blockIdx.y drives   \
         * the segment bounds); the fixed-order reduce finishes bias + cast. */\
        reduce_splitk_m1_kernel<T><<<(N + 255) / 256, 256, 0, stream>>>(     \
            ws, bias, C, N, S);                                              \
        return;                                                              \
      }                                                                      \
    }                                                                        \
    /* S115 WP-A: shift-3 first (rw <= 2 only: the production geometry), */  \
    /* generic division as the fallback. */                                  \
    if (sh8 && rw <= 1) {                                                    \
      launch_gemv_stream_m1<PFv, 1, 1, T, 3>(N, K, w_stride, rows, nt, nkb,  \
                                             block_n, cpb, A, W, w_s, lut,   \
                                             bias, C, stream);               \
      return;                                                                \
    }                                                                        \
    if (sh8 && rw == 2) {                                                    \
      launch_gemv_stream_m1<PFv, 2, 1, T, 3>(N, K, w_stride, rows, nt, nkb,  \
                                             block_n, cpb, A, W, w_s, lut,   \
                                             bias, C, stream);               \
      return;                                                                \
    }                                                                        \
    if (rw <= 1) {                                                           \
      launch_gemv_stream_m1<PFv, 1, 1, T>(N, K, w_stride, rows, nt, nkb,     \
                                          block_n, cpb, A, W, w_s, lut,      \
                                          bias, C, stream);                  \
    } else if (rw == 2) {                                                    \
      launch_gemv_stream_m1<PFv, 2, 1, T>(N, K, w_stride, rows, nt, nkb,     \
                                          block_n, cpb, A, W, w_s, lut,      \
                                          bias, C, stream);                  \
    } else if (rw <= 4) {  /* PF=4 never dispatched here (rw > 2 guard) */   \
      launch_gemv_stream_m1<2, 4, 1, T>(N, K, w_stride, rows, nt, nkb,       \
                                        block_n, cpb, A, W, w_s, lut, bias,  \
                                        C, stream);                          \
    } else {                                                                 \
      launch_gemv_stream_m1<2, 8, 1, T>(N, K, w_stride, rows, nt, nkb,       \
                                        block_n, cpb, A, W, w_s, lut, bias,  \
                                        C, stream);                          \
    }                                                                        \
  } while (0)
  if (gemv_pf4_enabled() && rw <= 2) {
    VLLM_M1_DISPATCH(4);
  } else {
    VLLM_M1_DISPATCH(2);
  }
#undef VLLM_M1_DISPATCH
}

// S30c WP2-N level-2 gate (default 0; flipped to 1 after parity).
int stream_m1_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_M1");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

// ---------------------------------------------------------------------------
// S33 WP1: whole-A M == 1 GEMV (numeric bit-identical to the production path).
// ---------------------------------------------------------------------------
// Stages the ENTIRE fp16 activation row (K * 2 B = 10 KB at the production
// K = 5120) plus the folded [nkb] scales into dynamic LDS once, then walks the
// K slices with zero __syncthreads() inside the loop (the m1 kernel pays two
// barriers per 1024-element slice for its A restaging).  Slice/lane/chunk
// traversal order, the widened-chunk dot2 chain, the kb folding and the
// acc += order are line-for-line those of fp8_emu_gemv_stream_m1_kernel, and
// the A values fed to the MACs are the same fp16 bits (a plain copy either
// way), so the results are bit-identical to the production kernel (WP1 判据 B:
// microbench max|delta| identical to the current path, 0-difference level).
// The W prefetch ring is deepened to 3 buffers -- there is no staging barrier
// left to hide the global loads behind (the m1 kernel prefetches 2 slices
// ahead across its per-slice barriers).
//
// Shape gate: the whole-A row must stay small enough that the grid still
// fills the CUs -- down (K = 17408 -> 34 KB row -> 1 block/CU) is excluded and
// stays on the production path (design D2).  qkv/o/GDN-in/GDN-out/gateup
// (K = 5120 -> 10.4 KB LDS) keep 4-5 blocks per CU.
//
// Gate: VLLM_DCU_FP8_GEMV_WA (default 0; W8A16 dispatch, M == 1 only).
constexpr size_t kWholeaMaxLds = (size_t)12 * 1024;

bool wholea_shape_ok(int K, int nkb) {
  const size_t smem = (size_t)K * sizeof(__half) + (size_t)nkb * sizeof(float);
  return smem <= kWholeaMaxLds && smem <= stream_smem_limit();
}

int wholea_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_WA");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

// S45 N2a: one fp16 lane of the production SiluAndMul
// (model_executor/layers/activation.py:178 forward_native):
// s32 = silu_fp32(f32(g16)); out16 = fp16(s32 * f32(u16)).
// `expf` must match the inductor kernel's libdevice.exp bit-for-bit; the
// torch.equal parity gate (.s45/n2a_parity.py) is the arbiter.
__device__ __forceinline__ uint32_t silu_mul_h2(uint32_t gp, uint32_t up) {
  const __half2 gh = *reinterpret_cast<const __half2*>(&gp);
  const __half2 uh = *reinterpret_cast<const __half2*>(&up);
  const float2 gf = __half22float2(gh);
  const float2 uf = __half22float2(uh);
  const float sx = gf.x / (1.0f + expf(-gf.x)) * uf.x;
  const float sy = gf.y / (1.0f + expf(-gf.y)) * uf.y;
  const __half2 rh = __floats2half2_rn(sx, sy);
  return *reinterpret_cast<const uint32_t*>(&rh);
}

__device__ __forceinline__ uint4 silu_mul_u4(uint4 g, uint4 u) {
  uint4 r;
  r.x = silu_mul_h2(g.x, u.x);
  r.y = silu_mul_h2(g.y, u.y);
  r.z = silu_mul_h2(g.z, u.z);
  r.w = silu_mul_h2(g.w, u.w);
  return r;
}

template <int RW, int CPL, typename T, int kCpbShift = -1>
__global__ void fp8_emu_gemv_wholea_m1_kernel(
    const uint8_t* __restrict__ a,      // [1, K] fp16 (W8A16 route); smul=1:
                                        // [1, 2K] gate_up output (g|u halves)
    const uint8_t* __restrict__ w,      // [N, K], row stride w_stride
    const float* __restrict__ w_s,      // [cdiv(N, block_n), nkb]
    const __half* __restrict__ lut,     // [256]
    const T* __restrict__ bias,         // [N] | null
    T* __restrict__ out,                // [1, N]
    const int N, const int K, const int64_t w_stride, const int rows,
    const int nkb, const int block_n, const int cpb, const int smul) {
  extern __shared__ __align__(16) uint32_t dyn[];
  __half* sA = reinterpret_cast<__half*>(dyn);         // [K] whole A row
  float* sscale = reinterpret_cast<float*>(sA + K);    // [nkb]
  __shared__ __half sl[256];

  // S103 WP-B: CPL widens the lane to CPL uint4 of W per (row, slice step);
  // the slice grows with it (the whole A row in LDS is unchanged).
  constexpr int kSlice = CPL * kStreamSlice;
  constexpr int kSliceChunks = kSlice / (CPL * kStreamChunk);  // W uint4/lane
  constexpr int kPf = 3;  // W prefetch ring depth (no staging barrier left)
  static_assert(kSliceChunks == 64,
                "one W uint4 per lane per (row, slice): the traversal order "
                "below relies on it");

  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;

  // One-time staging: LUT + whole A row + folded scales, then ONE barrier.
  fp8_lut_stage(sl, lut, nt);
  {
    const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
    uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);
    const int kv = K >> 3;  // fp16 uint4s in the row (stream gate: K % 16 == 0)
    for (int v = t; v < kv; v += nt) {
      uint4 g = av[v];
      // smul: fold the SiluAndMul into staging -- A[k] = silu(a[k]) * a[K+k]
      // reads the gate half at [0, K) and the up half at [K, 2K) of the same
      // row; the staged fp16 bits equal the materialized act exactly.
      if (smul) g = silu_mul_u4(g, av[v + kv]);
      sv[v] = g;
    }
    const int n0 = blockIdx.x * rows;
    const int nb = (int)(((int64_t)n0) / block_n);
    const float* __restrict__ wsr = w_s + (int64_t)nb * nkb;
    for (int kb = t; kb < nkb; kb += nt) sscale[kb] = wsr[kb];
  }
  __syncthreads();  // the only barrier after staging

  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);

  float acc[RW];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) acc[rr] = 0.0f;

  // W chunk pipeline, kPf slices ahead; literal buffer subscripts come from
  // the peel-by-kPf slice loop below (the m1 kernel's peel-by-two trick);
  // CPL uint4 per lane.
  uint4 pf[kPf][RW][CPL];
#pragma unroll
  for (int pre = 0; pre < kPf; ++pre) {
    const int sp = pre * kSlice;
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
#pragma unroll
      for (int c = 0; c < CPL; ++c) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row < N && sp + (c * 64 + lane) * kStreamChunk < K) {
          v = wv[(((int64_t)row * w_stride) >> 4) + (sp >> 4) + c * 64 + lane];
        }
        pf[pre][rr][c] = v;
      }
    }
  }

  // One slice body: consume pf[B] (slice S0's chunks), refill pf[B] with slice
  // REFILL.  Identical arithmetic to VLLM_FP8_STREAM_M1_SLICE -- the only
  // difference is where the A fp16 values come from (staged whole row).
#define VLLM_FP8_WHOLEA_M1_SLICE(S0, B, REFILL, FULL)                        \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int totc_ = (K - s0_) >> 4;                                    \
    const int chunks_ = min(kSliceChunks, totc_ / CPL);                      \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row = n0 + warp + rr * nwarp;                                \
      uint4 vvc[CPL];                                                        \
      _Pragma("unroll")                                                      \
      for (int c = 0; c < CPL; ++c) vvc[c] = pf[B][rr][c];                   \
      const int s2_ = (REFILL);                                              \
      _Pragma("unroll")                                                      \
      for (int c = 0; c < CPL; ++c) {                                        \
        uint4 vn = make_uint4(0u, 0u, 0u, 0u);                               \
        if (s2_ < K && row < N &&                                             \
            s2_ + (c * 64 + lane) * kStreamChunk < K) {                     \
          vn = wv[(((int64_t)row * w_stride) >> 4) + (s2_ >> 4) +            \
                  c * 64 + lane];                                           \
        }                                                                    \
        pf[B][rr][c] = vn;                                                   \
      }                                                                      \
      if (row < N) {                                                       \
        /* Whole-row LDS is absolute: this slice's A chunk sits at s0_;      \
         * one uint4 pair per c pass keeps the LDS access a b128 load and    \
         * keeps each pass contiguous across the wave. */                    \
        float loc = 0.0f;                                                    \
        _Pragma("unroll")                                                    \
        for (int c = 0; c < CPL; ++c) {                                      \
          /* Pass c owns chunks [c*64, c*64+64); a partial slice bounds it. */\
          if (!(FULL) && lane >= min(64, totc_ - c * 64)) continue;          \
          uint32_t p[8];                                                     \
          VLLM_GEMV_LUT_WIDEN(sl, vvc[c], p);                                \
          const uint4* __restrict__ ap = reinterpret_cast<const uint4*>(     \
              sA + s0_ + (c * 64 + lane) * kStreamChunk);                    \
          VLLM_GEMV_A_READ(ap, vvc[c], xa, xb);                              \
          float lc = 0.0f;                                                   \
          VLLM_GEMV_MAC(p, xa, xb, lc, false);                               \
          const int kbc = gemv_scale_block_idx(                              \
              (s0_ >> 4) + c * 64 + lane, cpb, kCpbShift);                   \
          loc += lc * sscale[kbc];                                           \
        }                                                                    \
        acc[rr] += loc;                                                      \
      }                                                                      \
    }                                                                        \
  } while (0)

  // K walk, peeled by kPf slices so pf's buffer index is a literal.  Invariant
  // on entry to a body: pf[B] holds slice S0 iff (S0 / kSlice) % kPf==B.
  int s0 = 0;
  for (; s0 + kPf * kSlice <= K; s0 += kPf * kSlice) {
    VLLM_FP8_WHOLEA_M1_SLICE(s0, 0, s0 + kPf * kSlice, true);
    VLLM_FP8_WHOLEA_M1_SLICE(s0 + kSlice, 1, s0 + (kPf + 1) * kSlice,
                             true);
    VLLM_FP8_WHOLEA_M1_SLICE(s0 + 2 * kSlice, 2, s0 + (kPf + 2) * kSlice,
                             true);
  }
  if (s0 < K) {
    VLLM_FP8_WHOLEA_M1_SLICE(s0, 0, s0 + kPf * kSlice, false);
    s0 += kSlice;
    if (s0 < K) {
      VLLM_FP8_WHOLEA_M1_SLICE(s0, 1, s0 + kPf * kSlice, false);
      s0 += kSlice;
      if (s0 < K) VLLM_FP8_WHOLEA_M1_SLICE(s0, 2, s0 + kPf * kSlice, false);
    }
  }
#undef VLLM_FP8_WHOLEA_M1_SLICE

  // Cross-lane reduction; lane 0 owns the row.  Identical to the m1 kernel.
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
    float v = acc[rr];
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
    if (lane == 0) {
      T o = static_cast<T>(v);
      if (bias != nullptr) o += static_cast<T>(bias[row]);
      out[row] = o;
    }
  }
}

// S33 WP1 fix attempt: L2-direct variant of the whole-A kernel.  The LDS
// variant's A reads are structurally 4-way bank-conflicted (32 B lane stride,
// 16 B-aligned b128); reading the whole A row straight from GLOBAL (L2-hot
// across the grid, perfectly coalesced 2 KB per 64-lane wave) removes the LDS
// traffic entirely.  Same values, same slice/lane/chunk order, same dot2
// chain -> bit-identical results.  LDS now holds only the folded scales.
// Gate: VLLM_DCU_FP8_GEMV_WA_L2=1 (with VLLM_DCU_FP8_GEMV_WA=1).
static bool wholea_l2_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_WA_L2");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

template <int RW, int CPL, typename T>
__global__ void fp8_emu_gemv_wholea_l2_m1_kernel(
    const uint8_t* __restrict__ a,      // [1, K] fp16 (W8A16 route)
    const uint8_t* __restrict__ w,      // [N, K], row stride w_stride
    const float* __restrict__ w_s,      // [cdiv(N, block_n), nkb]
    const __half* __restrict__ lut,     // [256]
    const T* __restrict__ bias,         // [N] | null
    T* __restrict__ out,                // [1, N]
    const int N, const int K, const int64_t w_stride, const int rows,
    const int nkb, const int block_n, const int cpb) {
  extern __shared__ __align__(16) uint32_t dyn[];
  float* sscale = reinterpret_cast<float*>(dyn);  // [nkb]
  __shared__ __half sl[256];

  constexpr int kSlice = CPL * kStreamSlice;
  constexpr int kSliceChunks = kSlice / (CPL * kStreamChunk);  // W uint4/lane
  constexpr int kPf = 3;
  static_assert(kSliceChunks == 64,
                "one W uint4 per lane per (row, slice): the traversal order "
                "below relies on it");

  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;

  // One-time staging: LUT + folded scales, then ONE barrier.
  fp8_lut_stage(sl, lut, nt);
  {
    const int n0 = blockIdx.x * rows;
    const int nb = (int)(((int64_t)n0) / block_n);
    const float* __restrict__ wsr = w_s + (int64_t)nb * nkb;
    for (int kb = t; kb < nkb; kb += nt) sscale[kb] = wsr[kb];
  }
  __syncthreads();  // the only barrier after staging

  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);

  float acc[RW];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) acc[rr] = 0.0f;

  // W chunk pipeline, kPf slices ahead (literal subscripts via the peel);
  // CPL uint4 per lane.
  uint4 pf[kPf][RW][CPL];
#pragma unroll
  for (int pre = 0; pre < kPf; ++pre) {
    const int sp = pre * kSlice;
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
#pragma unroll
      for (int c = 0; c < CPL; ++c) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row < N && sp + (c * 64 + lane) * kStreamChunk < K) {
          v = wv[(((int64_t)row * w_stride) >> 4) + (sp >> 4) + c * 64 + lane];
        }
        pf[pre][rr][c] = v;
      }
    }
  }

  // One slice body: identical arithmetic to VLLM_FP8_WHOLEA_M1_SLICE, except
  // the A fp16 values come straight from global (L2-hot) instead of LDS.
#define VLLM_FP8_WHOLEA_L2_M1_SLICE(S0, B, REFILL)                           \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int totc_ = (K - s0_) >> 4;                                    \
    const int chunks_ = min(kSliceChunks, totc_ / CPL);                      \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row = n0 + warp + rr * nwarp;                                \
      uint4 vvc[CPL];                                                        \
      _Pragma("unroll")                                                      \
      for (int c = 0; c < CPL; ++c) vvc[c] = pf[B][rr][c];                   \
      const int s2_ = (REFILL);                                              \
      _Pragma("unroll")                                                      \
      for (int c = 0; c < CPL; ++c) {                                        \
        uint4 vn = make_uint4(0u, 0u, 0u, 0u);                               \
        if (s2_ < K && row < N &&                                             \
            s2_ + (c * 64 + lane) * kStreamChunk < K) {                     \
          vn = wv[(((int64_t)row * w_stride) >> 4) + (s2_ >> 4) +            \
                  c * 64 + lane];                                           \
        }                                                                    \
        pf[B][rr][c] = vn;                                                   \
      }                                                                      \
      if (row < N) {                                                       \
        /* A read straight from global (L2-hot, coalesced), one uint4 pair  \
         * per c pass. */                                                    \
        float loc = 0.0f;                                                    \
        _Pragma("unroll")                                                    \
        for (int c = 0; c < CPL; ++c) {                                      \
          /* Pass c owns chunks [c*64, c*64+64); a partial slice bounds it. */\
          if (lane >= min(64, totc_ - c * 64)) continue;                     \
          uint32_t p[8];                                                     \
          VLLM_GEMV_LUT_WIDEN(sl, vvc[c], p);                                \
          const uint4* __restrict__ ap =                                     \
              reinterpret_cast<const uint4*>(a) + (s0_ >> 3) +               \
              (c * 64 + lane) * 2;                                           \
          VLLM_GEMV_A_READ(ap, vvc[c], xa, xb);                              \
          float lc = 0.0f;                                                   \
          VLLM_GEMV_MAC(p, xa, xb, lc, false);                               \
          const int kbc = gemv_scale_block_idx(                              \
              (s0_ >> 4) + c * 64 + lane, cpb, -1);                         \
          loc += lc * sscale[kbc];                                           \
        }                                                                    \
        acc[rr] += loc;                                                      \
      }                                                                      \
    }                                                                        \
  } while (0)

  int s0 = 0;
  for (; s0 + kPf * kSlice <= K; s0 += kPf * kSlice) {
    VLLM_FP8_WHOLEA_L2_M1_SLICE(s0, 0, s0 + kPf * kSlice);
    VLLM_FP8_WHOLEA_L2_M1_SLICE(s0 + kSlice, 1,
                                s0 + (kPf + 1) * kSlice);
    VLLM_FP8_WHOLEA_L2_M1_SLICE(s0 + 2 * kSlice, 2,
                                s0 + (kPf + 2) * kSlice);
  }
  if (s0 < K) {
    VLLM_FP8_WHOLEA_L2_M1_SLICE(s0, 0, s0 + kPf * kSlice);
    s0 += kSlice;
    if (s0 < K) {
      VLLM_FP8_WHOLEA_L2_M1_SLICE(s0, 1, s0 + kPf * kSlice);
      s0 += kSlice;
      if (s0 < K) VLLM_FP8_WHOLEA_L2_M1_SLICE(s0, 2, s0 + kPf * kSlice);
    }
  }
#undef VLLM_FP8_WHOLEA_L2_M1_SLICE

#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
    float v = acc[rr];
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
    if (lane == 0) {
      T o = static_cast<T>(v);
      if (bias != nullptr) o += static_cast<T>(bias[row]);
      out[row] = o;
    }
  }
}

template <int RW, int CPL, typename T>
void launch_gemv_wholea_l2_m1(int N, int K, int64_t w_stride, int rows, int nt,
                              int nkb, int block_n, int cpb, const uint8_t* A,
                              const uint8_t* W, const float* w_s,
                              const __half* lut, const T* bias, T* C,
                              hipStream_t stream) {
  const size_t smem = (size_t)nkb * sizeof(float);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
  fp8_emu_gemv_wholea_l2_m1_kernel<RW, CPL, T><<<grid, block, smem, stream>>>(
      A, W, w_s, lut, bias, C, N, K, w_stride, rows, nkb, block_n, cpb);
}

template <typename T>
void dispatch_gemv_wholea_l2_m1(int N, int K, int64_t w_stride, int rows,
                                int nt, int nkb, int block_n, int cpb, int cpl,
                                const uint8_t* A, const uint8_t* W,
                                const float* w_s, const __half* lut,
                                const T* bias, T* C, hipStream_t stream) {
  const int rw = gemv_rw(rows, nt);
  // S103 WP-B: CPL gate (scale-group stride divides; RW <= 2 only).
  if (cpl > 1 && ((cpb % cpl) != 0 || rw > 2 || cpl > 4)) cpl = 1;
  if (cpl > 1) {
#define S103_WA_L2_CPL_CASE(CPLv)                                           \
  do {                                                                       \
    if (rw <= 1)                                                             \
      launch_gemv_wholea_l2_m1<1, CPLv, T>(N, K, w_stride, rows, nt, nkb,    \
                                           block_n, cpb, A, W, w_s, lut,     \
                                           bias, C, stream);                 \
    else                                                                     \
      launch_gemv_wholea_l2_m1<2, CPLv, T>(N, K, w_stride, rows, nt, nkb,    \
                                           block_n, cpb, A, W, w_s, lut,     \
                                           bias, C, stream);                 \
  } while (0)
    switch (cpl) {
      case 2: S103_WA_L2_CPL_CASE(2); break;
      case 4: S103_WA_L2_CPL_CASE(4); break;
      default: cpl = 1; break;
    }
    if (cpl > 1) return;
#undef S103_WA_L2_CPL_CASE
  }
  if (rw <= 1) {
    launch_gemv_wholea_l2_m1<1, 1, T>(N, K, w_stride, rows, nt, nkb, block_n,
                                      cpb, A, W, w_s, lut, bias, C, stream);
  } else if (rw == 2) {
    launch_gemv_wholea_l2_m1<2, 1, T>(N, K, w_stride, rows, nt, nkb, block_n,
                                      cpb, A, W, w_s, lut, bias, C, stream);
  } else if (rw <= 4) {
    launch_gemv_wholea_l2_m1<4, 1, T>(N, K, w_stride, rows, nt, nkb, block_n,
                                      cpb, A, W, w_s, lut, bias, C, stream);
  } else {
    launch_gemv_wholea_l2_m1<8, 1, T>(N, K, w_stride, rows, nt, nkb, block_n,
                                      cpb, A, W, w_s, lut, bias, C, stream);
  }
}

template <int RW, int CPL, typename T, int kCpbShift = -1>
void launch_gemv_wholea_m1(int N, int K, int64_t w_stride, int rows, int nt,
                           int nkb, int block_n, int cpb, const uint8_t* A,
                           const uint8_t* W, const float* w_s,
                           const __half* lut, const T* bias, T* C,
                           hipStream_t stream, const int smul = 0) {
  // Whole fp16 A row + the [nkb] folded scales.
  const size_t smem = (size_t)K * sizeof(__half) + (size_t)nkb * sizeof(float);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
  fp8_emu_gemv_wholea_m1_kernel<RW, CPL, T, kCpbShift>
      <<<grid, block, smem, stream>>>(
          A, W, w_s, lut, bias, C, N, K, w_stride, rows, nkb, block_n, cpb,
          smul);
}

// M == 1 dispatch of the whole-A kernel; rows/nt come from
// `stream_block_select` (the P2 rows override keeps working), so RW mirrors
// dispatch_gemv_stream_m1.
template <typename T>
void dispatch_gemv_wholea_m1(int N, int K, int64_t w_stride, int rows, int nt,
                             int nkb, int block_n, int cpb, int cpl,
                             const uint8_t* A,
                             const uint8_t* W, const float* w_s,
                             const __half* lut, const T* bias, T* C,
                             hipStream_t stream, const int smul = 0) {
  const int rw = gemv_rw(rows, nt);
  // S115 WP-A: cpb == 8 shift arm (see dispatch_gemv_stream).
  const bool sh8 = gemv_cpb_shift_enabled() && cpb == 8;
  // S103 WP-B: CPL gate (scale-group stride divides; RW <= 2 only).  The
  // whole-A smem is CPL-independent (the A row is fully staged already).
  if (cpl > 1 && ((cpb % cpl) != 0 || rw > 2 || cpl > 4)) cpl = 1;
  if (cpl > 1) {
#define S103_WA_CPL_CASE(CPLv, SHIFTv)                                       \
  do {                                                                       \
    if (rw <= 1)                                                             \
      launch_gemv_wholea_m1<1, CPLv, T, SHIFTv>(                             \
          N, K, w_stride, rows, nt, nkb, block_n, cpb, A, W, w_s, lut, bias,  \
          C, stream, smul);                                                  \
    else                                                                     \
      launch_gemv_wholea_m1<2, CPLv, T, SHIFTv>(                             \
          N, K, w_stride, rows, nt, nkb, block_n, cpb, A, W, w_s, lut, bias,  \
          C, stream, smul);                                                  \
  } while (0)
    switch (cpl) {
      case 2:
        if (sh8) S103_WA_CPL_CASE(2, 3);
        S103_WA_CPL_CASE(2, -1);
        break;
      case 4:
        if (sh8) S103_WA_CPL_CASE(4, 3);
        S103_WA_CPL_CASE(4, -1);
        break;
      default: cpl = 1; break;
    }
    if (cpl > 1) return;
#undef S103_WA_CPL_CASE
  }
  // S115 WP-A: shift-3 copies for the RW <= 2 geometries (production).
  if (sh8 && rw <= 2) {
    if (rw <= 1) {
      launch_gemv_wholea_m1<1, 1, T, 3>(N, K, w_stride, rows, nt, nkb, block_n,
                                        cpb, A, W, w_s, lut, bias, C, stream,
                                        smul);
    } else {
      launch_gemv_wholea_m1<2, 1, T, 3>(N, K, w_stride, rows, nt, nkb, block_n,
                                        cpb, A, W, w_s, lut, bias, C, stream,
                                        smul);
    }
    return;
  }
  if (rw <= 1) {
    launch_gemv_wholea_m1<1, 1, T>(N, K, w_stride, rows, nt, nkb, block_n, cpb, A,
                                   W, w_s, lut, bias, C, stream, smul);
  } else if (rw == 2) {
    launch_gemv_wholea_m1<2, 1, T>(N, K, w_stride, rows, nt, nkb, block_n, cpb, A,
                                   W, w_s, lut, bias, C, stream, smul);
  } else if (rw <= 4) {
    launch_gemv_wholea_m1<4, 1, T>(N, K, w_stride, rows, nt, nkb, block_n, cpb, A,
                                   W, w_s, lut, bias, C, stream, smul);
  } else {
    launch_gemv_wholea_m1<8, 1, T>(N, K, w_stride, rows, nt, nkb, block_n, cpb, A,
                                   W, w_s, lut, bias, C, stream, smul);
  }
}


// ---------------------------------------------------------------------------
// S104 WP-B (P1): M-flat whole-A GEMV.  Same chunk traversal, LUT widen and
// dot2 chain as `fp8_emu_gemv_wholea_m1_kernel`, but all MS activation rows
// are staged in LDS once (M*K fp16) and the K walk carries no per-slice
// staging barrier.  One W chunk is widened once and immediately feeds all MS
// rows, which is the "one W load / one LUT / M rows" shape the S103
// decomposition asked for.  Price: M*K*2 bytes of LDS per block, so the gate
// is M*K*2 + nkb*4 <= 56 KiB and the kernel exists only for M <= 8 (M=5..8
// only fits the short-K shapes).
// Gate: VLLM_DCU_FP8_GEMV_WHOLEA_M (default 0 = production stream path).
template <int RW, int MS, int CPL, typename T>
__global__ void fp8_emu_gemv_wholea_ms_kernel(
    const uint8_t* __restrict__ a,      // [M, K] fp16
    const uint8_t* __restrict__ w,      // [N, K], row stride w_stride
    const float* __restrict__ w_s,      // [cdiv(N, block_n), nkb]
    const __half* __restrict__ lut,     // [256]
    const T* __restrict__ bias,         // [N] | null
    T* __restrict__ out,                // [M, N]
    const int M, const int N, const int K, const int64_t w_stride,
    const int rows, const int nkb, const int block_n, const int cpb) {
  extern __shared__ __align__(16) uint32_t dyn[];
  __half* sA = reinterpret_cast<__half*>(dyn);                 // [MS][K]
  float* sscale = reinterpret_cast<float*>(sA + (int64_t)MS * K);  // [nkb]
  __shared__ __half sl[256];

  constexpr int kSlice = CPL * kStreamSlice;
  constexpr int kSliceChunks = kSlice / (CPL * kStreamChunk);
  constexpr int kPf = 3;  // W prefetch ring depth (no staging barrier left)
  static_assert(kSliceChunks == 64,
                "one W uint4 per lane per (row, slice): the traversal order "
                "below relies on it");

  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;
  const int kv = K >> 3;  // fp16 uint4 per A row

  // One-time staging: LUT + MS whole A rows + folded scales, then ONE barrier.
  fp8_lut_stage(sl, lut, nt);
  {
    const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
    uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);
    for (int i = t; i < MS * kv; i += nt) {
      const int m = i / kv;
      const int v = i - m * kv;
      uint4 g = make_uint4(0u, 0u, 0u, 0u);
      if (m < M) g = av[m * kv + v];
      sv[m * kv + v] = g;
    }
    const int n0 = blockIdx.x * rows;
    const int nb = (int)(((int64_t)n0) / block_n);
    const float* __restrict__ wsr = w_s + (int64_t)nb * nkb;
    for (int kb = t; kb < nkb; kb += nt) sscale[kb] = wsr[kb];
  }
  __syncthreads();  // the only barrier after staging

  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);

  float acc[RW][MS];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr)
#pragma unroll
    for (int m = 0; m < MS; ++m) acc[rr][m] = 0.0f;

  // W chunk pipeline, kPf slices ahead (same peel-by-kPf structure as the m1
  // kernel; the peel is what keeps the ring subscript a literal).
  uint4 pf[kPf][RW][CPL];
#pragma unroll
  for (int pre = 0; pre < kPf; ++pre) {
    const int sp = pre * kSlice;
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
#pragma unroll
      for (int c = 0; c < CPL; ++c) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row < N && sp + (c * 64 + lane) * kStreamChunk < K) {
          v = wv[(((int64_t)row * w_stride) >> 4) + (sp >> 4) + c * 64 + lane];
        }
        pf[pre][rr][c] = v;
      }
    }
  }

  // One slice body: consume pf[B] (slice S0's chunks), refill pf[B] with slice
  // REFILL.  The widened chunk p[] feeds every m before the next chunk load.
#define VLLM_FP8_WHOLEA_MS_SLICE(S0, B, REFILL)                              \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int totc_ = (K - s0_) >> 4;                                        \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row = n0 + warp + rr * nwarp;                                \
      uint4 vvc[CPL];                                                        \
      _Pragma("unroll")                                                      \
      for (int c = 0; c < CPL; ++c) vvc[c] = pf[B][rr][c];                   \
      const int s2_ = (REFILL);                                              \
      _Pragma("unroll")                                                      \
      for (int c = 0; c < CPL; ++c) {                                        \
        uint4 vn = make_uint4(0u, 0u, 0u, 0u);                               \
        if (s2_ < K && row < N &&                                            \
            s2_ + (c * 64 + lane) * kStreamChunk < K) {                      \
          vn = wv[(((int64_t)row * w_stride) >> 4) + (s2_ >> 4) +            \
                  c * 64 + lane];                                            \
        }                                                                    \
        pf[B][rr][c] = vn;                                                   \
      }                                                                      \
      if (row < N) {                                                         \
        _Pragma("unroll")                                                    \
        for (int c = 0; c < CPL; ++c) {                                      \
          if (lane >= min(64, totc_ - c * 64)) continue;                     \
          uint32_t p[8];                                                     \
          VLLM_GEMV_LUT_WIDEN(sl, vvc[c], p);                                \
          const int kbc = gemv_scale_block_idx(                              \
              (s0_ >> 4) + c * 64 + lane, cpb, -1);                         \
          _Pragma("unroll")                                                  \
          for (int m = 0; m < MS; ++m) {                                     \
            if (m < M) {                                                     \
              const uint4* __restrict__ ap =                                 \
                  reinterpret_cast<const uint4*>(                            \
                      sA + (int64_t)m * K + s0_ +                            \
                      (c * 64 + lane) * kStreamChunk);                       \
              VLLM_GEMV_A_READ(ap, vvc[c], xa, xb);                          \
              float lc;                                                      \
              VLLM_GEMV_MAC(p, xa, xb, lc, false);                           \
              acc[rr][m] += lc * sscale[kbc];                                \
            }                                                                \
          }                                                                  \
        }                                                                    \
      }                                                                      \
    }                                                                        \
  } while (0)

  // K walk, peeled by kPf slices so pf's buffer index is a literal.
  int s0 = 0;
  for (; s0 + kPf * kSlice <= K; s0 += kPf * kSlice) {
    VLLM_FP8_WHOLEA_MS_SLICE(s0, 0, s0 + kPf * kSlice);
    VLLM_FP8_WHOLEA_MS_SLICE(s0 + kSlice, 1, s0 + (kPf + 1) * kSlice);
    VLLM_FP8_WHOLEA_MS_SLICE(s0 + 2 * kSlice, 2, s0 + (kPf + 2) * kSlice);
  }
  if (s0 < K) {
    VLLM_FP8_WHOLEA_MS_SLICE(s0, 0, s0 + kPf * kSlice);
    s0 += kSlice;
    if (s0 < K) {
      VLLM_FP8_WHOLEA_MS_SLICE(s0, 1, s0 + kPf * kSlice);
      s0 += kSlice;
      if (s0 < K) VLLM_FP8_WHOLEA_MS_SLICE(s0, 2, s0 + kPf * kSlice);
    }
  }
#undef VLLM_FP8_WHOLEA_MS_SLICE

  // Cross-lane reduction; lane 0 owns the row, one output row per m.
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        float v = acc[rr][m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) {
          T o = static_cast<T>(v);
          if (bias != nullptr) o += static_cast<T>(bias[row]);
          out[(int64_t)m * N + row] = o;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// S132 D1-A1: exact M=16 single-pass W8A16 stream kernel (two 8-row groups
// reuse one W chunk read and one LUT widen).
//
// The production M=16 verify batch is served by the split route (two M=8
// `fp8_emu_gemv_stream_block_kernel` launches), which reads the whole weight
// twice per launch pair.  This kernel keeps ONE geometry (same rows/nt rule,
// same kStreamSlice walk, same per-chunk MAC) and gives each 8-row group its
// own accumulator set: a widened W chunk feeds group 0 (rows 0..7) and group 1
// (rows 8..15) before the next chunk load.  Per group this is exactly the
// M=8 kernel's operation sequence on the same A slice -- the acc chains,
// scale folding and lane mapping are unchanged -- so the [16, N] output is
// bit-identical to the two-launch split (A1 contract, torch.equal gate).
//
// LDS budget: the A window is 16 rows x kSlice fp16 (32 KiB) + one folded
// [nkb] scale row (the M=8 kernel's layout: rows divides block_n, so every
// block row shares the same w_s row, and the per-group scale multiply reads
// the same sscale[kbc] the split's two launches each read) -- the ms16_shape_ok
// gate below rejects shapes over the stream limit.
//
// Gate: VLLM_DCU_FP8_GEMV_MS16 (default 0 = production split dispatch).
// Only the exact runtime M == 16 takes this arm (the caller guarantees it);
// every other M keeps the split/tiled routes untouched.
// ---------------------------------------------------------------------------
constexpr int kMs16Groups = 2;  // two 8-row groups share one W pass
constexpr int kMs16Rows = 16;   // total activation rows (2 groups x 8)

template <int RW, typename T>
__global__ void fp8_emu_gemv_stream_ms16_kernel(
    const uint8_t* __restrict__ a,      // [16, K] fp16 (W8A16 route)
    const uint8_t* __restrict__ w,      // [N, K], row stride w_stride
    const float* __restrict__ w_s,      // [cdiv(N, block_n), nkb]
    const __half* __restrict__ lut,     // [256]
    const T* __restrict__ bias,         // [N] | null
    T* __restrict__ out,                // [16, N]
    const int N, const int K, const int64_t w_stride,
    const int rows, const int nkb, const int block_n, const int cpb,
    const int ch4) {
  constexpr int MS = 8;  // rows per group; the two groups reuse MS logic
  extern __shared__ __align__(16) uint32_t dyn[];
  // [16][kSlice] fp16 A slices, then the [nkb] folded scale row (layout and
  // indexing identical to the M=8 kernel's sscale).
  __half* sA = reinterpret_cast<__half*>(dyn);
  float* sscale =
      reinterpret_cast<float*>(sA + (int64_t)kMs16Rows * kStreamSlice);
  __shared__ __half sl[256];

  constexpr int kSlice = kStreamSlice;   // CPL=1 for this arm
  constexpr int kSliceChunks = kSlice / kStreamChunk;
  constexpr int kPf = 2;                 // production pipeline depth
  static_assert(kSliceChunks == 64,
                "one W uint4 per lane per (row, slice): the traversal order "
                "below relies on it");

  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;

  fp8_lut_stage(sl, lut, nt);
  __syncthreads();  // orders the LUT store; per-slice staging re-syncs below

  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);

  // One accumulator bank per (row slot, activation row): RW W rows in
  // flight, 16 activation rows, per group -- exactly acc[RW][MS] twice.
  float acc[kMs16Groups][RW][MS];
#pragma unroll
  for (int g = 0; g < kMs16Groups; ++g)
#pragma unroll
    for (int rr = 0; rr < RW; ++rr)
#pragma unroll
      for (int m = 0; m < MS; ++m) acc[g][rr][m] = 0.0f;

  // W chunk pipeline (production pf[2], CPL=1).
  uint4 pf[kPf][RW];
#pragma unroll
  for (int pre = 0; pre < kPf; ++pre) {
    const int sp = pre * kSlice;
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (row < N && sp + lane * kStreamChunk < K) {
        v = wv[(((int64_t)row * w_stride) >> 4) + (sp >> 4) + lane];
      }
      pf[pre][rr] = v;
    }
  }

  // One slice body: consume pf[B] (slice S0's chunks), refill pf[B] with
  // slice REFILL.  The widened chunk feeds group 0 then group 1; each
  // group's inner loop is byte-for-byte the M=8 kernel's MAC body (same
  // per-row A slice, same dot2 chain, same scale index), so the output is
  // the two-launch split's result with one launch.
#define VLLM_FP8_MS16_SLICE(S0, B, REFILL, FULL)                             \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int sl_el_ = min(kSlice, K - s0_);                                 \
    const int totc_ = sl_el_ >> 4;                                           \
    const int s2_ = (REFILL);                                                \
    /* Per-slice A staging: 16 rows x kSliceV8 uint4, one barrier.  The */   \
    /* M=8 kernel runs this loop per launch; here it runs once for both */  \
    /* groups' 8 rows.  Layout [16][kSliceV8] uint4 == [16][kSlice] fp16. */ \
    {                                                                        \
      constexpr int ksv = kSlice >> 3;           /* fp16 uint4 per row */    \
      const int full_ = sl_el_ >> 3;                                         \
      uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);                 \
      for (int i = t; i < kMs16Rows * ksv; i += nt) {                        \
        const int m = i / ksv;                                               \
        const int v = i - m * ksv;                                           \
        uint4 val = make_uint4(0u, 0u, 0u, 0u);                              \
        if (v < full_) val = av[m * (K >> 3) + (s0_ >> 3) + v];              \
        sv[m * ksv + v] = val;                                               \
      }                                                                      \
      const int nb = (int)(((int64_t)n0) / block_n);                         \
      const float* __restrict__ wsr = w_s + (int64_t)nb * nkb;               \
      for (int kb = t; kb < nkb; kb += nt) sscale[kb] = wsr[kb];             \
    }                                                                        \
    __syncthreads();                                                         \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row = n0 + warp + rr * nwarp;                                \
      const uint4 vvc = pf[B][rr];                                           \
      {                                                                      \
        uint4 vn = make_uint4(0u, 0u, 0u, 0u);                               \
        if (s2_ < K && row < N && s2_ + lane * kStreamChunk < K) {           \
          vn = wv[(((int64_t)row * w_stride) >> 4) + (s2_ >> 4) + lane];     \
        }                                                                    \
        pf[B][rr] = vn;                                                      \
      }                                                                      \
      if (row < N) {                                                         \
        if (!(FULL) && lane >= min(64, totc_)) continue;                     \
        uint32_t p[8];                                                       \
        VLLM_GEMV_LUT_WIDEN(sl, vvc, p);                                     \
        const int kbc = gemv_scale_block_idx((s0_ >> 4) + lane, cpb, -1);    \
        uint4 xa, xb;                                                        \
        _Pragma("unroll")                                                    \
        for (int g = 0; g < kMs16Groups; ++g) {                              \
          _Pragma("unroll")                                                  \
          for (int m = 0; m < MS; ++m) {                                     \
            const uint4* __restrict__ ap =                                   \
                reinterpret_cast<const uint4*>(                              \
                    sA + (((int64_t)g * MS + m) * kSlice) +                  \
                    lane * kStreamChunk);                                    \
            VLLM_GEMV_A_READ(ap, vvc, xa, xb);                               \
            float lc;                                                        \
            if (ch4) {                                                       \
              VLLM_GEMV_MAC_CH(p, xa, xb, lc, false, 4);                     \
            } else {                                                         \
              VLLM_GEMV_MAC(p, xa, xb, lc, false);                           \
            }                                                                \
            acc[g][rr][m] += lc * sscale[kbc];                               \
          }                                                                  \
        }                                                                    \
      }                                                                      \
    }                                                                        \
    __syncthreads();  /* sA is reused by the next slice's staging */         \
  } while (0)

  int s0 = 0;
  for (; s0 + kPf * kSlice <= K; s0 += kPf * kSlice) {
    VLLM_FP8_MS16_SLICE(s0, 0, s0 + kPf * kSlice, true);
    VLLM_FP8_MS16_SLICE(s0 + kSlice, 1, s0 + (kPf + 1) * kSlice, true);
  }
  if (s0 < K) {
    VLLM_FP8_MS16_SLICE(s0, 0, s0 + kPf * kSlice, false);
    s0 += kSlice;
    if (s0 < K) VLLM_FP8_MS16_SLICE(s0, 1, s0 + kPf * kSlice, false);
  }
#undef VLLM_FP8_MS16_SLICE

  // Cross-lane reduction; lane 0 owns the row, group g writes rows 8g..8g+7.
#pragma unroll
  for (int g = 0; g < kMs16Groups; ++g) {
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
      if (row >= N) continue;
#pragma unroll
      for (int m = 0; m < MS; ++m) {
        float v = acc[g][rr][m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) {
          T o = static_cast<T>(v);
          if (bias != nullptr) o += static_cast<T>(bias[row]);
          out[(int64_t)(g * MS + m) * N + row] = o;
        }
      }
    }
  }
}

// S132 D1-A1 gate: exact M=16 single-pass W8A16 arm.  Default 0 = the
// production split dispatch; flipping the env only changes which arm the
// M == 16 call takes (the A1 contract keeps both bit-identical).
int ms16_singlepass_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_MS16");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

// S132 D1-A2: CH=4 MAC inside the MS16 single-pass kernel.  The A1 PMC
// attribution (runs/s132-fp8-m16-longctx, 2026-11-28) shows the single pass
// is latency-bound, not traffic-bound: MemUnitBusy 15% (m8 arm 22%), so the
// doubled per-chunk dot2 chain, not the W read, is the wall.  CH=4 splits the
// 8-deep chain into 4 independent 2-deep chains (S103 WP-C trick, 4 extra
// VGPRs).  NOT bit-identical to A1 (different accumulation order): the A2
// arm carries its own acceptance/greedy/quality sign-off and never reuses
// A1's bitwise conclusion.
int ms16_ch4_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_MS16_CH4");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

// Shape gate for the MS16 arm: same slice geometry as the M=8 streaming
// kernel, but 16 A slices + one folded [nkb] scale row in LDS.
bool ms16_shape_ok(int K, int nkb) {
  if ((K % 8) != 0) return false;
  const size_t smem =
      (size_t)kMs16Rows * kStreamSlice * sizeof(__half) +
      (size_t)nkb * sizeof(float);
  return smem <= stream_smem_limit();
}

template <int RW, typename T>
void launch_gemv_stream_ms16(int N, int K, int64_t w_stride, int rows, int nt,
                             int nkb, int block_n, int cpb, const uint8_t* A,
                             const uint8_t* W, const float* w_s,
                             const __half* lut, const T* bias, T* C,
                             hipStream_t stream) {
  const size_t smem =
      (size_t)kMs16Rows * kStreamSlice * sizeof(__half) +
      (size_t)nkb * sizeof(float);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
  fp8_emu_gemv_stream_ms16_kernel<RW, T>
      <<<grid, block, smem, stream>>>(A, W, w_s, lut, bias, C, N, K,
                                      w_stride, rows, nkb, block_n, cpb,
                                      ms16_ch4_enabled() ? 1 : 0);
}

template <typename T>
void dispatch_gemv_stream_ms16(int N, int K, int64_t w_stride, int rows,
                               int nt, int nkb, int block_n, int cpb,
                               const uint8_t* A, const uint8_t* W,
                               const float* w_s, const __half* lut,
                               const T* bias, T* C, hipStream_t stream) {
  const int rw = gemv_rw(rows, nt);
  if (rw == 1)
    launch_gemv_stream_ms16<1, T>(N, K, w_stride, rows, nt, nkb, block_n, cpb,
                                  A, W, w_s, lut, bias, C, stream);
  else if (rw == 2)
    launch_gemv_stream_ms16<2, T>(N, K, w_stride, rows, nt, nkb, block_n, cpb,
                                  A, W, w_s, lut, bias, C, stream);
  else if (rw <= 4)
    launch_gemv_stream_ms16<4, T>(N, K, w_stride, rows, nt, nkb, block_n, cpb,
                                  A, W, w_s, lut, bias, C, stream);
  else
    launch_gemv_stream_ms16<8, T>(N, K, w_stride, rows, nt, nkb, block_n, cpb,
                                  A, W, w_s, lut, bias, C, stream);
}

// ---------------------------------------------------------------------------
// S133 R2: exact M=16 single-pass W8A16 stream kernel, SLICE=512 variant.
//
// WP2 re-verified the S117b probe direction in THIS build (.s133/probe/
// ms16_slice512_probe.{hip,o,run1..3.txt}: slice512/depth1 148.3 GB/s probe
// basis vs slice1024 115.9, MS8 anchor 167.2 interpretable, X1 row-sum
// rel diff 2.489e-07 = fp32 rounding only).  This port keeps the A1 kernel's
// structure (two 8-row groups reuse one W pass, per-slice A staging, folded
// scale row, pf[2] pipeline) and changes only the slice geometry, exactly
// like the probe's half-slice branch:
//   * A window halves: 16 rows x 512 fp16 = 16 KiB LDS (blocks/CU doubles at
//     the same LDS cap -- the S117b-attributed mechanism);
//   * W reads narrow to uint2 (8 codes per lane; 64 lanes x 8 = 512);
//   * the per-(chunk, m) MAC chain halves: 4 dot2 over one uint4 of A
//     (8 fp16) instead of 8 dot2 over two uint4;
//   * the scale-block index reads 8-code chunks: (s0>>4)+(lane>>1) in 16-code
//     chunk units, so the same gemv_scale_block_idx/cpb rule applies.
// The accumulation order differs from BOTH the split and the A1 arm (fp32
// rounding face of the half slices), so this arm carries its own numeric
// gate and quality sign-off; it is not bitwise with either.
//
// Gate: VLLM_DCU_FP8_GEMV_MS16_S512 (default 0 = production split dispatch).
// Independent of VLLM_DCU_FP8_GEMV_MS16 (S132 A1, stays 0).  Only the exact
// runtime M == 16 takes this arm; every other M keeps split/tiled.
// ---------------------------------------------------------------------------
constexpr int kMs16S512Slice = 512;  // fp16 A window per row (halves LDS)

template <int RW, typename T>
__global__ void fp8_emu_gemv_stream_ms16_s512_kernel(
    const uint8_t* __restrict__ a,      // [16, K] fp16 (W8A16 route)
    const uint8_t* __restrict__ w,      // [N, K], row stride w_stride
    const float* __restrict__ w_s,      // [cdiv(N, block_n), nkb]
    const __half* __restrict__ lut,     // [256]
    const T* __restrict__ bias,         // [N] | null
    T* __restrict__ out,                // [16, N]
    const int N, const int K, const int64_t w_stride,
    const int rows, const int nkb, const int block_n, const int cpb) {
  constexpr int MS = 8;
  constexpr int kSlice = kMs16S512Slice;
  extern __shared__ __align__(16) uint32_t dyn[];
  __half* sA = reinterpret_cast<__half*>(dyn);
  float* sscale =
      reinterpret_cast<float*>(sA + (int64_t)kMs16Rows * kSlice);
  __shared__ __half sl[256];

  constexpr int ksv = kSlice >> 3;  // fp16 uint4 per slice row == 64
  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;

  fp8_lut_stage(sl, lut, nt);
  __syncthreads();  // orders the LUT store; per-slice staging re-syncs below

  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
  const uint2* __restrict__ wv2 = reinterpret_cast<const uint2*>(w);

  float acc[kMs16Groups][RW][MS];
#pragma unroll
  for (int g = 0; g < kMs16Groups; ++g)
#pragma unroll
    for (int rr = 0; rr < RW; ++rr)
#pragma unroll
      for (int m = 0; m < MS; ++m) acc[g][rr][m] = 0.0f;

  // W chunk pipeline over uint2 (one uint2 per lane per (row, slice)).
  constexpr int kPf = 2;
  uint2 pf[kPf][RW];
#pragma unroll
  for (int pre = 0; pre < kPf; ++pre) {
    const int sp = pre * kSlice;
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
      uint2 v = make_uint2(0u, 0u);
      if (row < N && sp + lane * 8 < K) {
        v = wv2[(((int64_t)row * w_stride) >> 3) + (sp >> 3) + lane];
      }
      pf[pre][rr] = v;
    }
  }

#define VLLM_FP8_MS16_S512_SLICE(S0, B, REFILL, FULL)                        \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int sl_el_ = min(kSlice, K - s0_);                                 \
    const int totc_ = sl_el_ >> 3;           /* 8-code chunks in the slice */ \
    const int s2_ = (REFILL);                                                \
    {                                                                        \
      const int full_ = sl_el_ >> 3;                                         \
      uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);                 \
      for (int i = t; i < kMs16Rows * ksv; i += nt) {                        \
        const int m = i / ksv;                                               \
        const int v = i - m * ksv;                                           \
        uint4 val = make_uint4(0u, 0u, 0u, 0u);                              \
        if (v < full_) val = av[m * (K >> 3) + (s0_ >> 3) + v];              \
        sv[m * ksv + v] = val;                                               \
      }                                                                      \
      const int nb = (int)(((int64_t)n0) / block_n);                         \
      const float* __restrict__ wsr = w_s + (int64_t)nb * nkb;               \
      for (int kb = t; kb < nkb; kb += nt) sscale[kb] = wsr[kb];             \
    }                                                                        \
    __syncthreads();                                                         \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row = n0 + warp + rr * nwarp;                                \
      const uint2 vvc = pf[B][rr];                                           \
      {                                                                      \
        uint2 vn = make_uint2(0u, 0u);                                       \
        if (s2_ < K && row < N && s2_ + lane * 8 < K) {                      \
          vn = wv2[(((int64_t)row * w_stride) >> 3) + (s2_ >> 3) + lane];    \
        }                                                                    \
        pf[B][rr] = vn;                                                      \
      }                                                                      \
      if (row < N) {                                                         \
        if (!(FULL) && lane >= min(64, totc_)) continue;                     \
        uint32_t p[4];                                                       \
        fp8x4_to_f16x2x2_w(sl, vvc.x, p[0], p[1]);                           \
        fp8x4_to_f16x2x2_w(sl, vvc.y, p[2], p[3]);                           \
        const int kbc = gemv_scale_block_idx((s0_ >> 4) + (lane >> 1), cpb,  \
                                             -1);                            \
        const int a0 = lane << 3;            /* fp16 offset of this lane */  \
        _Pragma("unroll")                                                    \
        for (int g = 0; g < kMs16Groups; ++g) {                              \
          _Pragma("unroll")                                                  \
          for (int m = 0; m < MS; ++m) {                                     \
            const uint4* __restrict__ ap =                                   \
                reinterpret_cast<const uint4*>(                              \
                    sA + (((int64_t)g * MS + m) * kSlice) + a0);             \
            const uint4 xa = ap[0];          /* 8 fp16, 16 B aligned */      \
            float lc = dot2(p[0], xa.x, 0.0f);                               \
            lc = dot2(p[1], xa.y, lc);                                       \
            lc = dot2(p[2], xa.z, lc);                                       \
            lc = dot2(p[3], xa.w, lc);                                       \
            acc[g][rr][m] += lc * sscale[kbc];                               \
          }                                                                  \
        }                                                                    \
      }                                                                      \
    }                                                                        \
    __syncthreads();  /* sA is reused by the next slice's staging */         \
  } while (0)

  int s0 = 0;
  for (; s0 + kPf * kSlice <= K; s0 += kPf * kSlice) {
    VLLM_FP8_MS16_S512_SLICE(s0, 0, s0 + kPf * kSlice, true);
    VLLM_FP8_MS16_S512_SLICE(s0 + kSlice, 1, s0 + (kPf + 1) * kSlice, true);
  }
  if (s0 < K) {
    VLLM_FP8_MS16_S512_SLICE(s0, 0, s0 + kPf * kSlice, false);
    s0 += kSlice;
    if (s0 < K) VLLM_FP8_MS16_S512_SLICE(s0, 1, s0 + kPf * kSlice, false);
  }
#undef VLLM_FP8_MS16_S512_SLICE

  // Cross-lane reduction; lane 0 owns the row, group g writes rows 8g..8g+7.
#pragma unroll
  for (int g = 0; g < kMs16Groups; ++g) {
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
      if (row >= N) continue;
#pragma unroll
      for (int m = 0; m < MS; ++m) {
        float v = acc[g][rr][m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) {
          T o = static_cast<T>(v);
          if (bias != nullptr) o += static_cast<T>(bias[row]);
          out[(int64_t)(g * MS + m) * N + row] = o;
        }
      }
    }
  }
}

// S133 R2 gate: exact M=16 slice512 single-pass arm.  Default 0 = the
// production split dispatch; independent of VLLM_DCU_FP8_GEMV_MS16.
int ms16_s512_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_MS16_S512");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

// Shape gate for the slice512 arm: 16 A slices of 512 fp16 (16 KiB) + one
// folded [nkb] scale row in LDS; K must cover whole 8-code lanes.
bool ms16_s512_shape_ok(int K, int nkb) {
  if ((K % 8) != 0) return false;
  const size_t smem =
      (size_t)kMs16Rows * kMs16S512Slice * sizeof(__half) +
      (size_t)nkb * sizeof(float);
  return smem <= stream_smem_limit();
}

template <int RW, typename T>
void launch_gemv_stream_ms16_s512(int N, int K, int64_t w_stride, int rows,
                                  int nt, int nkb, int block_n, int cpb,
                                  const uint8_t* A, const uint8_t* W,
                                  const float* w_s, const __half* lut,
                                  const T* bias, T* C, hipStream_t stream) {
  const size_t smem =
      (size_t)kMs16Rows * kMs16S512Slice * sizeof(__half) +
      (size_t)nkb * sizeof(float);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
  fp8_emu_gemv_stream_ms16_s512_kernel<RW, T>
      <<<grid, block, smem, stream>>>(A, W, w_s, lut, bias, C, N, K,
                                      w_stride, rows, nkb, block_n, cpb);
}

template <typename T>
void dispatch_gemv_stream_ms16_s512(int N, int K, int64_t w_stride, int rows,
                                    int nt, int nkb, int block_n, int cpb,
                                    const uint8_t* A, const uint8_t* W,
                                    const float* w_s, const __half* lut,
                                    const T* bias, T* C, hipStream_t stream) {
  const int rw = gemv_rw(rows, nt);
  if (rw == 1)
    launch_gemv_stream_ms16_s512<1, T>(N, K, w_stride, rows, nt, nkb, block_n,
                                       cpb, A, W, w_s, lut, bias, C, stream);
  else if (rw == 2)
    launch_gemv_stream_ms16_s512<2, T>(N, K, w_stride, rows, nt, nkb, block_n,
                                       cpb, A, W, w_s, lut, bias, C, stream);
  else if (rw <= 4)
    launch_gemv_stream_ms16_s512<4, T>(N, K, w_stride, rows, nt, nkb, block_n,
                                       cpb, A, W, w_s, lut, bias, C, stream);
  else
    launch_gemv_stream_ms16_s512<8, T>(N, K, w_stride, rows, nt, nkb, block_n,
                                       cpb, A, W, w_s, lut, bias, C, stream);
}

// S104 WP-B gate: whole-A M-flat arm.  Off by default; the shape gate is the
// design's LDS budget (`M*K*2 + nkb*4 <= 56 KiB`), and M is clamped to the
// instantiated set {2,4,8} (M=3 runs the MS=4 kernel, M=5..7 the MS=8 one).
int wholea_ms_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_WHOLEA_M");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

bool wholea_ms_shape_ok(int M, int K, int nkb) {
  if (M < 2 || M > 8 || (K % 8) != 0) return false;
  // The launch sizes the buffer by the instantiated MS slot (M=3 -> MS=4), not
  // by the runtime M, so the gate has to use the same number.
  const int ms = M <= 2 ? 2 : (M <= 4 ? 4 : 8);
  const size_t smem =
      (size_t)ms * K * sizeof(__half) + (size_t)nkb * sizeof(float);
  return smem <= stream_smem_limit();
}

template <int RW, int MS, typename T>
void launch_gemv_wholea_ms(int M, int N, int K, int64_t w_stride, int rows,
                           int nt, int nkb, int block_n, int cpb,
                           const uint8_t* A, const uint8_t* W, const float* w_s,
                           const __half* lut, const T* bias, T* C,
                           hipStream_t stream) {
  const size_t smem = (size_t)MS * K * sizeof(__half) +
                      (size_t)nkb * sizeof(float);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
  fp8_emu_gemv_wholea_ms_kernel<RW, MS, 1, T>
      <<<grid, block, smem, stream>>>(A, W, w_s, lut, bias, C, M,
                                       N, K, w_stride, rows, nkb,
                                       block_n, cpb);
}

// M >= 2 dispatch of the whole-A M-flat kernel.  MS is the next instantiated
// slot (2/4/8) and RW comes from the same rows/nt rule as the stream path.
template <typename T>
void dispatch_gemv_wholea_ms(int M, int N, int K, int64_t w_stride, int rows,
                             int nt, int nkb, int block_n, int cpb,
                             const uint8_t* A, const uint8_t* W,
                             const float* w_s, const __half* lut, const T* bias,
                             T* C, hipStream_t stream) {
  const int rw = gemv_rw(rows, nt);
  const int ms = M <= 2 ? 2 : (M <= 4 ? 4 : 8);
#define S104_WA_MS_RW(MSv)                                                    \
  do {                                                                        \
    if (rw <= 1)                                                              \
      launch_gemv_wholea_ms<1, MSv, T>(M, N, K, w_stride, rows, nt, nkb,      \
                                       block_n, cpb, A, W, w_s, lut, bias,    \
                                       C, stream);                            \
    else if (rw == 2)                                                         \
      launch_gemv_wholea_ms<2, MSv, T>(M, N, K, w_stride, rows, nt, nkb,      \
                                       block_n, cpb, A, W, w_s, lut, bias,    \
                                       C, stream);                            \
    else if (rw <= 4)                                                         \
      launch_gemv_wholea_ms<4, MSv, T>(M, N, K, w_stride, rows, nt, nkb,      \
                                       block_n, cpb, A, W, w_s, lut, bias,    \
                                       C, stream);                            \
    else                                                                      \
      launch_gemv_wholea_ms<8, MSv, T>(M, N, K, w_stride, rows, nt, nkb,      \
                                       block_n, cpb, A, W, w_s, lut, bias,    \
                                       C, stream);                            \
  } while (0)
  if (ms == 2) {
    S104_WA_MS_RW(2);
  } else if (ms == 4) {
    S104_WA_MS_RW(4);
  } else {
    S104_WA_MS_RW(8);
  }
#undef S104_WA_MS_RW
}


// ---------------------------------------------------------------------------
// S107 P1': whole-A M-flat GEMV with the activation rows staged as fp8 codes.
// Same W traversal, W widening and dot2 chain as the S104 fp16 arm
// (`fp8_emu_gemv_wholea_ms_kernel`), but `sA` holds one byte per activation
// element instead of two: the staging LDS drops from MS*K*2 to MS*K bytes,
// which is what the S104 occupancy analysis asked for (K=5120/M=4: 40 KiB
// -> 20 KiB, i.e. 1 -> 3 blocks per CU; K=8704/M=4: 68 KiB, over the 56 KiB
// gate, -> 34 KiB, inside it).  The price is per-(m, chunk) widen work: each
// (m, chunk) reads one 16 B uint4 of codes from LDS and pushes its 16 codes
// through the LDS LUT before the MAC -- 16 2 B random reads, the same
// component the S103 kill_lut arm priced at 19% of the M=4 step (there it was
// 4-per-16 B on the W chunk).
// W8A8 entry only: the staging reads `a` as the caller's quantized fp8
// activation (K a multiple of 16, 16 B-aligned -- both hold for the quantizer
// output the W8A8 route feeds), so this arm needs no host-side change.  The
// arithmetic inside a block is bit-identical to the streaming W8A8 arm: only
// A's storage and the point where its codes are widened move.
// Gate: VLLM_DCU_FP8_GEMV_WHOLEA_M8 (default 0 = production stream path).
// LDS gate: MS*K + MS*nkb*4 <= 56 KiB (MS = the instantiated slot, 2/4/8).
template <int RW, int MS, int CPL, typename T>
__global__ void fp8_emu_gemv_wholea_ms8_kernel(
    const uint8_t* __restrict__ a,      // [M, K] fp8 codes
    const uint8_t* __restrict__ w,      // [N, K], row stride w_stride
    const float* __restrict__ a_s,      // [M, nkb]
    const float* __restrict__ w_s,      // [cdiv(N, block_n), nkb]
    const __half* __restrict__ lut,     // [256]
    const T* __restrict__ bias,         // [N] | null
    T* __restrict__ out,                // [M, N]
    const int M, const int N, const int K, const int64_t w_stride,
    const int rows, const int nkb, const int block_n, const int cpb) {
  extern __shared__ __align__(16) uint32_t dyn[];
  const int kv = K >> 4;  // fp8 uint4 (16 codes) per A row
  uint4* sA = reinterpret_cast<uint4*>(dyn);               // [MS][kv]
  float* sscale = reinterpret_cast<float*>(sA + MS * kv);  // [MS][nkb]
  __shared__ __half sl[256];

  constexpr int kSlice = CPL * kStreamSlice;
  constexpr int kSliceChunks = kSlice / (CPL * kStreamChunk);
  // S108 P1: ring depth 2 (was 3) -- one W uint4 in flight per slice pair.
  constexpr int kPf = 2;
  static_assert(kSliceChunks == 64,
                "one W uint4 per lane per (row, slice): the traversal order "
                "below relies on it");

  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;

  // One-time staging: LUT + MS whole A rows (fp8 codes) + folded per-(m,
  // block_k) scales, then ONE barrier.
  fp8_lut_stage(sl, lut, nt);
  {
    const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
    for (int i = t; i < MS * kv; i += nt) {
      const int m = i / kv;
      uint4 g = make_uint4(0u, 0u, 0u, 0u);
      if (m < M) g = av[i];
      sA[i] = g;
    }
    const int n0 = blockIdx.x * rows;
    const int nb = (int)(((int64_t)n0) / block_n);
    const float* __restrict__ wsr = w_s + (int64_t)nb * nkb;
    for (int i = t; i < MS * nkb; i += nt) {
      const int m = i / nkb;
      const int kb = i - m * nkb;
      sscale[i] = (m < M) ? a_s[(int64_t)m * nkb + kb] * wsr[kb] : 0.0f;
    }
  }
  __syncthreads();  // the only barrier after staging

  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);

  float acc[RW][MS];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr)
#pragma unroll
    for (int m = 0; m < MS; ++m) acc[rr][m] = 0.0f;

  // W chunk pipeline, kPf slices ahead (same peel-by-kPf structure as the m1
  // kernel; the peel is what keeps the ring subscript a literal).
  uint4 pf[kPf][RW][CPL];
#pragma unroll
  for (int pre = 0; pre < kPf; ++pre) {
    const int sp = pre * kSlice;
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
#pragma unroll
      for (int c = 0; c < CPL; ++c) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row < N && sp + (c * 64 + lane) * kStreamChunk < K) {
          v = wv[(((int64_t)row * w_stride) >> 4) + (sp >> 4) + c * 64 + lane];
        }
        pf[pre][rr][c] = v;
      }
    }
  }

  // One slice body: consume pf[B] (slice S0's chunks) with the dot2 chain,
  // then refill pf[B] with slice REFILL.  The widened W chunk p[] feeds every
  // m; each m then widens its own 16 fp8 codes of A through the LDS table
  // before the dot2 chain.
  // S108 P1: compute-then-refill.  The refill used to overwrite the buffer the
  // MAC was still reading, which forced the `vvc[CPL]` holding copy; a chunk
  // refilled here is consumed one slice of compute later (ring depth kPf = 2),
  // which leaves the compiler the promisable order at no register cost --
  // measured 53 -> 45 VGPR at RW=1/MS=4 (the other order, widen-refill-MAC,
  // costs 51).
#define VLLM_FP8_WHOLEA_MS8_SLICE(S0, B, REFILL)                             \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int totc_ = (K - s0_) >> 4;                                        \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row = n0 + warp + rr * nwarp;                                \
      if (row < N) {                                                         \
        _Pragma("unroll")                                                    \
        for (int c = 0; c < CPL; ++c) {                                      \
          if (lane >= min(64, totc_ - c * 64)) continue;                     \
          uint32_t p[8];                                                     \
          VLLM_GEMV_LUT_WIDEN(sl, pf[B][rr][c], p);                          \
          const int kbc = gemv_scale_block_idx(                              \
              (s0_ >> 4) + c * 64 + lane, cpb, -1);                         \
          const int adx = (s0_ >> 4) + c * 64 + lane;                        \
          _Pragma("unroll")                                                  \
          for (int m = 0; m < MS; ++m) {                                     \
            if (m < M) {                                                     \
              const uint4 av = sA[m * kv + adx];                             \
              uint4 xa, xb;                                                  \
              fp8x4_to_f16x2x2(sl, av.x, xa.x, xa.y);                        \
              fp8x4_to_f16x2x2(sl, av.y, xa.z, xa.w);                        \
              fp8x4_to_f16x2x2(sl, av.z, xb.x, xb.y);                        \
              fp8x4_to_f16x2x2(sl, av.w, xb.z, xb.w);                        \
              float lc;                                                      \
              VLLM_GEMV_MAC(p, xa, xb, lc, false);                           \
              acc[rr][m] += lc * sscale[m * nkb + kbc];                      \
            }                                                                \
          }                                                                  \
        }                                                                    \
      }                                                                      \
      const int s2_ = (REFILL);                                              \
      _Pragma("unroll")                                                      \
      for (int c = 0; c < CPL; ++c) {                                        \
        uint4 vn = make_uint4(0u, 0u, 0u, 0u);                               \
        if (s2_ < K && row < N &&                                            \
            s2_ + (c * 64 + lane) * kStreamChunk < K) {                      \
          vn = wv[(((int64_t)row * w_stride) >> 4) + (s2_ >> 4) +            \
                  c * 64 + lane];                                            \
        }                                                                    \
        pf[B][rr][c] = vn;                                                   \
      }                                                                      \
    }                                                                        \
  } while (0)

  // K walk, peeled by kPf slices so pf's buffer index is a literal.
  int s0 = 0;
  for (; s0 + kPf * kSlice <= K; s0 += kPf * kSlice) {
    VLLM_FP8_WHOLEA_MS8_SLICE(s0, 0, s0 + kPf * kSlice);
    VLLM_FP8_WHOLEA_MS8_SLICE(s0 + kSlice, 1, s0 + (kPf + 1) * kSlice);
  }
  if (s0 < K) {
    VLLM_FP8_WHOLEA_MS8_SLICE(s0, 0, s0 + kPf * kSlice);
    s0 += kSlice;
    if (s0 < K) VLLM_FP8_WHOLEA_MS8_SLICE(s0, 1, s0 + kPf * kSlice);
  }
#undef VLLM_FP8_WHOLEA_MS8_SLICE



  // Cross-lane reduction; lane 0 owns the row, one output row per m.
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        float v = acc[rr][m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) {
          T o = static_cast<T>(v);
          if (bias != nullptr) o += static_cast<T>(bias[row]);
          out[(int64_t)m * N + row] = o;
        }
      }
    }
  }
}




// S108 P2: the same arm with the A-side widen done in arithmetic instead of
// through the 256-entry LDS table (`fp8x4_to_f16x2x2_alu`).  Per (m, chunk)
// the A-side LDS traffic drops from 16 codes + 32 B of table reads to the 16
// codes alone; the table stays staged because the W side still uses it.  The
// widen is bit-identical to the table on all 256 codes, so the outputs stay
// `torch.equal` with the LUT arm.
template <int RW, int MS, int CPL, typename T>
__global__ void
fp8_emu_gemv_wholea_ms8lf_kernel(
    const uint8_t* __restrict__ a,      // [M, K] fp8 codes
    const uint8_t* __restrict__ w,      // [N, K], row stride w_stride
    const float* __restrict__ a_s,      // [M, nkb]
    const float* __restrict__ w_s,      // [cdiv(N, block_n), nkb]
    const __half* __restrict__ lut,     // [256]
    const T* __restrict__ bias,         // [N] | null
    T* __restrict__ out,                // [M, N]
    const int M, const int N, const int K, const int64_t w_stride,
    const int rows, const int nkb, const int block_n, const int cpb) {
  extern __shared__ __align__(16) uint32_t dyn[];
  const int kv = K >> 4;  // fp8 uint4 (16 codes) per A row
  uint4* sA = reinterpret_cast<uint4*>(dyn);               // [MS][kv]
  float* sscale = reinterpret_cast<float*>(sA + MS * kv);  // [MS][nkb]
  __shared__ __half sl[256];

  constexpr int kSlice = CPL * kStreamSlice;
  constexpr int kSliceChunks = kSlice / (CPL * kStreamChunk);
  // S108 P1: ring depth 2 (was 3) -- one W uint4 in flight per slice pair.
  constexpr int kPf = 2;
  static_assert(kSliceChunks == 64,
                "one W uint4 per lane per (row, slice): the traversal order "
                "below relies on it");

  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;

  // One-time staging: LUT + MS whole A rows (fp8 codes) + folded per-(m,
  // block_k) scales, then ONE barrier.
  fp8_lut_stage(sl, lut, nt);
  {
    const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
    for (int i = t; i < MS * kv; i += nt) {
      const int m = i / kv;
      uint4 g = make_uint4(0u, 0u, 0u, 0u);
      if (m < M) g = av[i];
      sA[i] = g;
    }
    const int n0 = blockIdx.x * rows;
    const int nb = (int)(((int64_t)n0) / block_n);
    const float* __restrict__ wsr = w_s + (int64_t)nb * nkb;
    for (int i = t; i < MS * nkb; i += nt) {
      const int m = i / nkb;
      const int kb = i - m * nkb;
      sscale[i] = (m < M) ? a_s[(int64_t)m * nkb + kb] * wsr[kb] : 0.0f;
    }
  }
  __syncthreads();  // the only barrier after staging

  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);

  float acc[RW][MS];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr)
#pragma unroll
    for (int m = 0; m < MS; ++m) acc[rr][m] = 0.0f;

  // W chunk pipeline, kPf slices ahead (same peel-by-kPf structure as the m1
  // kernel; the peel is what keeps the ring subscript a literal).
  uint4 pf[kPf][RW][CPL];
#pragma unroll
  for (int pre = 0; pre < kPf; ++pre) {
    const int sp = pre * kSlice;
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
#pragma unroll
      for (int c = 0; c < CPL; ++c) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row < N && sp + (c * 64 + lane) * kStreamChunk < K) {
          v = wv[(((int64_t)row * w_stride) >> 4) + (sp >> 4) + c * 64 + lane];
        }
        pf[pre][rr][c] = v;
      }
    }
  }

  // One slice body: consume pf[B] (slice S0's chunks) with the dot2 chain,
  // then refill pf[B] with slice REFILL.  The widened W chunk p[] feeds every
  // m; each m then widens its own 16 fp8 codes of A through the LDS table
  // before the dot2 chain.
  // (S108 P2 clone of the P1 slice body.)
  // S108 P1: compute-then-refill.  The refill used to overwrite the buffer the
  // MAC was still reading, which forced the `vvc[CPL]` holding copy; a chunk
  // refilled here is consumed one slice of compute later (ring depth kPf = 2),
  // which leaves the compiler the promisable order at no register cost --
  // measured 53 -> 45 VGPR at RW=1/MS=4 (the other order, widen-refill-MAC,
  // costs 51).
#define VLLM_FP8_WHOLEA_MS8LF_SLICE(S0, B, REFILL)                             \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int totc_ = (K - s0_) >> 4;                                        \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row = n0 + warp + rr * nwarp;                                \
      if (row < N) {                                                         \
        _Pragma("unroll")                                                    \
        for (int c = 0; c < CPL; ++c) {                                      \
          if (lane >= min(64, totc_ - c * 64)) continue;                     \
          uint32_t p[8];                                                     \
          VLLM_GEMV_LUT_WIDEN(sl, pf[B][rr][c], p);                          \
          const int kbc = gemv_scale_block_idx(                              \
              (s0_ >> 4) + c * 64 + lane, cpb, -1);                         \
          const int adx = (s0_ >> 4) + c * 64 + lane;                        \
          _Pragma("unroll")                                                  \
          for (int m = 0; m < MS; ++m) {                                     \
            if (m < M) {                                                     \
              const uint4 av = sA[m * kv + adx];                             \
              uint4 xa, xb;                                                  \
              fp8x4_to_f16x2x2_alu(av.x, xa.x, xa.y);                        \
              fp8x4_to_f16x2x2_alu(av.y, xa.z, xa.w);                        \
              fp8x4_to_f16x2x2_alu(av.z, xb.x, xb.y);                        \
              fp8x4_to_f16x2x2_alu(av.w, xb.z, xb.w);                        \
              float lc;                                                      \
              VLLM_GEMV_MAC(p, xa, xb, lc, false);                           \
              acc[rr][m] += lc * sscale[m * nkb + kbc];                      \
            }                                                                \
          }                                                                  \
        }                                                                    \
      }                                                                      \
      const int s2_ = (REFILL);                                              \
      _Pragma("unroll")                                                      \
      for (int c = 0; c < CPL; ++c) {                                        \
        uint4 vn = make_uint4(0u, 0u, 0u, 0u);                               \
        if (s2_ < K && row < N &&                                            \
            s2_ + (c * 64 + lane) * kStreamChunk < K) {                      \
          vn = wv[(((int64_t)row * w_stride) >> 4) + (s2_ >> 4) +            \
                  c * 64 + lane];                                            \
        }                                                                    \
        pf[B][rr][c] = vn;                                                   \
      }                                                                      \
    }                                                                        \
  } while (0)

  // K walk, peeled by kPf slices so pf's buffer index is a literal.
  int s0 = 0;
  for (; s0 + kPf * kSlice <= K; s0 += kPf * kSlice) {
    VLLM_FP8_WHOLEA_MS8LF_SLICE(s0, 0, s0 + kPf * kSlice);
    VLLM_FP8_WHOLEA_MS8LF_SLICE(s0 + kSlice, 1, s0 + (kPf + 1) * kSlice);
  }
  if (s0 < K) {
    VLLM_FP8_WHOLEA_MS8LF_SLICE(s0, 0, s0 + kPf * kSlice);
    s0 += kSlice;
    if (s0 < K) VLLM_FP8_WHOLEA_MS8LF_SLICE(s0, 1, s0 + kPf * kSlice);
  }
#undef VLLM_FP8_WHOLEA_MS8LF_SLICE



  // Cross-lane reduction; lane 0 owns the row, one output row per m.
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        float v = acc[rr][m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) {
          T o = static_cast<T>(v);
          if (bias != nullptr) o += static_cast<T>(bias[row]);
          out[(int64_t)m * N + row] = o;
        }
      }
    }
  }
}




// S108 verdict (2026-11-19): both arms measured worse than the shipped
// stream arm and are kept OFF by default -- P1 (VGPR 53 -> 45) changed nothing
// at the only geometry where the warp count could move (K=3072/M=4, rows=4,
// 256 threads: 4 blk/16 warps in both vgpr regimes), and the LUT-free widen
// costs more in VALU than it saves in LDS reads (127.7 vs 47.6 ms/step at
// M=4).  See docs/result/z100-s108-wa8-vgpr-lutfree-result.md.
//
// S107 P1' gate: fp8 whole-A arm.  Off by default; the shape gate is the same
// 56 KiB LDS budget with one byte per staged activation element, and M is
// clamped to the instantiated set {2,4,8} exactly like the fp16 arm.
int wholea_ms8_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_WHOLEA_M8");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

bool wholea_ms8_shape_ok(int M, int K, int nkb, const uint8_t* A) {
  if (M < 2 || M > 8 || (K % 16) != 0) return false;
  // The staged rows are 16 B uint4 words, so the caller's buffer has to be
  // 16-byte aligned as well.
  if ((reinterpret_cast<uintptr_t>(A) % 16) != 0) return false;
  // Sized by the instantiated MS slot (M=3 -> MS=4), not by the runtime M.
  const int ms = M <= 2 ? 2 : (M <= 4 ? 4 : 8);
  const size_t smem = (size_t)ms * K + (size_t)ms * nkb * sizeof(float);
  return smem <= stream_smem_limit();
}

template <int RW, int MS, typename T>
void launch_gemv_wholea_ms8(int M, int N, int K, int64_t w_stride, int rows,
                            int nt, int nkb, int block_n, int cpb,
                            const uint8_t* A, const uint8_t* W,
                            const float* a_s, const float* w_s,
                            const __half* lut, const T* bias, T* C,
                            hipStream_t stream) {
  const size_t smem = (size_t)MS * K + (size_t)MS * nkb * sizeof(float);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
  fp8_emu_gemv_wholea_ms8_kernel<RW, MS, 1, T>
      <<<grid, block, smem, stream>>>(A, W, a_s, w_s, lut, bias, C,
                                       M, N, K, w_stride, rows, nkb,
                                       block_n, cpb);
}

// M >= 2 dispatch of the fp8 whole-A arm; MS is the next instantiated slot
// and RW comes from the same rows/nt rule as the stream path.
template <typename T>
void dispatch_gemv_wholea_ms8(int M, int N, int K, int64_t w_stride, int rows,
                              int nt, int nkb, int block_n, int cpb,
                              const uint8_t* A, const uint8_t* W,
                              const float* a_s, const float* w_s,
                              const __half* lut, const T* bias, T* C,
                              hipStream_t stream) {
  const int rw = gemv_rw(rows, nt);
  const int ms = M <= 2 ? 2 : (M <= 4 ? 4 : 8);
#define S107_WA_MS8_RW(MSv)                                                  \
  do {                                                                       \
    if (rw <= 1)                                                             \
      launch_gemv_wholea_ms8<1, MSv, T>(M, N, K, w_stride, rows, nt, nkb,    \
                                        block_n, cpb, A, W, a_s, w_s, lut,   \
                                        bias, C, stream);                    \
    else if (rw == 2)                                                        \
      launch_gemv_wholea_ms8<2, MSv, T>(M, N, K, w_stride, rows, nt, nkb,    \
                                        block_n, cpb, A, W, a_s, w_s, lut,   \
                                        bias, C, stream);                    \
    else if (rw <= 4)                                                        \
      launch_gemv_wholea_ms8<4, MSv, T>(M, N, K, w_stride, rows, nt, nkb,    \
                                        block_n, cpb, A, W, a_s, w_s, lut,   \
                                        bias, C, stream);                    \
    else                                                                     \
      launch_gemv_wholea_ms8<8, MSv, T>(M, N, K, w_stride, rows, nt, nkb,    \
                                        block_n, cpb, A, W, a_s, w_s, lut,   \
                                        bias, C, stream);                    \
  } while (0)
  if (ms == 2) {
    S107_WA_MS8_RW(2);
  } else if (ms == 4) {
    S107_WA_MS8_RW(4);
  } else {
    S107_WA_MS8_RW(8);
  }
#undef S107_WA_MS8_RW
}

// S108 P2 gate: LUT-free A-side widen.  Off by default; when set it takes the
// wa8 arm and swaps only the widen primitive, so the shape gate, the launch
// geometry and the arithmetic order are the ones S107's arm already has.
// Priority: WHOLEA_M8_LF=1 > WHOLEA_M8=1 > stream.
int wholea_ms8lf_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_WHOLEA_M8_LF");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

template <int RW, int MS, typename T>
void launch_gemv_wholea_ms8lf(int M, int N, int K, int64_t w_stride, int rows,
                              int nt, int nkb, int block_n, int cpb,
                              const uint8_t* A, const uint8_t* W,
                              const float* a_s, const float* w_s,
                              const __half* lut, const T* bias, T* C,
                              hipStream_t stream) {
  const size_t smem = (size_t)MS * K + (size_t)MS * nkb * sizeof(float);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
  fp8_emu_gemv_wholea_ms8lf_kernel<RW, MS, 1, T>
      <<<grid, block, smem, stream>>>(A, W, a_s, w_s, lut, bias, C,
                                       M, N, K, w_stride, rows, nkb,
                                       block_n, cpb);
}

template <typename T>
void dispatch_gemv_wholea_ms8lf(int M, int N, int K, int64_t w_stride,
                                int rows, int nt, int nkb, int block_n,
                                int cpb, const uint8_t* A, const uint8_t* W,
                                const float* a_s, const float* w_s,
                                const __half* lut, const T* bias, T* C,
                                hipStream_t stream) {
  const int rw = gemv_rw(rows, nt);
  const int ms = M <= 2 ? 2 : (M <= 4 ? 4 : 8);
#define S108_WA_MS8LF_RW(MSv)                                                \
  do {                                                                       \
    if (rw <= 1)                                                             \
      launch_gemv_wholea_ms8lf<1, MSv, T>(M, N, K, w_stride, rows, nt, nkb,  \
                                          block_n, cpb, A, W, a_s, w_s, lut, \
                                          bias, C, stream);                  \
    else if (rw == 2)                                                        \
      launch_gemv_wholea_ms8lf<2, MSv, T>(M, N, K, w_stride, rows, nt, nkb,  \
                                          block_n, cpb, A, W, a_s, w_s, lut, \
                                          bias, C, stream);                  \
    else if (rw <= 4)                                                        \
      launch_gemv_wholea_ms8lf<4, MSv, T>(M, N, K, w_stride, rows, nt, nkb,  \
                                          block_n, cpb, A, W, a_s, w_s, lut, \
                                          bias, C, stream);                  \
    else                                                                     \
      launch_gemv_wholea_ms8lf<8, MSv, T>(M, N, K, w_stride, rows, nt, nkb,  \
                                          block_n, cpb, A, W, a_s, w_s, lut, \
                                          bias, C, stream);                  \
  } while (0)
  if (ms == 2) {
    S108_WA_MS8LF_RW(2);
  } else if (ms == 4) {
    S108_WA_MS8LF_RW(4);
  } else {
    S108_WA_MS8LF_RW(8);
  }
#undef S108_WA_MS8LF_RW
}


template <int PF, int MS, int RW, typename T, bool PK = false,
          bool EXACT = false, int CPL = 1, int CH = 1, int kCpbShift = -1>
void launch_gemv_stream_pf(int M, int N, int K, int64_t w_stride, int rows,
                           int nt, int nkb, int block_n, int cpb, bool a16,
                           const uint8_t* A, const uint8_t* W,
                           const float* a_s, const float* w_s,
                           const __half* lut, const T* bias, T* C,
                           hipStream_t stream) {
  const size_t smem = (size_t)MS * CPL * kStreamSlice * sizeof(__half) +
                      (size_t)(EXACT ? MS : M) * nkb * sizeof(float);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
  fp8_emu_gemv_stream_block_kernel<PF, MS, RW, T, PK, EXACT, CPL, CH, kCpbShift>
      <<<grid, block, smem, stream>>>(A, W, a_s, w_s, lut, bias, C, M, N, K,
                                      w_stride, rows, nkb, block_n, cpb,
                                      a16 ? 1 : 0);
}

template <int MS, int RW, typename T, bool PK = false, bool EXACT = false,
          int CPL = 1, int CH = 1, int kCpbShift = -1>
void launch_gemv_stream(int M, int N, int K, int64_t w_stride, int rows, int nt,
                        int nkb, int block_n, int cpb, bool a16,
                        const uint8_t* A, const uint8_t* W, const float* a_s,
                        const float* w_s, const __half* lut, const T* bias,
                        T* C, hipStream_t stream) {
  // S40 A1: the pf[4] ring instantiates only for RW <= 2 (if constexpr keeps
  // the RW > 2, PF = 4 fat kernels out of the binary).
  if constexpr (RW <= 2 && !PK) {
    if (gemv_pf4_enabled()) {
      launch_gemv_stream_pf<4, MS, RW, T, PK, EXACT, CPL, CH, kCpbShift>(
          M, N, K, w_stride, rows, nt, nkb, block_n, cpb, a16, A, W, a_s, w_s,
          lut, bias, C, stream);
      return;
    }
  }
  launch_gemv_stream_pf<2, MS, RW, T, PK, EXACT, CPL, CH, kCpbShift>(
      M, N, K, w_stride, rows, nt, nkb, block_n, cpb, a16, A, W, a_s, w_s, lut,
      bias, C, stream);
}

// S23 / O4: highest M that may still take the streaming decode kernel.
// Unset (or <= 0) means "no limit", i.e. today's dispatch untouched; a value V
// means "skip the stream path when M >= V", so `run_block`'s tile branch takes
// the call (with VLLM_DCU_FP8_DECODE_CFG picking the O3 tile).  Parsed once per
// process, same pattern as the knobs above, so an A/B needs no rebuild.
//
// Why a gate at all: on 5120:1536 (K = 1536) at M = 8 the stream kernel
// measures 92.1 us (86 GB/s) against 63.6 us (124 GB/s) for an O3 wide-BK tile,
// because the A slice -- and its LDS read amplification -- grows with M while
// the tiled GEMM is M-flat.  At M = 4 the same shape is 49.7 us on the stream
// path against ~63 us tiled, so the crossover sits between M = 4 and 8.
int stream_max_m() {
  static const int lim = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_STREAM_MAX_M");
    if (e == nullptr) return 0;
    const int v = std::atoi(e);
    return v > 0 ? v : 0;
  }();
  return lim;
}

// P2 A/B knob: rows per block for the streaming kernel, overriding the auto
// rule in `stream_block_select` (0 = auto).  The slice kernel has no per-row
// software pipeline left, so the old prefetch knob
// (VLLM_DCU_FP8_GEMV_PREF, PREF=1/3) retired with it.
int stream_rows_override() {
  static const int v = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_STREAM_ROWS");
    if (e == nullptr) return 0;
    const int x = std::atoi(e);
    return (x == 4 || x == 8 || x == 16 || x == 32 || x == 64) ? x : 0;
  }();
  return v;
}

// S117 WP1: split the rows override by M.  Default off, so the shipped
// geometry is unchanged until the service A/B accepts it.
int gemv_rows_hi_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_ROWS_HI");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

// Streaming path available *and* its geometry chosen.  Returns 0 = none,
// 1 = variant 1, 2 = variant 2.
//
// Variant 1: `rows` divides `block_n` (so a block never straddles a w_s row)
// and the grid still fills the 60 CUs; 512 threads is the block size the
// probe measured 621 GB/s with.  Its LDS budget is one A slice
// (`stream_ms_for(M)` * kStreamSlice fp16) plus the folded scales, so M = 8
// no longer falls out of the path at K = 5120 (the old whole-A tile was
// M*K*2 = 82 KiB there -- GEMV-OPT-20261025.md P0).
// Variant 2 additionally stages the *whole* A tile in registers-then-LDS, so
// its gate is still the full M*K*2 budget, and needs exactly 8 warps x RW=8
// rows and a block_n that rows=64 divides (its per-warp row ownership is
// fixed at launch).
int stream_block_select(int M, int N, int K, int64_t w_stride, int nkb,
                        int block_n, int block_k, int want, int& rows,
                        int& nt) {
  // S132 D1-A1 / S133 R2: the M=16 single-pass arms ride the same streaming
  // selector.  Without this exception the M gate below would reject M=16 and
  // the host entry would fall to the tiled GEMM -- a different accumulation
  // order.
  const bool ms16_select =
      (M == 16 && (ms16_singlepass_enabled() || ms16_s512_enabled()));
  if (want == 0 || M < 1 || (M > kMsMax && !ms16_select)) return 0;
  // S23 / O4: the M gate (see stream_max_m).  0 = no limit = today's dispatch.
  const int stream_m_lim = stream_max_m();
  if (stream_m_lim != 0 && M >= stream_m_lim) return 0;
  if (K < 64 || (K % kStreamChunk) != 0) return 0;
  if ((w_stride % kStreamChunk) != 0) return 0;
  if (block_k < kStreamChunk || (block_k % kStreamChunk) != 0) return 0;
  if (block_n < 8 || (block_n % 8) != 0) return 0;
  const bool want2 = (want == 2 && M <= 4 && (block_n % 64) == 0);
  const size_t smem =
      (want2 ? (size_t)M * K * sizeof(__half)
             : (size_t)stream_ms_for(M) * kStreamSlice * sizeof(__half)) +
      (size_t)M * nkb * sizeof(float);
  if (smem > stream_smem_limit()) return 0;
  if (want2) {
    // WP-A2 follow-up: whole-A geometry is env-tunable (VLLM_DCU_FP8_GEMV_
    // STREAM2_ROWS = rows per block); nt keeps RW = rows/(nt>>6) in {1,2,4,8}.
    // Default 64 = the shipped text (RW 8 at 512 threads).
    static const int rows2 = []() {
      const char* e = std::getenv("VLLM_DCU_FP8_GEMV_STREAM2_ROWS");
      const int v = e != nullptr ? std::atoi(e) : 64;
      switch (v) {
        case 8: return 8;    // nt 256, RW 2
        case 16: return 16;  // nt 512, RW 2
        case 32: return 32;  // nt 512, RW 4
        default: return 64;  // nt 512, RW 8 (shipped)
      }
    }();
    rows = rows2;
    nt = rows2 >= 16 ? 512 : 256;
    return 2;
  }
  // S39 A5 (B1-a): small-K runway.  For K <= 2048 (o/gdn_out, K = 1536) the
  // kStreamSlice = 1024 walk is 1.5 slices: the peel path runs the second
  // half-slice unpipelined.  rows=8 at nt=256 (RW = 2, two rows in flight
  // per warp) doubles the rows per block without widening the slice, which
  // measured faster on the o/out shapes; other shapes keep today's rule.
  // Gate: VLLM_DCU_FP8_GEMV_SMALLK (default 0 = today's dispatch).
  static const bool smallk_runway = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_SMALLK");
    return e != nullptr && std::atoi(e) != 0;
  }();
  if (smallk_runway && K <= 2048 && N >= 4096 && (block_n % 8) == 0) {
    rows = 8;
    nt = 256;
    return 1;
  }
  // P2 A/B knob (no rebuild): fixed rows per block; must divide block_n so a
  // block never straddles a w_s row.  Block size follows rows (one warp per
  // 8 rows, capped at 512 threads), so rows/nwarp is exact for the kernel's
  // per-warp W pipeline.
  // S117 WP1: the rows override (VLLM_DCU_FP8_GEMV_STREAM_ROWS, the S34-WP3
  // TP=2 tuning) only applies to the single-stream shapes it was fitted on.
  // On the TP=4 shards M = 5..8 is faster with the auto rule's rows=8 (one
  // weight pass over fewer, wider blocks): probe 43.48 -> 38.53 ms/step at
  // M=8, +11.4%, bit-identical output.  M <= 4 keeps rows=4, where it is
  // still the best geometry (M=4: 23.55 vs 25.06 ms/step).
  const int rows_ov = stream_rows_override();
  const bool rows_ov_applies = rows_ov != 0 && (block_n % rows_ov) == 0 &&
                               (!gemv_rows_hi_enabled() || M <= 4);
  if (rows_ov_applies) {
    rows = rows_ov;
    nt = rows_ov >= 8 ? 512 : rows_ov * 64;
    return 1;
  }
  // S103 WP-E: runtime arm override (set_gemv_arm op) pins rows/nt for A/B
  // sweeps without rebuilds.  Validated like the P2 override: rows must
  // divide block_n and the resulting RW must be a compiled instantiation
  // (1/2/4/8); nt defaults to the rows rule and is capped at 1024 threads.
  {
    const GemvArmOverride& ov = gemv_arm_override();
    if (ov.rows > 0 && (block_n % ov.rows) == 0) {
      const int nt_ov = ov.nt > 0 ? ov.nt : (ov.rows >= 8 ? 512 : ov.rows * 64);
      if (nt_ov >= 64 && (nt_ov % 64) == 0 && nt_ov <= 1024 &&
          ov.rows % (nt_ov >> 6) == 0 && ov.rows / (nt_ov >> 6) <= 8) {
        rows = ov.rows;
        nt = nt_ov;
        return 1;
      }
    }
  }
  // Load balance beats A-restaging: the perf1 s1 table shows 420-445 GB/s once
  // the grid has ~112+ blocks (N=3584/8704) but only 250-400 GB/s at 64-80
  // blocks (N=1280/4096/5120), because ceil(blocks/60) waves leave CUs idle at
  // the tail.  rows=8 (one row per warp at 512 threads, the geometry the
  // gemv_probe lds_* sweep ran 451 GB/s with at M=8) puts every production N
  // at 160+ blocks (N=1280 -> 160, N=8704 -> 1088); rows=4 only when 8 would
  // still leave fewer than kStreamMinBlocks.  The staging cost this re-tunes
  // is L2-resident: A rows are re-read per block, not re-streamed from DRAM.
  constexpr int kStreamMinBlocks = 120;
  rows = 8;
  if ((N + rows - 1) / rows < kStreamMinBlocks && (block_n % 4) == 0 &&
      (N + 3) / 4 >= kStreamMinBlocks)
    rows = 4;
  nt = rows >= 8 ? 512 : rows * 64;
  return 1;
}

// 0 = old GEMV, 1 = streaming variant 1 (default), 2 = variant 2.  Read once
// per process so an A/B needs no rebuild.
int stream_block_mode() {
  static const int mode = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_STREAM");
    if (e == nullptr) return 1;
    const int v = std::atoi(e);
    return v <= 0 ? 0 : (v == 2 ? 2 : 1);
  }();
  return mode;
}

// WP-A3 M3FAST: exact-M=3 arm of the streaming kernel (template dispatch
// below): MS=3 instantiation (no dead 4th row slot), compile-time m bounds
// (EXACT) and the v_pk_fma_f16 MAC (PK).  0 = today's dispatch (default).
// Gated behind the env so the production path is byte-identical until the
// A/B flips the knob; rollback = unset the env (no .so swap).
int gemv_m3fast_enabled() {
  static const bool on = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_M3FAST");
    return e != nullptr && std::atoi(e) != 0;
  }();
  return on;
}

template <typename T>
void dispatch_gemv_stream(int M, int N, int K, int64_t w_stride, int rows,
                          int nt, int nkb, int block_n, int cpb, bool a16,
                          const uint8_t* A, const uint8_t* W,
                          const float* a_s, const float* w_s,
                          const __half* lut, const T* bias, T* C,
                          hipStream_t stream) {
  // Rows per warp of the W pipeline: the selector pairs `rows` with a block
  // size of min(512, rows*64), so RW is a whole number in 1..8.
  const int rw = gemv_rw(rows, nt);
  // PK/EXACT select the M3FAST arms (fp16-pair MAC / compile-time M bound);
  // both are off unless VLLM_DCU_FP8_GEMV_M3FAST asked for them.
// S115 WP-A: `SHIFTv` only shapes the RW == 1 arm (the production geometry);
// the wider-RW fallbacks keep the generic division so the instance count of
// the fat kernels does not grow with RW.
#define VLLM_FP8_EMU_GEMV_STREAM_RW(MS, PKv, EXACTv, SHIFTv)                 \
  do {                                                                       \
    if (rw <= 1) {                                                           \
      launch_gemv_stream<MS, 1, T, PKv, EXACTv, 1, 1, SHIFTv>(               \
          M, N, K, w_stride, rows, nt, nkb, block_n, cpb, a16, A, W, a_s,    \
          w_s, lut, bias, C, stream);                                        \
      return;                                                                \
    }                                                                        \
    if (rw == 2) {                                                           \
      launch_gemv_stream<MS, 2, T, PKv, EXACTv>(                             \
          M, N, K, w_stride, rows, nt, nkb, block_n, cpb, a16, A, W, a_s,    \
          w_s, lut, bias, C, stream);                                        \
      return;                                                                \
    }                                                                        \
    if (rw <= 4) {                                                           \
      launch_gemv_stream<MS, 4, T, PKv, EXACTv>(                             \
          M, N, K, w_stride, rows, nt, nkb, block_n, cpb, a16, A, W, a_s,    \
          w_s, lut, bias, C, stream);                                        \
      return;                                                                \
    }                                                                        \
    launch_gemv_stream<MS, 8, T, PKv, EXACTv>(                               \
        M, N, K, w_stride, rows, nt, nkb, block_n, cpb, a16, A, W, a_s, w_s, \
        lut, bias, C, stream);                                               \
    return;                                                                  \
  } while (0)
  // S103 WP-C: the M >= 3 production arms at RW = 1 only (the geometry the
  // trace shows: MS=4/RW=1 for k=3 -> M=4, MS=kMsMax/RW=1 for M=5..8).  Every
  // other geometry keeps today's instantiations, so the compile growth stays
  // at 7 arms per MS instead of a full cross product.
#define S103_STREAM_ARGS                                                      \
  M, N, K, w_stride, rows, nt, nkb, block_n, cpb, a16, A, W, a_s, w_s, lut,   \
      bias, C, stream
#define S103_STREAM_ARM(MSv, PKv, CPLv, CHv, SHIFTv)                         \
  do {                                                                        \
    launch_gemv_stream<MSv, 1, T, PKv, false, CPLv, CHv, SHIFTv>(              \
        S103_STREAM_ARGS);                                                    \
    return;                                                                   \
  } while (0)
#define S103_STREAM_ARMEX(MSv, PKv, CPLv, CHv, SHIFTv)                       \
  do {                                                                        \
    launch_gemv_stream<MSv, 1, T, PKv, true, CPLv, CHv, SHIFTv>(               \
        S103_STREAM_ARGS);                                                    \
    return;                                                                   \
  } while (0)
// S115 WP-A: every non-PK group gets a shift-3 copy (pk keeps the generic
// division: the M3FAST arm is not on any production path).
// S115 WP-B: when the runtime M equals the instantiated slot (M == MSv) the
// `m < M` guard and the `EXACT ? MS : M` row count are constants, so an
// EXACT arm is tried first; M != MSv keeps the guarded arm.
#define S103_STREAM_ARMSET2(MSv, CPLv, CHv)                                  \
  do {                                                                       \
    if (exact) {                                                             \
      if (sh8) S103_STREAM_ARMEX(MSv, false, CPLv, CHv, 3);                  \
      S103_STREAM_ARMEX(MSv, false, CPLv, CHv, -1);                          \
    }                                                                        \
    if (sh8) S103_STREAM_ARM(MSv, false, CPLv, CHv, 3);                      \
    S103_STREAM_ARM(MSv, false, CPLv, CHv, -1);                              \
  } while (0)
#define S103_STREAM_ARMSET(MSv, cpl, ch, pk)                                  \
  do {                                                                        \
    const bool exact = (M == MSv);                                            \
    if (cpl == 1 && ch == 1 && !pk) S103_STREAM_ARMSET2(MSv, 1, 1);           \
    if (cpl == 1 && ch >= 4 && !pk) S103_STREAM_ARMSET2(MSv, 1, 4);           \
    if (cpl >= 2 && ch == 1 && !pk) S103_STREAM_ARMSET2(MSv, 2, 1);           \
    if (cpl >= 2 && ch >= 4 && !pk) S103_STREAM_ARMSET2(MSv, 2, 4);           \
    if (cpl == 1 && ch == 1 && pk) S103_STREAM_ARM(MSv, true, 1, 1, -1);      \
    if (cpl == 1 && ch >= 4 && pk) S103_STREAM_ARM(MSv, true, 1, 4, -1);      \
    if (cpl >= 2 && ch == 1 && pk) S103_STREAM_ARM(MSv, true, 2, 1, -1);      \
    if (cpl >= 2 && ch >= 4 && pk) S103_STREAM_ARM(MSv, true, 2, 4, -1);      \
  } while (0)
  {
    const int ch = gemv_chains();
    const bool pk = gemv_pk_enabled();
    const bool sh8 = gemv_cpb_shift_enabled() && cpb == 8;
    int cpl = gemv_cpl();
    // LDS gate: the CPL-wide A window must fit; fall back to CPL = 1 if not.
    const size_t need =
        (size_t)(M <= 4 ? 4 : kMsMax) * (size_t)(cpl >= 2 ? 2 : 1) *
            kStreamSlice * sizeof(__half) +
        (size_t)M * nkb * sizeof(float);
    if (need > stream_smem_limit()) cpl = 1;
    if (rw == 1 && M >= 3 && (cpl > 1 || ch > 1 || pk)) {
      if (M <= 4) {
        S103_STREAM_ARMSET(4, cpl, ch, pk);
      } else {
        S103_STREAM_ARMSET(kMsMax, cpl, ch, pk);
      }
    }
  }
#undef S103_STREAM_ARMSET
#undef S103_STREAM_ARMSET2
#undef S103_STREAM_ARMEX
#undef S103_STREAM_ARM
#undef S103_STREAM_ARGS
  // S115 WP-A: shift-3 first, generic division as the fallback.
  // S115 WP-B: the production geometry is RW = 1 with CPL = CH = 1, PK off, so
  // the ARMSET above is not entered; M == MSv is specialised here instead (one
  // instantiation per dtype/shift, the guard and the row count go constant).
#define S115_EXACT_RW1(MSv, SHIFTv)                                          \
  do {                                                                       \
    launch_gemv_stream<MSv, 1, T, false, true, 1, 1, SHIFTv>(                 \
        M, N, K, w_stride, rows, nt, nkb, block_n, cpb, a16, A, W, a_s, w_s,  \
        lut, bias, C, stream);                                               \
    return;                                                                  \
  } while (0)
  const bool sh8 = gemv_cpb_shift_enabled() && cpb == 8;
  if (rw <= 1 && M == 4) {
    if (sh8) S115_EXACT_RW1(4, 3);
    S115_EXACT_RW1(4, -1);
  }
  if (rw <= 1 && M == kMsMax) {
    if (sh8) S115_EXACT_RW1(kMsMax, 3);
    S115_EXACT_RW1(kMsMax, -1);
  }
#undef S115_EXACT_RW1
  if (M <= 1) {
    if (sh8) VLLM_FP8_EMU_GEMV_STREAM_RW(1, false, false, 3);
    VLLM_FP8_EMU_GEMV_STREAM_RW(1, false, false, -1);
  }
  if (M <= 2) {
    if (sh8) VLLM_FP8_EMU_GEMV_STREAM_RW(2, false, false, 3);
    VLLM_FP8_EMU_GEMV_STREAM_RW(2, false, false, -1);
  }
  if (M <= 4) {
    if (gemv_m3fast_enabled() && M == 3)
      VLLM_FP8_EMU_GEMV_STREAM_RW(3, true, true, -1);
    if (sh8) VLLM_FP8_EMU_GEMV_STREAM_RW(4, false, false, 3);
    VLLM_FP8_EMU_GEMV_STREAM_RW(4, false, false, -1);
  }
  if (sh8) VLLM_FP8_EMU_GEMV_STREAM_RW(kMsMax, false, false, 3);
  VLLM_FP8_EMU_GEMV_STREAM_RW(kMsMax, false, false, -1);
#undef VLLM_FP8_EMU_GEMV_STREAM_RW
}

// ---------------------------------------------------------------------------
// streaming decode kernel, variant 2: A hoisted out of the row loop
// ---------------------------------------------------------------------------
// Same geometry as variant 1 (one block per `rows` rows of W, one warp per row
// at a time, lane-strided uint4 loads), but the loop order is K-outer /
// rows-inner with RW rows per warp held in registers:
//
//   for each K chunk:  load this lane's A chunk once (MS x 2 x 128-bit LDS)
//                      for r in 0..RW-1: load W[r][chunk], widen, dot2
//
// A lane's K position is identical for every row, so variant 1's per-row A
// re-read (MS*2 128-bit LDS reads + 4*64 LUT reads per 1 KiB of W) is paid
// once per chunk instead of once per row, the W loads of RW rows are in flight
// together, and the cross-lane reduction happens once per (row, m) for the
// whole K loop instead of per row.  Costs RW*MS fp32 accumulators, so it is
// only instantiated for M <= 4.
template <int MS, int RW, typename T>
__global__ void fp8_emu_gemv_stream2_block_kernel(
    const uint8_t* __restrict__ a, const uint8_t* __restrict__ w,
    const float* __restrict__ a_s, const float* __restrict__ w_s,
    const __half* __restrict__ lut, const T* __restrict__ bias,
    T* __restrict__ out, const int M, const int N, const int K,
    const int64_t w_stride, const int rows, const int nkb, const int block_n,
    const int cpb, const int a16) {
  // `sA` is accessed as uint4 by the MAC reader and (W8A16) written as
  // uint4, so the dynamic LDS base must be 16 B aligned; the declaration
  // alone only guarantees 4 B (the 512 B static LUT currently puts it at a
  // 16 B boundary by layout accident -- make it explicit).
  extern __shared__ __align__(16) uint32_t dyn[];
  __half* sA = reinterpret_cast<__half*>(dyn);                     // [M][K]
  float* sscale = reinterpret_cast<float*>(sA + (int64_t)M * K);   // [M][nkb]
  __shared__ __half sl[256];

  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int K4 = K >> 2;

  fp8_lut_stage(sl, lut, nt);
  __syncthreads();
  {
    uint32_t* sA32 = reinterpret_cast<uint32_t*>(sA);
    if (a16 != 0) {  // W8A16: A is already fp16, only copy it.
      const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
      uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);
      const int64_t tot = ((int64_t)M * K) >> 3;  // 8 fp16 per uint4
      for (int64_t i = t; i < tot; i += nt) sv[i] = av[i];
    } else {
      const uint32_t* __restrict__ a32 = reinterpret_cast<const uint32_t*>(a);
      const int64_t tot = (int64_t)M * K4;
      for (int64_t i = t; i < tot; i += nt) {
        uint32_t lo, hi;
        fp8x4_to_f16x2x2(sl, a32[i], lo, hi);
        sA32[2 * i] = lo;
        sA32[2 * i + 1] = hi;
      }
    }
  }
  {
    const int nb = (int)(((int64_t)blockIdx.x * rows) / block_n);
    const float* __restrict__ wsr = w_s + (int64_t)nb * nkb;
    const int tot = M * nkb;
    for (int i = t; i < tot; i += nt) {
      const int m = i / nkb;
      const int kb = i - m * nkb;
      sscale[i] = (a16 != 0) ? wsr[kb] : a_s[(int64_t)m * nkb + kb] * wsr[kb];
    }
  }
  __syncthreads();

  const int n0 = blockIdx.x * rows;
  const int k4v = K4 >> 2;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);
  const int rbase = n0 + warp * RW;

  float acc[RW][MS];
#pragma unroll
  for (int r = 0; r < RW; ++r) {
#pragma unroll
    for (int m = 0; m < MS; ++m) acc[r][m] = 0.0f;
  }

  const int niter = (k4v + 63) >> 6;
  for (int j = 0; j < niter; ++j) {
    const int i = lane + (j << 6);
    const int ic = min(i, k4v - 1);
    const int kb = ic / cpb;

    uint4 xa[MS], xb[MS];
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        const uint4* __restrict__ ap = reinterpret_cast<const uint4*>(
            sA + (int64_t)m * K + ic * kStreamChunk);
        xa[m] = ap[0];
        xb[m] = ap[1];
      }
    }

#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = rbase + r;
      if (row < N) {
        const uint4* __restrict__ wp =
            wv + (((int64_t)row * w_stride) >> 4);
        // Padded lanes (i >= k4v) must contribute exactly zero, not the
        // clamped chunk again.
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (i < k4v) vv = wp[i];
        uint32_t p[8];
        fp8x4_to_f16x2x2_w(sl, vv.x, p[0], p[1]);
        fp8x4_to_f16x2x2_w(sl, vv.y, p[2], p[3]);
        fp8x4_to_f16x2x2_w(sl, vv.z, p[4], p[5]);
        fp8x4_to_f16x2x2_w(sl, vv.w, p[6], p[7]);
#pragma unroll
        for (int m = 0; m < MS; ++m) {
          if (m < M) {
            float loc = 0.0f;
            loc = dot2(p[0], xa[m].x, loc);
            loc = dot2(p[1], xa[m].y, loc);
            loc = dot2(p[2], xa[m].z, loc);
            loc = dot2(p[3], xa[m].w, loc);
            loc = dot2(p[4], xb[m].x, loc);
            loc = dot2(p[5], xb[m].y, loc);
            loc = dot2(p[6], xb[m].z, loc);
            loc = dot2(p[7], xb[m].w, loc);
            acc[r][m] += loc * sscale[m * nkb + kb];
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < RW; ++r) {
    const int row = rbase + r;
    if (row >= N) continue;
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        float v = acc[r][m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) {
          T o = static_cast<T>(v);
          if (bias != nullptr) o += static_cast<T>(bias[row]);
          out[(int64_t)m * N + row] = o;
        }
      }
    }
  }
}

template <int MS, int RW, typename T>
void launch_gemv_stream2(int M, int N, int K, int64_t w_stride, int rows, int nt,
                         int nkb, int block_n, int cpb, bool a16,
                         const uint8_t* A, const uint8_t* W, const float* a_s,
                         const float* w_s, const __half* lut, const T* bias,
                         T* C, hipStream_t stream) {
  const size_t smem = (size_t)M * K * sizeof(__half) +
                      (size_t)M * nkb * sizeof(float);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
  fp8_emu_gemv_stream2_block_kernel<MS, RW, T><<<grid, block, smem, stream>>>(
      A, W, a_s, w_s, lut, bias, C, M, N, K, w_stride, rows, nkb, block_n,
      cpb, a16 ? 1 : 0);
}

template <typename T>
void dispatch_gemv_stream2(int M, int N, int K, int64_t w_stride, int rows,
                           int nt, int nkb, int block_n, int cpb, bool a16,
                           const uint8_t* A, const uint8_t* W,
                           const float* a_s, const float* w_s,
                           const __half* lut, const T* bias, T* C,
                           hipStream_t stream) {
  // WP-A2 follow-up: RW follows the (env-tunable) rows/nt geometry instead of
  // the fixed 64/512 -> 8 pairing, so the whole-A variant can be probed at a
  // smaller register budget (acc = RW x MS floats per lane).  Each warp owns
  // RW *contiguous* rows (`rbase = n0 + warp * RW`), so the geometry has to
  // match an instantiated RW exactly.
  const int krw = gemv_rw(rows, nt);
#define VLLM_FP8_EMU_GEMV_STREAM2_CASE(MS, KRW)                             \
  do {                                                                      \
    launch_gemv_stream2<MS, KRW, T>(M, N, K, w_stride, rows, nt, nkb,       \
                                    block_n, cpb, a16, A, W, a_s, w_s,     \
                                    lut, bias, C, stream);                 \
    return;                                                                 \
  } while (0)
  if (M <= 1) {
    if (krw <= 1) VLLM_FP8_EMU_GEMV_STREAM2_CASE(1, 1);
    if (krw <= 2) VLLM_FP8_EMU_GEMV_STREAM2_CASE(1, 2);
    if (krw <= 4) VLLM_FP8_EMU_GEMV_STREAM2_CASE(1, 4);
    VLLM_FP8_EMU_GEMV_STREAM2_CASE(1, 8);
  }
  if (M <= 2) {
    if (krw <= 1) VLLM_FP8_EMU_GEMV_STREAM2_CASE(2, 1);
    if (krw <= 2) VLLM_FP8_EMU_GEMV_STREAM2_CASE(2, 2);
    if (krw <= 4) VLLM_FP8_EMU_GEMV_STREAM2_CASE(2, 4);
    VLLM_FP8_EMU_GEMV_STREAM2_CASE(2, 8);
  }
  if (krw <= 1) VLLM_FP8_EMU_GEMV_STREAM2_CASE(4, 1);
  if (krw <= 2) VLLM_FP8_EMU_GEMV_STREAM2_CASE(4, 2);
  if (krw <= 4) VLLM_FP8_EMU_GEMV_STREAM2_CASE(4, 4);
  VLLM_FP8_EMU_GEMV_STREAM2_CASE(4, 8);
#undef VLLM_FP8_EMU_GEMV_STREAM2_CASE
}

// Fold one finished block_k window into the (scale-applied) accumulator.
template <int BM, int BN, int TM, int TN>
__device__ __forceinline__ void fp8_gemm_fold_block_scale(
    int tx, int ty, int m0, int n0, int M, int N, int kb, int nkb, int block_n,
    const float* __restrict__ a_s, const float* __restrict__ w_s,
    float (&blk)[TM][TN], float (&acc)[TM][TN]) {
  using C = FConf<BM, BN, TM, TN>;
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + C::MG * i;
    if (row >= M) continue;
    const float sa = a_s[(int64_t)row * nkb + kb];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = n0 + tx + C::NG * j;
      if (col >= N) continue;
      acc[i][j] += blk[i][j] * sa * w_s[(int64_t)(col / block_n) * nkb + kb];
      blk[i][j] = 0.0f;
    }
  }
}

template <int BM, int BN, int TM, int TN, typename T, int MINB = 1>
__global__ void __launch_bounds__((BM / TM) * (BN / TN), MINB)
    fp8_emu_gemm_block_kernel(const uint8_t* __restrict__ A,
                              const uint8_t* __restrict__ W,
                              const int64_t w_stride,
                              const float* __restrict__ a_s,
                              const float* __restrict__ w_s, const int nkb,
                              const int cpb, const int block_n,
                              const __half* __restrict__ lut,
                              const T* __restrict__ bias,
                              T* __restrict__ C, int M, int N, int K) {
  using C_ = FConf<BM, BN, TM, TN>;
  constexpr int NT = C_::NT;
  constexpr int FRAGS = C_::A4 + C_::B4;
  static_assert(C_::MG * TM == BM && C_::NG * TN == BN, "tile/thread mismatch");
  static_assert(BM * kFKw4 >= 1 && BN * kFKw4 >= 1, "empty tile");

  __shared__ uint32_t As[2][BM * kFKp];
  __shared__ uint32_t Bs[2][BN * kFKp];
  __shared__ __half sl[256];

  const int tid = threadIdx.x;
  const int tx = tid % C_::NG;  // along N
  const int ty = tid / C_::NG;  // along M
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int K4 = K >> 2;
  const int NK = (K + kFBk - 1) / kFBk;

  fp8_lut_stage(sl, lut, NT);
  __syncthreads();

  float acc[TM][TN];  // finished K blocks, scale already applied
  float blk[TM][TN];  // the block_k window being accumulated
#pragma unroll
  for (int i = 0; i < TM; ++i) {
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = 0.0f;
      blk[i][j] = 0.0f;
    }
  }

  uint32_t f0[FRAGS], f1[FRAGS];
  fp8_gemm_load<BM, BN, TM, TN>(A, W, w_stride, m0, n0, M, N, K, K4, 0,
                                      tid, f0);

  int c = 0;  // K chunk index (kFBk elements each)
  for (; c + 1 < NK; c += 2) {
    fp8_gemm_store<BM, BN, TM, TN>(tid, f0, sl, As[0], Bs[0]);
    __syncthreads();
    fp8_gemm_load<BM, BN, TM, TN>(A, W, w_stride, m0, n0, M, N, K, K4,
                                        (c + 1) * kFBk, tid, f1);
    fp8_gemm_compute<BM, BN, TM, TN>(tx, ty, As[0], Bs[0], blk);
    if (((c + 1) % cpb) == 0)
      fp8_gemm_fold_block_scale<BM, BN, TM, TN>(tx, ty, m0, n0, M, N, c / cpb,
                                                nkb, block_n, a_s, w_s, blk,
                                                acc);

    fp8_gemm_store<BM, BN, TM, TN>(tid, f1, sl, As[1], Bs[1]);
    __syncthreads();
    fp8_gemm_load<BM, BN, TM, TN>(A, W, w_stride, m0, n0, M, N, K, K4,
                                        (c + 2) * kFBk, tid, f0);
    fp8_gemm_compute<BM, BN, TM, TN>(tx, ty, As[1], Bs[1], blk);
    if (((c + 2) % cpb) == 0)
      fp8_gemm_fold_block_scale<BM, BN, TM, TN>(tx, ty, m0, n0, M, N,
                                                (c + 1) / cpb, nkb, block_n,
                                                a_s, w_s, blk, acc);
  }
  if (c < NK) {  // odd NK: the leftover slice is number 0 (c is even here)
    fp8_gemm_store<BM, BN, TM, TN>(tid, f0, sl, As[0], Bs[0]);
    __syncthreads();
    fp8_gemm_compute<BM, BN, TM, TN>(tx, ty, As[0], Bs[0], blk);
    if (((c + 1) % cpb) == 0)
      fp8_gemm_fold_block_scale<BM, BN, TM, TN>(tx, ty, m0, n0, M, N, c / cpb,
                                                nkb, block_n, a_s, w_s, blk,
                                                acc);
  }

  // Epilogue: the per-block scales are already folded in; cast, then bias.
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + C_::MG * i;
    if (row >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = n0 + tx + C_::NG * j;
      if (col >= N) continue;
      T o = static_cast<T>(acc[i][j]);
      if (bias != nullptr) o += static_cast<T>(bias[col]);
      C[(int64_t)row * N + col] = o;
    }
  }
}

template <int BM, int BN, int TM, int TN, typename T, int MINB = 1>
void launch_gemm_block(int M, int N, int K, int64_t w_stride, int nkb, int cpb,
                       int block_n, const uint8_t* A, const uint8_t* W,
                       const float* a_s, const float* w_s, const __half* lut,
                       const T* bias, T* C, hipStream_t stream) {
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 block((BM / TM) * (BN / TN));
  fp8_emu_gemm_block_kernel<BM, BN, TM, TN, T, MINB>
      <<<grid, block, 0, stream>>>(A, W, w_stride, a_s, w_s, nkb, cpb,
                                   block_n, lut, bias, C, M, N, K);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// same, but with a wider K chunk (BK elements per stage)
// ---------------------------------------------------------------------------
// S20 left exactly one discriminator open between "per-chunk staging
// serialisation" and everything else: `kFBk = 64`, i.e. half as many staging
// rounds for the same staged bytes (.s20/S20_kernel_NOTES.md §5.6, §6.2-6: the
// cfg 16 kernel issues its instructions at only 38% of peak, and the two
// candidate causes -- LDS bank conflicts and the staging rounds -- cannot be
// separated without this variant).  A wider BK keeps the per-byte staging cost
// identical (same widening, same stores, same LDS reads per element) and halves
// the barrier count, the loop overhead and the number of exposed round trips.
//
// Kept self-contained instead of templating kFBk through the shared helpers:
// the prefill tiles (cfgs 1..10) must keep compiling to byte-identical code, and
// `kFBk` also drives the scale-fold cadence (`cpb = block_k / kFBk`), so sharing
// it would put every prefill cfg on the diff for no gain.
template <int BK, int BM, int BN, int TM, int TN>
struct KConf {
  static_assert(BK == 32 || BK == 64 || BK == 128,
                "KConf: LogKw4 is only defined for BK = 32/64/128");
  static constexpr int Kw4 = BK / 4;   // fp8 dwords per row per chunk
  static constexpr int Kw = BK / 2;    // fp16 dwords per row per chunk
  static constexpr int Kp = Kw + 1;    // padded LDS row stride
  static constexpr int LogKw4 = (BK == 32) ? 3 : ((BK == 64) ? 4 : 5);
  static constexpr int MG = BM / TM;
  static constexpr int NG = BN / TN;
  static constexpr int NT = MG * NG;
  static constexpr int A4 = (BM * Kw4 + NT - 1) / NT;
  static constexpr int B4 = (BN * Kw4 + NT - 1) / NT;
};

template <int BK, int BM, int BN, int TM, int TN>
__device__ __forceinline__ void fp8_gemm_load_wide(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ W,
    int64_t w_stride, int m0, int n0, int M, int N, int K, int K4, int k0,
    int tid, uint32_t* __restrict__ dst) {
  using C = KConf<BK, BM, BN, TM, TN>;
  const uint32_t* __restrict__ ap =
      reinterpret_cast<const uint32_t*>(A + (int64_t)m0 * K + k0);
  const uint32_t* __restrict__ wp =
      reinterpret_cast<const uint32_t*>(W + (int64_t)n0 * w_stride + k0);
  const int w4 = (int)(w_stride >> 2);
  const bool kfull = (k0 + BK) <= K;
#pragma unroll
  for (int u = 0; u < C::A4; ++u) {
    const int idx = tid + u * C::NT;
    const int r = idx >> C::LogKw4;
    const int jd = idx & (C::Kw4 - 1);
    uint32_t v = 0;
    if (idx < BM * C::Kw4 && m0 + r < M && (kfull || (k0 + (jd + 1) * 4) <= K))
      v = ap[(int64_t)r * K4 + jd];
    dst[u] = v;
  }
#pragma unroll
  for (int u = 0; u < C::B4; ++u) {
    const int idx = tid + u * C::NT;
    const int r = idx >> C::LogKw4;
    const int jd = idx & (C::Kw4 - 1);
    uint32_t v = 0;
    if (idx < BN * C::Kw4 && n0 + r < N && (kfull || (k0 + (jd + 1) * 4) <= K))
      v = wp[(int64_t)r * w4 + jd];
    dst[C::A4 + u] = v;
  }
}

template <int BK, int BM, int BN, int TM, int TN>
__device__ __forceinline__ void fp8_gemm_store_wide(
    int tid, const uint32_t* __restrict__ src, const __half* __restrict__ lut,
    uint32_t* __restrict__ As, uint32_t* __restrict__ Bs) {
  using C = KConf<BK, BM, BN, TM, TN>;
#pragma unroll
  for (int u = 0; u < C::A4; ++u) {
    const int idx = tid + u * C::NT;
    if (idx >= BM * C::Kw4) continue;
    const int r = idx >> C::LogKw4;
    const int jd = idx & (C::Kw4 - 1);
    uint32_t lo, hi;
    fp8x4_to_f16x2x2(lut, src[u], lo, hi);
    As[r * C::Kp + 2 * jd] = lo;
    As[r * C::Kp + 2 * jd + 1] = hi;
  }
#pragma unroll
  for (int u = 0; u < C::B4; ++u) {
    const int idx = tid + u * C::NT;
    if (idx >= BN * C::Kw4) continue;
    const int r = idx >> C::LogKw4;
    const int jd = idx & (C::Kw4 - 1);
    uint32_t lo, hi;
    fp8x4_to_f16x2x2_w(lut, src[C::A4 + u], lo, hi);
    Bs[r * C::Kp + 2 * jd] = lo;
    Bs[r * C::Kp + 2 * jd + 1] = hi;
  }
}

template <int BK, int BM, int BN, int TM, int TN>
__device__ __forceinline__ void fp8_gemm_compute_wide(
    int tx, int ty, const uint32_t* __restrict__ as,
    const uint32_t* __restrict__ bs, float (&acc)[TM][TN]) {
  using C = KConf<BK, BM, BN, TM, TN>;
#pragma unroll
  for (int u = 0; u < C::Kw; ++u) {
    uint32_t a[TM], b[TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) a[i] = as[(ty + C::MG * i) * C::Kp + u];
#pragma unroll
    for (int j = 0; j < TN; ++j) b[j] = bs[(tx + C::NG * j) * C::Kp + u];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        acc[i][j] = dot2(a[i], b[j], acc[i][j]);
      }
    }
  }
}


// Wide K chunk with the ORIGINAL two-stage double buffer (2 x BK elements of
// LDS instead of RST+1 stages).  This is the configuration that keeps cfg 16's
// occupancy while still halving the staging rounds: at BK = 64 the LDS footprint
// is 2 x (BM + BN) * (BK/2 + 1) * 4 = 19 KiB, i.e. still 3 blocks/CU, whereas
// the pipelined BK = 64 variant needs 4 stages = 38 KiB and drops to 1 block/CU
// -- which is exactly what costs it 64% at N = 8704 (measured, see
// .s23/w2/O3/sweep/sweep_wide_dev3.log).
template <int BK, int BM, int BN, int TM, int TN, typename T>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    fp8_emu_gemm_block_wide2_kernel(const uint8_t* __restrict__ A,
                                    const uint8_t* __restrict__ W,
                                    const int64_t w_stride,
                                    const float* __restrict__ a_s,
                                    const float* __restrict__ w_s,
                                    const int nkb, const int cpb,
                                    const int block_n,
                                    const __half* __restrict__ lut,
                                    const T* __restrict__ bias,
                                    T* __restrict__ C, int M, int N, int K) {
  using C_ = KConf<BK, BM, BN, TM, TN>;
  constexpr int NT = C_::NT;
  constexpr int FRAGS = C_::A4 + C_::B4;
  static_assert(C_::MG * TM == BM && C_::NG * TN == BN, "tile/thread mismatch");

  __shared__ uint32_t As[2][BM * C_::Kp];
  __shared__ uint32_t Bs[2][BN * C_::Kp];
  __shared__ __half sl[256];

  const int tid = threadIdx.x;
  const int tx = tid % C_::NG;
  const int ty = tid / C_::NG;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int K4 = K >> 2;
  const int NK = (K + BK - 1) / BK;

  fp8_lut_stage(sl, lut, NT);
  __syncthreads();

  float acc[TM][TN];
  float blk[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = 0.0f;
      blk[i][j] = 0.0f;
    }
  }

  uint32_t f0[FRAGS], f1[FRAGS];
  fp8_gemm_load_wide<BK, BM, BN, TM, TN>(A, W, w_stride, m0, n0, M, N, K, K4,
                                         0, tid, f0);
  int c = 0;
  for (; c + 1 < NK; c += 2) {
    fp8_gemm_store_wide<BK, BM, BN, TM, TN>(tid, f0, sl, As[0], Bs[0]);
    __syncthreads();
    fp8_gemm_load_wide<BK, BM, BN, TM, TN>(A, W, w_stride, m0, n0, M, N, K, K4,
                                           (c + 1) * BK, tid, f1);
    fp8_gemm_compute_wide<BK, BM, BN, TM, TN>(tx, ty, As[0], Bs[0], blk);
    if (((c + 1) % cpb) == 0)
      fp8_gemm_fold_block_scale<BM, BN, TM, TN>(tx, ty, m0, n0, M, N, c / cpb,
                                                nkb, block_n, a_s, w_s, blk,
                                                acc);
    fp8_gemm_store_wide<BK, BM, BN, TM, TN>(tid, f1, sl, As[1], Bs[1]);
    __syncthreads();
    fp8_gemm_load_wide<BK, BM, BN, TM, TN>(A, W, w_stride, m0, n0, M, N, K, K4,
                                           (c + 2) * BK, tid, f0);
    fp8_gemm_compute_wide<BK, BM, BN, TM, TN>(tx, ty, As[1], Bs[1], blk);
    if (((c + 2) % cpb) == 0)
      fp8_gemm_fold_block_scale<BM, BN, TM, TN>(tx, ty, m0, n0, M, N,
                                                (c + 1) / cpb, nkb, block_n,
                                                a_s, w_s, blk, acc);
  }
  if (c < NK) {
    fp8_gemm_store_wide<BK, BM, BN, TM, TN>(tid, f0, sl, As[0], Bs[0]);
    __syncthreads();
    fp8_gemm_compute_wide<BK, BM, BN, TM, TN>(tx, ty, As[0], Bs[0], blk);
    if (((c + 1) % cpb) == 0)
      fp8_gemm_fold_block_scale<BM, BN, TM, TN>(tx, ty, m0, n0, M, N, c / cpb,
                                                nkb, block_n, a_s, w_s, blk,
                                                acc);
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + C_::MG * i;
    if (row >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = n0 + tx + C_::NG * j;
      if (col >= N) continue;
      T o = static_cast<T>(acc[i][j]);
      if (bias != nullptr) o += static_cast<T>(bias[col]);
      C[(int64_t)row * N + col] = o;
    }
  }
}

template <int BK, int BM, int BN, int TM, int TN, typename T>
void launch_gemm_block_wide2(int M, int N, int K, int64_t w_stride, int nkb,
                             int cpb, int block_n, const uint8_t* A,
                             const uint8_t* W, const float* a_s,
                             const float* w_s, const __half* lut, const T* bias,
                             T* C, hipStream_t stream) {
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 block((BM / TM) * (BN / TN));
  fp8_emu_gemm_block_wide2_kernel<BK, BM, BN, TM, TN, T>
      <<<grid, block, 0, stream>>>(A, W, w_stride, a_s, w_s, nkb, cpb, block_n,
                                   lut, bias, C, M, N, K);
}


// ---------------------------------------------------------------------------
// W8A16: fp16 activations against fp8 block-scaled weights
// ---------------------------------------------------------------------------
// Same tiling, LDS layout, `v_dot2_f32_f16` MAC order and block-boundary scale
// fold as `fp8_emu_gemm_block_wide2_kernel`; only the A side differs.  A is
// already fp16, so the staging loads two fp16 lanes per dword straight from HBM
// (`K / 2` dwords per row) and stores them into LDS without the 256-entry LUT,
// and the fold degenerates to `blk * w_s` because no per-token activation scale
// exists.  This is the whole point of the W8A16 route: the activation is never
// quantized, so every layer drops the quantize launch and the A-side LUT
// traffic, while the weight stays fp8 in HBM (decode bandwidth unchanged).
//
// The A fragment count doubles against the fp8 tile of the same geometry
// (`Kw = BK / 2` dwords per row instead of `BK / 4`), which is why the W8A16
// tile set stops at BN = 64/128 and omits the W8A8 wide-N tiles (BN = 128,
// TN = 8): those would spill their register fragments.
template <int BK, int BM, int BN, int TM, int TN>
struct A16Conf {
  static_assert(BK == 32 || BK == 64 || BK == 128,
                "A16Conf: LogKw/LogKw4 are only defined for BK = 32/64/128");
  static constexpr int Kw4 = BK / 4;  // fp8 dwords per row per chunk (W side)
  static constexpr int Kw = BK / 2;   // fp16 pairs per row per chunk (A side)
  static constexpr int Kp = Kw + 1;   // padded LDS row stride
  static constexpr int LogKw4 = (BK == 32) ? 3 : ((BK == 64) ? 4 : 5);
  static constexpr int LogKw = (BK == 32) ? 4 : ((BK == 64) ? 5 : 6);
  static constexpr int MG = BM / TM;
  static constexpr int NG = BN / TN;
  static constexpr int NT = MG * NG;
  static constexpr int A16 = (BM * Kw + NT - 1) / NT;
  static constexpr int B4 = (BN * Kw4 + NT - 1) / NT;
};

// Stage one K slice of A (fp16, no widening) and W (fp8 dwords) into registers.
template <int BK, int BM, int BN, int TM, int TN>
__device__ __forceinline__ void w8a16_load(
    const __half* __restrict__ A, const uint8_t* __restrict__ W,
    int64_t w_stride, int m0, int n0, int M, int N, int K, int k0, int tid,
    uint32_t* __restrict__ dst) {
  using C = A16Conf<BK, BM, BN, TM, TN>;
  const int a2 = K >> 1;  // fp16 pairs (= dwords) per row of the activation
  const uint32_t* __restrict__ ap =
      reinterpret_cast<const uint32_t*>(A) + (int64_t)m0 * a2 + (k0 >> 1);
  const uint32_t* __restrict__ wp =
      reinterpret_cast<const uint32_t*>(W + (int64_t)n0 * w_stride + k0);
  const int w4 = (int)(w_stride >> 2);
  const bool kfull = (k0 + BK) <= K;
#pragma unroll
  for (int u = 0; u < C::A16; ++u) {
    const int idx = tid + u * C::NT;
    const int r = idx >> C::LogKw;
    const int jd = idx & (C::Kw - 1);
    uint32_t v = 0;
    if (idx < BM * C::Kw && m0 + r < M && (kfull || (k0 + (jd + 1) * 2) <= K))
      v = ap[(int64_t)r * a2 + jd];
    dst[u] = v;
  }
#pragma unroll
  for (int u = 0; u < C::B4; ++u) {
    const int idx = tid + u * C::NT;
    const int r = idx >> C::LogKw4;
    const int jd = idx & (C::Kw4 - 1);
    uint32_t v = 0;
    if (idx < BN * C::Kw4 && n0 + r < N && (kfull || (k0 + (jd + 1) * 4) <= K))
      v = wp[(int64_t)r * w4 + jd];
    dst[C::A16 + u] = v;
  }
}

// Registers -> one LDS stage.  A dwords go in as they are (two fp16 lanes per
// dword, which is exactly one `v_dot2_f32_f16` operand); W dwords are widened.
template <int BK, int BM, int BN, int TM, int TN>
__device__ __forceinline__ void w8a16_store(
    int tid, const uint32_t* __restrict__ src, const __half* __restrict__ lut,
    uint32_t* __restrict__ As, uint32_t* __restrict__ Bs) {
  using C = A16Conf<BK, BM, BN, TM, TN>;
#pragma unroll
  for (int u = 0; u < C::A16; ++u) {
    const int idx = tid + u * C::NT;
    if (idx >= BM * C::Kw) continue;
    const int r = idx >> C::LogKw;
    const int jd = idx & (C::Kw - 1);
    As[r * C::Kp + jd] = src[u];
  }
#pragma unroll
  for (int u = 0; u < C::B4; ++u) {
    const int idx = tid + u * C::NT;
    if (idx >= BN * C::Kw4) continue;
    const int r = idx >> C::LogKw4;
    const int jd = idx & (C::Kw4 - 1);
    uint32_t lo, hi;
    fp8x4_to_f16x2x2_w(lut, src[C::A16 + u], lo, hi);
    Bs[r * C::Kp + 2 * jd] = lo;
    Bs[r * C::Kp + 2 * jd + 1] = hi;
  }
}

// Fold one finished block_k window into the accumulator: weight scale only.
template <int BK, int BM, int BN, int TM, int TN>
__device__ __forceinline__ void w8a16_fold_block_scale(
    int tx, int ty, int m0, int n0, int M, int N, int kb, int nkb, int block_n,
    const float* __restrict__ w_s, float (&blk)[TM][TN], float (&acc)[TM][TN]) {
  using C = A16Conf<BK, BM, BN, TM, TN>;
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + C::MG * i;
    if (row >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = n0 + tx + C::NG * j;
      if (col >= N) continue;
      acc[i][j] += blk[i][j] * w_s[(int64_t)(col / block_n) * nkb + kb];
      blk[i][j] = 0.0f;
    }
  }
}

template <int BK, int BM, int BN, int TM, int TN, typename T>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    fp8_emu_gemm_block_w8a16_kernel(const __half* __restrict__ A,
                                    const uint8_t* __restrict__ W,
                                    const int64_t w_stride,
                                    const float* __restrict__ w_s,
                                    const int nkb, const int cpb,
                                    const int block_n,
                                    const __half* __restrict__ lut,
                                    const T* __restrict__ bias,
                                    T* __restrict__ C, int M, int N, int K) {
  using C_ = A16Conf<BK, BM, BN, TM, TN>;
  constexpr int NT = C_::NT;
  constexpr int FRAGS = C_::A16 + C_::B4;
  static_assert(C_::MG * TM == BM && C_::NG * TN == BN, "tile/thread mismatch");

  __shared__ uint32_t As[2][BM * C_::Kp];
  __shared__ uint32_t Bs[2][BN * C_::Kp];
  __shared__ __half sl[256];

  const int tid = threadIdx.x;
  const int tx = tid % C_::NG;
  const int ty = tid / C_::NG;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int NK = (K + BK - 1) / BK;

  fp8_lut_stage(sl, lut, NT);
  __syncthreads();

  float acc[TM][TN];  // finished K blocks, scale already applied
  float blk[TM][TN];  // the block_k window being accumulated
#pragma unroll
  for (int i = 0; i < TM; ++i) {
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = 0.0f;
      blk[i][j] = 0.0f;
    }
  }

  uint32_t f0[FRAGS], f1[FRAGS];
  w8a16_load<BK, BM, BN, TM, TN>(A, W, w_stride, m0, n0, M, N, K, 0, tid, f0);
  int c = 0;
  for (; c + 1 < NK; c += 2) {
    w8a16_store<BK, BM, BN, TM, TN>(tid, f0, sl, As[0], Bs[0]);
    __syncthreads();
    w8a16_load<BK, BM, BN, TM, TN>(A, W, w_stride, m0, n0, M, N, K,
                                   (c + 1) * BK, tid, f1);
    fp8_gemm_compute_wide<BK, BM, BN, TM, TN>(tx, ty, As[0], Bs[0], blk);
    if (((c + 1) % cpb) == 0)
      w8a16_fold_block_scale<BK, BM, BN, TM, TN>(tx, ty, m0, n0, M, N, c / cpb,
                                                 nkb, block_n, w_s, blk, acc);

    w8a16_store<BK, BM, BN, TM, TN>(tid, f1, sl, As[1], Bs[1]);
    __syncthreads();
    w8a16_load<BK, BM, BN, TM, TN>(A, W, w_stride, m0, n0, M, N, K,
                                   (c + 2) * BK, tid, f0);
    fp8_gemm_compute_wide<BK, BM, BN, TM, TN>(tx, ty, As[1], Bs[1], blk);
    if (((c + 2) % cpb) == 0)
      w8a16_fold_block_scale<BK, BM, BN, TM, TN>(tx, ty, m0, n0, M, N,
                                                 (c + 1) / cpb, nkb, block_n,
                                                 w_s, blk, acc);
  }
  if (c < NK) {  // odd NK: the leftover slice is number 0 (c is even here)
    w8a16_store<BK, BM, BN, TM, TN>(tid, f0, sl, As[0], Bs[0]);
    __syncthreads();
    fp8_gemm_compute_wide<BK, BM, BN, TM, TN>(tx, ty, As[0], Bs[0], blk);
    if (((c + 1) % cpb) == 0)
      w8a16_fold_block_scale<BK, BM, BN, TM, TN>(tx, ty, m0, n0, M, N, c / cpb,
                                                 nkb, block_n, w_s, blk, acc);
  }

  // Epilogue: the block scales are already folded in; cast, then bias.
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + C_::MG * i;
    if (row >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = n0 + tx + C_::NG * j;
      if (col >= N) continue;
      T o = static_cast<T>(acc[i][j]);
      if (bias != nullptr) o += static_cast<T>(bias[col]);
      C[(int64_t)row * N + col] = o;
    }
  }
}

template <int BK, int BM, int BN, int TM, int TN, typename T>
void launch_gemm_block_w8a16(int M, int N, int K, int64_t w_stride, int nkb,
                             int block_k, int block_n, const __half* A,
                             const uint8_t* W, const float* w_s,
                             const __half* lut, const T* bias, T* C,
                             hipStream_t stream) {
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 block((BM / TM) * (BN / TN));
  fp8_emu_gemm_block_w8a16_kernel<BK, BM, BN, TM, TN, T>
      <<<grid, block, 0, stream>>>(A, W, w_stride, w_s, nkb, block_k / BK,
                                   block_n, lut, bias, C, M, N, K);
}

// W8A16 tile set (these are *not* the W8A8 cfgs -- see the A16Conf comment):
//   1: BK=32  32x64  2x4  -- fallback for any block_k % 32 == 0
//   2: BK=64  32x64  2x4  -- S24 cfg 36 geometry, prefill default
//   3: BK=64  64x64  4x4  -- S24 cfg 37
//   4: BK=128 32x32  2x2  -- S24 cfg 38
//   5: BK=64   8x64  1x2  -- exact-M decode tile (M <= 8 with the GEMV lowered)
// An incoming W8A8 cfg number is mapped onto the closest member so the existing
// `VLLM_DCU_FP8_PREFILL_CFG` / `VLLM_DCU_FP8_DECODE_CFG` A/B knobs stay usable.
int w8a16_cfg(int M, int N, int64_t block_k, int cfg) {
  // 20..31 are not W8A16 tiles: treat them as the auto rule instead of silently
  // falling through `default` (the entry accepts cfg 0..40 for A/B).
  if (cfg >= 20 && cfg <= 31) cfg = 0;
  switch (cfg) {
    case 32:
    case 33:
    case 34:
    case 35:
    case 36:
    case 39:
    case 40:
      cfg = 2;
      break;
    case 37:
      cfg = 3;
      break;
    case 38:
      cfg = 4;
      break;
    case 11:
    case 12:
    case 13:
    case 14:
    case 15:
    case 16:
    case 17:
    case 18:
    case 19:
      // These W8A8 numbers are decode tiles.  Only map them to the exact-M
      // W8A16 tile when the call really is a decode call; a prefill call
      // (M > kMsMax) must not run an BM = 8 tile with M/8 row blocks.
      cfg = (M <= kMsMax) ? 5 : ((N >= 6144) ? 2 : 1);
      break;
    case 1:
    case 2:
    case 3:
    case 4:
    case 5:
    case 6:
    case 7:
    case 8:
    case 9:
    case 10:
      cfg = 1;
      break;
    case 0:
    default:
      // Auto rule: exact-M tile on the decode range, the S24 wide-chunk tile on
      // the prefill range once the grid is wide or M is deep enough to amortise
      // the larger per-thread fragment count.
      cfg = (M <= kMsMax) ? 5 : ((N >= 6144 || (M > 32 && N >= 3072)) ? 2 : 1);
      break;
  }
  // A tile can only fold on a block_k boundary when its BK divides block_k.
  if ((cfg == 2 || cfg == 3 || cfg == 5) && (block_k % 64) != 0) cfg = 1;
  if (cfg == 4 && (block_k % 128) != 0) cfg = 1;
  return cfg;
}

template <typename T>
void dispatch_gemm_block_w8a16(int cfg, int M, int N, int K, int64_t w_stride,
                               int nkb, int block_k, int block_n,
                               const __half* A, const uint8_t* W,
                               const float* w_s, const __half* lut,
                               const T* bias, T* C, hipStream_t stream) {
#define VLLM_FP8_EMU_GEMM_W8A16_CASE(CFG, BK, BM, BN, TM, TN)                \
  case CFG:                                                                  \
    launch_gemm_block_w8a16<BK, BM, BN, TM, TN, T>(                          \
        M, N, K, w_stride, nkb, block_k, block_n, A, W, w_s, lut, bias, C,   \
        stream);                                                             \
    break
  switch (cfg) {
    VLLM_FP8_EMU_GEMM_W8A16_CASE(1, 32, 32, 64, 2, 4);
    VLLM_FP8_EMU_GEMM_W8A16_CASE(2, 64, 32, 64, 2, 4);
    VLLM_FP8_EMU_GEMM_W8A16_CASE(3, 64, 64, 64, 4, 4);
    VLLM_FP8_EMU_GEMM_W8A16_CASE(4, 128, 32, 32, 2, 2);
    VLLM_FP8_EMU_GEMM_W8A16_CASE(5, 64, 8, 64, 1, 2);
    default:
      launch_gemm_block_w8a16<32, 32, 64, 2, 4, T>(
          M, N, K, w_stride, nkb, block_k, block_n, A, W, w_s, lut, bias, C,
          stream);
      break;
  }
#undef VLLM_FP8_EMU_GEMM_W8A16_CASE
}

// Every kernel below indexes all operands on one device; a tensor that lives
// elsewhere would race or fault instead of failing here.
void check_same_device(const char* op,
                       std::initializer_list<const torch::Tensor*> tensors,
                       const std::optional<torch::Tensor>& bias) {
  const at::Device dev = (*tensors.begin())->device();
  for (const torch::Tensor* t : tensors) {
    TORCH_CHECK(t->device() == dev, op,
                ": all tensors must be on the same device (got ", dev, " and ",
                t->device(), ")");
  }
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->device() == dev, op,
                ": bias must be on the same device as the operands");
  }
}

void check_common(const torch::Tensor& a, const torch::Tensor& w,
                  const torch::Tensor& a_s, const torch::Tensor& w_s,
                  const torch::Tensor& lut,
                  const std::optional<torch::Tensor>& bias,
                  at::ScalarType out_dtype, int& a_s_stride, int& w_s_stride) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda() && a_s.is_cuda() && w_s.is_cuda() &&
                  lut.is_cuda(),
              "fp8_emu: all tensors must be on the GPU");
  check_same_device("fp8_emu", {&a, &w, &a_s, &w_s, &lut}, bias);
  TORCH_CHECK(a.element_size() == 1 && w.element_size() == 1,
              "fp8_emu: a/w must be 8-bit (fp8) tensors");
  TORCH_CHECK(a.scalar_type() == w.scalar_type(),
              "fp8_emu: a/w must have the same fp8 dtype");
  TORCH_CHECK(a_s.scalar_type() == at::kFloat && w_s.scalar_type() == at::kFloat,
              "fp8_emu: scales must be float32");
  TORCH_CHECK(lut.scalar_type() == at::kHalf && lut.numel() == 256,
              "fp8_emu: lut must be a 256-element fp16 tensor");
  TORCH_CHECK(a.is_contiguous() && w.is_contiguous() && a_s.is_contiguous() &&
                  w_s.is_contiguous() && lut.is_contiguous(),
              "fp8_emu: tensors must be contiguous");
  TORCH_CHECK(w.size(1) == a.size(1), "fp8_emu: K mismatch: a K=", a.size(1),
              " w K=", w.size(1));
  check_w_alu_dtype(w);
  TORCH_CHECK(a_s.numel() == a.size(0) || a_s.numel() == 1,
              "fp8_emu: a_s must have M or 1 elements, got ", a_s.numel());
  TORCH_CHECK(w_s.numel() == w.size(0) || w_s.numel() == 1,
              "fp8_emu: w_s must have N or 1 elements, got ", w_s.numel());
  TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16 ||
                  out_dtype == at::kFloat,
              "fp8_emu: unsupported out dtype ", out_dtype);
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->numel() == w.size(0),
                "fp8_emu: bias must be a contiguous GPU tensor of N elements");
    TORCH_CHECK(bias->scalar_type() == out_dtype,
                "fp8_emu: bias dtype must match out dtype");
  }
  a_s_stride = a_s.numel() == 1 ? 0 : 1;
  w_s_stride = w_s.numel() == 1 ? 0 : 1;
}

template <typename T>
void dispatch_result(const at::Tensor& out, int M, int N, int K,
                     int a_s_stride, int w_s_stride, const uint8_t* A,
                     const uint8_t* W, const uint32_t* a_h2, const float* a_s,
                     const float* w_s, const __half* lut, const void* bias_ptr,
                     bool gemv, int nthreads, int cfg, hipStream_t stream) {
  const T* bias = reinterpret_cast<const T*>(bias_ptr);
  T* C = reinterpret_cast<T*>(out.data_ptr());
  if (gemv) {
    launch_gemv<T>(M, N, K / 4, nthreads, a_s_stride, w_s_stride, A, W, a_h2,
                   a_s, w_s, lut, bias, C, stream);
    return;
  }
#define VLLM_FP8_EMU_GEMM_CASE(CFG, BM, BN, TM, TN)                     \
  case CFG:                                                             \
    launch_gemm<BM, BN, TM, TN, T>(M, N, K, a_s_stride, w_s_stride, A,  \
                                   W, a_s, w_s, lut, bias, C, stream);  \
    break
  switch (cfg) {
    VLLM_FP8_EMU_GEMM_CASE(1, 32, 64, 4, 4);
    VLLM_FP8_EMU_GEMM_CASE(2, 64, 64, 4, 4);
    VLLM_FP8_EMU_GEMM_CASE(3, 64, 128, 4, 8);
    case 4:
    default:
      launch_gemm<128, 128, 8, 8, T>(M, N, K, a_s_stride, w_s_stride, A, W,
                                     a_s, w_s, lut, bias, C, stream);
      break;
  }
#undef VLLM_FP8_EMU_GEMM_CASE
}

void run(const torch::Tensor& a, const torch::Tensor& w,
         const torch::Tensor& a_s, const torch::Tensor& w_s,
         const torch::Tensor& lut, const std::optional<torch::Tensor>& bias,
         torch::Tensor& out, bool gemv, int nthreads, int cfg) {
  int a_s_stride = 1, w_s_stride = 1;
  check_common(a, w, a_s, w_s, lut, bias, out.scalar_type(), a_s_stride,
               w_s_stride);
  const int M = (int)a.size(0), N = (int)w.size(0), K = (int)a.size(1);
  const void* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) bias_ptr = bias->data_ptr();

  const uint8_t* A = reinterpret_cast<const uint8_t*>(a.data_ptr());
  const uint8_t* W = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const float* a_s_p = reinterpret_cast<const float*>(a_s.data_ptr());
  const float* w_s_p = reinterpret_cast<const float*>(w_s.data_ptr());
  const __half* lut_p = reinterpret_cast<const __half*>(lut.data_ptr());
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();

  // Hoist the A widening out of the GEMV's per-column loop when it pays off:
  // every block re-reads A, so widening it once per launch removes M LDS reads
  // per A element per block.  M == 1 skips the extra kernel launch (the inline
  // path is already LDS-light there).
  const uint32_t* a_h2 = nullptr;
  at::Tensor a_scratch;
  if (gemv && M >= 2) {
    a_scratch = at::empty({(int64_t)M * K}, a.options().dtype(at::kHalf));
    a_h2 = reinterpret_cast<const uint32_t*>(a_scratch.data_ptr());
    const int64_t n_dwords = (int64_t)M * K / 4;
    const int threads = 256;
    fp8_emu_widen_a_kernel<<<(unsigned)((n_dwords + threads - 1) / threads),
                             threads, 0, stream>>>(A, lut_p,
                                                   const_cast<uint32_t*>(a_h2),
                                                   n_dwords);
  }

  switch (out.scalar_type()) {
    case at::kBFloat16:
      dispatch_result<at::BFloat16>(out, M, N, K, a_s_stride, w_s_stride, A, W,
                                    a_h2, a_s_p, w_s_p, lut_p, bias_ptr, gemv,
                                    nthreads, cfg, stream);
      break;
    case at::kHalf:
      dispatch_result<at::Half>(out, M, N, K, a_s_stride, w_s_stride, A, W,
                                a_h2, a_s_p, w_s_p, lut_p, bias_ptr, gemv,
                                nthreads, cfg, stream);
      break;
    default:
      dispatch_result<float>(out, M, N, K, a_s_stride, w_s_stride, A, W, a_h2,
                             a_s_p, w_s_p, lut_p, bias_ptr, gemv, nthreads,
                             cfg, stream);
      break;
  }
}

// ---------------------------------------------------------------------------
// block-scaled host side
// ---------------------------------------------------------------------------

void check_block_common(const torch::Tensor& a, const torch::Tensor& w,
                        const torch::Tensor& a_s, const torch::Tensor& w_s,
                        const torch::Tensor& lut,
                        const std::optional<torch::Tensor>& bias,
                        at::ScalarType out_dtype, int64_t block_n,
                        int64_t block_k, int64_t& w_stride, int& nkb) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda() && a_s.is_cuda() && w_s.is_cuda() &&
                  lut.is_cuda(),
              "fp8_emu_block: all tensors must be on the GPU");
  check_same_device("fp8_emu_block", {&a, &w, &a_s, &w_s, &lut}, bias);
  TORCH_CHECK(a.element_size() == 1 && w.element_size() == 1,
              "fp8_emu_block: a/w must be 8-bit (fp8) tensors");
  TORCH_CHECK(a.scalar_type() == w.scalar_type(),
              "fp8_emu_block: a/w must have the same fp8 dtype");
  TORCH_CHECK(a_s.scalar_type() == at::kFloat && w_s.scalar_type() == at::kFloat,
              "fp8_emu_block: scales must be float32");
  TORCH_CHECK(lut.scalar_type() == at::kHalf && lut.numel() == 256,
              "fp8_emu_block: lut must be a 256-element fp16 tensor");
  TORCH_CHECK(a.is_contiguous() && a_s.is_contiguous() &&
                  w_s.is_contiguous() && lut.is_contiguous(),
              "fp8_emu_block: a/a_s/w_s/lut must be contiguous");
  // W may be padded along K by process_fp8_weight_block_strategy, so only the
  // innermost dimension has to be contiguous.
  TORCH_CHECK(w.stride(1) == 1 && w.stride(0) > 0,
              "fp8_emu_block: w must be K-contiguous (stride(1) == 1)");
  TORCH_CHECK(w.size(1) == a.size(1), "fp8_emu_block: K mismatch: a K=",
              a.size(1), " w K=", w.size(1));
  check_w_alu_dtype(w);

  const int64_t K = a.size(1);
  TORCH_CHECK(block_k > 0 && block_k % 4 == 0,
              "fp8_emu_block: block_k must be a positive multiple of 4, got ",
              block_k);
  TORCH_CHECK(block_n > 0, "fp8_emu_block: block_n must be positive, got ",
              block_n);
  TORCH_CHECK(K % block_k == 0,
              "fp8_emu_block: K must be a multiple of block_k (K=", K,
              " block_k=", block_k, ")");
  nkb = (int)(K / block_k);
  w_stride = w.stride(0);
  TORCH_CHECK((w_stride % 4) == 0,
              "fp8_emu_block: w row stride must be a multiple of 4, got ",
              w_stride);
  // The kernels address a row as `W + n * w_stride` and then scan K elements;
  // a stride shorter than K (an overlapping as_strided view) would walk into
  // the next row and past the end of the tensor.
  TORCH_CHECK(w_stride >= K,
              "fp8_emu_block: w row stride must cover K (stride(0)=", w_stride,
              " K=", K, ")");

  const int64_t M = a.size(0), N = w.size(0), nblk = (N + block_n - 1) / block_n;
  TORCH_CHECK(a_s.dim() == 2 && a_s.size(0) == M && a_s.size(1) == nkb,
              "fp8_emu_block: a_s must be [M, cdiv(K, block_k)] = [", M, ", ",
              nkb, "], got ", a_s.sizes());
  TORCH_CHECK(w_s.dim() == 2 && w_s.size(0) == nblk && w_s.size(1) == nkb,
              "fp8_emu_block: w_s must be [cdiv(N, block_n), cdiv(K, block_k)]"
              " = [",
              nblk, ", ", nkb, "], got ", w_s.sizes());
  TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16 ||
                  out_dtype == at::kFloat,
              "fp8_emu_block: unsupported out dtype ", out_dtype);
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->numel() == w.size(0),
                "fp8_emu_block: bias must be a contiguous GPU tensor of N "
                "elements");
    TORCH_CHECK(bias->scalar_type() == out_dtype,
                "fp8_emu_block: bias dtype must match out dtype");
  }
}

template <typename T>
void dispatch_gemv_block(int M, int N, int K, int nt, int64_t w_stride, int nkb,
                         int block_n, bool has_a_s, const uint8_t* A,
                         const uint8_t* W, const uint32_t* a_h2,
                         const float* a_s, const float* w_s, const __half* lut,
                         const T* bias, T* C, hipStream_t stream) {
  launch_gemv_block<T>(M, N, K / 4, nt, w_stride, nkb, (int)(K / 4) / nkb,
                       block_n, has_a_s, A, W, a_h2, a_s, w_s, lut, bias, C,
                       stream);
}

// The GEMM path needs block_k to be a whole number of BK = 32 chunks so that a
// scale fold always lands on a chunk boundary.
template <typename T>
void dispatch_gemm_block_cfg(int cfg, int M, int N, int K, int64_t w_stride,
                             int nkb, int cpb, int block_n, const uint8_t* A,
                             const uint8_t* W, const float* a_s,
                             const float* w_s, const __half* lut,
                             const T* bias, T* C, hipStream_t stream) {
#define VLLM_FP8_EMU_GEMM_BLOCK_CASE(CFG, BM, BN, TM, TN)                  \
  case CFG:                                                                \
    launch_gemm_block<BM, BN, TM, TN, T>(M, N, K, w_stride, nkb, cpb,      \
                                         block_n, A, W, a_s, w_s, lut,     \
                                         bias, C, stream);                 \
    break
// Same tile with an explicit minimum-blocks-per-CU hint, which caps the VGPR
// budget (`__launch_bounds__(NT, MINB)` -> 65536/(NT*MINB) VGPR/thread).  The
// default cfg 1 tile needs 216 VGPR, i.e. <= 2 blocks/CU on 60 CUs, which is
// what the S18 profile blamed for the 9% memory-roofline efficiency.
#define VLLM_FP8_EMU_GEMM_BLOCK_CASE_MB(CFG, BM, BN, TM, TN, MINB)         \
  case CFG:                                                                \
    launch_gemm_block<BM, BN, TM, TN, T, MINB>(M, N, K, w_stride, nkb,     \
                                               cpb, block_n, A, W, a_s,    \
                                               w_s, lut, bias, C, stream); \
    break
// Multi-stage K pipeline (S23 / O3).  Numerically identical to the same tile
// in the 2-stage kernel above -- only the buffering depth differs -- so a cfg
// pair (16, N) is a clean A/B.
#define VLLM_FP8_EMU_GEMM_BLOCK_CASE_X(CFG, BK, BM, BN, TM, TN)            \
  case CFG:                                                                 \
    launch_gemm_block_wide2<BK, BM, BN, TM, TN, T>(                         \
        M, N, K, w_stride, nkb, cpb / (BK / kFBk), block_n, A, W, a_s, w_s, \
        lut, bias, C, stream);                                             \
    break
  // cfgs 32..35 stage BK = 64/128 elements per round; the scale fold at
  // `(c + 1) % cpb` only lands on a block_k boundary when block_k is a multiple
  // of BK, i.e. when the chunk count cpb is.
  if ((cfg == 32 || cfg == 35) && (cpb % (64 / kFBk)) != 0) cfg = 16;
  if ((cfg == 33 || cfg == 34) && (cpb % (128 / kFBk)) != 0) cfg = 16;
  // cfgs 36..39 (S24 L1) carry the same constraint into prefill; there the
  // fallback is the same BM/BN/TM/TN tile on the kFBk = 32 kernel, not the
  // decode tile, so a non-multiple block_k degrades to today's behaviour.
  // cfg 40 is the family's last untested design point: same 128-thread
  // geometry as the wide2 decode tiles with BM doubled to 16 (LDS ~13 KiB ->
  // 4-5 blocks/CU, between the decode tiles' 6 and 36-39's 1-2).
  if ((cfg == 36 || cfg == 37 || cfg == 39 || cfg == 40) &&
      (cpb % (64 / kFBk)) != 0)
    cfg = 5;
  if (cfg == 38 && (cpb % (128 / kFBk)) != 0) cfg = 4;
  switch (cfg) {
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(1, 32, 64, 4, 4);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(2, 64, 64, 4, 4);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(3, 64, 128, 4, 8);
    // 5: 256 threads, TM=2 -> 8 accumulators instead of 16 (register relief).
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(5, 32, 64, 2, 4);
    // 6: 256 threads, 4x4 -> 2 A + 2 B dwords staged per thread.
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(6, 32, 128, 2, 8);
    // 7: cfg 1 at 128 threads but forced to 4 / 6 blocks per CU (VGPR cap
    //    128 / 85).
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_MB(7, 32, 64, 4, 4, 4);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_MB(8, 32, 64, 4, 4, 6);
    // 9: cfg 2 (256 threads) forced to 3 blocks/CU (VGPR cap 85).
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_MB(9, 64, 64, 4, 4, 3);
    // 10: cfg 5 with 4 blocks/CU (VGPR cap 64).
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_MB(10, 32, 64, 2, 4, 4);
    // 11..15: decode tiles for M = 5..8.  The fallback tiles above are sized
    // for prefill (BM = 32/64/128); at M = 8 a BM = 32 tile computes 4x the
    // MACs that are needed and the epilogue discards 3/4 of them.  These tiles
    // are BM = 8 (exact M for the verify batch) and 128 threads, i.e. the same
    // per-thread work as cfg 5 at 1/4 the instruction count.  Measured: only
    // 1.0-1.2x over cfg 5/10 at M = 8, because these tiles have half the
    // resident threads of the BM=32 tile and the kernel is occupancy-bound --
    // cfgs 16..19 below restore the thread count (tools/dcu/s20_kernel_NOTES.md).
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(11, 8, 64, 1, 4);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_MB(12, 8, 64, 1, 4, 4);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(13, 8, 128, 1, 8);
    // 14: BM = 16 (2x M waste) but TM = 2 keeps the per-thread A/B ratio.
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(14, 16, 64, 2, 4);
    // 15: 64 threads (one warp per row tile).
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(15, 8, 64, 1, 8);
    // 16..19: same exact-M idea but TN=2/TN=1, i.e. twice/4x the threads.  The
    // M=8 decode kernel is occupancy-bound, not issue-bound: total resident
    // threads are (N/BN)*NT = N*BM/(TM*TN), so TN=4 (cfg 11) leaves only 4.5
    // warps/CU at N=8704 while the BM=32 fallback tile runs 9.07.  Measured
    // (tools/dcu/s20_kernel_NOTES.md S20 6): cfg 11/12 0.36-0.39 ms vs cfg
    // 13/15 0.44-0.52 ms, ordered exactly by warps/CU; cfg 16 (TN=2) then
    // reaches 1.7-1.8x over the legacy dispatch at the production shapes.
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(16, 8, 64, 1, 2);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(17, 8, 32, 1, 2);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(18, 8, 64, 1, 1);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE(19, 8, 128, 1, 2);
    // 32..35: cfg 16's tile with a wider K chunk on the original two-stage
    // buffer (see the kernel comment). 
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_X(32, 64, 8, 64, 1, 2);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_X(33, 128, 8, 64, 1, 2);
    // 34/35: BN = 32 so that a wide K chunk still fits three blocks per CU
    // (LDS 2 x (BM + BN) x (BK/2 + 1) x 4 = 20.8 / 10.6 KiB).  BN = 32 also
    // doubles the grid, which is the only way to put more than 12 blocks on a
    // 60-CU device at N = 768.
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_X(34, 128, 8, 32, 1, 2);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_X(35, 64, 8, 32, 1, 2);
    // 36..39 (S24 L1): the wide2 kernel family extended to prefill shapes.
    // S24 measured the prefill GEMM at 8.0-8.8 TF/s = 41-43% of the dot2 peak
    // with the cfg 0 default tile (the S24 longctx plan, removed; see
    // docs/design/z100/README.md), and the M-scan (mscan-dcu3.log) puts cfg 3 ahead of every
    // legacy tile at M >= 1024.  These stage BK = 64/128 elements per round to
    // halve the staging rounds, which is the same lever the S23 decode tiles
    // cashed (+15-24%).  Accumulation order is unchanged (k ascending, dot2
    // pairs, fold on the 128-element block boundary), so every prefill cfg is
    // bitwise identical to cfg 0.  LDS/CU: 36 = 25.3 KiB, 37 = 33.8, 38 = 33.3,
    // 39 = 50.7 (gfx906 has 64 KiB per CU).
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_X(36, 64, 32, 64, 2, 4);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_X(37, 64, 64, 64, 4, 4);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_X(38, 128, 32, 32, 2, 2);
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_X(39, 64, 64, 128, 4, 8);
    // 40 (S24 L1 residual): BM16/BN32 @ BK64.
    VLLM_FP8_EMU_GEMM_BLOCK_CASE_X(40, 64, 16, 32, 2, 2);
    case 4:
    default:
      launch_gemm_block<128, 128, 8, 8, T>(M, N, K, w_stride, nkb, cpb,
                                           block_n, A, W, a_s, w_s, lut, bias,
                                           C, stream);
      break;
  }
#undef VLLM_FP8_EMU_GEMM_BLOCK_CASE
#undef VLLM_FP8_EMU_GEMM_BLOCK_CASE_MB
#undef VLLM_FP8_EMU_GEMM_BLOCK_CASE_X
}

// Decode (M = 5..8) tiled-GEMM configuration.  `VLLM_DCU_FP8_DECODE_CFG` is an
// A/B knob (no rebuild): unset or 0 keeps the pre-S20 policy (cfg 5, or cfg 10
// for wide N); 11..15 force one of the exact-M tiles above; anything else picks
// the auto rule.  The default is deliberately the legacy policy until the
// end-to-end A/B accepts the new tiles.
int decode_gemm_cfg(int N) {
  // Parsed once per process, like every other knob in this file: the entry is
  // called per layer per step and must not pay a getenv in the hot path.
  // 16 = "auto": the exact-M tile with TN=2 (occupancy).
  static const int v = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_DECODE_CFG");
    if (e == nullptr) return 0;
    if (e[0] == 'a' || e[0] == 'A') return 16;  // "auto"
    return std::atoi(e);
  }();
  if (v == 0) return (N >= 6144) ? 10 : 5;
  if ((v >= 11 && v <= 19) || (v >= 32 && v <= 35)) return v;
  return 16;
}

void run_block(const torch::Tensor& a, const torch::Tensor& w,
               const torch::Tensor& a_s, const torch::Tensor& w_s,
               const torch::Tensor& lut,
               const std::optional<torch::Tensor>& bias, torch::Tensor& out,
               bool gemv, int nthreads, int cfg, int64_t block_n,
               int64_t block_k) {
  int64_t w_stride = 0;
  int nkb = 0;
  check_block_common(a, w, a_s, w_s, lut, bias, out.scalar_type(), block_n,
                     block_k, w_stride, nkb);
  const int M = (int)a.size(0), N = (int)w.size(0), K = (int)a.size(1);
  const void* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) bias_ptr = bias->data_ptr();

  const uint8_t* A = reinterpret_cast<const uint8_t*>(a.data_ptr());
  const uint8_t* W = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const float* a_s_p = reinterpret_cast<const float*>(a_s.data_ptr());
  const float* w_s_p = reinterpret_cast<const float*>(w_s.data_ptr());
  const __half* lut_p = reinterpret_cast<const __half*>(lut.data_ptr());
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();

  // Decode (gemv) picks the streaming kernel when its geometry fits: it is the
  // path the S18 probe measures several times faster than the tiled GEMM on
  // the real N=4352/K=5120 shard.  `VLLM_DCU_FP8_GEMV_STREAM` selects it
  // (0 = old GEMV, 1 = streaming variant 1 (default), 2 = variant 2).
  int s_rows = 0, s_nt = 0;
  const int s_mode =
      gemv ? stream_block_select(M, N, K, w_stride, nkb, (int)block_n,
                                 (int)block_k, stream_block_mode(), s_rows,
                                 s_nt)
           : 0;
  const bool use_stream = (s_mode != 0);

  // Shape-aware decode policy (perf1 s1 table, K=5120): the streaming GEMV
  // covers M = 1..8 whenever its slice-based LDS budget fits (one A slice +
  // folded scales; GEMV-OPT-20261025.md P0 lifted the old whole-A-tile gate
  // that pushed M >= 5 onto the tiled GEMM), otherwise the tiled GEMM, which
  // is 3-10x faster than the old GEMV was (M=8: GEMM 245-419 us vs old GEMV
  // 704-3628 us).  cfg 5 (32x64 TM2TN4, 256 threads) wins for N <= 5120 and
  // cfg 10 (same tile at 4 blocks/CU) for wide N; the crossover sits between
  // the measured 5120 and 8704 points.  Prefill (M > 8) never enters this
  // function.
  const int decode_cfg = decode_gemm_cfg(N);
  const bool gemv_use_gemm = gemv && !use_stream && M > 4 &&
                             (block_k % kFBk) == 0;

  const uint32_t* a_h2 = nullptr;
  at::Tensor a_scratch;
  if (gemv && !use_stream && !gemv_use_gemm && M >= 2) {
    a_scratch = at::empty({(int64_t)M * K}, a.options().dtype(at::kHalf));
    a_h2 = reinterpret_cast<const uint32_t*>(a_scratch.data_ptr());
    const int64_t n_dwords = (int64_t)M * K / 4;
    const int threads = 256;
    fp8_emu_widen_a_kernel<<<(unsigned)((n_dwords + threads - 1) / threads),
                             threads, 0, stream>>>(A, lut_p,
                                                   const_cast<uint32_t*>(a_h2),
                                                   n_dwords);
  }

  const int cpb = (int)(block_k / kFBk);
  if (!gemv) {
    TORCH_CHECK(block_k % kFBk == 0,
                "fp8_emu_block: block_k must be a multiple of ", kFBk,
                " for the GEMM path, got ", block_k);
  }

#define VLLM_FP8_EMU_BLOCK_DISPATCH(T, AT)                                   \
  do {                                                                       \
    if (gemv && !gemv_use_gemm) {                                            \
      if (use_stream) {                                                      \
        if (M >= 2 && wholea_ms8lf_enabled() &&                              \
            wholea_ms8_shape_ok(M, K, nkb, A)) {                             \
          dispatch_gemv_wholea_ms8lf<T>(                                     \
              M, N, K, w_stride, s_rows, s_nt, nkb, (int)block_n,            \
              (int)(block_k / kStreamChunk), A, W, a_s_p, w_s_p, lut_p,      \
              reinterpret_cast<const AT*>(bias_ptr),                         \
              reinterpret_cast<AT*>(out.data_ptr()), stream);                \
        } else if (M >= 2 && wholea_ms8_enabled() &&                         \
            wholea_ms8_shape_ok(M, K, nkb, A)) {                             \
          dispatch_gemv_wholea_ms8<T>(                                       \
              M, N, K, w_stride, s_rows, s_nt, nkb, (int)block_n,            \
              (int)(block_k / kStreamChunk), A, W, a_s_p, w_s_p, lut_p,      \
              reinterpret_cast<const AT*>(bias_ptr),                         \
              reinterpret_cast<AT*>(out.data_ptr()), stream);                \
        } else if (s_mode == 2) {                                            \
          dispatch_gemv_stream2<T>(M, N, K, w_stride, s_rows, s_nt, nkb,     \
                                   (int)block_n,                             \
                                   (int)(block_k / kStreamChunk), false, A,  \
                                   W, a_s_p, w_s_p, lut_p,                   \
                                   reinterpret_cast<const AT*>(bias_ptr),    \
                                   reinterpret_cast<AT*>(out.data_ptr()),    \
                                   stream);                                  \
        } else {                                                             \
          dispatch_gemv_stream<T>(M, N, K, w_stride, s_rows, s_nt, nkb,      \
                                  (int)block_n,                              \
                                  (int)(block_k / kStreamChunk), false,      \
                                  A, W, a_s_p, w_s_p, lut_p,                 \
                                  reinterpret_cast<const AT*>(bias_ptr),     \
                                  reinterpret_cast<AT*>(out.data_ptr()),     \
                                  stream);                                   \
        }                                                                    \
      } else {                                                               \
        dispatch_gemv_block<T>(M, N, K, nthreads, w_stride, nkb,             \
                               (int)block_n, true, A, W, a_h2, a_s_p, w_s_p, \
                               lut_p, reinterpret_cast<const AT*>(bias_ptr), \
                               reinterpret_cast<AT*>(out.data_ptr()),        \
                               stream);                                      \
      }                                                                      \
    } else {                                                                 \
      dispatch_gemm_block_cfg<T>(gemv ? decode_cfg : cfg, M, N, K,      \
                                 w_stride, nkb, cpb, (int)block_n, A, W,     \
                                 a_s_p, w_s_p, lut_p,                        \
                                 reinterpret_cast<const AT*>(bias_ptr),      \
                                 reinterpret_cast<AT*>(out.data_ptr()),      \
                                 stream);                                    \
    }                                                                        \
  } while (0)
  switch (out.scalar_type()) {
    case at::kBFloat16:
      VLLM_FP8_EMU_BLOCK_DISPATCH(at::BFloat16, at::BFloat16);
      break;
    case at::kHalf:
      VLLM_FP8_EMU_BLOCK_DISPATCH(at::Half, at::Half);
      break;
    default:
      VLLM_FP8_EMU_BLOCK_DISPATCH(float, float);
      break;
  }
#undef VLLM_FP8_EMU_BLOCK_DISPATCH
}


// ---------------------------------------------------------------------------
// W8A16 host side
// ---------------------------------------------------------------------------
// GEMV threshold for the W8A16 M branch.  The W8A8 route splits gemv/gemm on
// the python side with `_GEMV_MAX_M` (VLLM_DCU_FP8_GEMV_MAX_M); the W8A16
// entry owns the branch (routing matrix in
// docs/design/z100/w8a16/z100-w8a16-prefill-fp16-construction.md §3), so it reads the
// same knob once per process here (invariant 5: never per call) and clamps it
// to the compiled GEMV range.
int w8a16_gemv_max_m() {
  static const int m = []() {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_MAX_M");
    if (e == nullptr) return kMsMax;
    const int v = std::atoi(e);
    if (v < 1) return 1;
    return v > kMsMax ? kMsMax : v;
  }();
  return m;
}

void check_block_w8a16(const torch::Tensor& a, const torch::Tensor& w,
                       const torch::Tensor& w_s, const torch::Tensor& lut,
                       const std::optional<torch::Tensor>& bias,
                       at::ScalarType out_dtype, int64_t block_n,
                       int64_t block_k, int64_t& w_stride, int& nkb) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda() && w_s.is_cuda() && lut.is_cuda(),
              "fp8_emu_block_w8a16: all tensors must be on the GPU");
  check_same_device("fp8_emu_block_w8a16", {&a, &w, &w_s, &lut}, bias);
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2,
              "fp8_emu_block_w8a16: a and w must be 2-D, got ",
              a.dim(), " and ", w.dim());
  TORCH_CHECK(a.scalar_type() == at::kHalf,
              "fp8_emu_block_w8a16: activations must be float16 (gfx906 has no "
              "bf16 datapath), got ",
              a.scalar_type());
  TORCH_CHECK(a.is_contiguous(),
              "fp8_emu_block_w8a16: `a` must be contiguous");
  // Unlike the W8A8 route (whose A is a fresh quantizer output), the W8A16
  // activation is the caller's raw tensor and every kernel loads it through
  // 4-byte dwords (the streaming variant through 16-byte uint4, gated in
  // `run_block_w8a16`), so an odd-element view must fail loudly instead of
  // trapping on a misaligned address.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr()) % 4 == 0,
              "fp8_emu_block_w8a16: `a` must be 4-byte aligned (got a "
              "2-byte-aligned view); call .contiguous() on it");
  TORCH_CHECK(w.element_size() == 1,
              "fp8_emu_block_w8a16: `w` must be an 8-bit (fp8) tensor");
  TORCH_CHECK(w.stride(1) == 1 && w.stride(0) > 0,
              "fp8_emu_block_w8a16: w must be K-contiguous (stride(1) == 1)");
  TORCH_CHECK(w_s.scalar_type() == at::kFloat && w_s.is_contiguous(),
              "fp8_emu_block_w8a16: w_s must be a contiguous float32 tensor");
  TORCH_CHECK(lut.scalar_type() == at::kHalf && lut.numel() == 256 &&
                  lut.is_contiguous(),
              "fp8_emu_block_w8a16: lut must be a 256-element fp16 tensor");
  TORCH_CHECK(w.size(1) == a.size(1), "fp8_emu_block_w8a16: K mismatch: a K=",
              a.size(1), " w K=", w.size(1));
  const int64_t K = a.size(1), N = w.size(0);
  TORCH_CHECK(K % 8 == 0, "fp8_emu_block_w8a16: K must be a multiple of 8, got ",
              K);
  TORCH_CHECK(block_n > 0,
              "fp8_emu_block_w8a16: block_n must be positive, got ", block_n);
  TORCH_CHECK(block_k > 0 && block_k % 32 == 0,
              "fp8_emu_block_w8a16: block_k must be a positive multiple of 32, "
              "got ",
              block_k);
  TORCH_CHECK(K % block_k == 0,
              "fp8_emu_block_w8a16: K must be a multiple of block_k (K=", K,
              " block_k=", block_k, ")");
  nkb = (int)(K / block_k);
  w_stride = w.stride(0);
  TORCH_CHECK((w_stride % 8) == 0,
              "fp8_emu_block_w8a16: w row stride must be a multiple of 8, got ",
              w_stride);
  TORCH_CHECK(w_stride >= K,
              "fp8_emu_block_w8a16: w row stride must cover K (stride(0)=",
              w_stride, " K=", K, ")");
  // W is read as uint32 dwords by both the GEMV and the tile kernels.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr()) % 4 == 0,
              "fp8_emu_block_w8a16: `w` data_ptr must be 4-byte aligned");
  const int64_t nblk = (N + block_n - 1) / block_n;
  TORCH_CHECK(w_s.dim() == 2 && w_s.size(0) == nblk && w_s.size(1) == nkb,
              "fp8_emu_block_w8a16: w_s must be [cdiv(N, block_n), "
              "cdiv(K, block_k)] = [",
              nblk, ", ", nkb, "], got ", w_s.sizes());
  TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16 ||
                  out_dtype == at::kFloat,
              "fp8_emu_block_w8a16: unsupported out dtype ", out_dtype);
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->numel() == N,
                "fp8_emu_block_w8a16: bias must be a contiguous GPU tensor of "
                "N elements");
    TORCH_CHECK(bias->scalar_type() == out_dtype,
                "fp8_emu_block_w8a16: bias dtype must match out dtype");
  }
}

void run_block_w8a16(const torch::Tensor& a, const torch::Tensor& w,
                     const torch::Tensor& w_s, const torch::Tensor& lut,
                     const std::optional<torch::Tensor>& bias, torch::Tensor& out,
                     bool gemv, int nthreads, int cfg, int64_t block_n,
                     int64_t block_k) {
  int64_t w_stride = 0;
  int nkb = 0;
  check_block_w8a16(a, w, w_s, lut, bias, out.scalar_type(), block_n, block_k,
                    w_stride, nkb);
  const int M = (int)a.size(0), N = (int)w.size(0), K = (int)a.size(1);
  const void* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) bias_ptr = bias->data_ptr();

  const uint8_t* A = reinterpret_cast<const uint8_t*>(a.data_ptr());
  const __half* A16 = reinterpret_cast<const __half*>(a.data_ptr());
  // The W8A16 GEMV always reads A as fp16 pairs, i.e. through the PRECONV path
  // that the W8A8 route only enters after a separate widening launch.
  const uint32_t* a_h2 = reinterpret_cast<const uint32_t*>(a.data_ptr());
  const uint8_t* W = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const float* w_s_p = reinterpret_cast<const float*>(w_s.data_ptr());
  const __half* lut_p = reinterpret_cast<const __half*>(lut.data_ptr());
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();

  int s_rows = 0, s_nt = 0;
  const int s_mode =
      gemv ? stream_block_select(M, N, K, w_stride, nkb, (int)block_n,
                                 (int)block_k, stream_block_mode(), s_rows,
                                 s_nt)
           : 0;
  bool use_stream = (s_mode != 0);
  // S132 D1-A1 / S133 R2: the promised M=16 single-pass arms must never
  // degrade silently (a tiled-GEMM fallback would change the accumulation
  // order).  Fail loudly instead.
  if (M == 16 && (ms16_singlepass_enabled() || ms16_s512_enabled())) {
    TORCH_CHECK(
        (ms16_s512_enabled() ? ms16_s512_shape_ok(K, nkb) : true) &&
            (ms16_singlepass_enabled() ? ms16_shape_ok(K, nkb) : true),
        "fp8_emu_block_w8a16: MS16 single-pass requested but the "
        "shape gate rejected K=", K, " nkb=", nkb);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0,
                "fp8_emu_block_w8a16: MS16 single-pass needs a 16-byte "
                "aligned `a` (the streaming kernels read it as uint4)");
  }
  // The streaming kernels copy A as flat uint4 (16 B), one step beyond the
  // 4-byte guarantee checked above.  An activation that only meets the dword
  // alignment still runs -- on the non-streaming GEMV, whose staging reads
  // dwords -- so this stays a silent, correctness-preserving fallback.
  if (use_stream && (reinterpret_cast<uintptr_t>(a.data_ptr()) % 16) != 0)
    use_stream = false;
  // Same decode policy as the W8A8 route: M = 5..8 is M-flat on the tile and
  // cheaper there than on the streaming GEMV.
  const bool gemv_use_gemm = gemv && !use_stream && M > 4;
  const int c = w8a16_cfg(M, N, block_k, cfg);

// The W8A16 arm has no activation scale.  The kernels never read `a_s` when
// `a16` (or the HAS_A_S template argument) is off, but pass a device-valid
// pointer -- the weight scale -- instead of nullptr so that stays independent
// of how the compiler if-converts the uniform branch.
#define VLLM_FP8_EMU_BLOCK_W8A16(T, AT)                                      \
  do {                                                                       \
    if (gemv && !gemv_use_gemm) {                                            \
      if (use_stream) {                                                      \
        if (M == 16 && ms16_s512_enabled() &&                                \
            ms16_s512_shape_ok(K, nkb)) {                                    \
          dispatch_gemv_stream_ms16_s512<T>(                                 \
              N, K, w_stride, s_rows, s_nt, nkb, (int)block_n,               \
              (int)(block_k / kStreamChunk), A, W, w_s_p, lut_p,             \
              reinterpret_cast<const AT*>(bias_ptr),                         \
              reinterpret_cast<AT*>(out.data_ptr()), stream);                \
        } else if (M == 16 && ms16_singlepass_enabled() &&                   \
                   ms16_shape_ok(K, nkb)) {                                  \
          dispatch_gemv_stream_ms16<T>(                                      \
              N, K, w_stride, s_rows, s_nt, nkb, (int)block_n,               \
              (int)(block_k / kStreamChunk), A, W, w_s_p, lut_p,             \
              reinterpret_cast<const AT*>(bias_ptr),                         \
              reinterpret_cast<AT*>(out.data_ptr()), stream);                \
        } else if (M >= 2 && wholea_ms_enabled() &&                          \
            wholea_ms_shape_ok(M, K, nkb)) {                                 \
          dispatch_gemv_wholea_ms<T>(                                        \
              M, N, K, w_stride, s_rows, s_nt, nkb, (int)block_n,            \
              (int)(block_k / kStreamChunk), A, W, w_s_p, lut_p,             \
              reinterpret_cast<const AT*>(bias_ptr),                         \
              reinterpret_cast<AT*>(out.data_ptr()), stream);                \
        } else if (M == 1 && (stream_m1_enabled() || wholea_enabled())) {    \
          if (wholea_enabled() && wholea_shape_ok(K, nkb)) {                 \
            if (wholea_l2_enabled()) {                                       \
              dispatch_gemv_wholea_l2_m1<T>(                                 \
                  N, K, w_stride, s_rows, s_nt, nkb, (int)block_n,           \
                  (int)(block_k / kStreamChunk), gemv_cpl(), A, W, w_s_p, lut_p, \
                  reinterpret_cast<const AT*>(bias_ptr),                     \
                  reinterpret_cast<AT*>(out.data_ptr()), stream);            \
            } else {                                                         \
              dispatch_gemv_wholea_m1<T>(N, K, w_stride, s_rows, s_nt, nkb,  \
                                         (int)block_n,                       \
                                         (int)(block_k / kStreamChunk), gemv_cpl(), A,   \
                                         W, w_s_p, lut_p,                    \
                                         reinterpret_cast<const AT*>(        \
                                             bias_ptr),                      \
                                         reinterpret_cast<AT*>(              \
                                             out.data_ptr()),                \
                                         stream);                            \
            }                                                                \
          } else {                                                           \
            dispatch_gemv_stream_m1<T>(N, K, w_stride, s_rows, s_nt, nkb,    \
                                       (int)block_n,                         \
                                       (int)(block_k / kStreamChunk), gemv_cpl(), A, W,  \
                                       w_s_p, lut_p,                         \
                                       reinterpret_cast<const AT*>(bias_ptr),\
                                       reinterpret_cast<AT*>(out.data_ptr()),\
                                       stream);                              \
          }                                                                  \
        } else if (s_mode == 2) {                                            \
          dispatch_gemv_stream2<T>(M, N, K, w_stride, s_rows, s_nt, nkb,     \
                                   (int)block_n,                            \
                                   (int)(block_k / kStreamChunk), true, A,  \
                                   W, w_s_p, w_s_p, lut_p,                  \
                                   reinterpret_cast<const AT*>(bias_ptr),    \
                                   reinterpret_cast<AT*>(out.data_ptr()),    \
                                   stream);                                  \
        } else {                                                             \
          dispatch_gemv_stream<T>(M, N, K, w_stride, s_rows, s_nt, nkb,      \
                                  (int)block_n,                              \
                                  (int)(block_k / kStreamChunk), true,       \
                                  A, W, w_s_p, w_s_p, lut_p,                 \
                                  reinterpret_cast<const AT*>(bias_ptr),     \
                                  reinterpret_cast<AT*>(out.data_ptr()),     \
                                  stream);                                   \
        }                                                                    \
      } else {                                                               \
        dispatch_gemv_block<T>(M, N, K, nthreads, w_stride, nkb,             \
                               (int)block_n, /*has_a_s=*/false, A, W, a_h2,  \
                               w_s_p, w_s_p, lut_p,                          \
                               reinterpret_cast<const AT*>(bias_ptr),        \
                               reinterpret_cast<AT*>(out.data_ptr()),        \
                               stream);                                      \
      }                                                                      \
    } else {                                                                 \
      dispatch_gemm_block_w8a16<T>(c, M, N, K, w_stride, nkb, (int)block_k,  \
                                   (int)block_n, A16, W, w_s_p, lut_p,       \
                                   reinterpret_cast<const AT*>(bias_ptr),    \
                                   reinterpret_cast<AT*>(out.data_ptr()),    \
                                   stream);                                  \
    }                                                                        \
  } while (0)
  switch (out.scalar_type()) {
    case at::kBFloat16:
      VLLM_FP8_EMU_BLOCK_W8A16(at::BFloat16, at::BFloat16);
      break;
    case at::kHalf:
      VLLM_FP8_EMU_BLOCK_W8A16(at::Half, at::Half);
      break;
    default:
      VLLM_FP8_EMU_BLOCK_W8A16(float, float);
      break;
  }
#undef VLLM_FP8_EMU_BLOCK_W8A16
}

// ---------------------------------------------------------------------------
// S23 / O5: activation quantization fused into the block-scaled decode GEMM
// ---------------------------------------------------------------------------
// Motivation: a decode step of the 27B model issues 256 activation-quant
// launches + 256 fp8-emu GEMM launches.  Fusing removes the quant launch and
// the A round trip through HBM (~2.15 ms/step of GPU quant time plus 256
// launches), and it is cheap here because A is only M*K bytes (40 KiB at M=8
// and K=5120).
//
// Bit-exactness contract.  The quantizer below reproduces
// `csrc/quantization/w8a8/fp8/per_token_group_quant.cu:189-300`
// (per_token_group_quant_8bit_register_kernel, GROUP_SIZE 128) step for step:
//   1. absmax seeded with `eps`, `fmaxf(m, fabsf(v))` over the group's 128
//      elements.  The maximum is exact and order independent, so a different
//      element-to-lane partition (32 lanes x 4 elements here, 8 lanes x 16
//      there) yields the same value.
//   2. `y_s = m / 448.0f` (a real division, not a reciprocal multiply).
//   3. `inv_y = 1.0f / y_s` (a second real division); `scaled = v * inv_y`.
//   4. `q = fminf(fmaxf(scaled, -448.0f), 448.0f)` then the e4m3 cast through
//      `c10::Float8_e4m3fn`, i.e. the very same header conversion the reference
//      kernel uses, so rounding/saturation cannot drift.
//   5. `x_s` = `y_s` per 128-element group, fp32.
// The resulting fp8 code is then widened through the same 256-entry LDS LUT as
// the unfused path (lossless), so the dot2 stream and the `(acc*a_s)*w_s`
// epilogue order are untouched.
constexpr float kQFp8Max = 448.0f;   // e4m3 `max_8bit`
constexpr float kQFp8Min = -448.0f;
constexpr int kQGroup = 128;         // production block_k / quant group
constexpr int kQMaxNkb = 64;         // static sA budget: K <= 8192 at block_k 128

// One warp per (row, group): 32 lanes x 4 elements.  Standalone quantizer, used
// by the stream fallback (which must feed the existing stream kernel two real
// buffers) and by the `_quant_x` witness variant.
template <typename TA>
__global__ void fp8_emu_quant_a_kernel(const TA* __restrict__ a,
                                       uint8_t* __restrict__ xq,
                                       float* __restrict__ xs, int64_t ngroups,
                                       float eps) {
  const int64_t g = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (g >= ngroups) return;
  const int lane = threadIdx.x & 31;
  const int64_t base = g * kQGroup + lane * 4;
  float v[4];
  const TA* p = a + base;
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = static_cast<float>(p[i]);
  float m = eps;
#pragma unroll
  for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    m = fmaxf(m, __shfl_xor_sync((unsigned long long)0xffffffffu, m, off, 32));
  const float y_s = m / kQFp8Max;
  const float inv_y = 1.0f / y_s;
  if (lane == 0) xs[g] = y_s;
  uint8_t* q = xq + base;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float sc = fminf(fmaxf(v[i] * inv_y, kQFp8Min), kQFp8Max);
    c10::Float8_e4m3fn qb(sc);
    q[i] = *reinterpret_cast<const uint8_t*>(&qb);
  }
}

// Fused tile: the two-stage wide-chunk skeleton of
// `fp8_emu_gemm_block_wide2_kernel` with BK == block_k == 128, so one K chunk is
// exactly one quant group and the per-group scale is produced where it is
// consumed.  Geometry is fixed (BM=8, BN=64, TM=1, TN=2, NT=256) because the
// A quantizer needs one contiguous 32-lane group per row: with NT=256 and
// A-fragment count 1, thread `tid` owns row `tid >> 5`, position `tid & 31`.
// `a_s` (y_s) lives in LDS ([BM][nkb] fp32 = 1.28 KiB), so the hot path
// allocates `out` and nothing else.
constexpr int kQbk = kQGroup;
constexpr int kQkw4 = kQbk / 4;    // 32 fp8 dwords per row per chunk
constexpr int kQkp = kQbk / 2 + 1; // 65: padded fp16 LDS row stride

template <int BM, int BN, int TM, int TN, typename T, typename TA>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    fp8_emu_gemm_block_q_kernel(const TA* __restrict__ A,
                                const uint8_t* __restrict__ W,
                                const int64_t w_stride,
                                const float* __restrict__ w_s, const int nkb,
                                const int block_n, const __half* __restrict__ lut,
                                const T* __restrict__ bias, T* __restrict__ C,
                                int M, int N, int K, float eps,
                                uint8_t* __restrict__ xq_w,
                                float* __restrict__ xs_w) {
  using C_ = FConf<BM, BN, TM, TN>;
  constexpr int NT = C_::NT;
  constexpr int B4 = (BN * kQkw4 + NT - 1) / NT;
  static_assert(C_::MG * TM == BM && C_::NG * TN == BN, "tile/thread mismatch");
  static_assert(NT == BM * 32, "A quantizer needs one 32-lane group per row");
  static_assert(BM * kQkw4 == NT, "A fragment count must be 1");

  __shared__ uint32_t As[2][BM * kQkp];
  __shared__ uint32_t Bs[2][BN * kQkp];
  __shared__ float sA[BM][kQMaxNkb];
  __shared__ __half sl[256];

  const int tid = threadIdx.x;
  const int tx = tid % C_::NG;
  const int ty = tid / C_::NG;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int NK = (K + kQbk - 1) / kQbk;
  const int ar = tid >> 5;    // A row owned by this thread
  const int ajd = tid & 31;   // 4-element position inside the group

  fp8_lut_stage(sl, lut, NT);
  __syncthreads();

  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
  }

  const int row_a = m0 + ar;
  const bool arow = row_a < M;

  // Stage chunk `c`: quantize the A group (one per row), widen through the LUT,
  // and store the B slice exactly as the unfused two-stage kernel does.
  auto stage = [&](int c, int slot, const uint8_t* __restrict__ Wsrc,
                   int k0) {
    // ---- A: 4 elements per lane, 32 lanes per row-group ----
    float v[4];
    const int64_t abase = (int64_t)row_a * K + k0 + ajd * 4;
    if (arow) {
      const TA* p = A + abase;
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = static_cast<float>(p[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = 0.0f;
    }
    float mx = eps;
#pragma unroll
    for (int i = 0; i < 4; ++i) mx = fmaxf(mx, fabsf(v[i]));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    mx = fmaxf(mx, __shfl_xor_sync((unsigned long long)0xffffffffu, mx, off, 32));
    const float y_s = mx / kQFp8Max;
    const float inv_y = 1.0f / y_s;
    if (ajd == 0) sA[ar][c] = y_s;
    uint32_t lo, hi;
    {
      uint8_t q[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float sc = fminf(fmaxf(v[i] * inv_y, kQFp8Min), kQFp8Max);
        c10::Float8_e4m3fn qb(sc);
        q[i] = *reinterpret_cast<const uint8_t*>(&qb);
      }
      lo = (uint32_t)fp8_lut_u16(sl, q[0]) |
           ((uint32_t)fp8_lut_u16(sl, q[1]) << 16);
      hi = (uint32_t)fp8_lut_u16(sl, q[2]) |
           ((uint32_t)fp8_lut_u16(sl, q[3]) << 16);
      // The witness is redundant across grid.x (every N block quantizes the
      // same A groups), so only grid column 0 writes it.
      if (xq_w != nullptr && arow && blockIdx.x == 0) {
        uint8_t* dst = xq_w + abase;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = q[i];
      }
    }
    if (xs_w != nullptr && arow && ajd == 0 && blockIdx.x == 0)
      xs_w[(int64_t)row_a * nkb + c] = y_s;
    As[slot][ar * kQkp + 2 * ajd] = lo;
    As[slot][ar * kQkp + 2 * ajd + 1] = hi;

    // ---- B: same staging as fp8_gemm_load_wide + fp8_gemm_store_wide ----
#pragma unroll
    for (int u = 0; u < B4; ++u) {
      const int idx = tid + u * NT;
      const int r = idx >> 5;
      const int jd = idx & 31;
      const bool ok = idx < BN * kQkw4 && n0 + r < N && (k0 + kQbk) <= K;
      const uint32_t vv =
          ok ? reinterpret_cast<const uint32_t*>(Wsrc + (int64_t)(n0 + r) * w_stride +
                                                k0)[jd]
             : 0u;
      uint32_t wlo, whi;
      fp8x4_to_f16x2x2_w(sl, vv, wlo, whi);
      if (idx < BN * kQkw4) {
        Bs[slot][r * kQkp + 2 * jd] = wlo;
        Bs[slot][r * kQkp + 2 * jd + 1] = whi;
      }
    }
  };

  // compute_wide ACCUMULATES into blk, so it must start at zero: an
  // uninitialized blk adds register garbage for the first group and makes the
  // whole tile nondeterministic (measured: inf on 768:5120, then a finite
  // value that matched the BK=128 reference on the next run).
  float blk[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
#pragma unroll
    for (int j = 0; j < TN; ++j) blk[i][j] = 0.0f;
  }
  auto consume = [&](int c, int slot) {
    fp8_gemm_compute_wide<kQbk, BM, BN, TM, TN>(tx, ty, As[slot], Bs[slot], blk);
    // Fold this group's scales; cpb == 1 because BK == block_k, so every chunk
    // is exactly one scale block.  `acc += blk * sa * w_s` -- the same order as
    // fp8_gemm_fold_block_scale, just with the 128-element group instead of a
    // block_k window.
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      const int row = ty + C_::MG * i;
      if (m0 + row >= M) continue;
      const float sa = sA[row][c];
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int col = n0 + tx + C_::NG * j;
        if (col >= N) continue;
        acc[i][j] += blk[i][j] * sa * w_s[(int64_t)(col / block_n) * nkb + c];
        blk[i][j] = 0.0f;
      }
    }
  };

  // Two-stage pipeline, identical to the unfused kernel modulo the fused A
  // staging (barrier after stage, consume then next stage).
  int c = 0;
  for (; c + 1 < NK; c += 2) {
    stage(c, 0, W, c * kQbk);
    __syncthreads();
    consume(c, 0);
    stage(c + 1, 1, W, (c + 1) * kQbk);
    __syncthreads();
    consume(c + 1, 1);
  }
  if (c < NK) {
    stage(c, 0, W, c * kQbk);
    __syncthreads();
    consume(c, 0);
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + C_::MG * i;
    if (row >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = n0 + tx + C_::NG * j;
      if (col >= N) continue;
      T o = static_cast<T>(acc[i][j]);
      if (bias != nullptr) o += static_cast<T>(bias[col]);
      C[(int64_t)row * N + col] = o;
    }
  }
}

}  // namespace

void set_gemv_arm_impl(int rows, int nt, int cpl, int chains, int pk) {
  GemvArmOverride& o = gemv_arm_override();
  o.rows = rows;
  o.nt = nt;
  o.cpl = cpl;
  o.chains = chains;
  o.pk = pk;
}
// Op entry (torch int64 args).
void set_gemv_arm(int64_t rows, int64_t nt, int64_t cpl, int64_t chains,
                  int64_t pk) {
  TORCH_CHECK(rows == -1 || (rows >= 1 && rows <= 64),
              "set_gemv_arm: rows in 1..64 (or -1)");
  TORCH_CHECK(nt == -1 || (nt >= 64 && nt <= 1024 && (nt % 64) == 0),
              "set_gemv_arm: nt in {64,128,...,1024} (or -1)");
  TORCH_CHECK(cpl == -1 || cpl == 1 || cpl == 2 || cpl == 4,
              "set_gemv_arm: cpl in {1,2,4} (or -1)");
  TORCH_CHECK(chains == -1 || chains == 1 || chains == 4,
              "set_gemv_arm: chains in {1,4} (or -1)");
  TORCH_CHECK(pk == -1 || pk == 0 || pk == 1,
              "set_gemv_arm: pk in {0,1} (or -1)");
  set_gemv_arm_impl((int)rows, (int)nt, (int)cpl, (int)chains, (int)pk);
}


// ---------------------------------------------------------------------------
// S40 B1: fp16 dense GEMV in the streaming geometry (the lm_head kernel).
// ---------------------------------------------------------------------------
// The in-service dense path (bf16_emu_gemv_dot2_kernel) is one block per
// output row, 64 threads striding the row in dwords: a 256 B request
// granularity, no W prefetch ring, and the A row re-read from global by
// every one of the 62080 blocks.  At the production lm_head shape
// ([62080, 5120] fp16, 635.7 MB/step) that is ~900 us (707 GB/s; trace and
// window harness agree, see s40-b0-verdict.md).  This kernel ports the fp8
// m1 streaming geometry to raw fp16 weights: one block per `rows` output
// rows, one warp per row, kStreamSlice = 1024-element K slices, A staged to
// LDS once per slice, W read as uint4 = 8 fp16 elements (a lane owns 2
// consecutive uint4 = 1 KiB/slice request granularity) and the same PF-deep
// W prefetch ring as Track A (PF = 4 under VLLM_DCU_FP8_GEMV_PF4, else 2).
// No LUT, no folded scales, no sl: dot2 on raw fp16 pairs.
//
// Numerics: the accumulation order (lane-chunk serial dot2 + wave shfl tree)
// differs from the dot2 kernel's (thread-strided loop + LDS tree), so the
// result is NOT bit-identical -- the gate is max|delta| <= 3e-4 vs the
// in-service output plus the S29 logprob board (s40-b0-verdict.md).
//
// Gate: routed by vllm/model_executor/layers/utils.py under
// VLLM_DCU_FP16_GEMV_STREAM=1 (default 0) for M == 1, N >= 2048,
// K % 128 == 0, fp16 operands; the wrapper TORCH_CHECKs the same geometry.
template <int PF, int RW, typename T>
__global__ void fp16_gemv_stream_m1_kernel(
    const uint8_t* __restrict__ a,      // [1, K] fp16
    const uint8_t* __restrict__ w,      // [N, K] fp16, row stride w_stride
    const T* __restrict__ bias,         // [N] | null
    T* __restrict__ out,                // [1, N]
    const int N, const int K, const int64_t w_stride, const int rows) {
  const int Kend = K;
  extern __shared__ __align__(16) uint32_t dyn[];
  __half* sA = reinterpret_cast<__half*>(dyn);  // [kStreamSlice] A slice

  constexpr int kSliceV8 = kStreamSlice / 8;  // fp16 uint4 per W row slice
  static_assert(kSliceV8 == 2 * 64,
                "two W uint4 per lane per slice: the lane map below relies "
                "on it");

  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;

  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);
  const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
  uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);

  float acc[RW];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) acc[rr] = 0.0f;

  // W pipeline: the uint4 pair a lane will dot in slice s is loaded PF
  // slices ahead into rotating registers (literal buffer subscript via the
  // peel-by-PF slice loop, same construction as the m1 kernel).  Lane owns
  // fp16 elements [s + 16*lane, s + 16*lane + 16) of the slice.
  uint4 pf[PF][RW][2];
#pragma unroll
  for (int pre = 0; pre < PF; ++pre) {
    const int sp = pre * kStreamSlice;
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
      uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
      if (row < N && sp + lane * 16 < Kend) {
        // fp16 row base in uint4 units: row * w_stride elements / 8.
        const int64_t base =
            (((int64_t)row * w_stride) >> 3) + (sp >> 3) + lane * 2;
        v0 = wv[base];
        if (sp + lane * 16 + 8 < Kend) v1 = wv[base + 1];
      }
      pf[pre][rr][0] = v0;
      pf[pre][rr][1] = v1;
    }
  }

  // One slice body: stage A[s0..], consume pf[B], refill pf[B] from REFILL.
#define VLLM_FP16_STREAM_M1_SLICE(S0, B, REFILL)                             \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int sl_el_ = min(kStreamSlice, Kend - s0_);                        \
    const int full_ = sl_el_ >> 3;                                           \
    for (int v = t; v < kSliceV8; v += nt) {                                 \
      uint4 val = make_uint4(0u, 0u, 0u, 0u);                                \
      if (v < full_) val = av[(s0_ >> 3) + v];                               \
      sv[v] = val;                                                           \
    }                                                                        \
    __syncthreads();                                                         \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row = n0 + warp + rr * nwarp;                                \
      const uint4 v0 = pf[B][rr][0];                                         \
      const uint4 v1 = pf[B][rr][1];                                         \
      uint4 r0 = make_uint4(0u, 0u, 0u, 0u);                                 \
      uint4 r1 = make_uint4(0u, 0u, 0u, 0u);                                 \
      const int s2_ = (REFILL);                                              \
      if (s2_ < Kend && row < N && s2_ + lane * 16 < Kend) {                 \
        const int64_t base =                                                 \
            (((int64_t)row * w_stride) >> 3) + (s2_ >> 3) + lane * 2;        \
        r0 = wv[base];                                                       \
        if (s2_ + lane * 16 + 8 < Kend) r1 = wv[base + 1];                   \
      }                                                                      \
      pf[B][rr][0] = r0;                                                     \
      pf[B][rr][1] = r1;                                                     \
      if (row < N && lane * 16 < sl_el_) {                                   \
        const uint4 a0 = sv[2 * lane];                                       \
        const uint4 a1 = sv[2 * lane + 1];                                   \
        float loc = 0.0f;                                                    \
        loc = dot2(v0.x, a0.x, loc);                                         \
        loc = dot2(v0.y, a0.y, loc);                                         \
        loc = dot2(v0.z, a0.z, loc);                                         \
        loc = dot2(v0.w, a0.w, loc);                                         \
        loc = dot2(v1.x, a1.x, loc);                                         \
        loc = dot2(v1.y, a1.y, loc);                                         \
        loc = dot2(v1.z, a1.z, loc);                                         \
        loc = dot2(v1.w, a1.w, loc);                                         \
        acc[rr] += loc;                                                      \
      }                                                                      \
    }                                                                        \
    __syncthreads();                                                         \
  } while (0)

  int s0 = 0;
  if (PF >= 4) {
    for (; s0 + 4 * kStreamSlice <= Kend; s0 += 4 * kStreamSlice) {
      VLLM_FP16_STREAM_M1_SLICE(s0, 0, s0 + 4 * kStreamSlice);
      VLLM_FP16_STREAM_M1_SLICE(s0 + kStreamSlice, 1, s0 + 5 * kStreamSlice);
      VLLM_FP16_STREAM_M1_SLICE(s0 + 2 * kStreamSlice, 2,
                                s0 + 6 * kStreamSlice);
      VLLM_FP16_STREAM_M1_SLICE(s0 + 3 * kStreamSlice, 3,
                                s0 + 7 * kStreamSlice);
    }
    if (s0 < Kend) {
      VLLM_FP16_STREAM_M1_SLICE(s0, 0, s0 + 4 * kStreamSlice);
      s0 += kStreamSlice;
      if (s0 < Kend) {
        VLLM_FP16_STREAM_M1_SLICE(s0, 1, s0 + 4 * kStreamSlice);
        s0 += kStreamSlice;
        if (s0 < Kend) {
          VLLM_FP16_STREAM_M1_SLICE(s0, 2, s0 + 4 * kStreamSlice);
          s0 += kStreamSlice;
          if (s0 < Kend) VLLM_FP16_STREAM_M1_SLICE(s0, 3, s0 + 4 * kStreamSlice);
        }
      }
    }
  } else {
    for (; s0 + 2 * kStreamSlice <= Kend; s0 += 2 * kStreamSlice) {
      VLLM_FP16_STREAM_M1_SLICE(s0, 0, s0 + 2 * kStreamSlice);
      VLLM_FP16_STREAM_M1_SLICE(s0 + kStreamSlice, 1, s0 + 3 * kStreamSlice);
    }
    if (s0 < Kend) {
      VLLM_FP16_STREAM_M1_SLICE(s0, 0, s0 + 2 * kStreamSlice);
      s0 += kStreamSlice;
      if (s0 < Kend) VLLM_FP16_STREAM_M1_SLICE(s0, 1, s0 + 2 * kStreamSlice);
    }
  }
#undef VLLM_FP16_STREAM_M1_SLICE

#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
    float v = acc[rr];
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
    if (lane == 0) {
      T o = static_cast<T>(v);
      if (bias != nullptr) o += static_cast<T>(bias[row]);
      out[row] = o;
    }
  }
}

template <int PF, typename T>
void launch_fp16_gemv_stream_m1(int N, int K, int64_t w_stride, int rows,
                                int nt, const uint8_t* A, const uint8_t* W,
                                const T* bias, T* C, hipStream_t stream) {
  // One A slice (fp16); no LUT, no scales.  Geometry is fixed by the
  // wrapper's TORCH_CHECKs: rows = 4, nt = 256 -> one warp per row, RW = 1.
  const size_t smem = (size_t)kStreamSlice * sizeof(__half);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
 hipLaunchKernelGGL(( fp16_gemv_stream_m1_kernel<PF, 1, T>)
      , dim3(grid), dim3(block), smem, stream, A, W, bias, C, N, K, w_stride, rows);
}

// S103 WP-D: the lm_head GEMV for 2 <= M <= kMsMax.  M = 1 already reads the
// 1.27 GB fp16 head once (fp16_gemv_stream_m1, ~793 GB/s); at M >= 2 the old
// routing paid for the same weights about three times per step (a couple of
// M = 1 GEMV passes plus rocBLAS).  This kernel reads a weight row exactly
// once for all M tokens of the step: the row's slice is dotted against every
// staged A row before the register is refilled, so the extra work per token is
// the A side (LDS, one uint4 pair per (row, token)), not DRAM traffic.
template <int PF, int RW, int MS, typename T>
__global__ void fp16_gemv_stream_mn_kernel(
    const uint8_t* __restrict__ a,      // [MS, K] fp16
    const uint8_t* __restrict__ w,      // [N, K] fp16, row stride w_stride
    const T* __restrict__ bias,         // [N] | null
    T* __restrict__ out,                // [MS, N]
    const int M, const int N, const int K, const int64_t w_stride,
    const int rows) {
  const int Kend = K;
  extern __shared__ __align__(16) uint32_t dyn[];
  __half* sA = reinterpret_cast<__half*>(dyn);  // [MS][kStreamSlice] fp16

  constexpr int kSliceV8 = kStreamSlice / 8;  // fp16 uint4 per row slice
  static_assert(kSliceV8 == 2 * 64,
                "two W uint4 per lane per slice: the lane map below relies "
                "on it");

  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;

  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);
  const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
  uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);

  float acc[RW][MS];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
#pragma unroll
    for (int m = 0; m < MS; ++m) acc[rr][m] = 0.0f;
  }

  // Same W pipeline as the m1 kernel: the uint4 pair a lane will dot in slice
  // s is loaded PF slices ahead (literal buffer subscript via the peel).
  uint4 pf[PF][RW][2];
#pragma unroll
  for (int pre = 0; pre < PF; ++pre) {
    const int sp = pre * kStreamSlice;
#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
      const int row = n0 + warp + rr * nwarp;
      uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
      if (row < N && sp + lane * 16 < Kend) {
        const int64_t base =
            (((int64_t)row * w_stride) >> 3) + (sp >> 3) + lane * 2;
        v0 = wv[base];
        if (sp + lane * 16 + 8 < Kend) v1 = wv[base + 1];
      }
      pf[pre][rr][0] = v0;
      pf[pre][rr][1] = v1;
    }
  }

  // One slice body: stage A[m][s0..] for all M rows, consume pf[B], refill
  // pf[B] from REFILL, and dot this lane's W chunk against every A row.
#define VLLM_FP16_STREAM_MN_SLICE(S0, B, REFILL)                             \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int sl_el_ = min(kStreamSlice, Kend - s0_);                        \
    const int full_ = sl_el_ >> 3;                                           \
    for (int v = t; v < MS * kSliceV8; v += nt) {                            \
      const int m = v / kSliceV8;                                            \
      const int u = v - m * kSliceV8;                                        \
      uint4 val = make_uint4(0u, 0u, 0u, 0u);                                \
      if (m < M && u < full_)                                                \
        val = av[(int64_t)m * (K >> 3) + (s0_ >> 3) + u];                     \
      sv[m * kSliceV8 + u] = val;                                            \
    }                                                                        \
    __syncthreads();                                                         \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row = n0 + warp + rr * nwarp;                                \
      const uint4 v0 = pf[B][rr][0];                                         \
      const uint4 v1 = pf[B][rr][1];                                         \
      uint4 r0 = make_uint4(0u, 0u, 0u, 0u);                                 \
      uint4 r1 = make_uint4(0u, 0u, 0u, 0u);                                 \
      const int s2_ = (REFILL);                                              \
      if (s2_ < Kend && row < N && s2_ + lane * 16 < Kend) {                 \
        const int64_t base =                                                 \
            (((int64_t)row * w_stride) >> 3) + (s2_ >> 3) + lane * 2;        \
        r0 = wv[base];                                                       \
        if (s2_ + lane * 16 + 8 < Kend) r1 = wv[base + 1];                   \
      }                                                                      \
      pf[B][rr][0] = r0;                                                     \
      pf[B][rr][1] = r1;                                                     \
      if (row < N && lane * 16 < sl_el_) {                                   \
        _Pragma("unroll")                                                    \
        for (int m = 0; m < MS; ++m) {                                       \
          if (m < M) {                                                       \
            const uint4* __restrict__ ap =                                   \
                reinterpret_cast<const uint4*>(sA + m * kStreamSlice);       \
            const uint4 a0 = ap[2 * lane];                                   \
            const uint4 a1 = ap[2 * lane + 1];                               \
            float loc = 0.0f;                                                \
            loc = dot2(v0.x, a0.x, loc);                                     \
            loc = dot2(v0.y, a0.y, loc);                                     \
            loc = dot2(v0.z, a0.z, loc);                                     \
            loc = dot2(v0.w, a0.w, loc);                                     \
            loc = dot2(v1.x, a1.x, loc);                                     \
            loc = dot2(v1.y, a1.y, loc);                                     \
            loc = dot2(v1.z, a1.z, loc);                                     \
            loc = dot2(v1.w, a1.w, loc);                                     \
            acc[rr][m] += loc;                                               \
          }                                                                  \
        }                                                                    \
      }                                                                      \
    }                                                                        \
    __syncthreads();                                                         \
  } while (0)

  int s0 = 0;
  for (; s0 + PF * kStreamSlice <= Kend; s0 += PF * kStreamSlice) {
    VLLM_FP16_STREAM_MN_SLICE(s0, 0, s0 + PF * kStreamSlice);
    VLLM_FP16_STREAM_MN_SLICE(s0 + kStreamSlice, 1,
                              s0 + (PF + 1) * kStreamSlice);
    if (PF >= 4) {
      VLLM_FP16_STREAM_MN_SLICE(s0 + 2 * kStreamSlice, 2,
                                s0 + (PF + 2) * kStreamSlice);
      VLLM_FP16_STREAM_MN_SLICE(s0 + 3 * kStreamSlice, 3,
                                s0 + (PF + 3) * kStreamSlice);
    }
  }
  if (s0 < Kend) {
    VLLM_FP16_STREAM_MN_SLICE(s0, 0, s0 + PF * kStreamSlice);
    s0 += kStreamSlice;
    if (s0 < Kend) {
      VLLM_FP16_STREAM_MN_SLICE(s0, 1, s0 + PF * kStreamSlice);
      s0 += kStreamSlice;
      if (s0 < Kend && PF >= 4) {
        VLLM_FP16_STREAM_MN_SLICE(s0, 2, s0 + PF * kStreamSlice);
        s0 += kStreamSlice;
        if (s0 < Kend) VLLM_FP16_STREAM_MN_SLICE(s0, 3, s0 + PF * kStreamSlice);
      }
    }
  }
#undef VLLM_FP16_STREAM_MN_SLICE

#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m >= M) continue;
      float v = acc[rr][m];
#pragma unroll
      for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
      if (lane == 0) {
        T o = static_cast<T>(v);
        if (bias != nullptr) o += static_cast<T>(bias[row]);
        out[(int64_t)m * N + row] = o;
      }
    }
  }
}

template <int PF, int MS, typename T>
void launch_fp16_gemv_stream_mn(int M, int N, int K, int64_t w_stride,
                                int rows, int nt, const uint8_t* A,
                                const uint8_t* W, const T* bias, T* C,
                                hipStream_t stream) {
  // MS A rows (fp16); no LUT, no scales.
  const size_t smem = (size_t)MS * kStreamSlice * sizeof(__half);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
   fp16_gemv_stream_mn_kernel<PF, 1, MS, T><<<grid, block, smem, stream>>>(
      A, W, bias, C, M, N, K, w_stride, rows);
}

torch::Tensor fp16_gemv_stream_m1(torch::Tensor x, torch::Tensor w,
                                  std::optional<torch::Tensor> bias,
                                  int64_t nthreads) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "fp16_gemv_stream_m1: x/w on GPU");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2,
              "fp16_gemv_stream_m1: x and w must be 2-D, got ", x.dim(),
              " and ", w.dim());
  TORCH_CHECK(x.device() == w.device(),
              "fp16_gemv_stream_m1: x and w must be on the same device");
  TORCH_CHECK(x.scalar_type() == at::kHalf && w.scalar_type() == at::kHalf,
              "fp16_gemv_stream_m1: fp16 operands only, got x ",
              x.scalar_type(), " w ", w.scalar_type());
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(),
              "fp16_gemv_stream_m1: x/w must be contiguous");
  // S113 WP-5.2: the kernel stages A and W with uint4 (16 B) loads, so both
  // base pointers must be 16 B aligned. Every real caller gets that for free
  // (256 B-aligned allocations, offset-0 views); the gate exists so a future
  // sliced view fails loudly instead of faulting.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "fp16_gemv_stream_m1: x/w must be 16-byte aligned");
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(w.size(1) == K, "fp16_gemv_stream_m1: K mismatch");
  TORCH_CHECK(M == 1, "fp16_gemv_stream_m1: M must be 1, got ", M);
  TORCH_CHECK(N >= 2048, "fp16_gemv_stream_m1: N must be >= 2048, got ", N);
  TORCH_CHECK(K % 128 == 0, "fp16_gemv_stream_m1: K must be a multiple of "
                            "128, got ",
              K);
  TORCH_CHECK(nthreads == 256, "fp16_gemv_stream_m1: nthreads must be 256 "
                               "(rows=4, RW=1), got ",
              nthreads);
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->numel() == N &&
                    bias->scalar_type() == x.scalar_type(),
                "fp16_gemv_stream_m1: bias must be a contiguous GPU tensor of "
                "N fp16 elements");
  }

  const c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty({M, N}, x.options());
  const int rows = 4;
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const __half* bh = (bias.has_value() && bias->defined())
                         ? reinterpret_cast<const __half*>(bias->data_ptr())
                         : nullptr;
  if (gemv_pf4_enabled()) {
    launch_fp16_gemv_stream_m1<4, at::Half>(
        (int)N, (int)K, K, rows, (int)nthreads,
        reinterpret_cast<const uint8_t*>(x.data_ptr()),
        reinterpret_cast<const uint8_t*>(w.data_ptr()),
        reinterpret_cast<const at::Half*>(bh),
        reinterpret_cast<at::Half*>(out.data_ptr()), stream);
  } else {
    launch_fp16_gemv_stream_m1<2, at::Half>(
        (int)N, (int)K, K, rows, (int)nthreads,
        reinterpret_cast<const uint8_t*>(x.data_ptr()),
        reinterpret_cast<const uint8_t*>(w.data_ptr()),
        reinterpret_cast<const at::Half*>(bh),
        reinterpret_cast<at::Half*>(out.data_ptr()), stream);
  }
  return out;
}

// S103 WP-D: M <= kMsMax lm_head GEMV (one weight pass for the whole step).
torch::Tensor fp16_gemv_stream_mn(torch::Tensor x, torch::Tensor w,
                                  std::optional<torch::Tensor> bias,
                                  int64_t nthreads) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "fp16_gemv_stream_mn: x/w on GPU");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2,
              "fp16_gemv_stream_mn: x and w must be 2-D");
  TORCH_CHECK(x.device() == w.device(),
              "fp16_gemv_stream_mn: x and w must be on the same device");
  TORCH_CHECK(x.scalar_type() == at::kHalf && w.scalar_type() == at::kHalf,
              "fp16_gemv_stream_mn: fp16 operands only");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(),
              "fp16_gemv_stream_mn: x/w must be contiguous");
  // S113 WP-5.2: the kernel stages A and W with uint4 (16 B) loads, so both
  // base pointers must be 16 B aligned. Every real caller gets that for free
  // (256 B-aligned allocations, offset-0 views); the gate exists so a future
  // sliced view fails loudly instead of faulting.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "fp16_gemv_stream_mn: x/w must be 16-byte aligned");
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(w.size(1) == K, "fp16_gemv_stream_mn: K mismatch");
  TORCH_CHECK(M >= 1 && M <= kMsMax, "fp16_gemv_stream_mn: M must be 1..",
              (int)kMsMax, ", got ", M);
  TORCH_CHECK(N >= 2048, "fp16_gemv_stream_mn: N must be >= 2048, got ", N);
  TORCH_CHECK(K % 128 == 0,
              "fp16_gemv_stream_mn: K must be a multiple of 128, got ", K);
  TORCH_CHECK(nthreads == 256, "fp16_gemv_stream_mn: nthreads must be 256");
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->numel() == N &&
                    bias->scalar_type() == x.scalar_type(),
                "fp16_gemv_stream_mn: bad bias tensor");
  }

  const c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty({M, N}, x.options());
  const int rows = 4;
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const __half* bh = (bias.has_value() && bias->defined())
                         ? reinterpret_cast<const __half*>(bias->data_ptr())
                         : nullptr;
  const uint8_t* A = reinterpret_cast<const uint8_t*>(x.data_ptr());
  const uint8_t* W = reinterpret_cast<const uint8_t*>(w.data_ptr());
  at::Half* C = reinterpret_cast<at::Half*>(out.data_ptr());

#define S103_FP16_MN_MS(MSv)                                                 \
  launch_fp16_gemv_stream_mn<2, MSv, at::Half>(                              \
      (int)M, (int)N, (int)K, K, rows, (int)nthreads, A, W,                  \
      reinterpret_cast<const at::Half*>(bh), C, stream)
  if (M <= 2) {
    S103_FP16_MN_MS(2);
  } else if (M <= 4) {
    S103_FP16_MN_MS(4);
  } else {
    S103_FP16_MN_MS(kMsMax);
  }
#undef S103_FP16_MN_MS
  return out;
}

torch::Tensor fp16_gemv_stream_mn_meta(torch::Tensor x, torch::Tensor w,
                                       std::optional<torch::Tensor> bias,
                                       int64_t nthreads) {
  return at::empty({x.size(0), w.size(0)}, x.options());
}

torch::Tensor fp16_gemv_stream_m1_meta(torch::Tensor x, torch::Tensor w,
                                       std::optional<torch::Tensor> bias,
                                       int64_t nthreads) {
  return x.new_empty({x.size(0), w.size(0)});
}

torch::Tensor fp8_emu_gemv(torch::Tensor a, torch::Tensor w, torch::Tensor a_s,
                           torch::Tensor w_s, torch::Tensor lut,
                           std::optional<torch::Tensor> bias,
                           at::ScalarType out_dtype, int64_t nthreads) {
  // Check the rank before indexing: `a.size(1)` on a 1-D tensor would raise an
  // ATen IndexError instead of a readable message.
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2,
              "fp8_emu: a and w must be 2-D, got ", a.dim(), " and ", w.dim());
  const int64_t M = a.size(0), K = a.size(1), N = w.size(0);
  TORCH_CHECK(K % 4 == 0, "fp8_emu: K must be a multiple of 4, got ", K);
  TORCH_CHECK(K >= 4, "fp8_emu: K must be >= 4, got ", K);
  TORCH_CHECK(M >= 1 && M <= kMsMax, "fp8_emu: M must be in [1,", kMsMax,
              "] for the GEMV path, got ", M);
  TORCH_CHECK(nthreads > 0 && nthreads <= kNtMax &&
                  (nthreads & (nthreads - 1)) == 0,
              "fp8_emu: nthreads must be a power of two <= ", kNtMax);

  const c10::cuda::CUDAGuard guard(a.device());
  auto out = at::empty({M, N}, a_s.options().dtype(out_dtype));
  run(a, w, a_s, w_s, lut, bias, out, /*gemv=*/true, (int)nthreads, 0);
  return out;
}

torch::Tensor fp8_emu_gemm(torch::Tensor a, torch::Tensor w, torch::Tensor a_s,
                           torch::Tensor w_s, torch::Tensor lut,
                           std::optional<torch::Tensor> bias,
                           at::ScalarType out_dtype, int64_t cfg) {
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2,
              "fp8_emu: a and w must be 2-D, got ", a.dim(), " and ", w.dim());
  const int64_t M = a.size(0), K = a.size(1), N = w.size(0);
  TORCH_CHECK(K % 4 == 0 && K >= 4,
              "fp8_emu: K must be a positive multiple of 4, got ", K);
  TORCH_CHECK(M >= 1, "fp8_emu: M must be >= 1");
  TORCH_CHECK(cfg >= 0 && cfg <= 4, "fp8_emu: cfg must be 0..4, got ", cfg);

  const c10::cuda::CUDAGuard guard(a.device());
  auto out = at::empty({M, N}, a_s.options().dtype(out_dtype));
  int c = (int)cfg;
  if (c == 0) c = (M <= 32) ? 1 : 2;  // tuned: 32x64 for shallow M, else 64x64
  run(a, w, a_s, w_s, lut, bias, out, /*gemv=*/false, 0, c);
  return out;
}

torch::Tensor fp8_emu_gemv_meta(torch::Tensor a, torch::Tensor w,
                                torch::Tensor a_s, torch::Tensor w_s,
                                torch::Tensor lut,
                                std::optional<torch::Tensor> bias,
                                at::ScalarType out_dtype, int64_t nthreads) {
  return a.new_empty({a.size(0), w.size(0)},
                     a_s.options().dtype(out_dtype));
}

torch::Tensor fp8_emu_gemm_meta(torch::Tensor a, torch::Tensor w,
                                torch::Tensor a_s, torch::Tensor w_s,
                                torch::Tensor lut,
                                std::optional<torch::Tensor> bias,
                                at::ScalarType out_dtype, int64_t cfg) {
  return a.new_empty({a.size(0), w.size(0)},
                     a_s.options().dtype(out_dtype));
}

torch::Tensor fp8_emu_gemv_block(torch::Tensor a, torch::Tensor w,
                                 torch::Tensor a_s, torch::Tensor w_s,
                                 torch::Tensor lut,
                                 std::optional<torch::Tensor> bias,
                                 at::ScalarType out_dtype, int64_t nthreads,
                                 int64_t block_n, int64_t block_k) {
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2,
              "fp8_emu_block: a and w must be 2-D, got ", a.dim(), " and ",
              w.dim());
  const int64_t M = a.size(0), K = a.size(1), N = w.size(0);
  TORCH_CHECK(K % 4 == 0 && K >= 4,
              "fp8_emu_block: K must be a positive multiple of 4, got ", K);
  TORCH_CHECK(M >= 1 && M <= kMsMax, "fp8_emu_block: M must be in [1,",
              kMsMax, "] for the GEMV path, got ", M);
  TORCH_CHECK(nthreads > 0 && nthreads <= kNtMax &&
                  (nthreads & (nthreads - 1)) == 0,
              "fp8_emu_block: nthreads must be a power of two <= ", kNtMax);
  TORCH_CHECK(block_k > 0 && block_k % 4 == 0 && K % block_k == 0,
              "fp8_emu_block: block_k must divide K and be a multiple of 4");

  const c10::cuda::CUDAGuard guard(a.device());
  auto out = at::empty({M, N}, a_s.options().dtype(out_dtype));
  run_block(a, w, a_s, w_s, lut, bias, out, /*gemv=*/true, (int)nthreads, 0,
            block_n, block_k);
  return out;
}

torch::Tensor fp8_emu_gemm_block(torch::Tensor a, torch::Tensor w,
                                 torch::Tensor a_s, torch::Tensor w_s,
                                 torch::Tensor lut,
                                 std::optional<torch::Tensor> bias,
                                 at::ScalarType out_dtype, int64_t cfg,
                                 int64_t block_n, int64_t block_k) {
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2,
              "fp8_emu_block: a and w must be 2-D, got ", a.dim(), " and ",
              w.dim());
  const int64_t M = a.size(0), K = a.size(1), N = w.size(0);
  TORCH_CHECK(K % 4 == 0 && K >= 4,
              "fp8_emu_block: K must be a positive multiple of 4, got ", K);
  TORCH_CHECK(M >= 1, "fp8_emu_block: M must be >= 1");
  TORCH_CHECK(cfg >= 0 && cfg <= 40, "fp8_emu_block: cfg must be 0..40, got ",
              cfg);

  const c10::cuda::CUDAGuard guard(a.device());
  auto out = at::empty({M, N}, a_s.options().dtype(out_dtype));
  int c = (int)cfg;
  // cfg 0 auto rule, from the perf1 s1 sweep (K=5120, M=1..129):
  //   * cfg 5, 32x64 TM2TN4 at 256 threads, is the best tile for every M
  //     measured up to N=5120 (e.g. N=1280: 245 us vs 343 us for the old
  //     cfg 1 at M=1, and 248 us vs 418 us at M=16);
  //   * cfg 10, the same tile with a 4-blocks/CU VGPR cap, wins once the grid
  //     is wide (N=8704: 414 vs 532 us at M=1, 1541 vs 1976 us at M=129) or
  //     once deep M makes the narrow-tile grid tall (N=4352: M=64 462 vs
  //     592 us, M=129 828 vs 1014 us).
  // Crossovers are interpolated between the measured 5120 and 8704 points and
  // the measured 3584 all-M point; an explicit cfg (1..10) still overrides.
  if (c == 0) {
    if (M <= kMsMax && (block_k % kFBk) == 0) {
      // Decode/spec-verify batch.  Route it through the same policy the gemv
      // entry uses so `VLLM_DCU_FP8_DECODE_CFG` (and its default = the rule
      // below) is honoured on this entry too: previously the knob was only
      // consulted by `fp8_emu_gemv_block`, so reaching the exact-M tiles from
      // the production `M > VLLM_DCU_FP8_GEMV_MAX_M` dispatch required setting
      // `VLLM_DCU_FP8_GEMV_MAX_M=8` as well, which also re-routed M <= 4
      // (tools/dcu/s20_kernel_NOTES.md S20 6.4).
      c = decode_gemm_cfg(N);
    } else if (N >= 6144) {
      c = 10;
    } else if (M > 32 && N >= 4096) {
      c = 10;
    } else {
      c = 5;
    }
  }
  run_block(a, w, a_s, w_s, lut, bias, out, /*gemv=*/false, 0, c, block_n,
            block_k);
  return out;
}

torch::Tensor fp8_emu_gemv_block_meta(torch::Tensor a, torch::Tensor w,
                                      torch::Tensor a_s, torch::Tensor w_s,
                                      torch::Tensor lut,
                                      std::optional<torch::Tensor> bias,
                                      at::ScalarType out_dtype, int64_t nthreads,
                                      int64_t block_n, int64_t block_k) {
  return a.new_empty({a.size(0), w.size(0)}, a_s.options().dtype(out_dtype));
}

torch::Tensor fp8_emu_gemm_block_meta(torch::Tensor a, torch::Tensor w,
                                      torch::Tensor a_s, torch::Tensor w_s,
                                      torch::Tensor lut,
                                      std::optional<torch::Tensor> bias,
                                      at::ScalarType out_dtype, int64_t cfg,
                                      int64_t block_n, int64_t block_k) {
  return a.new_empty({a.size(0), w.size(0)}, a_s.options().dtype(out_dtype));
}

// ---------------------------------------------------------------------------
// S23 / O5 host side: fused activation quant + block-scaled GEMM
// ---------------------------------------------------------------------------
namespace {

// `cfg` for the fused entry.  Python passes `_prefill_cfg(M, N)`, which is 0
// unless VLLM_DCU_FP8_PREFILL_CFG is set; 0 on the decode range resolves to
// VLLM_DCU_FP8_DECODE_CFG so the fallback routes track the unfused dispatch.
// The primary fused tile has a fixed geometry (BM=8, BN=64) and ignores this
// value -- only the stream/GEMM fallbacks consult it, so
// VLLM_DCU_FP8_DECODE_CFG does not retile the fused hot path.
int fused_decode_cfg(int M, int N, int64_t cfg) {
  if (cfg != 0) return (int)cfg;
  return (M <= kMsMax) ? decode_gemm_cfg(N) : 0;
}

// Standalone quantizer launch (stream fallback and the prefill range).
template <typename TA>
void launch_quant_a(const TA* a, uint8_t* xq, float* xs, int64_t ngroups,
                    float eps, hipStream_t stream) {
  const int threads = 128;  // 4 warps = 4 groups per block
  const unsigned blocks = (unsigned)((ngroups + 3) / 4);
  fp8_emu_quant_a_kernel<TA><<<blocks, threads, 0, stream>>>(a, xq, xs, ngroups,
                                                             eps);
}

template <typename T, typename TA>
void dispatch_block_quant(int M, int N, int K, int64_t w_stride,
                          const torch::Tensor& w_s_t, int nkb, int block_n,
                          int block_k, int cfg, int s_mode, int s_rows,
                          int s_nt, float eps, const TA* A, const uint8_t* W,
                          const float* w_s, const __half* lut, const T* bias,
                          T* C, torch::Tensor* xq_w, torch::Tensor* xs_w,
                          hipStream_t stream) {
  const bool use_stream = s_mode != 0;
  // The fused tile keeps the per-group scales in static LDS
  // (`sA[BM][kQMaxNkb]`), so it only applies when K/block_k fits that budget;
  // a longer K (or a stream route) takes the standalone quantizer below.
  // `block_k == kQGroup` is guaranteed by `run_block_quant`'s entry check, so
  // the standalone quantizer (which hard-codes 128-element groups) can never
  // see a mismatched group size.
  const bool fused_tile = !use_stream && M <= kMsMax && block_k == kQGroup &&
                          nkb <= kQMaxNkb;

  if (fused_tile) {
    // Single launch; `out` is the only allocation unless `_quant_x` asked for
    // the witness, which the kernel itself emits from grid column 0 -- the
    // exact quantization the GEMM consumed.
    at::Tensor xq, xs;
    uint8_t* xq_p = nullptr;
    float* xs_p = nullptr;
    if (xq_w != nullptr) {
      *xq_w = at::empty({(int64_t)M, (int64_t)K},
                        w_s_t.options().dtype(at::kByte));
      *xs_w = at::empty({(int64_t)M, nkb}, w_s_t.options());
      xq_p = reinterpret_cast<uint8_t*>(xq_w->data_ptr());
      xs_p = reinterpret_cast<float*>(xs_w->data_ptr());
    }
    constexpr int BM = 8, BN = 64, TM = 1, TN = 2;
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dim3 block((BM / TM) * (BN / TN));
    fp8_emu_gemm_block_q_kernel<BM, BN, TM, TN, T, TA>
        <<<grid, block, 0, stream>>>(A, W, w_stride, w_s, nkb, block_n, lut,
                                     bias, C, M, N, K, eps, xq_p, xs_p);
    return;
  }

  // Fallback (stream decode, prefill range, or K/block_k > kQMaxNkb): one
  // quantizer launch into freshly allocated buffers (never reused across
  // layers, which would alias under CUDA graphs / concurrent requests), then
  // the existing unfused kernels.
  at::Tensor xq, xs;
  uint8_t* xq_p = nullptr;
  float* xs_p = nullptr;
  const int64_t ngroups = (int64_t)M * nkb;
  if (xq_w != nullptr) {
    *xq_w = at::empty({(int64_t)M, (int64_t)K},
                      w_s_t.options().dtype(at::kByte));
    *xs_w = at::empty({(int64_t)M, nkb}, w_s_t.options());
    xq_p = reinterpret_cast<uint8_t*>(xq_w->data_ptr());
    xs_p = reinterpret_cast<float*>(xs_w->data_ptr());
  } else {
    xq = at::empty({(int64_t)M, (int64_t)K}, w_s_t.options().dtype(at::kByte));
    xs = at::empty({(int64_t)M, nkb}, w_s_t.options());
    xq_p = reinterpret_cast<uint8_t*>(xq.data_ptr());
    xs_p = reinterpret_cast<float*>(xs.data_ptr());
  }
  launch_quant_a<TA>(A, xq_p, xs_p, ngroups, eps, stream);

  const uint8_t* aq = xq_p;
  const float* aq_s = xs_p;
  if (use_stream) {
    if (s_mode == 2) {
      dispatch_gemv_stream2<T>(M, N, K, w_stride, s_rows, s_nt, nkb, block_n,
                               (int)(block_k / kStreamChunk), false, aq, W,
                               aq_s, w_s, lut, bias, C, stream);
    } else {
      dispatch_gemv_stream<T>(M, N, K, w_stride, s_rows, s_nt, nkb, block_n,
                              (int)(block_k / kStreamChunk), false, aq, W,
                              aq_s, w_s, lut, bias, C, stream);
    }
    return;
  }
  // Prefill range (M > kMsMax) or GEMM fallback on the decode range (large
  // K/block_k): quant launch + the existing tiled dispatch.
  dispatch_gemm_block_cfg<T>(cfg, M, N, K, w_stride, nkb, (int)(block_k / kFBk),
                             block_n, aq, W, aq_s, w_s, lut, bias, C, stream);
}

void run_block_quant(const torch::Tensor& a, const torch::Tensor& w,
                     const torch::Tensor& w_s, const torch::Tensor& lut,
                     const std::optional<torch::Tensor>& bias,
                     torch::Tensor& out, int64_t cfg,
                     int64_t block_n, int64_t block_k, double eps,
                     torch::Tensor* xq_w, torch::Tensor* xs_w) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda() && w_s.is_cuda() && lut.is_cuda(),
              "fp8_emu_block_quant: all tensors must be on the GPU");
  check_same_device("fp8_emu_block_quant", {&a, &w, &w_s, &lut}, bias);
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2,
              "fp8_emu_block_quant: a and w must be 2-D, got ", a.dim(),
              " and ", w.dim());
  // Explicit dtype (not element_size): an int16 activation would otherwise be
  // reinterpreted as bf16 below.
  TORCH_CHECK(a.scalar_type() == at::kHalf || a.scalar_type() == at::kBFloat16,
              "fp8_emu_block_quant: `a` is the *unquantized* activation and must "
              "be float16 or bfloat16, got ",
              a.scalar_type());
  TORCH_CHECK(w.element_size() == 1 && w.scalar_type() == at::kFloat8_e4m3fn,
              "fp8_emu_block_quant: `w` must be fp8 e4m3");
  TORCH_CHECK(a.is_contiguous() && w.stride(1) == 1 && w.stride(0) > 0 &&
                  lut.is_contiguous() && w_s.is_contiguous(),
              "fp8_emu_block_quant: a/lut/w_s contiguous, w K-contiguous");
  TORCH_CHECK(lut.scalar_type() == at::kHalf && lut.numel() == 256,
              "fp8_emu_block_quant: lut must be a 256-element fp16 tensor");
  TORCH_CHECK(w_s.scalar_type() == at::kFloat && w_s.dim() == 2,
              "fp8_emu_block_quant: w_s must be a 2-D fp32 block-scale matrix");
  const int M = (int)a.size(0), N = (int)w.size(0), K = (int)a.size(1);
  TORCH_CHECK((int)w.size(1) == K, "fp8_emu_block_quant: K mismatch");
  TORCH_CHECK(block_k > 0 && K % block_k == 0,
              "fp8_emu_block_quant: block_k must divide K");
  const int nkb = (int)(K / block_k);
  const int64_t w_stride = w.stride(0);
  TORCH_CHECK((w_stride % 4) == 0,
              "fp8_emu_block_quant: w row stride must be a multiple of 4");
  TORCH_CHECK(w_s.size(0) == (N + block_n - 1) / block_n &&
                  w_s.size(1) == nkb,
              "fp8_emu_block_quant: w_s must be [cdiv(N,block_n), cdiv(K,block_k)]");
  // The whole fused entry quantizes in fixed 128-element groups, so a
  // different block_k cannot be served correctly (mismatched scale layout or,
  // for block_k > 128, an out-of-bounds scale write).
  TORCH_CHECK(block_k == kQGroup,
              "fp8_emu_block_quant: block_k must be ", kQGroup, ", got ",
              block_k);
  const void* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->numel() == w.size(0) &&
                    bias->scalar_type() == out.scalar_type(),
                "fp8_emu_block_quant: bad bias");
    bias_ptr = bias->data_ptr();
  }

  const __half* lut_p = reinterpret_cast<const __half*>(lut.data_ptr());
  const uint8_t* W = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const float* w_s_p = reinterpret_cast<const float*>(w_s.data_ptr());
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const int c = fused_decode_cfg(M, N, cfg);

  int s_rows = 0, s_nt = 0;
  const int s_mode =
      stream_block_select(M, N, K, w_stride, nkb, (int)block_n, (int)block_k,
                          stream_block_mode(), s_rows, s_nt);

#define VLLM_FP8_EMU_BLOCK_QUANT(T, AT)                                      \
  do {                                                                       \
    if (a.scalar_type() == at::kHalf) {                                       \
      dispatch_block_quant<T, at::Half>(                                     \
          M, N, K, w_stride, w_s, nkb, (int)block_n, (int)block_k, c,         \
          s_mode, s_rows, s_nt, (float)eps,                                  \
          reinterpret_cast<const at::Half*>(a.data_ptr()), W, w_s_p, lut_p,   \
          reinterpret_cast<const AT*>(bias_ptr),                             \
          reinterpret_cast<AT*>(out.data_ptr()), xq_w, xs_w, stream);        \
    } else {                                                                 \
      dispatch_block_quant<T, at::BFloat16>(                                 \
          M, N, K, w_stride, w_s, nkb, (int)block_n, (int)block_k, c,         \
          s_mode, s_rows, s_nt, (float)eps,                                  \
          reinterpret_cast<const at::BFloat16*>(a.data_ptr()), W, w_s_p,      \
          lut_p, reinterpret_cast<const AT*>(bias_ptr),                      \
          reinterpret_cast<AT*>(out.data_ptr()), xq_w, xs_w, stream);        \
    }                                                                        \
  } while (0)
  switch (out.scalar_type()) {
    case at::kBFloat16:
      VLLM_FP8_EMU_BLOCK_QUANT(at::BFloat16, at::BFloat16);
      break;
    case at::kHalf:
      VLLM_FP8_EMU_BLOCK_QUANT(at::Half, at::Half);
      break;
    default:
      VLLM_FP8_EMU_BLOCK_QUANT(float, float);
      break;
  }
#undef VLLM_FP8_EMU_BLOCK_QUANT
}

}  // namespace

torch::Tensor fp8_emu_gemm_block_quant(
    torch::Tensor a, torch::Tensor w, torch::Tensor w_s, torch::Tensor lut,
    std::optional<torch::Tensor> bias, at::ScalarType out_dtype,
    int64_t /*nthreads*/, int64_t cfg, int64_t block_n, int64_t block_k,
    double eps) {
  const c10::cuda::CUDAGuard guard(a.device());
  auto out = at::empty({a.size(0), w.size(0)}, w_s.options().dtype(out_dtype));
  run_block_quant(a, w, w_s, lut, bias, out, cfg, block_n, block_k, eps,
                  nullptr, nullptr);
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fp8_emu_gemm_block_quant_x(torch::Tensor a, torch::Tensor w, torch::Tensor w_s,
                           torch::Tensor lut, std::optional<torch::Tensor> bias,
                           at::ScalarType out_dtype, int64_t /*nthreads*/,
                           int64_t cfg, int64_t block_n, int64_t block_k,
                           double eps) {
  const c10::cuda::CUDAGuard guard(a.device());
  auto out = at::empty({a.size(0), w.size(0)}, w_s.options().dtype(out_dtype));
  torch::Tensor xq, xs;
  run_block_quant(a, w, w_s, lut, bias, out, cfg, block_n, block_k, eps,
                  &xq, &xs);
  return std::make_tuple(out, xq, xs);
}

torch::Tensor fp8_emu_gemm_block_quant_meta(
    torch::Tensor a, torch::Tensor w, torch::Tensor w_s, torch::Tensor lut,
    std::optional<torch::Tensor> bias, at::ScalarType out_dtype,
    int64_t /*nthreads*/, int64_t cfg, int64_t block_n, int64_t block_k,
    double eps) {
  return a.new_empty({a.size(0), w.size(0)}, w_s.options().dtype(out_dtype));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fp8_emu_gemm_block_quant_x_meta(torch::Tensor a, torch::Tensor w,
                                torch::Tensor w_s, torch::Tensor lut,
                                std::optional<torch::Tensor> bias,
                                at::ScalarType out_dtype, int64_t /*nthreads*/,
                                int64_t cfg, int64_t block_n, int64_t block_k,
                                double eps) {
  return std::make_tuple(
      a.new_empty({a.size(0), w.size(0)}, w_s.options().dtype(out_dtype)),
      a.new_empty({a.size(0), a.size(1)}, w_s.options().dtype(at::kByte)),
      a.new_empty({a.size(0), a.size(1) / block_k}, w_s.options()));
}

// ---------------------------------------------------------------------------
// W8A16 + prefill-dequant entry points
// ---------------------------------------------------------------------------
torch::Tensor fp8_emu_gemm_block_w8a16(torch::Tensor a, torch::Tensor w,
                                       torch::Tensor w_s, torch::Tensor lut,
                                       std::optional<torch::Tensor> bias,
                                       at::ScalarType out_dtype,
                                       int64_t nthreads, int64_t cfg,
                                       int64_t block_n, int64_t block_k) {
  // Check the rank before indexing: a 1-D `a` would otherwise raise an ATen
  // IndexError from a.size(1) and a 3-D `w` would allocate `out` first.
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2,
              "fp8_emu_block_w8a16: a and w must be 2-D, got ", a.dim(),
              " and ", w.dim());
  const int64_t M = a.size(0), K = a.size(1);
  TORCH_CHECK(K % 8 == 0 && K >= 8,
              "fp8_emu_block_w8a16: K must be a positive multiple of 8, got ", K);
  TORCH_CHECK(M >= 1, "fp8_emu_block_w8a16: M must be >= 1");
  TORCH_CHECK(cfg >= 0 && cfg <= 40,
              "fp8_emu_block_w8a16: cfg must be 0..40, got ", cfg);
  TORCH_CHECK(nthreads > 0 && nthreads <= kNtMax &&
                  (nthreads & (nthreads - 1)) == 0,
              "fp8_emu_block_w8a16: nthreads must be a power of two <= ", kNtMax);

  const c10::cuda::CUDAGuard guard(a.device());
  auto out = at::empty({M, w.size(0)}, a.options().dtype(out_dtype));
  // S132 D1-A1 / S133 R2: the exact M=16 single-pass arms ride the streaming
  // dispatch, so the gemv branch must accept M=16 when a gate is on (the
  // default M<=8 clamp would send the one-launch call to the tiled GEMM).
  run_block_w8a16(a, w, w_s, lut, bias, out,
                  /*gemv=*/M <= w8a16_gemv_max_m() ||
                      (M == 16 && (ms16_singlepass_enabled() ||
                                   ms16_s512_enabled())),
                  (int)nthreads, (int)cfg, block_n, block_k);
  return out;
}

torch::Tensor fp8_emu_gemm_block_w8a16_meta(
    torch::Tensor a, torch::Tensor w, torch::Tensor w_s, torch::Tensor lut,
    std::optional<torch::Tensor> bias, at::ScalarType out_dtype,
    int64_t /*nthreads*/, int64_t /*cfg*/, int64_t /*block_n*/,
    int64_t /*block_k*/) {
  return a.new_empty({a.size(0), w.size(0)}, a.options().dtype(out_dtype));
}

// ---------------------------------------------------------------------------
// S45 N2a: W8A16 down-projection GEMV with the SiluAndMul activation folded
// into the whole-A staging.  `a` is the gate_up output row [1, 2K] (g|u
// halves, K = act width); the wholea_m1 kernel stages
// A[k] = silu16(a[k]) * a[K+k], which is bit-identical to materializing the
// fp16 act (the production SiluAndMul) and running the plain kernel -- the
// torch.equal parity gate (.s45/n2a_parity.py) is the arbiter of the one
// risky identity (device expf vs the inductor kernel's libdevice.exp).
// Eligibility mirrors run_block_w8a16's M == 1 wholea arm exactly; anything
// else fails loudly (the python route never dispatches those shapes here).
// ---------------------------------------------------------------------------
torch::Tensor fp8_emu_gemm_block_w8a16_smul(
    torch::Tensor a, torch::Tensor w, torch::Tensor w_s, torch::Tensor lut,
    std::optional<torch::Tensor> bias, at::ScalarType out_dtype,
    int64_t /*nthreads*/, int64_t block_n, int64_t block_k) {
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2,
              "fp8_emu_block_w8a16_smul: a and w must be 2-D, got ", a.dim(),
              " and ", w.dim());
  const int64_t K2 = a.size(1);
  TORCH_CHECK(a.size(0) == 1, "fp8_emu_block_w8a16_smul: M == 1 only, got ",
              a.size(0));
  TORCH_CHECK(K2 % 2 == 0, "fp8_emu_block_w8a16_smul: a.size(1) must be even");
  // The wholea kernel stages A (and reads the `up` half) as uint4; a
  // 4-byte-aligned view would trap instead of falling back (there is no
  // non-streaming arm on this entry).
  TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0,
              "fp8_emu_block_w8a16_smul: `a` must be 16-byte aligned (the "
              "wholea kernel stages it as uint4); call .contiguous() on it");
  auto a_view = a.narrow(/*dim=*/1, /*start=*/0, /*length=*/K2 / 2);
  const int M = 1;
  const int N = (int)w.size(0);
  const int K = (int)(K2 / 2);

  TORCH_CHECK(wholea_enabled(),
              "fp8_emu_block_w8a16_smul: requires VLLM_DCU_FP8_GEMV_WA=1");
  TORCH_CHECK(!wholea_l2_enabled(),
              "fp8_emu_block_w8a16_smul: the WA_L2 variant has no smul arm");
  int64_t w_stride = 0;
  int nkb = 0;
  check_block_w8a16(a_view, w, w_s, lut, bias, out_dtype, block_n, block_k,
                    w_stride, nkb);
  int s_rows = 0, s_nt = 0;
  const int s_mode =
      stream_block_select(M, N, K, w_stride, nkb, (int)block_n, (int)block_k,
                          stream_block_mode(), s_rows, s_nt);
  TORCH_CHECK(s_mode != 0,
              "fp8_emu_block_w8a16_smul: shape not on the streaming path");
  TORCH_CHECK(wholea_shape_ok(K, nkb),
              "fp8_emu_block_w8a16_smul: wholea LDS gate rejected K=", K);

  const c10::cuda::CUDAGuard guard(a.device());
  auto out = at::empty({M, N}, a.options().dtype(out_dtype));
  const void* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) bias_ptr = bias->data_ptr();
  const uint8_t* A = reinterpret_cast<const uint8_t*>(a_view.data_ptr());
  const uint8_t* W = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const float* w_s_p = reinterpret_cast<const float*>(w_s.data_ptr());
  const __half* lut_p = reinterpret_cast<const __half*>(lut.data_ptr());
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();

  switch (out_dtype) {
    case at::kBFloat16:
      dispatch_gemv_wholea_m1<at::BFloat16>(
          N, K, w_stride, s_rows, s_nt, nkb, (int)block_n,
          (int)(block_k / kStreamChunk), gemv_cpl(), A, W, w_s_p, lut_p,
          reinterpret_cast<const at::BFloat16*>(bias_ptr),
          reinterpret_cast<at::BFloat16*>(out.data_ptr()), stream, /*smul=*/1);
      break;
    case at::kHalf:
      dispatch_gemv_wholea_m1<at::Half>(
          N, K, w_stride, s_rows, s_nt, nkb, (int)block_n,
          (int)(block_k / kStreamChunk), gemv_cpl(), A, W, w_s_p, lut_p,
          reinterpret_cast<const at::Half*>(bias_ptr),
          reinterpret_cast<at::Half*>(out.data_ptr()), stream, /*smul=*/1);
      break;
    default:
      TORCH_CHECK(false, "fp8_emu_block_w8a16_smul: unsupported out_dtype");
  }
  return out;
}

torch::Tensor fp8_emu_gemm_block_w8a16_smul_meta(
    torch::Tensor a, torch::Tensor w, torch::Tensor w_s, torch::Tensor lut,
    std::optional<torch::Tensor> bias, at::ScalarType out_dtype,
    int64_t /*nthreads*/, int64_t /*block_n*/, int64_t /*block_k*/) {
  TORCH_CHECK(a.dim() == 2 && a.size(1) % 2 == 0,
              "fp8_emu_block_w8a16_smul: a must be [1, 2K]");
  return a.new_empty({a.size(0), w.size(0)}, a.options().dtype(out_dtype));
}

void fp8_dequant_to_fp16_out(torch::Tensor out, torch::Tensor wq,
                             torch::Tensor ws, torch::Tensor lut,
                             int64_t block_n, int64_t block_k) {
  check_w_alu_dtype(wq);  // the W widen switch must not see e5m2
  const c10::cuda::CUDAGuard guard(out.device());
  vllm::gfx906_emu::dequant_fp8_block_to_fp16(out, wq, ws, lut, block_n,
                                             block_k);
}
