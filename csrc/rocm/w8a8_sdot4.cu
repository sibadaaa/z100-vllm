// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// W8A8 INT8 GEMM/GEMV for gfx906 (Vega20) built on the DL-Ops instruction
// `V_DOT4_I32_I8` (clang builtin `__builtin_amdgcn_sdot4`, clamp=false).
//
// Provenance:
//   Ported on 2026-10-08 from the author's earlier out-of-tree project
//   `/home/lyh/server/int8_sdot4/w8a8_sdot4_kernel.hip` (484 lines, same
//   author, Apache-2.0), which validated this shape in production on the
//   same hardware.  The device code below is algorithmically identical; the
//   changes are limited to:
//     * registration as `_rocm_C` ops instead of a standalone
//       `PYBIND11_MODULE` (`w8a8_gemv` -> `w8a8_sdot4_gemv`,
//       `w8a8_gemm` -> `w8a8_sdot4_gemm`),
//     * dropped the CPU int32 oracle (the Python-side validation uses
//       `torch.matmul(xq.int(), w.int().t())` as the exact oracle instead),
//     * added `*_meta` implementations so the ops can be traced by
//       `torch.compile` / fake tensor propagation.
//
// Why this kernel exists: gfx906 has no MFMA/WMMA, but it does have the
// int8 dot product (`V_DOT4_I32_I8`, 4 int8 MACs per instruction).  The
// Triton `tl.dot` path cannot reach it for W8A8 (int8 `tl.dot` still lowers
// to an FMA expansion in the gfx906 Triton backend), which is why the
// Triton-based `scaled_mm` fallback is ~10x slower here.
//
// Layout assumptions (native compressed-tensors W8A8):
//   * weights stay `[N, K]` int8, contiguous, per-channel `w_s` float32
//     (`[N]`).  They are never transposed and never dequantized, so the
//     resident memory footprint does not change.
//   * activations are per-token dynamic symmetric int8, `xq [M, K]` with
//     `x_s [M]`.
//   * `K % 4 == 0` (int32 packing granularity); the Python layer falls back
//     to Triton when that does not hold.
//   * epilogue order matches `triton_scaled_mm`: `(acc * x_s) * w_s`, then
//     cast to the output dtype, then `+ bias`.

#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include <hip/hip_fp16.h>

#include "rocm/gfx906_emu_common.cuh"
#include "rocm/w8a8_sdot4.h"

namespace {

constexpr int kMsMax = 8;      // GEMV covers M <= 8 (decode)
constexpr int kNtMax = 512;    // max GEMV threads per block (power of two)

// ---------------------------------------------------------------------------
// decode path: M <= 8
// ---------------------------------------------------------------------------
// One block per output column n (i.e. one row of W).  64 threads split K/4
// int32 words; `sdot4` accumulates in int32 (exact), then an LDS tree
// reduction folds the per-thread partials.  W is read once per row and the
// traffic does not depend on M.

template <int MS, typename T>
__global__ void w8a8_sdot4_gemv_kernel(const int8_t* __restrict__ xq,  // [M, K]
                                       const int8_t* __restrict__ w,   // [N, K]
                                       const float* __restrict__ x_s,
                                       const float* __restrict__ w_s,
                                       const T* __restrict__ bias,  // [N] | null
                                       T* __restrict__ out,         // [M, N]
                                       const int M, const int N, const int K4,
                                       const int x_s_stride,
                                       const int w_s_stride) {
  extern __shared__ int red[];  // [MS][nt]
  const int n = blockIdx.x;
  const int t = threadIdx.x;
  const int nt = blockDim.x;

  const int32_t* __restrict__ xp = reinterpret_cast<const int32_t*>(xq);
  const int32_t* __restrict__ wp =
      reinterpret_cast<const int32_t*>(w) + (int64_t)n * K4;

  int acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0;

  // Consecutive int32 words across threads -> coalesced loads.
  for (int i = t; i < K4; i += nt) {
    const int32_t ww = wp[i];
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) acc[m] = __builtin_amdgcn_sdot4(xp[m * K4 + i], ww, acc[m], false);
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
    // x_s_stride / w_s_stride are 0 for per-tensor (1-element) scales and 1
    // for per-token / per-channel scales -- same contract as the FP8
    // emulation kernel (csrc/rocm/fp8_emu_gemm.cu).
    const float v = static_cast<float>(red[t * nt]) * x_s[t * x_s_stride] *
                    w_s[n * w_s_stride];
    // Same order as triton_scaled_mm (and as the GEMM epilogue below):
    // (acc * x_s) * w_s, cast to the output dtype, then add bias in that
    // dtype.  The out-of-tree original folded the bias in fp32 before the
    // cast here, which made the GEMV path disagree with the GEMM path and
    // with the Triton fallback by 1 ulp of fp16.
    T o = static_cast<T>(v);
    if (bias != nullptr) o += static_cast<T>(bias[n]);
    out[t * (int64_t)N + n] = o;
  }
}

template <typename T>
void launch_gemv(int M, int N, int K4, int nt, int x_s_stride, int w_s_stride,
                 const int8_t* xq, const int8_t* w, const float* x_s,
                 const float* w_s, const T* bias, T* out,
                 hipStream_t stream) {
  const size_t smem = [&]() {
    if (M <= 1) return (size_t)1 * nt * sizeof(int);
    if (M <= 4) return (size_t)4 * nt * sizeof(int);
    return (size_t)kMsMax * nt * sizeof(int);
  }();
  dim3 grid(N), block(nt);
  if (M <= 1)
    w8a8_sdot4_gemv_kernel<1, T><<<grid, block, smem, stream>>>(
        xq, w, x_s, w_s, bias, out, M, N, K4, x_s_stride, w_s_stride);
  else if (M <= 4)
    w8a8_sdot4_gemv_kernel<4, T><<<grid, block, smem, stream>>>(
        xq, w, x_s, w_s, bias, out, M, N, K4, x_s_stride, w_s_stride);
  else
    w8a8_sdot4_gemv_kernel<kMsMax, T><<<grid, block, smem, stream>>>(
        xq, w, x_s, w_s, bias, out, M, N, K4, x_s_stride, w_s_stride);
}

// ---------------------------------------------------------------------------
// decode path, whole-row activation (S105 WP-B3)
// ---------------------------------------------------------------------------
// Same `v_dot4_i32_i8` arithmetic and int32 accumulation as
// `w8a8_sdot4_gemv_kernel`, but all MS activation rows are staged in LDS once
// (MS*K bytes of int8) and every CTA owns `rows` output rows of W.  The
// production GEMV re-reads the activation from L2 for every output row; this
// kernel pays A once per CTA:
//     A traffic / CTA = MS*K bytes,  W traffic / CTA = rows*K bytes
// so with rows=8, MS=4, K=5120 the activation is 20 KiB staged against 40 KiB
// streamed, and it stops competing with W for L2 bandwidth.  The LDS gate is
// MS*K <= 56 KiB (3 blocks/CU at K=5120/M=4), which is the crossover the fp16
// whole-row arm could not reach (40 KiB -> 1 block/CU, S104: +20.9%).
template <int RW, int MS, typename T>
__global__ void w8a8_sdot4_gemv_wholea_kernel(
    const int8_t* __restrict__ a,   // [M, K]
    const int8_t* __restrict__ w,   // [N, K]
    const float* __restrict__ x_s,  // [M] | [1]
    const float* __restrict__ w_s,  // [N] | [1]
    const T* __restrict__ bias,     // [N] | null
    T* __restrict__ out,            // [M, N]
    const int M, const int N, const int K, const int rows,
    const int x_s_stride, const int w_s_stride) {
  extern __shared__ __align__(16) int8_t sA[];  // [MS][K]
  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;
  const int kv = K >> 4;  // 16-byte chunks per row

  // One-time staging of every activation row (m >= runtime M zero-filled).
  const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
  uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);
  for (int i = t; i < MS * kv; i += nt) {
    const int m = i / kv;
    const int v = i - m * kv;
    uint4 g = make_uint4(0u, 0u, 0u, 0u);
    if (m < M) g = av[(int64_t)m * kv + v];
    sv[i] = g;
  }
  __syncthreads();  // the only barrier: the K walk below has none

  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);
  int32_t acc[RW][MS];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr)
#pragma unroll
    for (int m = 0; m < MS; ++m) acc[rr][m] = 0;

  // W prefetch ring (depth 2).  Literal slot indices keep the buffers in
  // registers; one 16 B chunk per lane per row, so 64 consecutive lanes read
  // a 1 KiB run of the row.
  uint4 pf0[RW], pf1[RW], cur[RW];
#define VLLM_INT8_WHOLEA_WLOAD(DST, JJ)                                      \
  do {                                                                       \
    const int jj_ = (JJ);                                                    \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row_ = n0 + warp + rr * nwarp;                               \
      DST[rr] = (jj_ < kv && row_ < N)                                       \
                    ? wv[(int64_t)row_ * kv + jj_]                           \
                    : make_uint4(0u, 0u, 0u, 0u);                            \
    }                                                                        \
  } while (0)

#define VLLM_INT8_WHOLEA_MAC(ARR, JJ)                                        \
  do {                                                                       \
    const int jj_ = (JJ);                                                    \
    if (jj_ < kv) {                                                          \
      _Pragma("unroll")                                                      \
      for (int rr = 0; rr < RW; ++rr) {                                      \
        const int32_t* wq_ =                                                 \
            reinterpret_cast<const int32_t*>(&(ARR)[rr]);                    \
        _Pragma("unroll")                                                    \
        for (int m = 0; m < MS; ++m) {                                       \
          if (m < M) {                                                       \
            const uint4 aa_ = *reinterpret_cast<const uint4*>(               \
                sA + (int64_t)m * K + (int64_t)jj_ * 16);                    \
            const int32_t* aq_ = reinterpret_cast<const int32_t*>(&aa_);     \
            _Pragma("unroll")                                                \
            for (int c = 0; c < 4; ++c)                                      \
              acc[rr][m] = __builtin_amdgcn_sdot4(                           \
                  aq_[c], wq_[c], acc[rr][m], false);                        \
          }                                                                  \
        }                                                                    \
      }                                                                      \
    }                                                                        \
  } while (0)

#define VLLM_INT8_WHOLEA_COPY(DST, SRC)                                      \
  _Pragma("unroll")                                                          \
  for (int rr = 0; rr < RW; ++rr) DST[rr] = SRC[rr]

  int j = lane;
  VLLM_INT8_WHOLEA_WLOAD(pf0, j);
  VLLM_INT8_WHOLEA_WLOAD(pf1, j + 64);
  for (; j + 64 < kv; j += 128) {
    // Copy the ring registers out, refill the slot, then compute: the global
    // load for chunk j+128 is in flight across the MACs of chunk j.
    VLLM_INT8_WHOLEA_COPY(cur, pf0);
    VLLM_INT8_WHOLEA_WLOAD(pf0, j + 128);
    VLLM_INT8_WHOLEA_MAC(cur, j);
    VLLM_INT8_WHOLEA_COPY(cur, pf1);
    VLLM_INT8_WHOLEA_WLOAD(pf1, j + 192);
    VLLM_INT8_WHOLEA_MAC(cur, j + 64);
  }
  VLLM_INT8_WHOLEA_COPY(cur, pf0);
  VLLM_INT8_WHOLEA_MAC(cur, j);
  VLLM_INT8_WHOLEA_COPY(cur, pf1);
  VLLM_INT8_WHOLEA_MAC(cur, j + 64);
#undef VLLM_INT8_WHOLEA_WLOAD
#undef VLLM_INT8_WHOLEA_MAC
#undef VLLM_INT8_WHOLEA_COPY

  // Cross-lane reduction: lane 0 of each 64-lane wavefront owns the row.
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        int32_t v = acc[rr][m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) {
          const float f = static_cast<float>(v) * x_s[m * x_s_stride] *
                          w_s[row * w_s_stride];
          T o = static_cast<T>(f);
          if (bias != nullptr) o += static_cast<T>(bias[row]);
          out[(int64_t)m * N + row] = o;
        }
      }
    }
  }
}

template <typename T>
void launch_gemv_wholea(int M, int N, int K, int rows, int nt, int x_s_stride,
                        int w_s_stride, const int8_t* a, const int8_t* w,
                        const float* x_s, const float* w_s, const T* bias,
                        T* out, hipStream_t stream) {
  const int nwarp = nt >> 6;
  const int rw = rows / nwarp;
  const int ms = M <= 2 ? 2 : (M <= 4 ? 4 : 8);
  const size_t smem = (size_t)ms * K;
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
#define VLLM_INT8_WHOLEA_LAUNCH(RWv, MSv)                                     \
  do {                                                                        \
    if (rw == 1)                                                              \
      w8a8_sdot4_gemv_wholea_kernel<1, MSv, T>                                \
          <<<grid, block, smem, stream>>>(a, w, x_s, w_s, bias, out, M, N, K, \
                                          rows, x_s_stride, w_s_stride);      \
    else if (rw == 2)                                                         \
      w8a8_sdot4_gemv_wholea_kernel<2, MSv, T>                                \
          <<<grid, block, smem, stream>>>(a, w, x_s, w_s, bias, out, M, N, K, \
                                          rows, x_s_stride, w_s_stride);      \
    else                                                                      \
      w8a8_sdot4_gemv_wholea_kernel<4, MSv, T>                                \
          <<<grid, block, smem, stream>>>(a, w, x_s, w_s, bias, out, M, N, K, \
                                          rows, x_s_stride, w_s_stride);      \
  } while (0)
  if (ms == 2) {
    VLLM_INT8_WHOLEA_LAUNCH(2, 2);
  } else if (ms == 4) {
    VLLM_INT8_WHOLEA_LAUNCH(2, 4);
  } else {
    VLLM_INT8_WHOLEA_LAUNCH(2, 8);
  }
#undef VLLM_INT8_WHOLEA_LAUNCH
}


// ---------------------------------------------------------------------------
// S110: W8A16-int8 whole-row decode GEMV  (activations stay fp16, weights int8)
// ---------------------------------------------------------------------------
// Same M-flat skeleton as `w8a8_sdot4_gemv_wholea_kernel` (one CTA owns `rows`
// rows of W, a 64-lane wavefront per row, a 2-deep W prefetch ring, MS
// activation rows flat in the accumulator), but the arithmetic is the W8A16
// contract the production decode arm runs:
//
//   * A is fp16 and is **never quantized** -- there is no activation scale
//     and no LUT;
//   * W is int8 (per-channel scale), dequantized in registers to fp16 and fed
//     to `v_dot2_f32_f16` (fp32 accumulator), the same MAC the fp8 emulation
//     route uses;
//   * the epilogue is `acc * w_s[row]` (one scalar per output row), because
//     the int8 conversion is per-channel -- no block-128 fold.
//
// Why the A rows are read from global instead of staged in LDS (the one
// deliberate deviation from the S105 wholea layout): A as fp16 doubles the
// staging footprint (`MS*K*2`), which at K=8704/MS=4 (69 KiB) and K=5120/MS=8
// (81 KiB) leaves the 56 KiB budget, i.e. the shapes that carry ~30% of the
// decode weight stream (mlp.down) would drop back to the shipped arm.  S109
// measured exactly this trade on the fp8 arm (A per (m, chunk) straight from
// global, L2-resident: -25.7% on gate_up and -49.9% on down at M=4 against the
// LDS-staged arm), and here A needs no widening at all, so the global read is
// a 32 B `global_load_dwordx4` pair per (m, chunk) against an L2 hit.  The
// kernel therefore needs **no dynamic LDS** and covers every decode shape.
//
// Numerical contract (G1 in the construction): per-channel int8 weights
// (rel ~3.9e-3 on the fp8 source) and fp16 activations, fp32 dot2
// accumulation.  This is a different summation order from the shipped
// block-128 fp8 fold, so bit equality with the production arm is explicitly
// not expected; the gate is a fp32/double reference.
template <int RW, int MS, bool STAGE_A, typename T>
__global__ void w8a16i_gemv_wholea_kernel(
    const __half* __restrict__ a,   // [M, K] fp16, 16 B aligned
    const int8_t* __restrict__ w,   // [N, K] int8, K-contiguous
    const float* __restrict__ w_s,  // [N] | [1]
    const T* __restrict__ bias,     // [N] | null
    T* __restrict__ out,            // [M, N]
    const int M, const int N, const int K, const int rows,
    const int w_s_stride) {
  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;

  const int kv = K >> 4;   // 16 int8 per chunk (one uint4 of W)
  const int kv8 = K >> 3;  // 8 fp16 per uint4 of A

  // A source: either the whole activation tile staged in dynamic LDS (one
  // barrier, `MS*K*2` bytes -- S105's wholea layout, which measured 493 GB/s
  // on the int8 arm) or the global/L2 read per (m, chunk) (S109's layout, no
  // LDS at all).  The host picks by the LDS budget, so the K=8704 and MS=8
  // shapes that used to fall off the wholea path still run this kernel.
  const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
  extern __shared__ __align__(16) __half sALDS[];
  const uint4* __restrict__ aSrc = av;
  if constexpr (STAGE_A) {
    uint4* __restrict__ sv = reinterpret_cast<uint4*>(sALDS);
    for (int i = t; i < MS * kv8; i += nt) {
      const int m = i / kv8;
      const int v = i - m * kv8;
      uint4 g = make_uint4(0u, 0u, 0u, 0u);
      if (m < M) g = av[(int64_t)m * kv8 + v];
      sv[i] = g;
    }
    __syncthreads();
    aSrc = reinterpret_cast<const uint4*>(sALDS);
  }
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);
  const int n0 = blockIdx.x * rows;

  float acc[RW][MS];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr)
#pragma unroll
    for (int m = 0; m < MS; ++m) acc[rr][m] = 0.0f;

  // W prefetch ring (depth 2): chunk j+128 is in flight while chunk j is
  // dotted.  Literal slot indices keep the buffers in registers.
  uint4 pf0[RW], pf1[RW], cur[RW];

#define VLLM_W8A16I_WLOAD(DST, JJ)                                            \
  do {                                                                       \
    const int jj_ = (JJ);                                                    \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row_ = n0 + warp + rr * nwarp;                               \
      DST[rr] = (jj_ < kv && row_ < N)                                       \
                    ? wv[(int64_t)row_ * kv + jj_]                           \
                    : make_uint4(0u, 0u, 0u, 0u);                            \
    }                                                                        \
  } while (0)

  // int8 -> fp16 pair: the compiler folds the byte sign-extend into the
  // `v_cvt_f32_i32_sdwa` source selector (WP-A1 ISA audit), 4 cvt + 2 pkrtz
  // per dword, i.e. 6 instructions per 4 codes.  Every int8 magnitude is
  // exactly representable in fp16, so the conversion is lossless.
#define VLLM_W8A16I_DEQ(DW, PAIR)                                             \
  do {                                                                       \
    const uint32_t dw_ = (DW);                                               \
    const int32_t s0_ = (int32_t)(int8_t)(dw_ & 0xFFu);                      \
    const int32_t s1_ = (int32_t)(int8_t)((dw_ >> 8) & 0xFFu);               \
    const int32_t s2_ = (int32_t)(int8_t)((dw_ >> 16) & 0xFFu);              \
    const int32_t s3_ = (int32_t)(int8_t)(dw_ >> 24);                        \
    auto h0_ = __builtin_amdgcn_cvt_pkrtz((float)s0_, (float)s1_);           \
    auto h1_ = __builtin_amdgcn_cvt_pkrtz((float)s2_, (float)s3_);           \
    *reinterpret_cast<decltype(h0_)*>(&(PAIR)[0] ) = h0_;                    \
    *reinterpret_cast<decltype(h1_)*>(&(PAIR)[1] ) = h1_;                     \
  } while (0)

#define VLLM_W8A16I_MAC(ARR, JJ)                                             \
  do {                                                                       \
    const int jj_ = (JJ);                                                    \
    if (jj_ < kv) {                                                          \
      _Pragma("unroll")                                                      \
      for (int rr = 0; rr < RW; ++rr) {                                      \
        const int row_ = n0 + warp + rr * nwarp;                             \
        if (row_ < N) {                                                      \
          uint32_t p[8];                                                     \
          const uint4 wq_ = (ARR)[rr];                                       \
          VLLM_W8A16I_DEQ(wq_.x, (p + 0));                                   \
          VLLM_W8A16I_DEQ(wq_.y, (p + 2));                                   \
          VLLM_W8A16I_DEQ(wq_.z, (p + 4));                                   \
          VLLM_W8A16I_DEQ(wq_.w, (p + 6));                                   \
          _Pragma("unroll")                                                  \
          for (int m = 0; m < MS; ++m) {                                     \
            if (m < M) {                                                     \
              const uint4* __restrict__ ap =                                 \
                  aSrc + (int64_t)m * kv8 + 2 * jj_;                          \
              const uint4 xa_ = ap[0], xb_ = ap[1];                          \
              float l_ = 0.0f;                                               \
              l_ = vllm::gfx906_emu::dot2(p[0], xa_.x, l_);                                    \
              l_ = vllm::gfx906_emu::dot2(p[1], xa_.y, l_);                                    \
              l_ = vllm::gfx906_emu::dot2(p[2], xa_.z, l_);                                    \
              l_ = vllm::gfx906_emu::dot2(p[3], xa_.w, l_);                                    \
              l_ = vllm::gfx906_emu::dot2(p[4], xb_.x, l_);                                    \
              l_ = vllm::gfx906_emu::dot2(p[5], xb_.y, l_);                                    \
              l_ = vllm::gfx906_emu::dot2(p[6], xb_.z, l_);                                    \
              l_ = vllm::gfx906_emu::dot2(p[7], xb_.w, l_);                                    \
              acc[rr][m] += l_;                                              \
            }                                                                \
          }                                                                  \
        }                                                                    \
      }                                                                      \
    }                                                                        \
  } while (0)

#define VLLM_W8A16I_COPY(DST, SRC)                                           \
  _Pragma("unroll")                                                          \
  for (int rr = 0; rr < RW; ++rr) DST[rr] = SRC[rr]

  int j = lane;
  VLLM_W8A16I_WLOAD(pf0, j);
  VLLM_W8A16I_WLOAD(pf1, j + 64);
  for (; j + 64 < kv; j += 128) {
    VLLM_W8A16I_COPY(cur, pf0);
    VLLM_W8A16I_WLOAD(pf0, j + 128);
    VLLM_W8A16I_MAC(cur, j);
    VLLM_W8A16I_COPY(cur, pf1);
    VLLM_W8A16I_WLOAD(pf1, j + 192);
    VLLM_W8A16I_MAC(cur, j + 64);
  }
  VLLM_W8A16I_COPY(cur, pf0);
  VLLM_W8A16I_MAC(cur, j);
  VLLM_W8A16I_COPY(cur, pf1);
  VLLM_W8A16I_MAC(cur, j + 64);
#undef VLLM_W8A16I_WLOAD
#undef VLLM_W8A16I_DEQ
#undef VLLM_W8A16I_MAC
#undef VLLM_W8A16I_COPY

  // Per-channel epilogue: acc * w_s[row] (no activation scale, no block fold).
#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
    const float ws = w_s[row * w_s_stride];
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        float v = acc[rr][m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) {
          const float f = v * ws;
          T o = static_cast<T>(f);
          if (bias != nullptr) o += static_cast<T>(bias[row]);
          out[(int64_t)m * N + row] = o;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// S110 variant B: same W8A16-int8 arithmetic, A staged per K slice.
// ---------------------------------------------------------------------------
// The global-A arm above reads 2 x 16 B of A per (m, chunk) from L2, i.e. 8x
// the W bytes at MS=4, which is what keeps it at ~296 GB/s while the same
// kernel runs 702 GB/s at M=1 (where A is negligible).  This variant stages
// one K slice of A (kSlice = 1024 fp16 per row) into LDS once per CTA per
// slice -- 8 KiB at MS=4, so occupancy is untouched, unlike whole-A staging
// (MS*K*2 = 40 KiB at K=5120, which drops to 1 block/CU; S104 measured that
// arm 20.9% slower).  Every (m, chunk) of the slice then reads A from LDS and
// A's L2 traffic falls by the slice's row-sharing factor.
//
// Structure is the streaming kernel's: two slices of W in flight (pf0/pf1),
// one barrier per slice, chunk -> lane mapping 1:1 (64 chunks per lane per
// slice).
template <int RW, int MS, typename T>
__global__ void w8a16i_gemv_slice_kernel(
    const __half* __restrict__ a,   // [M, K] fp16, 16 B aligned
    const int8_t* __restrict__ w,   // [N, K] int8, K-contiguous
    const float* __restrict__ w_s,  // [N] | [1]
    const T* __restrict__ bias,     // [N] | null
    T* __restrict__ out,            // [M, N]
    const int M, const int N, const int K, const int rows,
    const int w_s_stride) {
  constexpr int kSlice = 1024;         // fp16 elements per row per slice
  constexpr int kSliceChunks = kSlice / 16;  // 64 W uint4 per lane per slice
  constexpr int kSliceU4 = kSlice / 8;       // 128 A uint4 per row per slice

  extern __shared__ __align__(16) uint4 sA[];  // [MS][kSliceU4]
  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = nt >> 6;

  const int kv = K >> 4;   // W uint4 per row
  const int kv8 = K >> 3;  // A uint4 per row
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);
  const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
  const int n0 = blockIdx.x * rows;

  float acc[RW][MS];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr)
#pragma unroll
    for (int m = 0; m < MS; ++m) acc[rr][m] = 0.0f;

  uint4 pf[2][RW];  // two slices of W in flight (slot index is a literal)

#define VLLM_W8A16IS_WLOAD(DST, JJ)                                           \
  do {                                                                       \
    const int jj_ = (JJ);                                                    \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row_ = n0 + warp + rr * nwarp;                               \
      (DST)[rr] = (jj_ >= 0 && jj_ < kv && row_ < N)                         \
                      ? wv[(int64_t)row_ * kv + jj_]                         \
                      : make_uint4(0u, 0u, 0u, 0u);                          \
    }                                                                        \
  } while (0)

#define VLLM_W8A16IS_DEQ(DW, PAIR)                                            \
  do {                                                                       \
    const uint32_t dw_ = (DW);                                               \
    const int32_t s0_ = (int32_t)(int8_t)(dw_ & 0xFFu);                      \
    const int32_t s1_ = (int32_t)(int8_t)((dw_ >> 8) & 0xFFu);               \
    const int32_t s2_ = (int32_t)(int8_t)((dw_ >> 16) & 0xFFu);              \
    const int32_t s3_ = (int32_t)(int8_t)(dw_ >> 24);                        \
    auto h0_ = __builtin_amdgcn_cvt_pkrtz((float)s0_, (float)s1_);           \
    auto h1_ = __builtin_amdgcn_cvt_pkrtz((float)s2_, (float)s3_);           \
    *reinterpret_cast<decltype(h0_)*>(&(PAIR)[0]) = h0_;                     \
    *reinterpret_cast<decltype(h1_)*>(&(PAIR)[1]) = h1_;                     \
  } while (0)

  // One slice body: stage A[s0..s0+kSlice), then consume pf[B] and refill it
  // with slice REFILL's chunks.  Both barriers sit outside every divergent
  // branch (the row bound is warp-uniform).
#define VLLM_W8A16IS_SLICE(S0, B, REFILL)                                     \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int sl_el_ = min(kSlice, K - s0_);                                 \
    const int su4_ = sl_el_ >> 3;                                            \
    for (int i = t; i < MS * kSliceU4; i += nt) {                            \
      const int m_ = i / kSliceU4;                                           \
      const int v_ = i - m_ * kSliceU4;                                      \
      uint4 g_ = make_uint4(0u, 0u, 0u, 0u);                                 \
      if (m_ < M && v_ < su4_) g_ = av[(int64_t)m_ * kv8 + (s0_ >> 3) + v_]; \
      sA[i] = g_;                                                            \
    }                                                                        \
    __syncthreads();                                                         \
    const int totc_ = sl_el_ >> 4;   /* W chunks in this slice */            \
    const int s2_ = (REFILL);                                               \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row = n0 + warp + rr * nwarp;                                \
      const uint4 wq = pf[B][rr];                                            \
      VLLM_W8A16IS_WLOAD(pf[B], (s2_ >> 4) + lane);                          \
      if (row < N && lane < totc_) {                                         \
        uint32_t p[8];                                                       \
        VLLM_W8A16IS_DEQ(wq.x, (p + 0));                                     \
        VLLM_W8A16IS_DEQ(wq.y, (p + 2));                                     \
        VLLM_W8A16IS_DEQ(wq.z, (p + 4));                                     \
        VLLM_W8A16IS_DEQ(wq.w, (p + 6));                                     \
        _Pragma("unroll")                                                    \
        for (int m = 0; m < MS; ++m) {                                       \
          if (m < M) {                                                       \
            const uint4* __restrict__ ap = sA + m * kSliceU4 + 2 * lane;     \
            const uint4 xa = ap[0], xb = ap[1];                              \
            float l_ = 0.0f;                                                 \
            l_ = vllm::gfx906_emu::dot2(p[0], xa.x, l_);                     \
            l_ = vllm::gfx906_emu::dot2(p[1], xa.y, l_);                     \
            l_ = vllm::gfx906_emu::dot2(p[2], xa.z, l_);                     \
            l_ = vllm::gfx906_emu::dot2(p[3], xa.w, l_);                     \
            l_ = vllm::gfx906_emu::dot2(p[4], xb.x, l_);                     \
            l_ = vllm::gfx906_emu::dot2(p[5], xb.y, l_);                     \
            l_ = vllm::gfx906_emu::dot2(p[6], xb.z, l_);                     \
            l_ = vllm::gfx906_emu::dot2(p[7], xb.w, l_);                     \
            acc[rr][m] += l_;                                                \
          }                                                                  \
        }                                                                    \
      }                                                                      \
    }                                                                        \
    __syncthreads();                                                         \
  } while (0)

  VLLM_W8A16IS_WLOAD(pf[0], lane);
  VLLM_W8A16IS_WLOAD(pf[1], kSliceChunks + lane);
  int s0 = 0;
  for (; s0 + 2 * kSlice <= K; s0 += 2 * kSlice) {
    VLLM_W8A16IS_SLICE(s0, 0, s0 + 2 * kSlice);
    VLLM_W8A16IS_SLICE(s0 + kSlice, 1, s0 + 3 * kSlice);
  }
  if (s0 < K) {
    VLLM_W8A16IS_SLICE(s0, 0, s0 + 2 * kSlice);
    s0 += kSlice;
    if (s0 < K) VLLM_W8A16IS_SLICE(s0, 1, s0 + 2 * kSlice);
  }
#undef VLLM_W8A16IS_SLICE
#undef VLLM_W8A16IS_DEQ
#undef VLLM_W8A16IS_WLOAD

#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
    const float ws = w_s[row * w_s_stride];
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        float v = acc[rr][m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) {
          T o = static_cast<T>(v * ws);
          if (bias != nullptr) o += static_cast<T>(bias[row]);
          out[(int64_t)m * N + row] = o;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// S112 WP-B: double-buffered A staging, two-slot sA.
// ---------------------------------------------------------------------------
// The single-buffer arm above serializes A staging with W consumption: stage
// (i+1) cannot start until consume(i) has released the one sA buffer, and the
// A-stage segment grows linearly with MS (kbw priced it at 7 us/M; S112 WP-B
// measured that overlapping it changes M=3/4 by <0.5%, so the stage is not the
// M-cost -- see docs/result/z100-s112-result.md §4.4).  This arm stages A one
// slice ahead into the *other* half of a two-slot
// LDS buffer: the global loads of slice i+1 are issued before consume(i), the
// register -> LDS store happens after it, and one barrier per slice publishes
// the store.  W keeps the same 1024-element (two-chunk) ring, and the MAC order
// per chunk is untouched, so the output must be bit-identical to the
// single-buffer arm (WP-B hard gate, stronger than rel_err).
//
// SLICE (fp16 elements per A stage) is a template parameter: 2048 halves the
// barrier rate at 2*MS*4 KiB of dynamic LDS (32 KiB at MS=4, inside the S104
// 56 KiB gate); MS=8 keeps 1024 so the two slots stay in the gate as well.
//
// Each chunk copies its W ring slot into registers, refills that slot, and only
// then consumes the copy, so pf[slot] is read before it is overwritten for every
// RW.  (In the single-buffer arm the refill sits inside the per-row loop and
// clobbers pf[slot][rr>0] before it is consumed -- rows/nwarp > 1 was
// numerically wrong there; rows=8 in the S110/S112 units is rw=1, which is why
// the shipped numbers were unaffected.  That arm is kept for RW == 1 only.)
template <int RW, int MS, int SLICE, int NT, typename T>
__global__ void w8a16i_gemv_slice2_kernel(
    const __half* __restrict__ a,   // [M, K] fp16, 16 B aligned
    const int8_t* __restrict__ w,   // [N, K] int8, K-contiguous
    const float* __restrict__ w_s,  // [N] | [1]
    const T* __restrict__ bias,     // [N] | null
    T* __restrict__ out,            // [M, N]
    const int M, const int N, const int K, const int rows,
    const int w_s_stride) {
  constexpr int kCP = SLICE / 1024;    // 1024-element W chunks per slice
  constexpr int kA = SLICE / 8;        // A uint4 per row per slice
  constexpr int kTotal = MS * kA;      // A uint4 per slice
  constexpr int kAN = (kTotal + NT - 1) / NT;

  extern __shared__ __align__(16) uint4 sA2[];  // [2][MS][kA]
  const int t = threadIdx.x;
  const int lane = t & 63;
  const int warp = t >> 6;
  const int nwarp = NT >> 6;

  const int kv = K >> 4;   // W uint4 per row
  const int kv8 = K >> 3;  // A uint4 per row
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);
  const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
  const int n0 = blockIdx.x * rows;

  float acc[RW][MS];
#pragma unroll
  for (int rr = 0; rr < RW; ++rr)
#pragma unroll
    for (int m = 0; m < MS; ++m) acc[rr][m] = 0.0f;

  uint4 pf[2][RW];   // W chunks two slots ahead of the one being consumed
  uint4 areg[kAN];   // A slice s+1 in flight while slice s is consumed

#define VLLM_W8A16I2_WLOAD(DST, JJ)                                           \
  do {                                                                       \
    const int jj_ = (JJ);                                                    \
    _Pragma("unroll")                                                        \
    for (int rr = 0; rr < RW; ++rr) {                                        \
      const int row_ = n0 + warp + rr * nwarp;                               \
      (DST)[rr] = (jj_ >= 0 && jj_ < kv && row_ < N)                         \
                      ? wv[(int64_t)row_ * kv + jj_]                         \
                      : make_uint4(0u, 0u, 0u, 0u);                          \
    }                                                                        \
  } while (0)

#define VLLM_W8A16I2_DEQ(DW, PAIR)                                            \
  do {                                                                       \
    const uint32_t dw_ = (DW);                                               \
    const int32_t s0_ = (int32_t)(int8_t)(dw_ & 0xFFu);                      \
    const int32_t s1_ = (int32_t)(int8_t)((dw_ >> 8) & 0xFFu);               \
    const int32_t s2_ = (int32_t)(int8_t)((dw_ >> 16) & 0xFFu);              \
    const int32_t s3_ = (int32_t)(int8_t)(dw_ >> 24);                        \
    auto h0_ = __builtin_amdgcn_cvt_pkrtz((float)s0_, (float)s1_);           \
    auto h1_ = __builtin_amdgcn_cvt_pkrtz((float)s2_, (float)s3_);           \
    *reinterpret_cast<decltype(h0_)*>(&(PAIR)[0]) = h0_;                     \
    *reinterpret_cast<decltype(h1_)*>(&(PAIR)[1]) = h1_;                     \
  } while (0)

// Global loads of one A slice into registers (no LDS write yet).
#define VLLM_W8A16I2_AREAD(AREG, S0)                                          \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int sl_el_ = min(SLICE, K - s0_);                                  \
    const int su4_ = sl_el_ >> 3;                                            \
    _Pragma("unroll")                                                        \
    for (int u = 0; u < kAN; ++u) {                                          \
      const int i_ = t + u * NT;                                             \
      const int m_ = i_ / kA;                                                \
      const int v_ = i_ - m_ * kA;                                           \
      uint4 g_ = make_uint4(0u, 0u, 0u, 0u);                                 \
      if (i_ < kTotal && m_ < M && v_ < su4_)                                \
        g_ = av[(int64_t)m_ * kv8 + (s0_ >> 3) + v_];                        \
      (AREG)[u] = g_;                                                        \
    }                                                                        \
  } while (0)

// Publish those registers into LDS slot B.
#define VLLM_W8A16I2_ASTORE(B, AREG)                                          \
  do {                                                                       \
    _Pragma("unroll")                                                        \
    for (int u = 0; u < kAN; ++u) {                                          \
      const int i_ = t + u * NT;                                             \
      if (i_ < kTotal) sA2[(B) * kTotal + i_] = (AREG)[u];                    \
    }                                                                        \
  } while (0)

// S115 WP-C probe: with VLLM_W8A16I2_ACC_DIRECT the 8-dot2 chain is seeded
// with the accumulator the loop already carried across chunks, so the
// per-(m, chunk) tail add disappears (8 v_dot2 + 1 v_add -> 8 v_dot2).  The
// cross-chunk dependency is unchanged; the fp32 rounding groups are not, so
// this arm is lossy by construction and never shipped.
#ifdef VLLM_W8A16I2_ACC_DIRECT
#define S115_ACC_SEED(A) float& l_ = (A)
#define S115_ACC_FOLD(A) do {} while (0)
#else
#define S115_ACC_SEED(A) float l_ = 0.0f
#define S115_ACC_FOLD(A) (A) += l_
#endif

// Consume one slice out of LDS slot B; the second argument is the slice start
// whose W chunks the ring is refilled from (two chunks ahead of this one).
#define VLLM_W8A16I2_BODY(S0, B, P)                                           \
  do {                                                                       \
    const int s0_ = (S0);                                                    \
    const int sl_el_ = min(SLICE, K - s0_);                                  \
    const int totc_ = sl_el_ >> 4;   /* W chunks in this slice */            \
    _Pragma("unroll")                                                        \
    for (int c = 0; c < kCP; ++c) {                                          \
      uint4 wq_[RW];                                                         \
      _Pragma("unroll")                                                      \
      for (int rr = 0; rr < RW; ++rr)                                        \
        wq_[rr] = pf[((P) + c) & 1][rr];                                     \
      VLLM_W8A16I2_WLOAD(pf[((P) + c) & 1],                                  \
                         (s0_ >> 4) + (c + 2) * 64 + lane);                  \
      _Pragma("unroll")                                                      \
      for (int rr = 0; rr < RW; ++rr) {                                      \
        const int row = n0 + warp + rr * nwarp;                              \
        const int ch_ = c * 64 + lane;                                       \
        if (row < N && ch_ < totc_) {                                        \
          const uint4 wq = wq_[rr];                                          \
          uint32_t p[8];                                                     \
          VLLM_W8A16I2_DEQ(wq.x, (p + 0));                                   \
          VLLM_W8A16I2_DEQ(wq.y, (p + 2));                                   \
          VLLM_W8A16I2_DEQ(wq.z, (p + 4));                                   \
          VLLM_W8A16I2_DEQ(wq.w, (p + 6));                                   \
          _Pragma("unroll")                                                  \
          for (int m = 0; m < MS; ++m) {                                     \
            if (m < M) {                                                     \
              const uint4* __restrict__ ap =                                 \
                  sA2 + (B) * kTotal + m * kA + 2 * ch_;                      \
              const uint4 xa = ap[0], xb = ap[1];                            \
              S115_ACC_SEED(acc[rr][m]);                                     \
              l_ = vllm::gfx906_emu::dot2(p[0], xa.x, l_);                   \
              l_ = vllm::gfx906_emu::dot2(p[1], xa.y, l_);                   \
              l_ = vllm::gfx906_emu::dot2(p[2], xa.z, l_);                   \
              l_ = vllm::gfx906_emu::dot2(p[3], xa.w, l_);                   \
              l_ = vllm::gfx906_emu::dot2(p[4], xb.x, l_);                   \
              l_ = vllm::gfx906_emu::dot2(p[5], xb.y, l_);                   \
              l_ = vllm::gfx906_emu::dot2(p[6], xb.z, l_);                   \
              l_ = vllm::gfx906_emu::dot2(p[7], xb.w, l_);                   \
              S115_ACC_FOLD(acc[rr][m]);                                     \
            }                                                                \
          }                                                                  \
        }                                                                    \
      }                                                                      \
    }                                                                        \
  } while (0)

// One slice: issue the next A stage, consume this one, publish the stage.
#define VLLM_W8A16I2_SLICE(S0, B, P, S1)                                      \
  do {                                                                       \
    if ((S1) < K) VLLM_W8A16I2_AREAD(areg, (S1));                            \
    VLLM_W8A16I2_BODY((S0), (B), (P));                                       \
    if ((S1) < K) VLLM_W8A16I2_ASTORE((B) ^ 1, areg);                        \
    __syncthreads();                                                         \
  } while (0)

  VLLM_W8A16I2_AREAD(areg, 0);
  VLLM_W8A16I2_ASTORE(0, areg);
  VLLM_W8A16I2_WLOAD(pf[0], lane);
  VLLM_W8A16I2_WLOAD(pf[1], 64 + lane);
  __syncthreads();
  int s0 = 0;
  for (; s0 + 2 * SLICE <= K; s0 += 2 * SLICE) {
    VLLM_W8A16I2_SLICE(s0, 0, 0, s0 + SLICE);
    VLLM_W8A16I2_SLICE(s0 + SLICE, 1, kCP & 1, s0 + 2 * SLICE);
  }
  if (s0 < K) {
    VLLM_W8A16I2_SLICE(s0, 0, 0, s0 + SLICE);
    s0 += SLICE;
    if (s0 < K) VLLM_W8A16I2_SLICE(s0, 1, kCP & 1, s0 + 2 * SLICE);
  }
#undef VLLM_W8A16I2_SLICE
#undef VLLM_W8A16I2_BODY
#undef VLLM_W8A16I2_ASTORE
#undef VLLM_W8A16I2_AREAD
#undef VLLM_W8A16I2_DEQ
#undef VLLM_W8A16I2_WLOAD

#pragma unroll
  for (int rr = 0; rr < RW; ++rr) {
    const int row = n0 + warp + rr * nwarp;
    if (row >= N) continue;
    const float ws = w_s[row * w_s_stride];
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        float v = acc[rr][m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) {
          T o = static_cast<T>(v * ws);
          if (bias != nullptr) o += static_cast<T>(bias[row]);
          out[(int64_t)m * N + row] = o;
        }
      }
    }
  }
}
// MS slot for a runtime M (1/2 -> 2 rows, 3 -> 3, 4 -> 4, 5..8 -> 8; M == 1
// keeps 1 so the single-token step does not pay for dead accumulator rows).
// S112 WP-B step b: M=3 used the MS=4 template, which still stages and reads a
// fourth row's worth of A (the `m < M` guard only skips its dot2, not the
// stage), so k=2's verify shape paid 33% dead A traffic.  MS=3 is exact.
inline int w8a16i_ms_for(int M) {
  return M <= 1 ? 1 : (M <= 2 ? 2 : (M == 3 ? 3 : (M <= 4 ? 4 : 8)));
}

// LDS budget for the staged-A arm: the S104/S105 56 KiB gate, overridable for
// the margin sweep only.
int w8a16i_lds_limit() {
  const char* e = std::getenv("VLLM_DCU_W8A16_INT8_MAX_KIB");
  const int kib = e != nullptr ? std::atoi(e) : 56;
  return (kib > 0 ? kib : 56) * 1024;
}

template <typename T>
void launch_gemv_w8a16i(int M, int N, int K, int rows, int nt, int w_s_stride,
                        const __half* a, const int8_t* w, const float* w_s,
                        const T* bias, T* out, hipStream_t stream) {
  const int nwarp = nt >> 6;
  const int rw = rows / nwarp;
  const int ms = w8a16i_ms_for(M);
  dim3 grid((N + rows - 1) / rows);
  dim3 block(nt);
  // The staged-A arm costs MS*K*2 bytes of dynamic LDS (one barrier) and only
  // runs where that fits the gate; otherwise A is read per (m, chunk) from
  // global (L2-resident) and the kernel needs no dynamic LDS at all.
  const bool stage =
      (size_t)ms * K * sizeof(__half) <= (size_t)w8a16i_lds_limit();
  const size_t smem = (size_t)ms * K * sizeof(__half);
  // A-source mode: 0 = per-(m, chunk) from global (no LDS), 1 = whole-A tile
  // (only where MS*K*2 fits), 2 = one 1024-element slice per row (8 KiB at
  // MS=4).  Default 2: it keeps the row-sharing of the staged arms without
  // their occupancy cost.  Env override is an A/B knob, not a product switch.
  static const int mode = []() {
    const char* e = std::getenv("VLLM_DCU_W8A16_INT8_MODE");
    if (e == nullptr) return 2;
    const int v = std::atoi(e);
    return (v >= 0 && v <= 2) ? v : 2;
  }();
  const size_t slice_smem = (size_t)ms * 1024 * sizeof(__half);
  // S112 WP-B: two-slot (double-buffered) A staging.  BUF=2 selects it, SLICE
  // sets its A-stage granularity (0 = auto: 2048 where two MS*SLICE*2 slots fit
  // the S104 56 KiB gate, else 1024).  A/B knobs while the WP-B gates run.
  static const int buf2 = []() {
    const char* e = std::getenv("VLLM_DCU_W8A16_INT8_BUF");
    if (e == nullptr) return 0;   // auto
    const int v = std::atoi(e);
    return (v == 1 || v == 2) ? v : 0;
  }();
  static const int slice_env = []() {
    const char* e = std::getenv("VLLM_DCU_W8A16_INT8_SLICE");
    if (e == nullptr) return 0;
    const int v = std::atoi(e);
    return (v == 1024 || v == 2048) ? v : 0;
  }();
  int dbl_slice = slice_env != 0
                      ? slice_env
                      : ((size_t)2 * ms * 2048 * sizeof(__half) <=
                                 (size_t)w8a16i_lds_limit()
                             ? 2048
                             : 1024);
  if ((size_t)2 * ms * dbl_slice * sizeof(__half) >
      (size_t)w8a16i_lds_limit())
    dbl_slice = 1024;
  // Auto policy from the WP-B sweep (same-window, rows=8, GB/s shipped ->
  // chosen arm): M=1 683->708, M=2 645->651 (two-slot wins), M=3 533->534 and
  // M=4 448->450 (shipped slice kernel, bit-identical code, wins), M=5
  // 307->341 and M=8 224->242 (two-slot wins again).  So two slots for the
  // draft shapes (MS <= 2) and the MS=8 template, the shipped single-buffer
  // slice kernel for MS=3/4.  BUF=1/2 force one arm for A/B; see
  // runs/s112/wpB_table.json.
  const bool want_dbl = buf2 == 2 || (buf2 == 0 && (ms <= 2 || ms >= 8));
  const bool dbl = mode == 2 && want_dbl && nt == 512 &&
                   (size_t)2 * ms * dbl_slice * sizeof(__half) <=
                       (size_t)w8a16i_lds_limit();
  const size_t dbl_smem = (size_t)2 * ms * dbl_slice * sizeof(__half);
#define VLLM_W8A16I_LAUNCH(RWv, MSv, STAGED)                                 \
  do {                                                                       \
    if (rw == 1)                                                             \
      w8a16i_gemv_wholea_kernel<1, MSv, STAGED, T>                            \
          <<<grid, block, STAGED ? smem : 0, stream>>>(                      \
              a, w, w_s, bias, out, M, N, K, rows, w_s_stride);              \
    else if (rw == 2)                                                        \
      w8a16i_gemv_wholea_kernel<2, MSv, STAGED, T>                            \
          <<<grid, block, STAGED ? smem : 0, stream>>>(                      \
              a, w, w_s, bias, out, M, N, K, rows, w_s_stride);              \
    else                                                                     \
      w8a16i_gemv_wholea_kernel<4, MSv, STAGED, T>                            \
          <<<grid, block, STAGED ? smem : 0, stream>>>(                      \
              a, w, w_s, bias, out, M, N, K, rows, w_s_stride);              \
  } while (0)
#define VLLM_W8A16I_SLICE(RWv, MSv)                                          \
  do {                                                                       \
    if (rw == 1)                                                             \
      w8a16i_gemv_slice_kernel<1, MSv, T>                                    \
          <<<grid, block, slice_smem, stream>>>(                             \
              a, w, w_s, bias, out, M, N, K, rows, w_s_stride);              \
    else if (rw == 2)                                                        \
      w8a16i_gemv_slice_kernel<2, MSv, T>                                    \
          <<<grid, block, slice_smem, stream>>>(                             \
              a, w, w_s, bias, out, M, N, K, rows, w_s_stride);              \
    else                                                                     \
      w8a16i_gemv_slice_kernel<4, MSv, T>                                    \
          <<<grid, block, slice_smem, stream>>>(                             \
              a, w, w_s, bias, out, M, N, K, rows, w_s_stride);              \
  } while (0)
#define VLLM_W8A16I2_LAUNCH(RWv, MSv)                                        \
  do {                                                                       \
    if (rw == 1) {                                                         \
      if (dbl_slice == 2048)                                               \
        w8a16i_gemv_slice2_kernel<1, MSv, 2048, 512, T>                    \
            <<<grid, block, dbl_smem, stream>>>(                           \
                a, w, w_s, bias, out, M, N, K, rows, w_s_stride);          \
      else                                                                 \
        w8a16i_gemv_slice2_kernel<1, MSv, 1024, 512, T>                    \
            <<<grid, block, dbl_smem, stream>>>(                           \
                a, w, w_s, bias, out, M, N, K, rows, w_s_stride);          \
    } else if (rw == 2) {                                                  \
      if (dbl_slice == 2048)                                               \
        w8a16i_gemv_slice2_kernel<2, MSv, 2048, 512, T>                    \
            <<<grid, block, dbl_smem, stream>>>(                           \
                a, w, w_s, bias, out, M, N, K, rows, w_s_stride);          \
      else                                                                 \
        w8a16i_gemv_slice2_kernel<2, MSv, 1024, 512, T>                    \
            <<<grid, block, dbl_smem, stream>>>(                           \
                a, w, w_s, bias, out, M, N, K, rows, w_s_stride);          \
    } else {                                                               \
      if (dbl_slice == 2048)                                               \
        w8a16i_gemv_slice2_kernel<4, MSv, 2048, 512, T>                    \
            <<<grid, block, dbl_smem, stream>>>(                           \
                a, w, w_s, bias, out, M, N, K, rows, w_s_stride);          \
      else                                                                 \
        w8a16i_gemv_slice2_kernel<4, MSv, 1024, 512, T>                    \
            <<<grid, block, dbl_smem, stream>>>(                           \
                a, w, w_s, bias, out, M, N, K, rows, w_s_stride);          \
    }                                                                      \
  } while (0)
#define VLLM_W8A16I_MS(MSv)                                                  \
  do {                                                                       \
    if (dbl)                                                                 \
      VLLM_W8A16I2_LAUNCH(2, MSv);                                           \
    else if (mode == 2 && rw == 1)                                           \
      VLLM_W8A16I_SLICE(2, MSv);                                             \
    else if (mode == 2 && nt == 512)                                         \
      VLLM_W8A16I2_LAUNCH(2, MSv);                                           \
    else if (stage && mode == 1)                                             \
      VLLM_W8A16I_LAUNCH(2, MSv, true);                                      \
    else                                                                     \
      VLLM_W8A16I_LAUNCH(2, MSv, false);                                     \
  } while (0)
  if (ms == 1) {
    VLLM_W8A16I_MS(1);
  } else if (ms == 2) {
    VLLM_W8A16I_MS(2);
  } else if (ms == 3) {
    VLLM_W8A16I_MS(3);
  } else if (ms == 4) {
    VLLM_W8A16I_MS(4);
  } else {
    VLLM_W8A16I_MS(8);
  }
#undef VLLM_W8A16I_MS
#undef VLLM_W8A16I2_LAUNCH
#undef VLLM_W8A16I_SLICE
#undef VLLM_W8A16I_LAUNCH
}

// LDS budget of the wholea arm.  The S104 fp16 arm's 56 KiB gate is kept as
// the default; the env override exists for the WP0 margin sweep only.
int int8_wholea_lds_limit() {
  const char* e = std::getenv("VLLM_DCU_INT8_WHOLEA_MAX_KIB");
  const int kib = e != nullptr ? std::atoi(e) : 56;
  return (kib > 0 ? kib : 56) * 1024;
}


// ---------------------------------------------------------------------------
// prefill path: M > 8 (the 32x64 / 64x64 tiles below)
// ---------------------------------------------------------------------------
// Each block computes a BM x BN tile of C[m, n] = sum_k A[m, k] * W[n, k]
// with both operands int8 and K-contiguous ("NN" layout, i.e. the native
// [N, K] compressed-tensors weight).
//
//   * K is walked in BK = 32 chunks (8 int32).  A/W tiles go
//     global -> registers -> LDS with double buffering, so the global load
//     of chunk s^1 overlaps the sdot4 work on chunk s.
//   * Each thread owns TM x TN accumulators and issues TM*TN `sdot4`s per
//     K word.  LDS traffic / compute = 4*TM*TN/(TM+TN) MAC per word; >= 10
//     keeps LDS off the critical path.
//   * The LDS row stride is KW + 1 = 9 words (not 8) so that the 16 reader
//     threads land on 16 distinct banks (9*t mod 32 is injective for
//     t = 0..15) -> no read bank conflicts.  The write side is at most
//     3-way, but writes happen 1/20th as often as reads.
//   * Out-of-range M/N/K are handled by zero-filling at staging time and
//     bounds checks at store time; no separate fallback kernel.

constexpr int kGBk = 32;
constexpr int kGKw = kGBk / 4;  // 8 int32 words per K chunk
constexpr int kGKp = kGKw + 1;  // 9 (padded stride)
constexpr int kGLogKw = 3;

template <int BM, int BN, int TM, int TN>
struct GConf {
  static constexpr int MG = BM / TM;  // threads along M
  static constexpr int NG = BN / TN;  // threads along N
  static constexpr int NT = MG * NG;
  static constexpr int AB = BM * kGKw;
  static constexpr int BB = BN * kGKw;
  static constexpr int AFRAGS = AB / NT;
  static constexpr int BFRAGS = BB / NT;
  static constexpr int FRAGS = AFRAGS + BFRAGS;
};

// Stage one K slice of the A/W tiles from global into registers (zero-fill
// out of range).
template <int BM, int BN, int TM, int TN>
__device__ __forceinline__ void gemm_load(const int8_t* __restrict__ A,
                                          const int8_t* __restrict__ W, int m0,
                                          int n0, int M, int N, int K, int K4,
                                          int k0, int tid,
                                          int32_t* __restrict__ dst) {
  using C = GConf<BM, BN, TM, TN>;
  const int32_t* __restrict__ ap =
      reinterpret_cast<const int32_t*>(A + (int64_t)m0 * K + k0);
  const int32_t* __restrict__ wp =
      reinterpret_cast<const int32_t*>(W + (int64_t)n0 * K + k0);
  const bool kfull = (k0 + kGBk) <= K;
#pragma unroll
  for (int u = 0; u < C::AFRAGS; ++u) {
    const int idx = tid + u * C::NT;
    const int r = idx >> kGLogKw;
    const int kw = idx & (kGKw - 1);
    int32_t v = 0;
    if (m0 + r < M && (kfull || (k0 + (kw + 1) * 4) <= K)) v = ap[(int64_t)r * K4 + kw];
    dst[u] = v;
  }
#pragma unroll
  for (int u = 0; u < C::BFRAGS; ++u) {
    const int idx = tid + u * C::NT;
    const int r = idx >> kGLogKw;
    const int kw = idx & (kGKw - 1);
    int32_t v = 0;
    if (n0 + r < N && (kfull || (k0 + (kw + 1) * 4) <= K)) v = wp[(int64_t)r * K4 + kw];
    dst[C::AFRAGS + u] = v;
  }
}

// Registers -> LDS (slice S).
template <int BM, int BN, int TM, int TN, int S>
__device__ __forceinline__ void gemm_store(int tid,
                                           const int32_t* __restrict__ src,
                                           int32_t (&As)[2][BM * kGKp],
                                           int32_t (&Bs)[2][BN * kGKp]) {
  using C = GConf<BM, BN, TM, TN>;
#pragma unroll
  for (int u = 0; u < C::AFRAGS; ++u) {
    const int idx = tid + u * C::NT;
    As[S][(idx >> kGLogKw) * kGKp + (idx & (kGKw - 1))] = src[u];
  }
#pragma unroll
  for (int u = 0; u < C::BFRAGS; ++u) {
    const int idx = tid + u * C::NT;
    Bs[S][(idx >> kGLogKw) * kGKp + (idx & (kGKw - 1))] = src[C::AFRAGS + u];
  }
}

// LDS slice S -> TM x TN int32 accumulators (one sdot4 = 4 int8 MACs).
template <int BM, int BN, int TM, int TN, int S>
__device__ __forceinline__ void gemm_compute(int tx, int ty,
                                             const int32_t (&As)[2][BM * kGKp],
                                             const int32_t (&Bs)[2][BN * kGKp],
                                             int (&acc)[TM][TN]) {
  using C = GConf<BM, BN, TM, TN>;
  const int32_t* __restrict__ as = As[S];
  const int32_t* __restrict__ bs = Bs[S];
#pragma unroll
  for (int u = 0; u < kGKw; ++u) {
    int32_t a[TM], b[TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) a[i] = as[(ty + C::MG * i) * kGKp + u];
#pragma unroll
    for (int j = 0; j < TN; ++j) b[j] = bs[(tx + C::NG * j) * kGKp + u];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        acc[i][j] = __builtin_amdgcn_sdot4(a[i], b[j], acc[i][j], false);
      }
    }
  }
}

template <int BM, int BN, int TM, int TN, typename T>
__global__ void __launch_bounds__((BM / TM) * (BN / TN)) w8a8_sdot4_gemm_kernel(
    const int8_t* __restrict__ A, const int8_t* __restrict__ W,
    const float* __restrict__ x_s, const float* __restrict__ w_s,
    const T* __restrict__ bias, T* __restrict__ C, int M, int N, int K,
    int x_s_stride, int w_s_stride) {
  using C_ = GConf<BM, BN, TM, TN>;
  constexpr int NT = C_::NT;
  constexpr int FRAGS = C_::FRAGS;
  static_assert((BM * kGKw) % NT == 0 && (BN * kGKw) % NT == 0,
                "tile/thread mismatch");

  __shared__ int32_t As[2][BM * kGKp];
  __shared__ int32_t Bs[2][BN * kGKp];

  const int tid = threadIdx.x;
  const int tx = tid % C_::NG;  // along N
  const int ty = tid / C_::NG;  // along M
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int K4 = K >> 2;
  const int NK = (K + kGBk - 1) / kGBk;

  int acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0;
  }

  int32_t f0[FRAGS], f1[FRAGS];
  gemm_load<BM, BN, TM, TN>(A, W, m0, n0, M, N, K, K4, 0, tid, f0);

  // Per iteration: store LDS(S) -> syncthreads -> issue the next global
  // load -> compute from LDS(S).  One syncthreads suffices: it also
  // guarantees the slice consumed by the previous compute is free to reuse.
  int kb = 0;
  for (; kb + 1 < NK; kb += 2) {
    gemm_store<BM, BN, TM, TN, 0>(tid, f0, As, Bs);
    __syncthreads();
    // NOTE: k0 is a *byte* offset into the K dimension, not a slice index.
    gemm_load<BM, BN, TM, TN>(A, W, m0, n0, M, N, K, K4, (kb + 1) * kGBk, tid, f1);
    gemm_compute<BM, BN, TM, TN, 0>(tx, ty, As, Bs, acc);

    gemm_store<BM, BN, TM, TN, 1>(tid, f1, As, Bs);
    __syncthreads();
    gemm_load<BM, BN, TM, TN>(A, W, m0, n0, M, N, K, K4, (kb + 2) * kGBk, tid, f0);
    gemm_compute<BM, BN, TM, TN, 1>(tx, ty, As, Bs, acc);
  }
  if (kb < NK) {  // odd NK: the leftover slice is number 0 (kb is even here)
    gemm_store<BM, BN, TM, TN, 0>(tid, f0, As, Bs);
    __syncthreads();
    gemm_compute<BM, BN, TM, TN, 0>(tx, ty, As, Bs, acc);
  }

  // Epilogue: identical order to triton_scaled_mm -- (acc * x_s) * w_s,
  // then cast to the output dtype, then add bias.
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + C_::MG * i;
    if (row >= M) continue;
    const float sa = x_s[row * x_s_stride];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = n0 + tx + C_::NG * j;
      if (col >= N) continue;
      const float v = static_cast<float>(acc[i][j]) * sa * w_s[col * w_s_stride];
      T o = static_cast<T>(v);
      if (bias != nullptr) o += static_cast<T>(bias[col]);
      C[(int64_t)row * N + col] = o;
    }
  }
}

template <int BM, int BN, int TM, int TN, typename T>
void launch_gemm(int M, int N, int K, int x_s_stride, int w_s_stride,
                 const int8_t* A, const int8_t* W, const float* x_s,
                 const float* w_s, const T* bias, T* C, hipStream_t stream) {
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 block((BM / TM) * (BN / TN));
  w8a8_sdot4_gemm_kernel<BM, BN, TM, TN, T><<<grid, block, 0, stream>>>(
      A, W, x_s, w_s, bias, C, M, N, K, x_s_stride, w_s_stride);
}

// Scale contract (shared with csrc/rocm/fp8_emu_gemm.cu):
//   * x_s may hold M elements (dynamic per-token) or 1 (static per-tensor);
//   * w_s may hold N elements (per-channel) or 1 (per-tensor).
// A 1-element scale is addressed with stride 0.
void check_common(const torch::Tensor& xq, const torch::Tensor& w,
                  const torch::Tensor& x_s, const torch::Tensor& w_s,
                  const std::optional<torch::Tensor>& bias,
                  at::ScalarType out_dtype, int& x_s_stride, int& w_s_stride) {
  TORCH_CHECK(xq.is_cuda() && w.is_cuda() && x_s.is_cuda() && w_s.is_cuda(),
              "w8a8_sdot4: all tensors must be on the GPU");
  TORCH_CHECK(xq.scalar_type() == at::kChar && w.scalar_type() == at::kChar,
              "w8a8_sdot4: xq/w must be int8");
  TORCH_CHECK(x_s.scalar_type() == at::kFloat && w_s.scalar_type() == at::kFloat,
              "w8a8_sdot4: scales must be float32");
  TORCH_CHECK(xq.is_contiguous() && w.is_contiguous() && x_s.is_contiguous() &&
                  w_s.is_contiguous(),
              "w8a8_sdot4: tensors must be contiguous");
  TORCH_CHECK(w.size(1) == xq.size(1), "w8a8_sdot4: K mismatch: xq K=",
              xq.size(1), " w K=", w.size(1));
  TORCH_CHECK(x_s.numel() == xq.size(0) || x_s.numel() == 1,
              "w8a8_sdot4: x_s must have M or 1 elements, got ", x_s.numel());
  TORCH_CHECK(w_s.numel() == w.size(0) || w_s.numel() == 1,
              "w8a8_sdot4: w_s must have N or 1 elements, got ", w_s.numel());
  TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16 ||
                  out_dtype == at::kFloat,
              "w8a8_sdot4: unsupported out dtype ", out_dtype);
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->numel() == w.size(0),
                "w8a8_sdot4: bias must be a contiguous GPU tensor of N elements");
    TORCH_CHECK(bias->scalar_type() == out_dtype,
                "w8a8_sdot4: bias dtype must match out dtype");
  }
  x_s_stride = x_s.numel() == 1 ? 0 : 1;
  w_s_stride = w_s.numel() == 1 ? 0 : 1;
}

}  // namespace

torch::Tensor w8a8_sdot4_gemv(torch::Tensor xq, torch::Tensor w,
                              torch::Tensor x_s, torch::Tensor w_s,
                              std::optional<torch::Tensor> bias,
                              at::ScalarType out_dtype, int64_t nthreads) {
  int x_s_stride = 1, w_s_stride = 1;
  check_common(xq, w, x_s, w_s, bias, out_dtype, x_s_stride, w_s_stride);
  const int64_t M = xq.size(0), K = xq.size(1), N = w.size(0);
  TORCH_CHECK(K % 4 == 0, "w8a8_sdot4: K must be a multiple of 4, got ", K);
  TORCH_CHECK(M >= 1 && M <= kMsMax, "w8a8_sdot4: M must be in [1,", kMsMax,
              "] for the GEMV path, got ", M);
  TORCH_CHECK(nthreads > 0 && nthreads <= kNtMax &&
                  (nthreads & (nthreads - 1)) == 0,
              "w8a8_sdot4: nthreads must be a power of two <= ", kNtMax);

  const c10::cuda::CUDAGuard guard(xq.device());
  auto out = at::empty({M, N}, x_s.options().dtype(out_dtype));
  const void* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) bias_ptr = bias->data_ptr();

  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const int nt = static_cast<int>(nthreads);
  const int K4 = static_cast<int>(K / 4);

  // Plain (non-template) data_ptr() + reinterpret_cast: the templated
  // const_data_ptr<T>() instantiations are not exported by this libtorch.
  const int8_t* xq_p = reinterpret_cast<const int8_t*>(xq.data_ptr());
  const int8_t* w_p = reinterpret_cast<const int8_t*>(w.data_ptr());
  const float* xs_p = reinterpret_cast<const float*>(x_s.data_ptr());
  const float* ws_p = reinterpret_cast<const float*>(w_s.data_ptr());

  switch (out.scalar_type()) {
    case at::kBFloat16:
      launch_gemv<at::BFloat16>(
          M, N, K4, nt, x_s_stride, w_s_stride, xq_p, w_p, xs_p, ws_p,
          reinterpret_cast<const at::BFloat16*>(bias_ptr),
          reinterpret_cast<at::BFloat16*>(out.data_ptr()), stream);
      break;
    case at::kHalf:
      launch_gemv<at::Half>(M, N, K4, nt, x_s_stride, w_s_stride, xq_p, w_p,
                            xs_p, ws_p,
                            reinterpret_cast<const at::Half*>(bias_ptr),
                            reinterpret_cast<at::Half*>(out.data_ptr()), stream);
      break;
    default:
      launch_gemv<float>(M, N, K4, nt, x_s_stride, w_s_stride, xq_p, w_p, xs_p,
                         ws_p, reinterpret_cast<const float*>(bias_ptr),
                         reinterpret_cast<float*>(out.data_ptr()), stream);
      break;
  }
  return out;
}


// S105 WP-B3: whole-row activation GEMV for decode.  `rows` is the number of
// output rows (of W) per CTA; 0 picks 2 per 64-lane wavefront.  The LDS gate
// is `MS*K <= 56 KiB` (env override exists only for the WP0 margin sweep), so
// K=5120/M=4 gets 3 blocks/CU while K=8704/M=4 still fits one.
torch::Tensor w8a8_sdot4_gemv_wholea(torch::Tensor xq, torch::Tensor w,
                                     torch::Tensor x_s, torch::Tensor w_s,
                                     std::optional<torch::Tensor> bias,
                                     at::ScalarType out_dtype,
                                     int64_t nthreads, int64_t rows) {
  int x_s_stride = 1, w_s_stride = 1;
  check_common(xq, w, x_s, w_s, bias, out_dtype, x_s_stride, w_s_stride);
  const int64_t M = xq.size(0), K = xq.size(1), N = w.size(0);
  TORCH_CHECK(K % 16 == 0, "w8a8_sdot4 wholea: K must be a multiple of 16, got ",
              K);
  TORCH_CHECK(M >= 2 && M <= kMsMax,
              "w8a8_sdot4 wholea: M must be in [2,", kMsMax, "], got ", M);
  TORCH_CHECK(nthreads > 0 && nthreads <= kNtMax &&
                  (nthreads & (nthreads - 1)) == 0 && (nthreads % 64) == 0,
              "w8a8_sdot4 wholea: nthreads must be a multiple of 64, power of "
              "two, <= ", kNtMax, ", got ", nthreads);
  const int nt = static_cast<int>(nthreads);
  const int nwarp = nt >> 6;
  int r = static_cast<int>(rows);
  if (r <= 0) r = 2 * nwarp;
  TORCH_CHECK(r % nwarp == 0,
              "w8a8_sdot4 wholea: rows must be a multiple of nthreads/64, got ",
              r);
  const int rw = r / nwarp;
  TORCH_CHECK(rw >= 1 && rw <= 4,
              "w8a8_sdot4 wholea: rows/nwarp must be 1..4, got ", rw);
  const int ms = M <= 2 ? 2 : (M <= 4 ? 4 : 8);
  const size_t smem = (size_t)ms * K;
  TORCH_CHECK(static_cast<int64_t>(smem) <= int64_t(int8_wholea_lds_limit()),
              "w8a8_sdot4 wholea: LDS ", smem, " B over gate ",
              int8_wholea_lds_limit(), " B (MS=", ms, ", K=", K, ")");

  const c10::cuda::CUDAGuard guard(xq.device());
  auto out = at::empty({M, N}, x_s.options().dtype(out_dtype));
  const void* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) bias_ptr = bias->data_ptr();

  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const int8_t* a = reinterpret_cast<const int8_t*>(xq.data_ptr());
  const int8_t* w_p = reinterpret_cast<const int8_t*>(w.data_ptr());
  const float* xs = reinterpret_cast<const float*>(x_s.data_ptr());
  const float* ws = reinterpret_cast<const float*>(w_s.data_ptr());
  const int Mi = static_cast<int>(M), Ni = static_cast<int>(N),
            Ki = static_cast<int>(K);

  switch (out.scalar_type()) {
    case at::kBFloat16:
      launch_gemv_wholea<at::BFloat16>(
          Mi, Ni, Ki, r, nt, x_s_stride, w_s_stride, a, w_p, xs, ws,
          reinterpret_cast<const at::BFloat16*>(bias_ptr),
          reinterpret_cast<at::BFloat16*>(out.data_ptr()), stream);
      break;
    case at::kHalf:
      launch_gemv_wholea<at::Half>(
          Mi, Ni, Ki, r, nt, x_s_stride, w_s_stride, a, w_p, xs, ws,
          reinterpret_cast<const at::Half*>(bias_ptr),
          reinterpret_cast<at::Half*>(out.data_ptr()), stream);
      break;
    default:
      launch_gemv_wholea<float>(
          Mi, Ni, Ki, r, nt, x_s_stride, w_s_stride, a, w_p, xs, ws,
          reinterpret_cast<const float*>(bias_ptr),
          reinterpret_cast<float*>(out.data_ptr()), stream);
      break;
  }
  return out;
}

// S110: W8A16-int8 decode entry.  `a` is fp16 [M, K] and is never quantized;
// `w` is the per-channel int8 weight (the `Gfx906Sdot4Int8ScaledMMLinearKernel`
// layout: [N, K] int8 + `w_s` [N] fp32), dequantized inside the kernel.  The
// arithmetic is W8A16 semantics, which the production decode arm already uses
// (fp8 there, int8 here): no activation scale is accepted, and `w_s` is
// per-channel only (no block-128 fold).
torch::Tensor w8a16_sdot4i_gemv_wholea(torch::Tensor a, torch::Tensor w,
                                       torch::Tensor w_s,
                                       std::optional<torch::Tensor> bias,
                                       at::ScalarType out_dtype,
                                       int64_t nthreads, int64_t rows) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda() && w_s.is_cuda(),
              "w8a16_sdot4i: all tensors must be on the GPU");
  TORCH_CHECK(a.scalar_type() == at::kHalf,
              "w8a16_sdot4i: `a` must be float16 (W8A16 contract), got ",
              a.scalar_type());
  TORCH_CHECK(w.scalar_type() == at::kChar,
              "w8a16_sdot4i: `w` must be int8, got ", w.scalar_type());
  TORCH_CHECK(w_s.scalar_type() == at::kFloat,
              "w8a16_sdot4i: `w_s` must be float32");
  TORCH_CHECK(a.is_contiguous() && w.is_contiguous() && w_s.is_contiguous(),
              "w8a16_sdot4i: tensors must be contiguous");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2,
              "w8a16_sdot4i: a and w must be 2-D");
  const int64_t M = a.size(0), K = a.size(1), N = w.size(0);
  TORCH_CHECK(w.size(1) == K, "w8a16_sdot4i: K mismatch: a K=", K,
              " w K=", w.size(1));
  TORCH_CHECK(K % 16 == 0, "w8a16_sdot4i: K must be a multiple of 16, got ", K);
  TORCH_CHECK(M >= 1 && M <= kMsMax,
              "w8a16_sdot4i: M must be in [1,", kMsMax, "], got ", M);
  TORCH_CHECK(nthreads > 0 && nthreads <= kNtMax &&
                  (nthreads & (nthreads - 1)) == 0 && (nthreads % 64) == 0,
              "w8a16_sdot4i: nthreads must be a multiple of 64, power of two, "
              "<=", kNtMax, ", got ", nthreads);
  TORCH_CHECK(w_s.numel() == N || w_s.numel() == 1,
              "w8a16_sdot4i: w_s must have N or 1 elements, got ",
              w_s.numel());
  TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16 ||
                  out_dtype == at::kFloat,
              "w8a16_sdot4i: unsupported out dtype ", out_dtype);
  // A is read as 16 B uint4 (2 per (m, chunk)), so it must be 16 B aligned.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0,
              "w8a16_sdot4i: `a` must be 16-byte aligned; call .contiguous() "
              "on an odd-element view");
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->numel() == N,
                "w8a16_sdot4i: bias must be a contiguous GPU tensor of N "
                "elements");
    TORCH_CHECK(bias->scalar_type() == out_dtype,
                "w8a16_sdot4i: bias dtype must match out dtype");
  }

  const int nt = static_cast<int>(nthreads);
  const int nwarp = nt >> 6;
  int r = static_cast<int>(rows);
  if (r <= 0) r = 2 * nwarp;
  TORCH_CHECK(r % nwarp == 0,
              "w8a16_sdot4i: rows must be a multiple of nthreads/64, got ", r);
  const int rw = r / nwarp;
  TORCH_CHECK(rw >= 1 && rw <= 4,
              "w8a16_sdot4i: rows/nwarp must be 1..4, got ", rw);

  const c10::cuda::CUDAGuard guard(a.device());
  auto out = at::empty({M, N}, a.options().dtype(out_dtype));
  const void* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) bias_ptr = bias->data_ptr();
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();

  const __half* a_p = reinterpret_cast<const __half*>(a.data_ptr());
  const int8_t* w_p = reinterpret_cast<const int8_t*>(w.data_ptr());
  const float* ws_p = reinterpret_cast<const float*>(w_s.data_ptr());
  const int w_s_stride = w_s.numel() == 1 ? 0 : 1;
  const int Mi = static_cast<int>(M), Ni = static_cast<int>(N),
            Ki = static_cast<int>(K);

  switch (out.scalar_type()) {
    case at::kBFloat16:
      launch_gemv_w8a16i<at::BFloat16>(
          Mi, Ni, Ki, r, nt, w_s_stride, a_p, w_p, ws_p,
          reinterpret_cast<const at::BFloat16*>(bias_ptr),
          reinterpret_cast<at::BFloat16*>(out.data_ptr()), stream);
      break;
    case at::kHalf:
      launch_gemv_w8a16i<at::Half>(
          Mi, Ni, Ki, r, nt, w_s_stride, a_p, w_p, ws_p,
          reinterpret_cast<const at::Half*>(bias_ptr),
          reinterpret_cast<at::Half*>(out.data_ptr()), stream);
      break;
    default:
      launch_gemv_w8a16i<float>(
          Mi, Ni, Ki, r, nt, w_s_stride, a_p, w_p, ws_p,
          reinterpret_cast<const float*>(bias_ptr),
          reinterpret_cast<float*>(out.data_ptr()), stream);
      break;
  }
  return out;
}

torch::Tensor w8a8_sdot4_gemm(torch::Tensor xq, torch::Tensor w,
                              torch::Tensor x_s, torch::Tensor w_s,
                              std::optional<torch::Tensor> bias,
                              at::ScalarType out_dtype, int64_t cfg) {
  int x_s_stride = 1, w_s_stride = 1;
  check_common(xq, w, x_s, w_s, bias, out_dtype, x_s_stride, w_s_stride);
  const int64_t M = xq.size(0), K = xq.size(1), N = w.size(0);
  TORCH_CHECK(K % 4 == 0 && K >= 4,
              "w8a8_sdot4: K must be a positive multiple of 4, got ", K);
  TORCH_CHECK(M >= 1, "w8a8_sdot4: M must be >= 1");
  TORCH_CHECK(cfg >= 0 && cfg <= 4, "w8a8_sdot4: cfg must be 0..4, got ", cfg);

  const c10::cuda::CUDAGuard guard(xq.device());
  auto out = at::empty({M, N}, x_s.options().dtype(out_dtype));
  const void* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) bias_ptr = bias->data_ptr();

  int c = static_cast<int>(cfg);
  if (c == 0) c = (M <= 32) ? 1 : 2;  // tuned: 32x64 for shallow M, else 64x64

  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const int8_t* A = reinterpret_cast<const int8_t*>(xq.data_ptr());
  const int8_t* W = reinterpret_cast<const int8_t*>(w.data_ptr());
  const float* xs = reinterpret_cast<const float*>(x_s.data_ptr());
  const float* ws = reinterpret_cast<const float*>(w_s.data_ptr());
  const int Mi = static_cast<int>(M), Ni = static_cast<int>(N),
            Ki = static_cast<int>(K);

#define VLLM_SDOT4_GEMM_CASE(CFG, BM, BN, TM, TN, T)                       \
  case CFG:                                                               \
    launch_gemm<BM, BN, TM, TN, T>(                                       \
        Mi, Ni, Ki, x_s_stride, w_s_stride, A, W, xs, ws,                  \
        reinterpret_cast<const T*>(bias_ptr),                             \
        reinterpret_cast<T*>(out.data_ptr()), stream);                    \
    break

  switch (out.scalar_type()) {
    case at::kBFloat16:
      switch (c) {
        VLLM_SDOT4_GEMM_CASE(1, 32, 64, 4, 4, at::BFloat16);
        VLLM_SDOT4_GEMM_CASE(2, 64, 64, 4, 4, at::BFloat16);
        VLLM_SDOT4_GEMM_CASE(3, 64, 128, 4, 8, at::BFloat16);
        default:
          launch_gemm<128, 128, 8, 8, at::BFloat16>(
              Mi, Ni, Ki, x_s_stride, w_s_stride, A, W, xs, ws,
              reinterpret_cast<const at::BFloat16*>(bias_ptr),
              reinterpret_cast<at::BFloat16*>(out.data_ptr()), stream);
          break;
      }
      break;
    case at::kHalf:
      switch (c) {
        VLLM_SDOT4_GEMM_CASE(1, 32, 64, 4, 4, at::Half);
        VLLM_SDOT4_GEMM_CASE(2, 64, 64, 4, 4, at::Half);
        VLLM_SDOT4_GEMM_CASE(3, 64, 128, 4, 8, at::Half);
        default:
          launch_gemm<128, 128, 8, 8, at::Half>(
              Mi, Ni, Ki, x_s_stride, w_s_stride, A, W, xs, ws,
              reinterpret_cast<const at::Half*>(bias_ptr),
              reinterpret_cast<at::Half*>(out.data_ptr()), stream);
          break;
      }
      break;
    default:
      switch (c) {
        VLLM_SDOT4_GEMM_CASE(1, 32, 64, 4, 4, float);
        VLLM_SDOT4_GEMM_CASE(2, 64, 64, 4, 4, float);
        VLLM_SDOT4_GEMM_CASE(3, 64, 128, 4, 8, float);
        default:
          launch_gemm<128, 128, 8, 8, float>(
              Mi, Ni, Ki, x_s_stride, w_s_stride, A, W, xs, ws,
              reinterpret_cast<const float*>(bias_ptr),
              reinterpret_cast<float*>(out.data_ptr()), stream);
          break;
      }
      break;
  }
#undef VLLM_SDOT4_GEMM_CASE
  return out;
}

// ---------------------------------------------------------------------------
// Meta (fake tensor) implementations, so the ops survive `torch.compile`
// tracing without a graph break.  The shapes are fully determined by the
// arguments, so no computation is needed.
// ---------------------------------------------------------------------------

torch::Tensor w8a8_sdot4_gemv_meta(torch::Tensor xq, torch::Tensor w,
                                   torch::Tensor x_s, torch::Tensor w_s,
                                   std::optional<torch::Tensor> bias,
                                   at::ScalarType out_dtype, int64_t nthreads) {
  return at::empty({xq.size(0), w.size(0)}, xq.options().dtype(out_dtype));
}


torch::Tensor w8a8_sdot4_gemv_wholea_meta(torch::Tensor xq, torch::Tensor w,
                                          torch::Tensor x_s,
                                          torch::Tensor w_s,
                                          std::optional<torch::Tensor> bias,
                                          at::ScalarType out_dtype,
                                          int64_t nthreads, int64_t rows) {
  (void)nthreads;
  (void)rows;
  return at::empty({xq.size(0), w.size(0)}, xq.options().dtype(out_dtype));
}

torch::Tensor w8a16_sdot4i_gemv_wholea_meta(
    torch::Tensor a, torch::Tensor w, torch::Tensor w_s,
    std::optional<torch::Tensor> bias, at::ScalarType out_dtype,
    int64_t nthreads, int64_t rows) {
  (void)bias;
  (void)nthreads;
  (void)rows;
  return at::empty({a.size(0), w.size(0)}, a.options().dtype(out_dtype));
}

torch::Tensor w8a8_sdot4_gemm_meta(torch::Tensor xq, torch::Tensor w,
                                   torch::Tensor x_s, torch::Tensor w_s,
                                   std::optional<torch::Tensor> bias,
                                   at::ScalarType out_dtype, int64_t cfg) {
  return at::empty({xq.size(0), w.size(0)}, xq.options().dtype(out_dtype));
}
