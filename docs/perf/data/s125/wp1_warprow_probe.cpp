// S125 WP1: does the warp-per-row geometry still win on the PRODUCTION layout?
//
// The S124 levers probe measured warp-per-row 1.28x / 1.49x at M=4 / M=8, but
// on a different layout (packed-132B weights with the block scale inline, fp8
// activations widened on the fly, N=K=4096).  This probe re-runs the
// comparison on what the shipped kernel actually reads:
//
//   * W  = [N, K] fp8 rows with stride `w_stride` (padded), block_k = 128
//   * w_s= [cdiv(N, block_n), nkb] independent scale matrix (block_n = 128)
//   * A  = [M, K] fp16 (W8A16: the production decode weight leg)
//   * widen = 256-entry LDS LUT (S124 P2: de-LUT loses on every geometry)
//
// Arms
//   stream     : verbatim copy of the shipped `fp8_emu_gemv_stream_block_kernel`
//                slice body (PF=2, RW=1, LUT), launched with the rows/nt the
//                host selector actually picks: rows=4/nt=256 for M<=4,
//                rows=8/nt=512 for M>=5 (S117 ROWS_HI truth table).
//   stream-kA  : same body, per-slice A staging deleted (barriers kept) --
//                H1's upper bound on staging + barrier cost.
//   warprow1   : one warp per W row, one uint32 (4 codes) per lane per 128-code
//                block (the levers `g_warp` geometry, production layout).
//   warprow4   : one warp per W row, one uint4 (4 blocks = 16 codes) per lane.
//   warprowR8  : one warp owns 8 W rows, the A chunk stays in registers (A read
//                once per 8 rows instead of once per row).
//   cta-stride : CTA strides the row + LDS tree reduce (the S124 reference).
//
// Build / run (see .s125/run.sh):
//   hipcc -O3 --offload-arch=gfx906 -I csrc this.cpp -o wp1 && ./wp1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "rocm/gfx906_emu_common.cuh"

using namespace vllm::gfx906_emu;

constexpr int kSlice = 1024;  // kStreamSlice
constexpr int kChunk = 16;    // kStreamChunk

// ---------------------------------------------------------------------------
// arm 1: the shipped streaming GEMV slice body (FP8 stream, W8A16)
// ---------------------------------------------------------------------------
// ASTAGE: 0 = shipped per-slice A staging into LDS + barriers,
//         1 = staging deleted (probe-only upper bound on staging cost),
//         2 = A read straight from global/L2, no staging, no slice barriers
//             (the slice geometry kept intact -- this is H1's actual fix).
template <int MS, int ASTAGE, bool EXACT = false>
__global__ void stream_kernel(const __half* __restrict__ a,
                              const uint8_t* __restrict__ w,
                              const float* __restrict__ w_s,
                              const __half* __restrict__ lut,
                              __half* __restrict__ out, int M, int N, int K,
                              int64_t w_stride, int rows, int nkb,
                              int block_n) {
  extern __shared__ __align__(16) uint32_t dyn[];
  __half* sA = reinterpret_cast<__half*>(dyn);  // [MS][kSlice] (ASTAGE 0/1)
  // The folded scales follow the A stage; the global-A arm allocates no stage,
  // so they sit at the base there.
  float* sscale = reinterpret_cast<float*>(
      ASTAGE == 2 ? dyn : (uint32_t*)(sA + (int64_t)MS * kSlice));
  __shared__ __half sl[256];

  const int t = threadIdx.x, nt = blockDim.x;
  const int lane = t & 63, warp = t >> 6;
  static_assert(kSlice / kChunk == 64, "one W uint4 per lane per slice");
  constexpr int kSliceV8 = kSlice / 8;
  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);

  fp8_lut_stage(sl, lut, nt);
  {
    const float* __restrict__ wsr = w_s + (int64_t)(n0 / block_n) * nkb;
    const int mtot = EXACT ? MS : M;
    for (int i = t; i < mtot * nkb; i += nt) sscale[i] = wsr[i % nkb];
  }
  __syncthreads();

  float acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0.f;

  uint4 pf[2];
#pragma unroll
  for (int pre = 0; pre < 2; ++pre) {
    const int sp = pre * kSlice;
    const int row = n0 + warp;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (row < N && sp + lane * kChunk < K)
      v = wv[(((int64_t)row * w_stride) >> 4) + (sp >> 4) + lane];
    pf[pre] = v;
  }

#define SLICE(S0, B, REFILL, FULL)                                            \
  do {                                                                        \
    const int s0_ = (S0);                                                     \
    const int sl_el_ = min(kSlice, K - s0_);                                  \
    const int totc_ = sl_el_ >> 4;                                            \
    if (ASTAGE == 0) {                                                        \
      const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);       \
      uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);                  \
      const int full_ = sl_el_ >> 3;                                          \
      const int mrows_ = EXACT ? MS : M;                                      \
      for (int i = t; i < mrows_ * kSliceV8; i += nt) {                       \
        const int m = i / kSliceV8;                                           \
        const int v = i - m * kSliceV8;                                       \
        uint4 val = make_uint4(0u, 0u, 0u, 0u);                               \
        if (v < full_) val = av[m * (K >> 3) + (s0_ >> 3) + v];               \
        sv[m * kSliceV8 + v] = val;                                           \
      }                                                                       \
    }                                                                         \
    if (ASTAGE != 2) __syncthreads();                                         \
    const int row = n0 + warp;                                                \
    {                                                                         \
      uint4 vvc = pf[B];                                                      \
      const int s2_ = (REFILL);                                               \
      uint4 vn = make_uint4(0u, 0u, 0u, 0u);                                  \
      if (s2_ < K && row < N && s2_ + lane * kChunk < K)                      \
        vn = wv[(((int64_t)row * w_stride) >> 4) + (s2_ >> 4) + lane];        \
      pf[B] = vn;                                                             \
      if (row < N) {                                                          \
        if (!(FULL) && lane >= totc_) {                                       \
        } else {                                                              \
          const int kbc = ((s0_ >> 4) + lane) >> 3;                           \
          uint32_t p[8];                                                      \
          fp8x4_to_f16x2x2(sl, vvc.x, p[0], p[1]);                            \
          fp8x4_to_f16x2x2(sl, vvc.y, p[2], p[3]);                            \
          fp8x4_to_f16x2x2(sl, vvc.z, p[4], p[5]);                            \
          fp8x4_to_f16x2x2(sl, vvc.w, p[6], p[7]);                            \
          _Pragma("unroll") for (int m = 0; m < MS; ++m) {                    \
            if (EXACT || m < M) {                                             \
              const uint4* __restrict__ ap = reinterpret_cast<const uint4*>(  \
                  ASTAGE == 2 ? (a + (int64_t)m * K + s0_ +                   \
                                 (int64_t)lane * kChunk)                       \
                              : (sA + (int64_t)m * kSlice +                   \
                                 (int64_t)lane * kChunk));                     \
              const uint4 xa = ap[0], xb = ap[1];                             \
              float l = 0.f;                                                  \
              l = dot2(p[0], xa.x, l);                                        \
              l = dot2(p[1], xa.y, l);                                        \
              l = dot2(p[2], xa.z, l);                                        \
              l = dot2(p[3], xa.w, l);                                        \
              l = dot2(p[4], xb.x, l);                                        \
              l = dot2(p[5], xb.y, l);                                        \
              l = dot2(p[6], xb.z, l);                                        \
              l = dot2(p[7], xb.w, l);                                        \
              acc[m] += l * sscale[m * nkb + kbc];                            \
            }                                                                 \
          }                                                                   \
        }                                                                     \
      }                                                                       \
    }                                                                         \
    if (ASTAGE != 2) __syncthreads();                                         \
  } while (0)

  int s0 = 0;
  for (; s0 + 2 * kSlice <= K; s0 += 2 * kSlice) {
    SLICE(s0, 0, s0 + 2 * kSlice, true);
    SLICE(s0 + kSlice, 1, s0 + 3 * kSlice, true);
  }
  if (s0 < K) {
    SLICE(s0, 0, s0 + 2 * kSlice, false);
    s0 += kSlice;
    if (s0 < K) SLICE(s0, 1, s0 + 2 * kSlice, false);
  }
#undef SLICE

  // Cross-lane reduction inside the 64-lane unit; lane 0 owns the row (this is
  // the shipped kernel's reduce: shuffle, not an LDS tree over the block).
  const int row = n0 + warp;
  if (row < N) {
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (EXACT || m < M) {
        float v = acc[m];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) out[(int64_t)m * N + row] = (__half)v;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// arm 2: warp-per-row.  WL = 1: lane reads 4 codes of the current 128-code
// block.  WL = 4: lane reads one uint4 covering 4 blocks (16 codes).
// ---------------------------------------------------------------------------
// NKB > 0 pins the K walk to a compile-time trip count.  The levers probe
// (S124) had `for (blk = 0; blk < 4096/128; ...)` -- 32 iterations known at
// compile time, so the loop unrolled and the addressing hoisted; a runtime
// `nkb` forbids that.  This variant measures how much of the warp-row result
// was the constant trip count rather than the geometry.
template <int MS, int WL, bool EXACT = false, int NKB = -1>
__global__ void warprow_kernel(const __half* __restrict__ a,
                               const uint8_t* __restrict__ w,
                               const float* __restrict__ w_s,
                               const __half* __restrict__ lut,
                               __half* __restrict__ out, int M, int N, int K,
                               int64_t w_stride, int nkb, int block_n) {
  __shared__ __half sl[256];
  fp8_lut_stage(sl, lut, blockDim.x);
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (n >= N) return;
  const float* __restrict__ wsr = w_s + (int64_t)(n / block_n) * nkb;
  const uint8_t* __restrict__ wrow = w + (int64_t)n * w_stride;

  float acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0.f;

  const int kb_end = NKB > 0 ? NKB : nkb;
  if (WL == 1) {
    for (int kb = 0; kb < kb_end; ++kb) {
      const uint32_t wv = *reinterpret_cast<const uint32_t*>(
          wrow + (int64_t)kb * 128 + lane * 4);
      const float s = wsr[kb];
      uint32_t p0, p1;
      fp8x4_to_f16x2x2(sl, wv, p0, p1);
#pragma unroll
      for (int m = 0; m < MS; ++m) {
        if (EXACT || m < M) {
          const uint2 x = *reinterpret_cast<const uint2*>(
              a + (int64_t)m * K + (int64_t)kb * 128 + lane * 4);
          acc[m] += (dot2(p0, x.x, 0.f) + dot2(p1, x.y, 0.f)) * s;
        }
      }
    }
  } else {
    const int k4n = kb_end / 4;
    for (int k4 = 0; k4 < k4n; ++k4) {
      const int64_t kb0 = (int64_t)k4 * 512 + lane * 16;  // code offset
      const uint4 wv = *reinterpret_cast<const uint4*>(wrow + kb0);
      const float s = wsr[k4 * 4 + (lane >> 3)];
      uint32_t p[8];
      fp8x4_to_f16x2x2(sl, wv.x, p[0], p[1]);
      fp8x4_to_f16x2x2(sl, wv.y, p[2], p[3]);
      fp8x4_to_f16x2x2(sl, wv.z, p[4], p[5]);
      fp8x4_to_f16x2x2(sl, wv.w, p[6], p[7]);
      const int64_t koff = kb0;  // code offset == fp16 element offset in A
#pragma unroll
      for (int m = 0; m < MS; ++m) {
        if (EXACT || m < M) {
          const uint4 x0 = *reinterpret_cast<const uint4*>(
              a + (int64_t)m * K + koff);
          const uint4 x1 = *reinterpret_cast<const uint4*>(
              a + (int64_t)m * K + koff + 8);
          float l = 0.f;
          l = dot2(p[0], x0.x, l);
          l = dot2(p[1], x0.y, l);
          l = dot2(p[2], x0.z, l);
          l = dot2(p[3], x0.w, l);
          l = dot2(p[4], x1.x, l);
          l = dot2(p[5], x1.y, l);
          l = dot2(p[6], x1.z, l);
          l = dot2(p[7], x1.w, l);
          acc[m] += l * s;
        }
      }
    }
    // Tail: the blocks K/128 leaves over when nkb % 4 != 0 (K = 4352 -> 2).
    for (int kb = k4n * 4; kb < kb_end; ++kb) {
      const uint32_t wv = *reinterpret_cast<const uint32_t*>(
          wrow + (int64_t)kb * 128 + lane * 4);
      const float s = wsr[kb];
      uint32_t p0, p1;
      fp8x4_to_f16x2x2(sl, wv, p0, p1);
#pragma unroll
      for (int m = 0; m < MS; ++m) {
        if (EXACT || m < M) {
          const uint2 x = *reinterpret_cast<const uint2*>(
              a + (int64_t)m * K + (int64_t)kb * 128 + lane * 4);
          acc[m] += (dot2(p0, x.x, 0.f) + dot2(p1, x.y, 0.f)) * s;
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MS; ++m) {
    if (EXACT || m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
      if (lane == 0) out[(int64_t)m * N + n] = (__half)v;
    }
  }
}

// ---------------------------------------------------------------------------
// arm 2b: warp-per-row, uint4 W loads, with the two things the base variant
// lacks -- a 2-deep prefetch ring over the W uint4 (hide the 40-block serial
// DRAM chain) and 4 independent fp32 accumulator chains (break the 8-deep
// dot2 dependency).  Same widen (LUT) and same layout.
// ---------------------------------------------------------------------------
template <int MS, bool PF, bool CH4>
__global__ void warprow4_tuned_kernel(const __half* __restrict__ a,
                                      const uint8_t* __restrict__ w,
                                      const float* __restrict__ w_s,
                                      const __half* __restrict__ lut,
                                      __half* __restrict__ out, int M, int N,
                                      int K, int64_t w_stride, int nkb,
                                      int block_n) {
  __shared__ __half sl[256];
  fp8_lut_stage(sl, lut, blockDim.x);
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (n >= N) return;
  const float* __restrict__ wsr = w_s + (int64_t)(n / block_n) * nkb;
  const uint8_t* __restrict__ wrow = w + (int64_t)n * w_stride;
  const int k4 = nkb / 4;

  float acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0.f;

  auto load = [&](int i) {
    return *reinterpret_cast<const uint4*>(wrow + (int64_t)i * 512 + lane * 16);
  };
  uint4 pf[2];
  if (PF) {
    pf[0] = load(0);
    if (k4 > 1) pf[1] = load(1);
  }

  for (int i = 0; i < k4; ++i) {
    const uint4 wv = PF ? pf[i & 1] : load(i);
    if (PF && i + 2 < k4) pf[i & 1] = load(i + 2);
    const int64_t koff = (int64_t)i * 512 + lane * 16;
    const float s = wsr[i * 4 + (lane >> 3)];
    uint32_t p[8];
    fp8x4_to_f16x2x2(sl, wv.x, p[0], p[1]);
    fp8x4_to_f16x2x2(sl, wv.y, p[2], p[3]);
    fp8x4_to_f16x2x2(sl, wv.z, p[4], p[5]);
    fp8x4_to_f16x2x2(sl, wv.w, p[6], p[7]);
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        const uint4 x0 =
            *reinterpret_cast<const uint4*>(a + (int64_t)m * K + koff);
        const uint4 x1 =
            *reinterpret_cast<const uint4*>(a + (int64_t)m * K + koff + 8);
        if (CH4) {
          float l0, l1, l2, l3;
          l0 = dot2(p[0], x0.x, 0.f);
          l0 = dot2(p[4], x1.x, l0);
          l1 = dot2(p[1], x0.y, 0.f);
          l1 = dot2(p[5], x1.y, l1);
          l2 = dot2(p[2], x0.z, 0.f);
          l2 = dot2(p[6], x1.z, l2);
          l3 = dot2(p[3], x0.w, 0.f);
          l3 = dot2(p[7], x1.w, l3);
          acc[m] += ((l0 + l1) + (l2 + l3)) * s;
        } else {
          float l = 0.f;
          l = dot2(p[0], x0.x, l);
          l = dot2(p[1], x0.y, l);
          l = dot2(p[2], x0.z, l);
          l = dot2(p[3], x0.w, l);
          l = dot2(p[4], x1.x, l);
          l = dot2(p[5], x1.y, l);
          l = dot2(p[6], x1.z, l);
          l = dot2(p[7], x1.w, l);
          acc[m] += l * s;
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MS; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
      if (lane == 0) out[(int64_t)m * N + n] = (__half)v;
    }
  }
}

// ---------------------------------------------------------------------------
// arm 2c: warp-per-row W access with the A slice staged once per block in LDS
// (the "combine both geometries" arm).  W is read one uint4 per lane per 4
// 128-code blocks (warp-merged 512 B), A comes from LDS -- so the block pays
// the A staging cost once for 8 rows instead of once per row, and the barrier
// count equals the shipped stream arm's.
// ---------------------------------------------------------------------------
template <int MS, bool EXACT = false>
__global__ void warprow_lds_kernel(const __half* __restrict__ a,
                                   const uint8_t* __restrict__ w,
                                   const float* __restrict__ w_s,
                                   const __half* __restrict__ lut,
                                   __half* __restrict__ out, int M, int N,
                                   int K, int64_t w_stride, int nkb,
                                   int block_n) {
  extern __shared__ __align__(16) uint32_t dyn[];
  __half* sA = reinterpret_cast<__half*>(dyn);  // [MS][kSlice]
  float* sscale =
      reinterpret_cast<float*>(sA + (int64_t)MS * kSlice);  // [M][nkb? -> slice]
  __shared__ __half sl[256];
  const int t = threadIdx.x, nt = blockDim.x;
  const int lane = t & 31, warp = t >> 5;
  const int nwarp = nt >> 5;
  const int n = blockIdx.x * nwarp + warp;
  constexpr int kSliceV8 = kSlice / 8;
  constexpr int kSliceV4 = kSlice / 4;  // fp8 dwords per slice row

  fp8_lut_stage(sl, lut, nt);
  __syncthreads();

  float acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0.f;

  const float* __restrict__ wsr =
      (n < N) ? (w_s + (int64_t)(n / block_n) * nkb) : w_s;
  const uint8_t* __restrict__ wrow = (n < N) ? (w + (int64_t)n * w_stride) : w;

  const int mrows = EXACT ? MS : M;
  for (int s0 = 0; s0 < K; s0 += kSlice) {
    const int sl_el = min(kSlice, K - s0);
    const int full = sl_el >> 3;
    {  // stage this slice's A (fp16) once per block
      const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
      uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);
      for (int i = t; i < mrows * kSliceV8; i += nt) {
        const int m = i / kSliceV8;
        const int v = i - m * kSliceV8;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (v < full) val = av[m * (K >> 3) + (s0 >> 3) + v];
        sv[m * kSliceV8 + v] = val;
      }
    }
    __syncthreads();
    if (n < N) {
      // This warp walks its row in uint4 steps of 4 blocks (512 codes).
      const int nn = sl_el / 512;
      for (int i = 0; i < nn; ++i) {
        const int koff = i * 512 + lane * 16;         // offset inside the slice
        const uint4 wv = *reinterpret_cast<const uint4*>(
            wrow + (int64_t)s0 + koff);
        // uint4 at (i, lane) covers codes [i*512 + lane*16, +16), i.e.
        // block index (s0/128) + i*4 + (lane>>3).
        const float s = wsr[(s0 >> 7) + i * 4 + (lane >> 3)];
        uint32_t p[8];
        fp8x4_to_f16x2x2(sl, wv.x, p[0], p[1]);
        fp8x4_to_f16x2x2(sl, wv.y, p[2], p[3]);
        fp8x4_to_f16x2x2(sl, wv.z, p[4], p[5]);
        fp8x4_to_f16x2x2(sl, wv.w, p[6], p[7]);
#pragma unroll
        for (int m = 0; m < MS; ++m) {
          if (EXACT || m < M) {
            const uint4* __restrict__ ap = reinterpret_cast<const uint4*>(
                sA + (int64_t)m * kSlice + koff);
            const uint4 x0 = ap[0], x1 = ap[1];
            float l = 0.f;
            l = dot2(p[0], x0.x, l);
            l = dot2(p[1], x0.y, l);
            l = dot2(p[2], x0.z, l);
            l = dot2(p[3], x0.w, l);
            l = dot2(p[4], x1.x, l);
            l = dot2(p[5], x1.y, l);
            l = dot2(p[6], x1.z, l);
            l = dot2(p[7], x1.w, l);
            acc[m] += l * s;
          }
        }
      }
    }
    __syncthreads();
  }
  if (n < N) {
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (EXACT || m < M) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) out[(int64_t)m * N + n] = (__half)v;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// arm 2d: warp-per-row W walk + the A slice staged once per BLOCK in LDS, with
// R rows per warp (so one A stage serves 8*R rows instead of 8).  Accumulators
// stay per (row, m) in registers.
// ---------------------------------------------------------------------------
template <int MS, int R, bool EXACT = false>
__global__ void warprow_ldsR_kernel(const __half* __restrict__ a,
                                    const uint8_t* __restrict__ w,
                                    const float* __restrict__ w_s,
                                    const __half* __restrict__ lut,
                                    __half* __restrict__ out, int M, int N,
                                    int K, int64_t w_stride, int nkb,
                                    int block_n) {
  extern __shared__ __align__(16) uint32_t dyn[];
  __half* sA = reinterpret_cast<__half*>(dyn);  // [MS][kSlice]
  __shared__ __half sl[256];
  const int t = threadIdx.x, nt = blockDim.x;
  const int lane = t & 31, warp = t >> 5;
  const int nwarp = nt >> 5;
  const int n0 = blockIdx.x * (nwarp * R);
  constexpr int kSliceV8 = kSlice / 8;

  fp8_lut_stage(sl, lut, nt);
  float acc[R][MS];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int m = 0; m < MS; ++m) acc[r][m] = 0.f;

  const int mrows = EXACT ? MS : M;
  for (int s0 = 0; s0 < K; s0 += kSlice) {
    const int sl_el = min(kSlice, K - s0);
    const int full = sl_el >> 3;
    {
      const uint4* __restrict__ av = reinterpret_cast<const uint4*>(a);
      uint4* __restrict__ sv = reinterpret_cast<uint4*>(sA);
      for (int i = t; i < mrows * kSliceV8; i += nt) {
        const int m = i / kSliceV8;
        const int v = i - m * kSliceV8;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (v < full) val = av[m * (K >> 3) + (s0 >> 3) + v];
        sv[m * kSliceV8 + v] = val;
      }
    }
    __syncthreads();
    const int nn = sl_el / 512;
    for (int i = 0; i < nn; ++i) {
      const int koff = i * 512 + lane * 16;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int n = n0 + warp + r * nwarp;
        if (n >= N) continue;
        const uint4 wv = *reinterpret_cast<const uint4*>(
            w + (int64_t)n * w_stride + s0 + koff);
        const float s =
            w_s[(int64_t)(n / block_n) * nkb + (s0 >> 7) + i * 4 + (lane >> 3)];
        uint32_t p[8];
        fp8x4_to_f16x2x2(sl, wv.x, p[0], p[1]);
        fp8x4_to_f16x2x2(sl, wv.y, p[2], p[3]);
        fp8x4_to_f16x2x2(sl, wv.z, p[4], p[5]);
        fp8x4_to_f16x2x2(sl, wv.w, p[6], p[7]);
#pragma unroll
        for (int m = 0; m < MS; ++m) {
          if (EXACT || m < M) {
            const uint4* __restrict__ ap = reinterpret_cast<const uint4*>(
                sA + (int64_t)m * kSlice + koff);
            const uint4 x0 = ap[0], x1 = ap[1];
            float l = 0.f;
            l = dot2(p[0], x0.x, l);
            l = dot2(p[1], x0.y, l);
            l = dot2(p[2], x0.z, l);
            l = dot2(p[3], x0.w, l);
            l = dot2(p[4], x1.x, l);
            l = dot2(p[5], x1.y, l);
            l = dot2(p[6], x1.z, l);
            l = dot2(p[7], x1.w, l);
            acc[r][m] += l * s;
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int n = n0 + warp + r * nwarp;
    if (n >= N) continue;
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (EXACT || m < M) {
        float v = acc[r][m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) out[(int64_t)m * N + n] = (__half)v;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// arm 3: one warp owns R W rows, the A chunk stays in registers
// ---------------------------------------------------------------------------
template <int MS, int R>
__global__ void warprowR_kernel(const __half* __restrict__ a,
                                const uint8_t* __restrict__ w,
                                const float* __restrict__ w_s,
                                const __half* __restrict__ lut,
                                __half* __restrict__ out, int M, int N, int K,
                                int64_t w_stride, int nkb, int block_n) {
  __shared__ __half sl[256];
  fp8_lut_stage(sl, lut, blockDim.x);
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R;

  float acc[R][MS];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int m = 0; m < MS; ++m) acc[r][m] = 0.f;

  for (int kb = 0; kb < nkb; ++kb) {
    uint2 xr[MS];
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M)
        xr[m] = *reinterpret_cast<const uint2*>(
            a + (int64_t)m * K + (int64_t)kb * 128 + lane * 4);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int n = n0 + r;
      if (n >= N) continue;
      const uint32_t wv = *reinterpret_cast<const uint32_t*>(
          w + (int64_t)n * w_stride + (int64_t)kb * 128 + lane * 4);
      const float s = w_s[(int64_t)(n / block_n) * nkb + kb];
      uint32_t p0, p1;
      fp8x4_to_f16x2x2(sl, wv, p0, p1);
#pragma unroll
      for (int m = 0; m < MS; ++m) {
        if (m < M)
          acc[r][m] += (dot2(p0, xr[m].x, 0.f) + dot2(p1, xr[m].y, 0.f)) * s;
      }
    }
  }

#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int n = n0 + r;
    if (n >= N) continue;
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        float v = acc[r][m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) out[(int64_t)m * N + n] = (__half)v;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// arm 4: CTA-stride + LDS tree (the S124 "vendored" reference geometry)
// ---------------------------------------------------------------------------
template <int MS>
__global__ void cta_stride_kernel(const __half* __restrict__ a,
                                  const uint8_t* __restrict__ w,
                                  const float* __restrict__ w_s,
                                  const __half* __restrict__ lut,
                                  __half* __restrict__ out, int M, int N,
                                  int K, int64_t w_stride, int nkb,
                                  int block_n) {
  extern __shared__ float red[];
  __shared__ __half sl[256];
  const int n = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
  fp8_lut_stage(sl, lut, nt);
  __syncthreads();
  const uint8_t* __restrict__ row = w + (int64_t)n * w_stride;
  const float* __restrict__ wsr = w_s + (int64_t)(n / block_n) * nkb;
  float acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0.f;
  const int K4 = K >> 2;
  for (int i = t; i < K4; i += nt) {
    const int kb = i >> 5;  // 32 dwords per 128-code block
    const uint32_t wv = reinterpret_cast<const uint32_t*>(row)[i];
    const float s = wsr[kb];
    uint32_t p0, p1;
    fp8x4_to_f16x2x2(sl, wv, p0, p1);
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        const uint2 x =
            *reinterpret_cast<const uint2*>(a + (int64_t)m * K + (int64_t)i * 4);
        acc[m] += (dot2(p0, x.x, 0.f) + dot2(p1, x.y, 0.f)) * s;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MS; ++m) red[m * nt + t] = acc[m];
  __syncthreads();
  for (int off = nt >> 1; off > 0; off >>= 1) {
    if (t < off) {
#pragma unroll
      for (int m = 0; m < MS; ++m) red[m * nt + t] += red[m * nt + t + off];
    }
    __syncthreads();
  }
  if (t < M) out[t * (int64_t)N + n] = (__half)red[t * nt];
}

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------
// stream / warprow1 / warprow4 run with EXACT when M == MS, i.e. exactly the
// instantiation the production dispatch would pick (S115 WP-B); the `-g`
// variants keep the `m < M` guard on for the whole slot (the naive form).
enum Arm {
  A_STREAM = 0,
  A_STREAM_GA,
  A_STREAM_G,
  A_STREAM_KA,
  A_WR1,
  A_WR1_G,
  A_WR4,
  A_WR4_G,
  A_WR1_C,
  A_WR4_C,
  A_WR4_LDS,
  A_WR4_LDS_R2,
  A_WR4_LDS_R4,
  A_WR4_PF,
  A_WR4_CH,
  A_WR4_PFCH,
  A_WR_R2,
  A_WR_R4,
  A_TREE,
  A_COUNT
};
static const char* kArmName[A_COUNT] = {
    "stream",     "stream-gA",  "stream-g",    "stream-kA",  "warprow1",
    "warprow1-g", "warprow4",   "warprow4-g",  "warprow1c",  "warprow4c",
    "warprow4lds", "wr4ldsR2",  "wr4ldsR4",    "warprow4pf", "warprow4ch",
    "warprow4pfc", "warprowR2", "warprowR4",   "cta-stride"};

static int slot(int M) { return M <= 2 ? 2 : (M <= 4 ? 4 : 8); }

// production rows/nt (S117 ROWS_HI truth table): M<=4 -> rows=4/nt=256
static void stream_geom(int M, int& rows, int& nt) {
  rows = M <= 4 ? 4 : 8;
  nt = rows >= 8 ? 512 : rows * 64;
}

// Dynamic LDS: the A stage (ASTAGE == 0/1) + the folded scales.  The scales are
// written even in the global-A arm, so they must be sized in every arm.
static size_t stream_smem(int ms, int nkb, bool with_stage) {
  return (with_stage ? (size_t)ms * kSlice * sizeof(__half) : 0) +
         (size_t)ms * nkb * sizeof(float);
}

struct Ctx {
  const __half* a;
  const uint8_t* w;
  const float* w_s;
  const __half* lut;
  __half* out;
  int N, K, nkb, block_n;
};

template <int MS>
static void launch_ms(Arm arm, const Ctx& c, int M, hipStream_t s) {
  const int N = c.N;
  const bool exact = (M == MS);
  int rows, nt;
  stream_geom(M, rows, nt);
  const size_t sm = stream_smem(MS, c.nkb, /*with_stage=*/true);
  const size_t sm_ga = stream_smem(MS, c.nkb, /*with_stage=*/false);
  const int grid = (N + rows - 1) / rows;
  switch (arm) {
    case A_STREAM:
    case A_STREAM_GA:
    case A_STREAM_G:
    case A_STREAM_KA: {
      const bool ex = (arm != A_STREAM_G) && exact;
      if (arm == A_STREAM_KA)
        stream_kernel<MS, 1><<<grid, nt, sm, s>>>(c.a, c.w, c.w_s, c.lut, c.out,
                                                  M, N, c.K, c.K, rows, c.nkb,
                                                  c.block_n);
      else if (arm == A_STREAM_GA)
        stream_kernel<MS, 2><<<grid, nt, sm_ga, s>>>(
            c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, rows, c.nkb,
            c.block_n);
      else if (ex)
        stream_kernel<MS, 0, true><<<grid, nt, sm, s>>>(
            c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, rows, c.nkb,
            c.block_n);
      else
        stream_kernel<MS, 0, false><<<grid, nt, sm, s>>>(
            c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, rows, c.nkb,
            c.block_n);
      break;
    }
    case A_WR1:
    case A_WR1_G:
      if (exact && arm == A_WR1)
        warprow_kernel<MS, 1, true><<<(N + 7) / 8, 256, 0, s>>>(
            c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      else
        warprow_kernel<MS, 1, false><<<(N + 7) / 8, 256, 0, s>>>(
            c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      break;
    case A_WR4:
    case A_WR4_G:
      if (exact && arm == A_WR4)
        warprow_kernel<MS, 4, true><<<(N + 7) / 8, 256, 0, s>>>(
            c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      else
        warprow_kernel<MS, 4, false><<<(N + 7) / 8, 256, 0, s>>>(
            c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      break;
    case A_WR1_C:
      warprow_kernel<MS, 1, true, 40><<<(N + 7) / 8, 256, 0, s>>>(
          c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      break;
    case A_WR4_C:
      warprow_kernel<MS, 4, true, 40><<<(N + 7) / 8, 256, 0, s>>>(
          c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      break;
    case A_WR4_LDS: {
      const size_t sml = (size_t)MS * kSlice * sizeof(__half) +
                         (size_t)MS * c.nkb * sizeof(float);
      if (exact)
        warprow_lds_kernel<MS, true><<<(N + 7) / 8, 256, sml, s>>>(
            c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      else
        warprow_lds_kernel<MS, false><<<(N + 7) / 8, 256, sml, s>>>(
            c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      break;
    }
    case A_WR4_LDS_R2: {
      const size_t sml = (size_t)MS * kSlice * sizeof(__half);
      warprow_ldsR_kernel<MS, 2><<<(N + 15) / 16, 256, sml, s>>>(
          c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      break;
    }
    case A_WR4_LDS_R4: {
      const size_t sml = (size_t)MS * kSlice * sizeof(__half);
      warprow_ldsR_kernel<MS, 4><<<(N + 31) / 32, 256, sml, s>>>(
          c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      break;
    }
    case A_WR4_PF:
    case A_WR4_CH:
    case A_WR4_PFCH:
      if (arm == A_WR4_PF)
        warprow4_tuned_kernel<MS, true, false><<<(N + 7) / 8, 256, 0, s>>>(
            c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      else if (arm == A_WR4_CH)
        warprow4_tuned_kernel<MS, false, true><<<(N + 7) / 8, 256, 0, s>>>(
            c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      else
        warprow4_tuned_kernel<MS, true, true><<<(N + 7) / 8, 256, 0, s>>>(
            c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      break;
    case A_WR_R2:
      warprowR_kernel<MS, 2><<<(N + 15) / 16, 256, 0, s>>>(
          c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      break;
    case A_WR_R4:
      warprowR_kernel<MS, 4><<<(N + 31) / 32, 256, 0, s>>>(
          c.a, c.w, c.w_s, c.lut, c.out, M, N, c.K, c.K, c.nkb, c.block_n);
      break;
    case A_TREE: {
      const size_t smt = (size_t)MS * 256 * sizeof(float);
      cta_stride_kernel<MS><<<N, 256, smt, s>>>(c.a, c.w, c.w_s, c.lut, c.out,
                                               M, N, c.K, c.K, c.nkb,
                                               c.block_n);
      break;
    }
    default:
      break;
  }
}

static void launch(Arm arm, const Ctx& c, int M, hipStream_t s) {
  switch (slot(M)) {
    case 2: launch_ms<2>(arm, c, M, s); break;
    case 4: launch_ms<4>(arm, c, M, s); break;
    default: launch_ms<8>(arm, c, M, s); break;
  }
}

template <typename F>
static double bench(F&& run, int iters = 100) {
  for (int i = 0; i < 15; ++i) run();
  hipDeviceSynchronize();
  hipEvent_t a, b;
  hipEventCreate(&a);
  hipEventCreate(&b);
  hipEventRecord(a);
  for (int i = 0; i < iters; ++i) run();
  hipEventRecord(b);
  hipEventSynchronize(b);
  float ms = 0.f;
  hipEventElapsedTime(&ms, a, b);
  hipEventDestroy(a);
  hipEventDestroy(b);
  return ms / iters;
}

// The e4m3fn value table, as the shipped host LUT builds it (fp16 lossless for
// every finite code).  `nan_code` marks the two NaN payloads (0x7F / 0xFF).
static void make_e4m3fn_table(std::vector<__half>& lut, std::vector<double>& val,
                              std::vector<char>& nan_code) {
  lut.assign(256, __float2half(0.f));
  val.assign(256, 0.0);
  nan_code.assign(256, 0);
  for (int c = 0; c < 256; ++c) {
    const int sgn = (c & 0x80) ? -1 : 1;
    const int e = (c >> 3) & 0xF, mant = c & 0x7;
    if (e == 0xF && mant == 0x7) {  // e4m3fn NaN
      lut[c] = __float2half(NAN);
      nan_code[c] = 1;
      val[c] = 0.0;
      continue;
    }
    const double v = e == 0 ? (mant / 8.0) * std::pow(2.0, -6.0)
                            : (1.0 + mant / 8.0) * std::pow(2.0, e - 7.0);
    val[c] = sgn * v;
    lut[c] = __float2half((float)val[c]);
  }
}

// CPU fp32 reference from the same fp8 operands (double accumulation).
static void reference(const std::vector<__half>& A, const std::vector<uint8_t>& W,
                      const std::vector<float>& ws,
                      const std::vector<double>& val, int M, int N, int K,
                      int block_n, std::vector<double>& ref) {
  const int nkb = K / 128;
  ref.assign((size_t)M * N, 0.0);
  for (int n = 0; n < N; ++n) {
    const float* srow = &ws[(size_t)(n / block_n) * nkb];
    for (int m = 0; m < M; ++m) {
      double acc = 0.0;
      for (int kb = 0; kb < nkb; ++kb) {
        double part = 0.0;
        for (int i = 0; i < 128; ++i) {
          const int k = kb * 128 + i;
          part += val[W[(size_t)n * K + k]] * (double)__half2float(A[(size_t)m * K + k]);
        }
        acc += part * (double)srow[kb];
      }
      ref[(size_t)m * N + n] = acc;
    }
  }
}

static void report_error(const char* arm, const std::vector<float>& got,
                         const std::vector<double>& ref, int M, int N,
                         double& worst_rel) {
  double max_abs = 0.0, max_rel = 0.0, scale = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    scale = std::max(scale, std::fabs(ref[i]));
    const double d = std::fabs((double)got[i] - ref[i]);
    if (std::isnan(d) || std::isinf(d)) {
      max_abs = INFINITY;
      max_rel = INFINITY;
      continue;
    }
    max_abs = std::max(max_abs, d);
    max_rel = std::max(max_rel, std::fabs(ref[i]) > 1e-6 ? d / std::fabs(ref[i]) : 0.0);
  }
  worst_rel = std::max(worst_rel, max_rel);
  std::printf("  %-11s max|d|=%.3e  max rel=%.3e  (M=%d N=%d, |ref|max=%.3e)\n",
              arm, max_abs, max_rel, M, N, scale);
}

int main(int argc, char** argv) {
  const int block_n = 128;
  std::mt19937 rng(11);
  // e4m3fn has two NaN payloads (0x7F / 0xFF) and quantised weights never hold
  // them; drawing them would turn both arms into NaN and make the comparison
  // vacuous (std::max(NaN) keeps the accumulator).
  std::uniform_int_distribution<int> u8(0, 255);
  std::vector<__half> hlut;
  std::vector<double> lutv;
  std::vector<char> lutnan;
  make_e4m3fn_table(hlut, lutv, lutnan);

  // ---- correctness: every arm vs the CPU fp64 reference -------------------
  // Small N keeps the CPU reference cheap; K and block_k are production.
  {
    const int M = 8, N = 128, K = 5120;
    const int nkb = K / 128;
    std::vector<__half> hA((size_t)M * K);
    std::vector<uint8_t> hW((size_t)N * K);
    std::vector<float> hws((size_t)(N / block_n) * nkb);
    std::normal_distribution<float> dA(0.f, 0.7f), dS(0.f, 0.02f);
    for (auto& x : hA) x = __float2half(dA(rng));
    for (auto& x : hW) {
      uint8_t v = (uint8_t)u8(rng);
      if (v == 0x7F || v == 0xFF) v &= 0x7E;  // keep it finite
      x = v;
    }
    for (auto& x : hws) x = dS(rng);  // all-positive scales in practice
    for (auto& x : hws) x = std::fabs(x) + 1e-3f;

    std::vector<double> ref;
    reference(hA, hW, hws, lutv, M, N, K, block_n, ref);

    Ctx c;
    c.N = N;
    c.K = K;
    c.nkb = nkb;
    c.block_n = block_n;
    __half *dA_, *dOut_, *dLut_;
    uint8_t* dW_;
    float* dS_;
    hipMalloc(&dA_, hA.size() * sizeof(__half));
    hipMalloc(&dW_, hW.size());
    hipMalloc(&dS_, hws.size() * sizeof(float));
    hipMalloc(&dLut_, 256 * sizeof(__half));
    hipMalloc(&dOut_, (size_t)M * N * sizeof(__half));
    hipMemcpy(dA_, hA.data(), hA.size() * sizeof(__half), hipMemcpyHostToDevice);
    hipMemcpy(dW_, hW.data(), hW.size(), hipMemcpyHostToDevice);
    hipMemcpy(dS_, hws.data(), hws.size() * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(dLut_, hlut.data(), 256 * sizeof(__half), hipMemcpyHostToDevice);
    c.a = dA_;
    c.w = dW_;
    c.w_s = dS_;
    c.lut = dLut_;
    c.out = dOut_;

    std::printf("correctness (fp8 operands identical to kernel input, fp64 CPU ref):\n");
    double worst = 0.0;
    for (int arm = 0; arm < A_COUNT; ++arm) {
      if (arm == A_STREAM_KA) {  // staging deliberately removed: perf-only arm
        std::printf("  %-11s skipped (probe-only: A never staged)\n",
                    kArmName[arm]);
        continue;
      }
      hipMemset(dOut_, 0, (size_t)M * N * sizeof(__half));
      launch((Arm)arm, c, M, 0);
      hipDeviceSynchronize();
      {
        hipError_t e = hipGetLastError();
        if (e != hipSuccess) std::printf("      launch error: %s\n", hipGetErrorString(e));
      }
      std::vector<__half> hOut((size_t)M * N);
      hipMemcpy(hOut.data(), dOut_, (size_t)M * N * sizeof(__half),
                hipMemcpyDeviceToHost);
      std::vector<float> got(hOut.size());
      for (size_t i = 0; i < hOut.size(); ++i) got[i] = __half2float(hOut[i]);
      report_error(kArmName[arm], got, ref, M, N, worst);

    }
    hipFree(dA_);
    hipFree(dW_);
    hipFree(dS_);
    hipFree(dLut_);
    hipFree(dOut_);
    if (worst > 2e-2) {
      std::printf("ABORT: an arm deviates from the reference by %.3e (rel)\n", worst);
      return 1;
    }
    std::printf("  -> all arms within %.3e rel of the fp64 reference\n\n", worst);
  }

  // ---- perf matrix -------------------------------------------------------
  // (N, K) cells: the design's sweep plus every per-rank production shape
  // (TP4: qkv 2048x5120, gate_up 8704x5120, down 1280x4352, o_proj 1280x1536).
  struct Cell { int N, K; const char* label; };
  const Cell cells[] = {
      {1024, 5120, "design-1024"}, {1536, 5120, "design-1536"},
      {2048, 5120, "qkv"},         {4352, 5120, "design-4352"},
      {8704, 5120, "gate_up"},     {1280, 4352, "down"},
      {1280, 1536, "o_proj"},
  };
  const int K = 5120;
  const int Ms[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int NMAX = 8704, MMAX = 8, KMAX = 5120;
  const int nkb = K / 128;

  __half *dA_, *dOut_, *dLut_;
  uint8_t* dW_;
  float* dS_;
  std::vector<__half> hA((size_t)MMAX * KMAX);
  std::vector<uint8_t> hW((size_t)NMAX * KMAX);
  std::vector<float> hws((size_t)(NMAX / block_n) * (KMAX / 128));
  std::normal_distribution<float> dA(0.f, 0.7f), dS(0.f, 0.02f);
  for (auto& x : hA) x = __float2half(dA(rng));
  for (auto& x : hW) {
      uint8_t v = (uint8_t)u8(rng);
      if (v == 0x7F || v == 0xFF) v &= 0x7E;  // keep it finite
      x = v;
    }
  for (auto& x : hws) x = std::fabs(dS(rng)) + 1e-3f;
  hipMalloc(&dA_, hA.size() * sizeof(__half));
  hipMalloc(&dW_, hW.size());
  hipMalloc(&dS_, hws.size() * sizeof(float));
  hipMalloc(&dLut_, 256 * sizeof(__half));
  hipMalloc(&dOut_, (size_t)MMAX * NMAX * sizeof(__half));
  hipMemcpy(dA_, hA.data(), hA.size() * sizeof(__half), hipMemcpyHostToDevice);
  hipMemcpy(dW_, hW.data(), hW.size(), hipMemcpyHostToDevice);
  hipMemcpy(dS_, hws.data(), hws.size() * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(dLut_, hlut.data(), 256 * sizeof(__half), hipMemcpyHostToDevice);

  Ctx c;
  c.a = dA_;
  c.w = dW_;
  c.w_s = dS_;
  c.lut = dLut_;
  c.out = dOut_;
  c.block_n = block_n;

  std::printf("W=[N,K=5120] fp8 (w_s [N/128][40] independent), A=[M,K] fp16, LUT widen\n");
  std::printf("%-11s %-2s %-5s %-9s %-10s %-9s\n", "arm", "M", "N", "ms",
              "GB/s(W)", "vs stream");

  for (const Cell& cell : cells) {
    const int N = cell.N;
    const double bytes = (double)N * cell.K;
    c.N = N;
    c.K = cell.K;
    c.nkb = cell.K / 128;
    std::printf("### %s: N=%d K=%d (W %.1f MiB)\n", cell.label, N, cell.K,
                bytes / 1048576.0);
    for (int M : Ms) {
      double base = 0.0;
      for (int arm = 0; arm < A_COUNT; ++arm) {
        const double ms =
            bench([&] { launch((Arm)arm, c, M, 0); });
        if (arm == A_STREAM) base = ms;
        std::printf("%-11s %-2d %-5d %-9.4f %-10.1f %-9.3f\n", kArmName[arm], M,
                    N, ms, bytes / (ms * 1e6), base / ms);
      }
      std::printf("\n");
    }
  }
  return 0;
}
