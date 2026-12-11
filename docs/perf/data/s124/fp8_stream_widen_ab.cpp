// Faithful A/B of the W-side widen inside OUR production streaming GEMV.
// The kernel below is the shipped `fp8_emu_gemv_stream_block_kernel` slice body
// (RW=1, CPL=1, per-slice fp16 A staging + per-block_k folded scales, PEEL 2
// prefetch ring) with the ONLY difference being the W widen primitive:
//   WIDEN 0 = 256-entry LDS LUT   (shipped)
//   WIDEN 1 = exact ALU, repo form (fp8x4_to_f16x2x2_alu)
//   WIDEN 2 = exact ALU, branchless scalars
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
#include "rocm/gfx906_emu_common.cuh"

using namespace vllm::gfx906_emu;

__device__ __forceinline__ uint16_t alu1(uint32_t c) {
  const uint32_t s = (c & 0x80u) << 8;
  const uint32_t e = (c >> 3) & 0xFu;
  const uint32_t m = c & 0x7u;
  const uint32_t nrm = s | ((e + 8u) << 10) | (m << 7);
  const uint32_t sub = s | kFp8SubnF16[m];
  const uint32_t nan = 0x7E00u;
  const uint32_t v = e == 0u ? sub : nrm;
  return (uint16_t)((e == 0xFu && m == 0x7u) ? nan : v);
}
__device__ __forceinline__ uint32_t alu2(uint32_t two) {
  return (uint32_t)alu1(two & 0xFFu) | ((uint32_t)alu1((two >> 8) & 0xFFu) << 16);
}

constexpr int kSlice = 1024, kChunk = 16;
constexpr int kSliceChunks = kSlice / kChunk;   // 64
constexpr int kSliceDw = kSlice / 4;
constexpr int kTileBytes = 512 * sizeof(float);  // red[] per thread

template <int MS, int WIDEN, int PF>
__global__ void stream(const uint8_t* __restrict__ a, const uint8_t* __restrict__ w,
                       const float* __restrict__ a_s, const float* __restrict__ w_s,
                       const __half* __restrict__ lut, __half* __restrict__ out,
                       int M, int N, int K, int64_t w_stride, int rows,
                       int nkb, int block_n, int cpb) {
  extern __shared__ __align__(16) uint32_t dyn[];
  __half* sA = reinterpret_cast<__half*>(dyn);                    // [MS][kSlice]
  float* sscale = reinterpret_cast<float*>(sA + (int64_t)MS * kSlice);
  __shared__ __half sl[256];
  const int t = threadIdx.x, nt = blockDim.x;
  const int lane = t & 63, warp = t >> 6, nwarp = nt >> 6;
  const int K4 = K >> 2;
  const int n0 = blockIdx.x * rows;
  const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w);
  const uint32_t* __restrict__ a32 = reinterpret_cast<const uint32_t*>(a);
  constexpr int kSliceV8 = kSlice / 8;

  fp8_lut_stage(sl, lut, nt);  // A-side widen keeps the table
  {
    const int nb = (int)(((int64_t)n0) / block_n);
    const float* wsr = w_s + (int64_t)nb * nkb;
    for (int i = t; i < M * nkb; i += nt) {
      const int m = i / nkb, kb = i - m * nkb;
      sscale[i] = a_s[m * nkb + kb] * wsr[kb];
    }
  }
  __syncthreads();

  float acc[1][MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[0][m] = 0.f;

  uint4 pf[PF][1][1];
#pragma unroll
  for (int pre = 0; pre < PF; ++pre) {
    const int sp = pre * kSlice;
    const int row = n0 + warp;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (row < N && sp + lane * kChunk < K)
      v = wv[(((int64_t)row * w_stride) >> 4) + (sp >> 4) + lane];
    pf[pre][0][0] = v;
  }

#define SLICE(S0, B, REFILL, FULL)                                             \
  do {                                                                         \
    const int s0_ = (S0);                                                      \
    const int sl_el_ = min(kSlice, K - s0_);                                   \
    const int totc_ = sl_el_ >> 4;                                             \
    {                                                                          \
      const int full_ = sl_el_ >> 2;                                           \
      uint32_t* __restrict__ sv = reinterpret_cast<uint32_t*>(sA);             \
      for (int i = t; i < M * kSliceDw; i += nt) {                             \
        const int m = i / kSliceDw, d = i - m * kSliceDw;                      \
        uint32_t lo = 0, hi = 0;                                               \
        if (d < full_) fp8x4_to_f16x2x2(sl, a32[(int64_t)m * K4 + (s0_ >> 2) + d], lo, hi); \
        uint32_t* dst = sv + m * (kSlice >> 1) + 2 * d;                        \
        dst[0] = lo; dst[1] = hi;                                              \
      }                                                                        \
    }                                                                          \
    __syncthreads();                                                           \
    const int row = n0 + warp;                                                 \
    {                                                                          \
      uint4 vvc = pf[B][0][0];                                                 \
      const int s2_ = (REFILL);                                                \
      uint4 vn = make_uint4(0u, 0u, 0u, 0u);                                   \
      if (s2_ < K && row < N && s2_ + lane * kChunk < K)                       \
        vn = wv[(((int64_t)row * w_stride) >> 4) + (s2_ >> 4) + lane];        \
      pf[B][0][0] = vn;                                                        \
      if (row < N) {                                                           \
        if (!(FULL) && lane >= totc_) {} else {                                \
          const int kbc = ((s0_ >> 4) + lane) >> 3;                            \
          uint32_t p[8];                                                       \
          if (WIDEN == 0) {                                                    \
            fp8x4_to_f16x2x2(sl, vvc.x, p[0], p[1]);                           \
            fp8x4_to_f16x2x2(sl, vvc.y, p[2], p[3]);                           \
            fp8x4_to_f16x2x2(sl, vvc.z, p[4], p[5]);                           \
            fp8x4_to_f16x2x2(sl, vvc.w, p[6], p[7]);                           \
          } else if (WIDEN == 1) {                                            \
            fp8x4_to_f16x2x2_alu(vvc.x, p[0], p[1]);                           \
            fp8x4_to_f16x2x2_alu(vvc.y, p[2], p[3]);                           \
            fp8x4_to_f16x2x2_alu(vvc.z, p[4], p[5]);                           \
            fp8x4_to_f16x2x2_alu(vvc.w, p[6], p[7]);                           \
          } else {                                                            \
            p[0] = alu2(vvc.x); p[1] = alu2(vvc.x >> 16);                      \
            p[2] = alu2(vvc.y); p[3] = alu2(vvc.y >> 16);                      \
            p[4] = alu2(vvc.z); p[5] = alu2(vvc.z >> 16);                      \
            p[6] = alu2(vvc.w); p[7] = alu2(vvc.w >> 16);                      \
          }                                                                   \
          _Pragma("unroll")                                                   \
          for (int m = 0; m < MS; ++m) {                                      \
            const uint4* __restrict__ ap = reinterpret_cast<const uint4*>(    \
                sA + (int64_t)m * kSlice + lane * kChunk);                    \
            const uint4 xa = ap[0], xb = ap[1];                               \
            float l = 0.f;                                                    \
            l = dot2(p[0], xa.x, l); l = dot2(p[1], xa.y, l);                 \
            l = dot2(p[2], xa.z, l); l = dot2(p[3], xa.w, l);                 \
            l = dot2(p[4], xb.x, l); l = dot2(p[5], xb.y, l);                 \
            l = dot2(p[6], xb.z, l); l = dot2(p[7], xb.w, l);                 \
            acc[0][m] += l * sscale[m * nkb + kbc];                           \
          }                                                                   \
        }                                                                     \
      }                                                                       \
    }                                                                         \
    __syncthreads();                                                          \
  } while (0)

  int s0 = 0;
  for (; s0 + PF * kSlice <= K; s0 += PF * kSlice) {
    SLICE(s0, 0, s0 + PF * kSlice, true);
    SLICE(s0 + kSlice, 1, s0 + (PF + 1) * kSlice, true);
  }
  if (s0 < K) {
    SLICE(s0, 0, s0 + PF * kSlice, false);
    s0 += kSlice;
    if (s0 < K) SLICE(s0, 1, s0 + (PF + 1) * kSlice, false);
  }
#undef SLICE

  // Reduce: [MS][nt] fp32 in `red` (dynamic smem tail), then cast.
  float* red = reinterpret_cast<float*>(dyn + (MS * kSlice + MS * nkb * 4) / 4);
#pragma unroll
  for (int m = 0; m < MS; ++m) red[m * nt + t] = acc[0][m];
  __syncthreads();
  for (int off = nt >> 1; off > 0; off >>= 1) {
    if (t < off) {
#pragma unroll
      for (int m = 0; m < MS; ++m) red[m * nt + t] += red[m * nt + t + off];
    }
    __syncthreads();
  }
  if (t < M) out[t * (int64_t)N + blockIdx.x * rows + warp] = (__half)red[t * nt];
}

template <typename F>
double bench(F&& run, int iters = 200) {
  for (int i = 0; i < 20; ++i) run();
  hipDeviceSynchronize();
  hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
  hipEventRecord(a);
  for (int i = 0; i < iters; ++i) run();
  hipEventRecord(b); hipEventSynchronize(b);
  float ms = 0.f; hipEventElapsedTime(&ms, a, b);
  hipEventDestroy(a); hipEventDestroy(b);
  return ms / iters;
}
static int slot(int M) { return M <= 2 ? 2 : (M <= 4 ? 4 : 8); }

int main() {
  const int N = 4352, K = 5120, rows = 8, nt = 512, nkb = K / 128, block_n = 128;
  const int cpb = 128 / 16;
  uint8_t* dA; uint8_t* dW; __half* dC; __half* dLut; float* dAs; float* dWs;
  hipMalloc(&dA, (size_t)8 * K);
  hipMalloc(&dW, (size_t)N * K);
  hipMalloc(&dC, (size_t)8 * N * sizeof(__half));
  hipMalloc(&dLut, 256 * sizeof(__half));
  hipMalloc(&dAs, 8 * nkb * sizeof(float));
  hipMalloc(&dWs, (size_t)(N / block_n) * nkb * sizeof(float));
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> u8(0, 255);
  std::vector<uint8_t> hA((size_t)8 * K), hW((size_t)N * K);
  for (auto& v : hA) v = (uint8_t)u8(rng);
  for (auto& v : hW) v = (uint8_t)u8(rng);
  std::vector<float> hAs(8 * nkb, 0.01f), hWs((size_t)(N / block_n) * nkb, 0.01f);
  std::vector<__half> hLut(256);
  for (int i = 0; i < 256; ++i) {
    const uint16_t bits = (uint16_t)(((i & 0x80) << 8) | ((i & 0x7F) << 7));
    __builtin_memcpy(&hLut[i], &bits, sizeof(bits));
  }
  hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice);
  hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice);
  hipMemcpy(dLut, hLut.data(), 256 * sizeof(__half), hipMemcpyHostToDevice);
  hipMemcpy(dAs, hAs.data(), hAs.size() * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(dWs, hWs.data(), hWs.size() * sizeof(float), hipMemcpyHostToDevice);
  const double bytes = (double)N * K;
  const size_t grid = (N + rows - 1) / rows;
  printf("production streaming GEMV (rows=%d nt=%d), N=%d K=%d, %.1f MiB W\n",
         rows, nt, N, K, bytes / 1048576.0);
  printf("%-24s %-3s %-9s %-9s\n", "W widen", "M", "ms", "GB/s");
  for (int M : {1, 2, 4, 8}) {
    const int s = slot(M);
    const size_t smem = (size_t)s * kSlice * sizeof(__half) + (size_t)s * nkb * 4
                        + (size_t)s * nt * sizeof(float);
#define CELL(LBL, WIDENV)                                                      \
    do {                                                                       \
      double ms = bench([&] {                                                  \
        switch (s) {                                                           \
          case 2: stream<2, WIDENV, 2><<<grid, nt, smem>>>(dA,dW,dAs,dWs,dLut,dC,M,N,K,K,rows,nkb,block_n,cpb); break; \
          case 4: stream<4, WIDENV, 2><<<grid, nt, smem>>>(dA,dW,dAs,dWs,dLut,dC,M,N,K,K,rows,nkb,block_n,cpb); break; \
          default: stream<8, WIDENV, 2><<<grid, nt, smem>>>(dA,dW,dAs,dWs,dLut,dC,M,N,K,K,rows,nkb,block_n,cpb); break; \
        }                                                                      \
      });                                                                      \
      printf("%-24s %-3d %-9.4f %-9.1f\n", LBL, M, ms, bytes / (ms * 1e6));     \
    } while (0)
    CELL("LDS LUT (shipped)", 0);
    CELL("exact ALU (repo)", 1);
    CELL("exact ALU branchless", 2);
    printf("\n");
  }
  return 0;
}
