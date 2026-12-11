// W-side widen cost with the REPO primitives (gfx906_emu_common.cuh):
//   fp8x4_to_f16x2x2 (LDS table)  vs  fp8x4_to_f16x2x2_alu (bit map)
// Geometry = our block-scaled GEMV (one block per output row, CTA-stride over
// K/4 dwords, per-block_k scales read from a separate w_s tensor).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
#include "rocm/gfx906_emu_common.cuh"

using namespace vllm::gfx906_emu;

template <int MS, bool ALU, bool STAGE>
__global__ void gemv(const uint8_t* __restrict__ a, const uint8_t* __restrict__ w,
                     const float* __restrict__ a_s, const float* __restrict__ w_s,
                     const __half* __restrict__ lut, __half* __restrict__ out,
                     int M, int N, int K4, int64_t w_stride, int nkb, int dpb) {
  extern __shared__ float red[];
  __shared__ __half sl[256];
  const int n = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
  if (STAGE) { fp8_lut_stage(sl, lut, nt); __syncthreads(); }
  const uint32_t* __restrict__ wp =
      reinterpret_cast<const uint32_t*>(w + (int64_t)n * w_stride);
  const uint32_t* __restrict__ ap = reinterpret_cast<const uint32_t*>(a);
  const float* __restrict__ wsr = w_s + (int64_t)n * nkb;
  float acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0.f;
  for (int i = t; i < K4; i += nt) {
    const uint32_t wa = wp[i];
    uint32_t w0, w1;
    if (ALU) fp8x4_to_f16x2x2_alu(wa, w0, w1);
    else fp8x4_to_f16x2x2(sl, wa, w0, w1);
    const float wsv = wsr[i / dpb];
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        uint32_t x0, x1;
        fp8x4_to_f16x2x2(sl, ap[(int64_t)m * K4 + i], x0, x1);
        acc[m] += (dot2(w0, x0, 0.f) + dot2(w1, x1, 0.f)) * wsv * a_s[m];
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MS; ++m) if (m < M) red[m * nt + t] = acc[m];
  __syncthreads();
  for (int off = nt >> 1; off > 0; off >>= 1) {
    if (t < off) {
#pragma unroll
      for (int m = 0; m < MS; ++m) if (m < M) red[m * nt + t] += red[m * nt + t + off];
    }
    __syncthreads();
  }
  if (t < M) out[t * (int64_t)N + n] = (__half)red[t * nt];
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
static int slot(int M) { return M <= 1 ? 1 : (M <= 4 ? 4 : 8); }

int main() {
  const int N = 4096, K = 4096, K4 = K / 4, dpb = 32, nkb = K / 128;
  uint8_t *dA, *dW; __half *dC, *dLut; float *dAs, *dWs;
  hipMalloc(&dA, (size_t)8 * K);
  hipMalloc(&dW, (size_t)N * K);
  hipMalloc(&dC, (size_t)8 * N * sizeof(__half));
  hipMalloc(&dLut, 256 * sizeof(__half));
  hipMalloc(&dAs, 8 * sizeof(float));
  hipMalloc(&dWs, (size_t)N * nkb * sizeof(float));
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> u8(0, 255);
  std::normal_distribution<float> dist(0.f, 0.05f);
  std::vector<float> hAs(8, 0.01f);
  std::vector<float> hWs((size_t)N * nkb, 0.01f);
  std::vector<uint8_t> hA((size_t)8 * K), hW((size_t)N * K);
  for (auto& v : hA) v = (uint8_t)u8(rng);
  for (auto& v : hW) v = (uint8_t)u8(rng);
  std::vector<__half> hLut(256);
  for (int i = 0; i < 256; ++i) {
    uint16_t bits = (uint16_t)(((i & 0x80) << 8) | ((i & 0x7F) << 7));
    __builtin_memcpy(&hLut[i], &bits, 2);
  }
  hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice);
  hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice);
  hipMemcpy(dLut, hLut.data(), 256 * sizeof(__half), hipMemcpyHostToDevice);
  hipMemcpy(dAs, hAs.data(), 8 * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(dWs, hWs.data(), hWs.size() * sizeof(float), hipMemcpyHostToDevice);
  const double bytes = (double)N * K;
  printf("fp8 block-128 GEMV (repo primitives), N=%d K=%d, %.1f MiB W\n",
         N, K, bytes / 1048576.0);
  printf("%-34s %-3s %-9s %-9s\n", "W widen", "M", "ms", "GB/s");
  for (int M : {1, 2, 4, 8}) {
    const int s = slot(M);
    const size_t smem = (size_t)s * 256 * 4;
    char nm[64];
#define CELL(LBL, ALUV, STGV)                                                   \
    do {                                                                        \
      snprintf(nm, sizeof(nm), "%s", LBL);                                      \
      double ms = bench([&] {                                                   \
        switch (s) {                                                            \
          case 1: gemv<1, ALUV, STGV><<<N,256,smem>>>(dA,dW,dAs,dWs,dLut,dC,M,N,K4,K,nkb,dpb); break; \
          case 4: gemv<4, ALUV, STGV><<<N,256,smem>>>(dA,dW,dAs,dWs,dLut,dC,M,N,K4,K,nkb,dpb); break; \
          default: gemv<8, ALUV, STGV><<<N,256,smem>>>(dA,dW,dAs,dWs,dLut,dC,M,N,K4,K,nkb,dpb); break; \
        }                                                                       \
      });                                                                       \
      printf("%-34s %-3d %-9.4f %-9.1f\n", nm, M, ms, bytes / (ms * 1e6));        \
    } while (0)
    CELL("LUT (shipped)", false, true);
    CELL("ALU (repo fp8_to_f16_bits)", true, false);
    printf("\n");
  }
  return 0;
}
