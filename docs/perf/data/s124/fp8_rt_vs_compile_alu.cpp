// Runtime-uniform ALU-vs-LUT widen: the cost of keeping both widen arms in one
// kernel (one uniform branch per W chunk) against the compile-time ALU build.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
#include <cstring>

__device__ __forceinline__ float fdot2(uint32_t w2, uint32_t x2, float acc) {
  return __builtin_amdgcn_fdot2(*reinterpret_cast<const __half2*>(&w2),
                                *reinterpret_cast<const __half2*>(&x2), acc, false);
}
__device__ __forceinline__ uint32_t pair_lut(const __half* sl, uint32_t w) {
  return (uint32_t)__half_as_ushort(sl[w & 0xFF]) |
         ((uint32_t)__half_as_ushort(sl[(w >> 8) & 0xFF]) << 16);
}
// e4m3fn bit map (exact for all 256 codes; see .s108/lutfree_probe.py).
__device__ __constant__ uint16_t kSub[8] = {0x0000, 0x1800, 0x1C00, 0x1E00,
                                            0x2000, 0x2100, 0x2200, 0x2300};
__device__ __forceinline__ uint16_t bits1(uint32_t c) {
  const uint32_t s = (c & 0x80u) << 8;
  const uint32_t e = (c >> 3) & 0xFu;
  const uint32_t m = c & 0x7u;
  if (e != 0) return (uint16_t)(e == 0xFu && m == 0x7u ? 0x7E00u
                                                      : (s | ((e + 8u) << 10) | (m << 7)));
  return (uint16_t)(s | kSub[m]);
}
__device__ __forceinline__ uint32_t pair_alu(uint32_t w) {
  return (uint32_t)bits1(w & 0xFF) | ((uint32_t)bits1((w >> 8) & 0xFF) << 16);
}
// MODE: 0 = LUT, 1 = ALU, 2 = runtime flag (kernel arg, uniform)
template <int MS, int MODE>
__global__ void tree(const __half* __restrict__ lux_unused, const uint8_t* __restrict__ B,
                     const __half* __restrict__ lut, __half* __restrict__ out,
                     int M, int N, int K, int64_t w_stride, int alu_rt) {
  extern __shared__ float red[];
  __shared__ __half sl[256];
  const int n = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
  if (MODE != 1) { for (int i = t; i < 256; i += nt) sl[i] = lut[i]; __syncthreads(); }
  const uint8_t* row = B + (int64_t)n * w_stride;
  const int K4 = K >> 2;
  float acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0.f;
  for (int i = t; i < K4; i += nt) {
    const int blk = i >> 5;
    const uint32_t wa = reinterpret_cast<const uint32_t*>(row + (int64_t)blk * 132)[i & 31];
    const float scale = *(const float*)(row + (int64_t)blk * 132 + 128);
    uint32_t w0, w1;
    if (MODE == 1 || (MODE == 2 && alu_rt)) {
      w0 = pair_alu(wa); w1 = pair_alu(wa >> 16);
    } else {
      w0 = pair_lut(sl, wa); w1 = pair_lut(sl, wa >> 16);
    }
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        const uint32_t* arow = reinterpret_cast<const uint32_t*>(lux_unused) + (int64_t)m * (K4 * 2);
        acc[m] += (fdot2(w0, arow[2 * i], 0.f) + fdot2(w1, arow[2 * i + 1], 0.f)) * scale;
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
  const int N = 4096, K = 4096, perRow = K + 4 * (K / 128);
  __half *dA, *dC; uint8_t* dW; __half* dLut;
  hipMalloc(&dA, (size_t)8 * K * sizeof(__half));
  hipMalloc(&dW, (size_t)N * perRow);
  hipMalloc(&dC, (size_t)8 * N * sizeof(__half));
  hipMalloc(&dLut, 256 * sizeof(__half));
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> u8(0, 255);
  std::normal_distribution<float> dist(0.f, 0.05f);
  std::vector<__half> hA((size_t)8 * K);
  for (auto& v : hA) v = __float2half_rn(dist(rng) * 4.f);
  std::vector<uint8_t> hW((size_t)N * perRow, 0);
  for (int r = 0; r < N; ++r) {
    uint8_t* row = hW.data() + (size_t)r * perRow;
    for (int b = 0; b < K / 128; ++b) {
      for (int i = 0; i < 128; ++i) row[b * 132 + i] = (uint8_t)u8(rng);
      float s = 0.01f; __builtin_memcpy(row + b * 132 + 128, &s, 4);
    }
  }
  std::vector<__half> hLut(256);
  for (int i = 0; i < 256; ++i) {
    uint16_t bits = (uint16_t)(((i & 0x80) << 8) | ((i & 0x7F) << 7));
    __builtin_memcpy(&hLut[i], &bits, 2);
  }
  hipMemcpy(dA, hA.data(), hA.size() * sizeof(__half), hipMemcpyHostToDevice);
  hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice);
  hipMemcpy(dLut, hLut.data(), 256 * sizeof(__half), hipMemcpyHostToDevice);
  const double bytes = (double)N * perRow;
  printf("fp8 block-128, N=%d K=%d, %.1f MiB weight bytes\n", N, K, bytes / 1048576.0);
  printf("%-30s %-3s %-9s %-9s\n", "widen", "M", "ms", "GB/s");
  for (int M : {1, 2, 4, 8}) {
    const int s = slot(M);
    const size_t smem = (size_t)s * 256 * 4;
    char nm[64];
#define CELL(LBL, MODEV, RT)                                                   \
    do {                                                                       \
      snprintf(nm, sizeof(nm), "%s", LBL);                                     \
      double ms = bench([&] {                                                  \
        switch (s) {                                                           \
          case 1: tree<1, MODEV><<<N,256,smem>>>(dA,dW,dLut,dC,M,N,K,perRow,RT); break; \
          case 4: tree<4, MODEV><<<N,256,smem>>>(dA,dW,dLut,dC,M,N,K,perRow,RT); break; \
          default: tree<8, MODEV><<<N,256,smem>>>(dA,dW,dLut,dC,M,N,K,perRow,RT); break; \
        }                                                                      \
      });                                                                      \
      printf("%-30s %-3d %-9.4f %-9.1f\n", nm, M, ms, bytes / (ms * 1e6));      \
    } while (0)
    CELL("LUT (shipped)", 0, 0);
    CELL("ALU compile-time", 1, 0);
    CELL("runtime flag = ALU", 2, 1);
    CELL("runtime flag = LUT", 2, 0);
    printf("\n");
  }
  return 0;
}
