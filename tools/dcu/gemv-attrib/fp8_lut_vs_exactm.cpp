// FP8 block-128: separate the three levers inside OUR shipped geometry.
//   dequant  : 256-entry LDS LUT  vs  ALU bit shift
//   predication: runtime-M `if (m<M)`  vs  exact-M template
//   reduction: LDS tree (1 barrier/level)  vs  warp shuffle
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>

__device__ __forceinline__ float fdot2(uint32_t w2, uint32_t x2, float acc) {
  return __builtin_amdgcn_fdot2(*reinterpret_cast<const __half2*>(&w2),
                                *reinterpret_cast<const __half2*>(&x2), acc, false);
}
__device__ __forceinline__ uint16_t alu(uint8_t b) {
  return (uint16_t)(((b & 0x80) << 8) | ((b & 0x7F) << 7));
}
__device__ __forceinline__ uint32_t pair_alu(uint32_t w) {
  return (uint32_t)alu((uint8_t)w) | ((uint32_t)alu((uint8_t)(w >> 8)) << 16);
}
__device__ __forceinline__ uint32_t pair_lut(const __half* sl, uint32_t w) {
  return (uint32_t)__half_as_ushort(sl[w & 0xFF]) |
         ((uint32_t)__half_as_ushort(sl[(w >> 8) & 0xFF]) << 16);
}

template <int MS, bool EXACT, bool LUT>
__global__ void tree(const half* __restrict__ A, const uint8_t* __restrict__ B,
                     const __half* __restrict__ lut, half* __restrict__ out,
                     int M, int N, int K, int64_t w_stride) {
  extern __shared__ float red[];
  __shared__ __half sl[256];
  const int n = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
  if (LUT) { for (int i = t; i < 256; i += nt) sl[i] = lut[i]; __syncthreads(); }
  const uint8_t* row = B + (int64_t)n * w_stride;
  const uint32_t* ap = reinterpret_cast<const uint32_t*>(A);
  const int K4 = K >> 2;
  float acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0.f;
  for (int i = t; i < K4; i += nt) {
    const int blk = i >> 5;
    const uint32_t wa = reinterpret_cast<const uint32_t*>(row + (int64_t)blk * 132)[i & 31];
    const float scale = *(const float*)(row + (int64_t)blk * 132 + 128);
    const uint32_t w0 = LUT ? pair_lut(sl, wa) : pair_alu(wa);
    const uint32_t w1 = LUT ? pair_lut(sl, wa >> 16) : pair_alu(wa >> 16);
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (EXACT || m < M) {
        const uint32_t* arow = ap + (int64_t)m * (K4 * 2);
        acc[m] += (fdot2(w0, arow[2 * i], 0.f) + fdot2(w1, arow[2 * i + 1], 0.f)) * scale;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MS; ++m) if (EXACT || m < M) red[m * nt + t] = acc[m];
  __syncthreads();
  for (int off = nt >> 1; off > 0; off >>= 1) {
    if (t < off) {
#pragma unroll
      for (int m = 0; m < MS; ++m) if (EXACT || m < M) red[m * nt + t] += red[m * nt + t + off];
    }
    __syncthreads();
  }
  if (t < M) out[t * (int64_t)N + n] = (half)red[t * nt];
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
  half *dA, *dC; uint8_t* dW; __half* dLut;
  hipMalloc(&dA, (size_t)8 * K * sizeof(half));
  hipMalloc(&dW, (size_t)N * perRow);
  hipMalloc(&dC, (size_t)8 * N * sizeof(half));
  hipMalloc(&dLut, 256 * sizeof(__half));
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> u8(0, 255);
  std::normal_distribution<float> dist(0.f, 0.05f);
  std::vector<half> hA((size_t)8 * K);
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
    // Host-side bit cast: `__ushort_as_half` is device-only on DTK 26.04, so
    // build the fp16 pattern into the vector storage directly.
    const uint16_t bits =
        (uint16_t)(((i & 0x80) << 8) | ((i & 0x7F) << 7));
    __builtin_memcpy(&hLut[i], &bits, sizeof(bits));
  }
  hipMemcpy(dA, hA.data(), hA.size() * sizeof(half), hipMemcpyHostToDevice);
  hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice);
  hipMemcpy(dLut, hLut.data(), 256 * sizeof(__half), hipMemcpyHostToDevice);
  const double bytes = (double)N * perRow;
  printf("fp8 block-128, N=%d K=%d, %.1f MiB weight bytes\n", N, K, bytes / 1048576.0);
  printf("%-44s %-3s %-9s %-9s\n", "levers", "M", "ms", "GB/s");
  for (int M : {1, 2, 4, 8}) {
    const int s = slot(M);
    const size_t smem = (size_t)s * 256 * 4;
    char nm[96];
#define CELL(LBL, EXV, LUV)                                                        \
    do {                                                                           \
      snprintf(nm, sizeof(nm), "%s", LBL);                                         \
      double ms = bench([&] {                                                      \
        switch (s) {                                                               \
          case 1: tree<1,EXV,LUV><<<N,256,smem>>>(dA,dW,dLut,dC,M,N,K,perRow); break;  \
          case 4: tree<4,EXV,LUV><<<N,256,smem>>>(dA,dW,dLut,dC,M,N,K,perRow); break;  \
          default: tree<8,EXV,LUV><<<N,256,smem>>>(dA,dW,dLut,dC,M,N,K,perRow); break; \
        }                                                                          \
      });                                                                          \
      printf("%-44s %-3d %-9.4f %-9.1f\n", nm, M, ms, bytes / (ms * 1e6));          \
    } while (0)
    CELL("LUT + runtime-M  (shipped)", false, true);
    CELL("ALU + runtime-M", false, false);
    CELL("LUT + exact-M", true, true);
    CELL("ALU + exact-M", true, false);
    printf("\n");
  }
  return 0;
}
