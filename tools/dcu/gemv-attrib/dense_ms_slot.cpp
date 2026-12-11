// Disentangle the two things inside the vendored kernel's `if (m < M)`:
//   (a) SLOT WASTE  : MS is one of {1,4,8}, so M=2 runs a 4-wide unrolled body
//   (b) PREDICATION : the guard is a runtime value, so the dead lanes still emit
//                     their global_load_dword + s_waitcnt vmcnt(0)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>

__device__ __forceinline__ float dot2(uint32_t w2, uint32_t x2, float acc) {
  return __builtin_amdgcn_fdot2(*reinterpret_cast<const __half2*>(&w2),
                                *reinterpret_cast<const __half2*>(&x2), acc, false);
}
// MS = width of the unrolled body, EXACT = whether M is known to the compiler
template <int MS, bool EXACT>
__global__ void k(const uint32_t* __restrict__ xp, const uint32_t* __restrict__ wp,
                  half* __restrict__ out, int M, int N, int K2) {
  extern __shared__ float red[];
  const int n = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
  const uint32_t* __restrict__ wrow = wp + (int64_t)n * K2;
  float acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0.0f;
  for (int i = t; i < K2; i += nt) {
    const uint32_t wh = wrow[i];
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (EXACT || m < M) acc[m] = dot2(wh, xp[(int64_t)m * K2 + i], acc[m]);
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
  if (t < MS) out[t * (int64_t)N + n] = (half)red[t * nt];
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
int main() {
  const int N = 4096, K = 4096, K2 = K / 2;
  uint32_t *dW; half *dA, *dC;
  hipMalloc(&dA, (size_t)8 * K * sizeof(half));
  hipMalloc(&dW, (size_t)N * K * sizeof(half));
  hipMalloc(&dC, (size_t)8 * N * sizeof(half));
  std::mt19937 rng(2); std::normal_distribution<float> dist(0.f, 0.05f);
  std::vector<half> h((size_t)N * K);
  for (auto& v : h) v = __float2half_rn(dist(rng));
  hipMemcpy(dW, h.data(), h.size() * sizeof(half), hipMemcpyHostToDevice);
  hipMemcpy(dA, h.data(), (size_t)8 * K * sizeof(half), hipMemcpyHostToDevice);
  const double bytes = (double)N * K * 2.0;
  auto const uint32 = reinterpret_cast<const uint32_t*>(dA);
  printf("N=%d K=%d  (%.0f MiB)   dword+dot2, nt=256\n", N, K, bytes / 1048576.0);
  printf("%-40s %-3s %-9s %-9s\n", "body width / M knowledge", "M", "ms", "GB/s");
  struct C { const char* nm; int ms; bool exact; };
  const C cells[] = {
      {"MS=4, runtime M (shipped slot for M=2/3)", 4, false},
      {"MS=4, M known = 2 (predication folds)", 4, true},
      {"MS=2, M known = 2 (also no slot waste)", 2, true},
  };
  for (int M : {2, 3}) {
    for (const C& c : cells) {

      double ms = bench([&] {
        const size_t sm = (size_t)c.ms * 256 * 4;
        if (c.ms == 4 && !c.exact) k<4, false><<<N, 256, sm>>>(uint32, dW, dC, M, N, K2);
        else if (c.ms == 4)        k<4, true ><<<N, 256, sm>>>(uint32, dW, dC, M, N, K2);
        else                       k<2, true ><<<N, 256, sm>>>(uint32, dW, dC, M, N, K2);
      });
      printf("%-40s %-3d %-9.4f %-9.1f\n", c.nm, M, ms, bytes / (ms * 1e6));
    }
    printf("\n");
  }
  return 0;
}
