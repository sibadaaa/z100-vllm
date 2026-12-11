// Clean attribution on the served per-rank GEMV shape (N=17408, K=5120).
// Every variant here keeps blockDim == the stride it was written for, so no
// variant silently does less work (an earlier draft let blockDim < TP).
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
union h8 { uint4 in; __half2 o2[4]; };

// FastLLM: uint4 both sides, one fp32 lane accumulator per element, exact PART
template <int PART>
__global__ void ff256(const half* __restrict__ A, const half* __restrict__ B,
                      half* __restrict__ C, int m, int k) {
  __shared__ float sdata[PART][256];
  const unsigned tid = threadIdx.x;
  const int p = blockIdx.x;
  const half* __restrict__ baseB = B + (size_t)p * m;
  float acc[PART];
#pragma unroll
  for (int x = 0; x < PART; x++) acc[x] = 0.f;
  h8 rb, ra;
  for (int i = tid * 8; i < m; i += 256 * 8) {
    rb.in = *reinterpret_cast<const uint4*>(baseB + i);
#pragma unroll
    for (int x = 0; x < PART; x++) {
      ra.in = *reinterpret_cast<const uint4*>(A + (size_t)x * m + i);
      float s = 0.f;
      s += __low2float(ra.o2[0]) * __low2float(rb.o2[0]);
      s += __high2float(ra.o2[0]) * __high2float(rb.o2[0]);
      s += __low2float(ra.o2[1]) * __low2float(rb.o2[1]);
      s += __high2float(ra.o2[1]) * __high2float(rb.o2[1]);
      s += __low2float(ra.o2[2]) * __low2float(rb.o2[2]);
      s += __high2float(ra.o2[2]) * __high2float(rb.o2[2]);
      s += __low2float(ra.o2[3]) * __low2float(rb.o2[3]);
      s += __high2float(ra.o2[3]) * __high2float(rb.o2[3]);
      acc[x] += s;
    }
  }
#pragma unroll
  for (int x = 0; x < PART; x++) sdata[x][tid] = acc[x];
  __syncthreads();
  for (unsigned s = 128; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int x = 0; x < PART; x++) sdata[x][tid] += sdata[x][tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int x = 0; x < PART; x++) C[p + (size_t)k * x] = (half)sdata[x][0];
  }
}

// vendored shape with switchable load width and M mode; nt is a runtime value
template <int MS, bool EXACT, bool U4, int NTMODE>
__global__ void vd(const uint32_t* __restrict__ xp, const uint32_t* __restrict__ wp,
                   half* __restrict__ out, int M, int N, int K2) {
  extern __shared__ float red[];
  const int n = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
  const uint32_t* __restrict__ wrow = wp + (int64_t)n * K2;
  float acc[MS];
#pragma unroll
  for (int m = 0; m < MS; ++m) acc[m] = 0.0f;
  if (U4) {
    const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(wrow);
    const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(xp);
    const int K8 = K2 >> 2;
    for (int i = t; i < K8; i += nt) {
      const uint4 wh = w4[i];
#pragma unroll
      for (int m = 0; m < MS; ++m) {
        if (EXACT || m < M) {
          const uint4 xh = x4[(int64_t)m * K8 + i];
          acc[m] = dot2(wh.x, xh.x, acc[m]);
          acc[m] = dot2(wh.y, xh.y, acc[m]);
          acc[m] = dot2(wh.z, xh.z, acc[m]);
          acc[m] = dot2(wh.w, xh.w, acc[m]);
        }
      }
    }
  } else {
    for (int i = t; i < K2; i += nt) {
      const uint32_t wh = wrow[i];
#pragma unroll
      for (int m = 0; m < MS; ++m) {
        if (EXACT || m < M) acc[m] = dot2(wh, xp[(int64_t)m * K2 + i], acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MS; ++m) if (EXACT || m < M) red[m * nt + t] = acc[m];
  __syncthreads();
  for (int off = nt >> 1; off > 0; off >>= 1) {
    if (t < off) {
#pragma unroll
      for (int m = 0; m < MS; ++m)
        if (EXACT || m < M) red[m * nt + t] += red[m * nt + t + off];
    }
    __syncthreads();
  }
  if (t < MS) out[t * (int64_t)N + n] = (half)red[t * nt];
}

template <typename F>
double bench(F&& run, int iters = 100) {
  for (int i = 0; i < 10; ++i) run();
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
  const int N = 17408, K = 5120, K2 = K / 2;
  half *dA, *dC; uint32_t* dW;
  hipMalloc(&dA, (size_t)8 * K * sizeof(half));
  hipMalloc(&dW, (size_t)N * K * sizeof(half));
  hipMalloc(&dC, (size_t)8 * N * sizeof(half));
  std::mt19937 rng(11);
  std::normal_distribution<float> dist(0.f, 0.05f);
  std::vector<half> hA((size_t)8 * K), hW((size_t)N * K);
  for (auto& v : hA) v = __float2half_rn(dist(rng));
  for (auto& v : hW) v = __float2half_rn(dist(rng));
  hipMemcpy(dA, hA.data(), hA.size() * sizeof(half), hipMemcpyHostToDevice);
  hipMemcpy(dW, hW.data(), hW.size() * sizeof(half), hipMemcpyHostToDevice);
  const double bytesW = (double)N * K * 2.0;
  printf("N=%d K=%d  weight = %.0f MiB; measured read roof on this card = 783 GB/s\n",
         N, K, bytesW / 1048576.0);
  printf("%-46s %-3s %-9s %-9s\n", "variant", "M", "ms", "GB/s");
  const uint32_t* xp = reinterpret_cast<const uint32_t*>(dA);
  for (int M : {1, 2, 4, 8}) {
    // FastLLM native: fp16, 256 threads, PART = M (its own launcher)
    for (int nt : {64, 128, 256}) {
      char nm[96];
      snprintf(nm, sizeof(nm), "FastLLM uint4+fp32-fma  nt=%d%s", nt,
               nt == 256 ? " (its own launch)" : " (invalid: its stride is 256)");
      if (nt == 256) {
        double ms = bench([&] {
          switch (M) {
            case 1: ff256<1><<<N, 256>>>(dA, reinterpret_cast<half*>(dW), dC, K, N); break;
            case 2: ff256<2><<<N, 256>>>(dA, reinterpret_cast<half*>(dW), dC, K, N); break;
            case 4: ff256<4><<<N, 256>>>(dA, reinterpret_cast<half*>(dW), dC, K, N); break;
            default: ff256<8><<<N, 256>>>(dA, reinterpret_cast<half*>(dW), dC, K, N); break;
          }
        });
        printf("%-46s %-3d %-9.4f %-9.1f\n", nm, M, ms, bytesW / (ms * 1e6));
      }
      (void)nt;
    }
    const int s = M <= 1 ? 1 : (M <= 4 ? 4 : 8);
    for (int nt : {64, 128, 256}) {
      char nm[96];
      snprintf(nm, sizeof(nm), "vendored dword+dot2 runtime-M nt=%d", nt);
      double ms = bench([&] {
        const size_t smem = (size_t)s * nt * 4;
        switch (s) {
          case 1: vd<1, false, false, 0><<<N, nt, smem>>>(xp, dW, dC, M, N, K2); break;
          case 4: vd<4, false, false, 0><<<N, nt, smem>>>(xp, dW, dC, M, N, K2); break;
          default: vd<8, false, false, 0><<<N, nt, smem>>>(xp, dW, dC, M, N, K2); break;
        }
      });
      printf("%-46s %-3d %-9.4f %-9.1f\n", nm, M, ms, bytesW / (ms * 1e6));

      snprintf(nm, sizeof(nm), "improved uint4+dot2 exact-M  nt=%d", nt);
      ms = bench([&] {
        const size_t smem = (size_t)M * nt * 4;
        switch (M) {
          case 1: vd<1, true, true, 0><<<N, nt, smem>>>(xp, dW, dC, M, N, K2); break;
          case 2: vd<2, true, true, 0><<<N, nt, smem>>>(xp, dW, dC, M, N, K2); break;
          case 4: vd<4, true, true, 0><<<N, nt, smem>>>(xp, dW, dC, M, N, K2); break;
          default: vd<8, true, true, 0><<<N, nt, smem>>>(xp, dW, dC, M, N, K2); break;
        }
      });
      printf("%-46s %-3d %-9.4f %-9.1f\n", nm, M, ms, bytesW / (ms * 1e6));

      snprintf(nm, sizeof(nm), "improved dword+dot2 exact-M nt=%d", nt);
      ms = bench([&] {
        const size_t smem = (size_t)M * nt * 4;
        switch (M) {
          case 1: vd<1, true, false, 0><<<N, nt, smem>>>(xp, dW, dC, M, N, K2); break;
          case 2: vd<2, true, false, 0><<<N, nt, smem>>>(xp, dW, dC, M, N, K2); break;
          case 4: vd<4, true, false, 0><<<N, nt, smem>>>(xp, dW, dC, M, N, K2); break;
          default: vd<8, true, false, 0><<<N, nt, smem>>>(xp, dW, dC, M, N, K2); break;
        }
      });
      printf("%-46s %-3d %-9.4f %-9.1f\n", nm, M, ms, bytesW / (ms * 1e6));
    }
    printf("\n");
  }
  return 0;
}
