// S124 P3: attribute the FastLLM "4 -> 1 batched launch" gain (1.39x claim).
// Separates:
//   (a) launch / dispatch fixed overhead   : 4 empty launches vs 1
//   (b) tail wave                         : the same 4 GEMVs, run in one grid
//                                           vs four grids, on a grid size that
//                                           is a whole multiple of the 60 CUs
//   (c) A (activation row) re-read         : A re-read 4x vs 1x, and whether
//                                           it hits L2 either way
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>

union h8 { uint4 in; __half2 o2[4]; };

__global__ void empty_k() {}

template <int THREADS>
__global__ void gemv1(const half* __restrict__ A, const half* __restrict__ B,
                      half* __restrict__ C, int m, int k) {
  __shared__ float sd[THREADS];
  const unsigned tid = threadIdx.x;
  const int p = blockIdx.x;
  const half* __restrict__ baseB = B + (size_t)p * m;
  float acc = 0.f;
  h8 rb, ra;
  for (int i = tid * 8; i < m; i += THREADS * 8) {
    rb.in = *reinterpret_cast<const uint4*>(baseB + i);
    ra.in = *reinterpret_cast<const uint4*>(A + i);
    float s = 0.f;
    s += __low2float(ra.o2[0]) * __low2float(rb.o2[0]);
    s += __high2float(ra.o2[0]) * __high2float(rb.o2[0]);
    s += __low2float(ra.o2[1]) * __low2float(rb.o2[1]);
    s += __high2float(ra.o2[1]) * __high2float(rb.o2[1]);
    s += __low2float(ra.o2[2]) * __low2float(rb.o2[2]);
    s += __high2float(ra.o2[2]) * __high2float(rb.o2[2]);
    s += __low2float(ra.o2[3]) * __low2float(rb.o2[3]);
    s += __high2float(ra.o2[3]) * __high2float(rb.o2[3]);
    acc += s;
  }
  sd[tid] = acc;
  __syncthreads();
  for (unsigned s = THREADS / 2; s > 0; s >>= 1) {
    if (tid < s) sd[tid] += sd[tid + s];
    __syncthreads();
  }
  if (tid == 0) C[p] = (half)sd[0];
}

// one grid, blockIdx.x selects the weight then the row (FastLLM's scheme)
template <int THREADS>
__global__ void gemv4(const half* __restrict__ A, const half* __restrict__ B0,
                      const half* __restrict__ B1, const half* __restrict__ B2,
                      const half* __restrict__ B3, half* __restrict__ C0,
                      half* __restrict__ C1, half* __restrict__ C2,
                      half* __restrict__ C3, int r0, int r1, int r2, int r3,
                      int m) {
  __shared__ float sd[THREADS];
  const unsigned tid = threadIdx.x;
  const int g = blockIdx.x;
  int row; const half *B; half *C;
  if (g < r0) { row = g; B = B0; C = C0; }
  else if (g < r0 + r1) { row = g - r0; B = B1; C = C1; }
  else if (g < r0 + r1 + r2) { row = g - r0 - r1; B = B2; C = C2; }
  else { row = g - r0 - r1 - r2; B = B3; C = C3; }
  const half* __restrict__ baseB = B + (size_t)row * m;
  float acc = 0.f;
  h8 rb, ra;
  for (int i = tid * 8; i < m; i += THREADS * 8) {
    rb.in = *reinterpret_cast<const uint4*>(baseB + i);
    ra.in = *reinterpret_cast<const uint4*>(A + i);
    float s = 0.f;
    s += __low2float(ra.o2[0]) * __low2float(rb.o2[0]);
    s += __high2float(ra.o2[0]) * __high2float(rb.o2[0]);
    s += __low2float(ra.o2[1]) * __low2float(rb.o2[1]);
    s += __high2float(ra.o2[1]) * __high2float(rb.o2[1]);
    s += __low2float(ra.o2[2]) * __low2float(rb.o2[2]);
    s += __high2float(ra.o2[2]) * __high2float(rb.o2[2]);
    s += __low2float(ra.o2[3]) * __low2float(rb.o2[3]);
    s += __high2float(ra.o2[3]) * __high2float(rb.o2[3]);
    acc += s;
  }
  sd[tid] = acc;
  __syncthreads();
  for (unsigned s = THREADS / 2; s > 0; s >>= 1) {
    if (tid < s) sd[tid] += sd[tid + s];
    __syncthreads();
  }
  if (tid == 0) C[row] = (half)sd[0];
}

template <typename F>
double bench(F&& run, int iters = 400) {
  for (int i = 0; i < 30; ++i) run();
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
  int cu = 60;
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
    cu = prop.multiProcessorCount;
    printf("CU count (measured, hipDeviceProperties) = %d\n", cu);
  }
  const int m = 4096;
  // (a) launch overhead: 4 empty launches vs 1 (per-thread-block count equal).
  for (int THREADS : {128, 256}) {
    double e4 = bench([&] { empty_k<<<cu, THREADS>>>(); empty_k<<<cu, THREADS>>>();
                           empty_k<<<cu, THREADS>>>(); empty_k<<<cu, THREADS>>>(); });
    double e1 = bench([&] { empty_k<<<4 * cu, THREADS>>>(); });
    printf("launch overhead THREADS=%d: 4 launches %.4f ms, 1 launch %.4f ms, delta %.4f ms\n",
           THREADS, e4, e1, e4 - e1);
  }
  for (int THREADS : {128, 256}) {
    // (b) three row mixes over the same total work:
    //   mode 0 = the shipped q/k/v/o split (4096/1024/1024/4096)
    //   mode 1 = the same split nudged to whole multiples of `cu` (tests
    //            whether the gain is tail-wave quantization)
    //   mode 2 = four *equal* grids (removes split unevenness entirely)
    for (int mode = 0; mode < 3; ++mode) {
      int r0, r1, r2, r3;
      if (mode == 0) {
        r0 = 4096; r1 = 1024; r2 = 1024; r3 = 4096;
      } else if (mode == 1) {
        r0 = cu * 68; r1 = cu * 17; r2 = cu * 17; r3 = cu * 68;
      } else {
        r0 = r1 = r2 = r3 = 2560;  // 4 x 2560 = 10240 = the same total
      }
      const int total = r0 + r1 + r2 + r3;
      half *dA, *b0, *b1, *b2, *b3, *c0, *c1, *c2, *c3;
      hipMalloc(&dA, (size_t)m * 2);
      hipMalloc(&b0, (size_t)r0 * m * 2); hipMalloc(&b1, (size_t)r1 * m * 2);
      hipMalloc(&b2, (size_t)r2 * m * 2); hipMalloc(&b3, (size_t)r3 * m * 2);
      hipMalloc(&c0, (size_t)r0 * 2); hipMalloc(&c1, (size_t)r1 * 2);
      hipMalloc(&c2, (size_t)r2 * 2); hipMalloc(&c3, (size_t)r3 * 2);
      std::mt19937 rng(1); std::normal_distribution<float> dist(0.f, 0.05f);
      std::vector<half> h((size_t)total * m);
      for (auto& v : h) v = __float2half_rn(dist(rng));
      hipMemcpy(dA, h.data(), (size_t)m * 2, hipMemcpyHostToDevice);
      hipMemcpy(b0, h.data(), (size_t)r0 * m * 2, hipMemcpyHostToDevice);
      hipMemcpy(b1, h.data(), (size_t)r1 * m * 2, hipMemcpyHostToDevice);
      hipMemcpy(b2, h.data(), (size_t)r2 * m * 2, hipMemcpyHostToDevice);
      hipMemcpy(b3, h.data(), (size_t)r3 * m * 2, hipMemcpyHostToDevice);
      const double wbytes = (double)total * m * 2.0;
      double sep = bench([&] {
        gemv1<256><<<r0, THREADS>>>(dA, b0, c0, m, r0);
        gemv1<256><<<r1, THREADS>>>(dA, b1, c1, m, r1);
        gemv1<256><<<r2, THREADS>>>(dA, b2, c2, m, r2);
        gemv1<256><<<r3, THREADS>>>(dA, b3, c3, m, r3);
      });
      double fus = bench([&] {
        gemv4<256><<<total, THREADS>>>(dA, b0, b1, b2, b3, c0, c1, c2, c3,
                                       r0, r1, r2, r3, m);
      });
      const int nblk_max = r0 > r3 ? r0 : r3;
      const int waves = (nblk_max + cu - 1) / cu;
      const int waves_fused = (total + cu - 1) / cu;
      printf("THREADS=%d mode=%d rows=%d/%d/%d/%d waves(separate tail)=%d/%d/%d/%d "
             "waves(fused)=%d\n",
             THREADS, mode, r0, r1, r2, r3, (r0 + cu - 1) / cu, (r1 + cu - 1) / cu,
             (r2 + cu - 1) / cu, (r3 + cu - 1) / cu, waves_fused);
      printf("   separate : %.4f ms  (%.0f GB/s)\n", sep, wbytes / (sep * 1e6));
      printf("   fused    : %.4f ms  (%.0f GB/s)   %.2fx\n\n", fus,
             wbytes / (fus * 1e6), sep / fus);
      (void)waves;
      hipFree(dA); hipFree(b0); hipFree(b1); hipFree(b2); hipFree(b3);
      hipFree(c0); hipFree(c1); hipFree(c2); hipFree(c3);
    }
  }
  return 0;
}
