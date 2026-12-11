// Measured read roof under the same conditions as the probes (single card, no
// other load): a pure streaming sum over the same weight buffer.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <vector>
__global__ void sumk(const uint4* __restrict__ p, float* __restrict__ out, long n4) {
  float acc = 0.f;
  const long stride = (long)gridDim.x * blockDim.x;
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 4 * stride < n4; i += 4 * stride) {
    uint4 v0 = p[i], v1 = p[i + stride], v2 = p[i + 2 * stride], v3 = p[i + 3 * stride];
    acc += (float)__half2float(*(__half*)&v0.x) + (float)__half2float(*(__half*)&v1.x) +
           (float)__half2float(*(__half*)&v2.x) + (float)__half2float(*(__half*)&v3.x);
  }
  for (; i < n4; i += stride) {
    uint4 v = p[i];
    acc += (float)__half2float(*(__half*)&v.x);
  }
  if (acc == 1234.5f) out[0] = acc;
}
int main() {
  const long bytes = 170L * 1024 * 1024;  // same size as the N=17408 K=5120 fp16 weight
  uint4* d; hipMalloc(&d, bytes);
  hipMemset(d, 0, bytes);
  float* o; hipMalloc(&o, 4);
  for (int blocks : {1024, 2048, 4096, 8192}) {
    for (int i = 0; i < 5; ++i) sumk<<<blocks, 256>>>(d, o, bytes / 16);
    hipDeviceSynchronize();
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    hipEventRecord(a);
    for (int i = 0; i < 50; ++i) sumk<<<blocks, 256>>>(d, o, bytes / 16);
    hipEventRecord(b); hipEventSynchronize(b);
    float ms = 0; hipEventElapsedTime(&ms, a, b);
    printf("read roof: blocks=%-5d  %.4f ms  %.1f GB/s\n", blocks, ms / 50, bytes / ((ms / 50) * 1e6));
    hipEventDestroy(a); hipEventDestroy(b);
  }
  return 0;
}
