// FP8 block-128 decode GEMV: separate GEOMETRY from ARITHMETIC from DEQUANT.
// Every cell uses ALU dequant unless stated, so the three factors are separable:
//   geometry : warp-per-row (FastLLM)  vs  CTA-stride + LDS tree (vendored)
//   arith    : half2 mul/add (fp16 acc) vs fdot2 (fp32 acc) vs fp32 lane fma
//   dequant  : ALU shift vs 256-entry LDS LUT
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>

enum { AR_HALF2 = 0, AR_DOT2 = 1, AR_F32 = 2 };
enum { DQ_ALU = 0, DQ_LUT = 1 };

__device__ __forceinline__ float fdot2(uint32_t w2, uint32_t x2, float acc) {
  return __builtin_amdgcn_fdot2(*reinterpret_cast<const __half2*>(&w2),
                                *reinterpret_cast<const __half2*>(&x2), acc, false);
}
__device__ __forceinline__ uint16_t fp8_alu(uint8_t b) {
  return (uint16_t)(((b & 0x80) << 8) | ((b & 0x7F) << 7));
}
template <int DQ>
__device__ __forceinline__ uint32_t pair(const __half* sl, uint32_t w) {
  if (DQ == DQ_LUT)
    return (uint32_t)__half_as_ushort(sl[w & 0xFF]) |
           ((uint32_t)__half_as_ushort(sl[(w >> 8) & 0xFF]) << 16);
  return (uint32_t)fp8_alu((uint8_t)w) | ((uint32_t)fp8_alu((uint8_t)(w >> 8)) << 16);
}

// geometry A: warp owns one output row, walks its 128-byte blocks serially
template <int W, int MS, int AR, int DQ>
__global__ void g_warp(const half* __restrict__ A, const uint8_t* __restrict__ B,
                       const __half* __restrict__ lut, half* __restrict__ C,
                       int M, int k, int perRow) {
  __shared__ __half sl[256];
  if (DQ == DQ_LUT) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sl[i] = lut[i];
    __syncthreads();
  }
  const int warpId = threadIdx.x >> 5, laneId = threadIdx.x & 31;
  const int st = blockIdx.x * W + warpId;
  if (st >= k) return;
  const float magic = exp2f(8.0f);
  const uint8_t* baseB = B + (size_t)st * perRow;
  float acc[MS];
#pragma unroll
  for (int x = 0; x < MS; x++) acc[x] = 0.f;
  for (int blk = 0; blk < 4096 / 128; blk++) {
    const uint8_t* blkData = baseB + (size_t)blk * 132;
    const float blkScale = *(const float*)(blkData + 128);
    const int i = blk * 128 + laneId * 4;
    const uint32_t bb = *(const uint32_t*)(blkData + laneId * 4);
    const uint32_t b0 = pair<DQ>(sl, bb), b1 = pair<DQ>(sl, bb >> 16);
#pragma unroll
    for (int x = 0; x < MS; x++) {
      if (x < M) {
        const uint2 ra = *reinterpret_cast<const uint2*>(A + (size_t)x * 4096 + i);
        if (AR == AR_HALF2) {
          const half2 p = __hadd2(__hmul2(*reinterpret_cast<const half2*>(&ra.x),
                                          *reinterpret_cast<const half2*>(&b0)),
                                  __hmul2(*reinterpret_cast<const half2*>(&ra.y),
                                          *reinterpret_cast<const half2*>(&b1)));
          acc[x] += (__half2float(p.x) + __half2float(p.y)) * blkScale;
        } else if (AR == AR_DOT2) {
          acc[x] += (fdot2(b0, ra.x, 0.f) + fdot2(b1, ra.y, 0.f)) * blkScale;
        } else {
          const half2 a0 = *reinterpret_cast<const half2*>(&ra.x);
          const half2 a1 = *reinterpret_cast<const half2*>(&ra.y);
          const half2 w0 = *reinterpret_cast<const half2*>(&b0);
          const half2 w1 = *reinterpret_cast<const half2*>(&b1);
          acc[x] += (__low2float(a0) * __low2float(w0) + __high2float(a0) * __high2float(w0) +
                     __low2float(a1) * __low2float(w1) + __high2float(a1) * __high2float(w1)) * blkScale;
        }
      }
    }
  }
#pragma unroll
  for (int x = 0; x < MS; x++) {
    float v = acc[x];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
    acc[x] = v;
  }
  if (laneId == 0) {
#pragma unroll
    for (int x = 0; x < MS; x++)
      if (x < M) C[st + (size_t)k * x] = (half)(acc[x] * magic);
  }
}

// geometry B: whole CTA strides the row (one dword of fp8 per thread per step),
// then an LDS tree with one barrier per level
template <int MS, int AR, int DQ>
__global__ void g_tree(const half* __restrict__ A, const uint8_t* __restrict__ B,
                       const __half* __restrict__ lut, half* __restrict__ out,
                       int M, int N, int K, int64_t w_stride) {
  extern __shared__ float red[];
  __shared__ __half sl[256];
  const int n = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
  if (DQ == DQ_LUT) {
    for (int i = t; i < 256; i += nt) sl[i] = lut[i];
    __syncthreads();
  }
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
    const uint32_t w0 = pair<DQ>(sl, wa), w1 = pair<DQ>(sl, wa >> 16);
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        const uint32_t* arow = ap + (int64_t)m * (K4 * 2);
        const uint32_t x0 = arow[2 * i], x1 = arow[2 * i + 1];
        if (AR == AR_DOT2) {
          acc[m] += (fdot2(w0, x0, 0.f) + fdot2(w1, x1, 0.f)) * scale;
        } else if (AR == AR_HALF2) {
          const half2 p = __hadd2(__hmul2(*reinterpret_cast<const half2*>(&x0),
                                          *reinterpret_cast<const half2*>(&w0)),
                                  __hmul2(*reinterpret_cast<const half2*>(&x1),
                                          *reinterpret_cast<const half2*>(&w1)));
          acc[m] += (__half2float(p.x) + __half2float(p.y)) * scale;
        } else {
          const half2 a0 = *reinterpret_cast<const half2*>(&x0), a1 = *reinterpret_cast<const half2*>(&x1);
          const half2 q0 = *reinterpret_cast<const half2*>(&w0), q1 = *reinterpret_cast<const half2*>(&w1);
          acc[m] += (__low2float(a0) * __low2float(q0) + __high2float(a0) * __high2float(q0) +
                     __low2float(a1) * __low2float(q1) + __high2float(a1) * __high2float(q1)) * scale;
        }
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
  half *dA, *dC; uint8_t* dWb; __half* dLut;
  hipMalloc(&dA, (size_t)8 * K * sizeof(half));
  hipMalloc(&dWb, (size_t)N * perRow);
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
      float s = 0.01f;
      __builtin_memcpy(row + b * 132 + 128, &s, 4);
    }
  }
  std::vector<__half> hLut(256);
  for (int i = 0; i < 256; ++i) {
    // Host-side bit cast: `__ushort_as_half` is device-only on DTK 26.04.
    const uint16_t bits = (uint16_t)(((i & 0x80) << 8) | ((i & 0x7F) << 7));
    __builtin_memcpy(&hLut[i], &bits, sizeof(bits));
  }
  hipMemcpy(dA, hA.data(), hA.size() * sizeof(half), hipMemcpyHostToDevice);
  hipMemcpy(dWb, hW.data(), hW.size(), hipMemcpyHostToDevice);
  hipMemcpy(dLut, hLut.data(), 256 * sizeof(__half), hipMemcpyHostToDevice);
  const double bytes = (double)N * perRow;
  printf("fp8 block-128, N=%d K=%d, weight bytes used for GB/s = %.1f MiB\n", N, K, bytes / 1048576.0);
  printf("%-48s %-3s %-9s %-9s\n", "geometry / arithmetic / dequant", "M", "ms", "GB/s");
  for (int M : {1, 2, 4, 8}) {
    const int s = slot(M);
    const size_t smem = (size_t)s * 256 * 4;
    char nm[96];
#define WARP(NM, ARv, DQv)                                                              \
    do {                                                                                \
      snprintf(nm, sizeof(nm), "%s", NM);                                               \
      double ms = bench([&] {                                                           \
        switch (s) {                                                                    \
          case 1: g_warp<8,1,ARv,DQv><<<(K+7)/8,256>>>(dA,dWb,dLut,dC,M,N,perRow); break; \
          case 4: g_warp<8,4,ARv,DQv><<<(K+7)/8,256>>>(dA,dWb,dLut,dC,M,N,perRow); break; \
          default: g_warp<8,8,ARv,DQv><<<(K+7)/8,256>>>(dA,dWb,dLut,dC,M,N,perRow); break; \
        }                                                                               \
      });                                                                               \
      printf("%-48s %-3d %-9.4f %-9.1f\n", nm, M, ms, bytes / (ms * 1e6));               \
    } while (0)
#define TREE(NM, ARv, DQv)                                                              \
    do {                                                                                \
      snprintf(nm, sizeof(nm), "%s", NM);                                               \
      double ms = bench([&] {                                                           \
        switch (s) {                                                                    \
          case 1: g_tree<1,ARv,DQv><<<N,256,smem>>>(dA,dWb,dLut,dC,M,N,K,perRow); break;  \
          case 4: g_tree<4,ARv,DQv><<<N,256,smem>>>(dA,dWb,dLut,dC,M,N,K,perRow); break;  \
          default: g_tree<8,ARv,DQv><<<N,256,smem>>>(dA,dWb,dLut,dC,M,N,K,perRow); break; \
        }                                                                               \
      });                                                                               \
      printf("%-48s %-3d %-9.4f %-9.1f\n", nm, M, ms, bytes / (ms * 1e6));               \
    } while (0)
    WARP ("warp-per-row / half2 (fp16 acc) / ALU", AR_HALF2, DQ_ALU);
    WARP ("warp-per-row / dot2  (fp32 acc) / ALU", AR_DOT2, DQ_ALU);
    WARP ("warp-per-row / dot2  / LUT", AR_DOT2, DQ_LUT);
    TREE ("CTA-stride+tree / half2 / ALU", AR_HALF2, DQ_ALU);
    TREE ("CTA-stride+tree / dot2  / ALU", AR_DOT2, DQ_ALU);
    TREE ("CTA-stride+tree / dot2  / LUT (vendored)", AR_DOT2, DQ_LUT);
    printf("\n");
  }
  return 0;
}
