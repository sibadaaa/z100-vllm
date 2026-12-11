// Orthogonal attribution of the FastLLM-vs-vendored GEMV gap on Z100 (gfx906).
//  fp8 block-128: {warp-per-row, CTA-stride+tree} x {ALU dequant, LDS LUT}
//  dense fp16:    {uint4 load, dword load} x {fp32 lane fma, dot2} x {exact-M, runtime-M}
// All variants use the MS-matched shared-memory slot the real launchers use.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>

__device__ __forceinline__ float dot2(uint32_t w2, uint32_t x2, float acc) {
  return __builtin_amdgcn_fdot2(*reinterpret_cast<const __half2*>(&w2),
                                *reinterpret_cast<const __half2*>(&x2), acc, false);
}
__device__ __forceinline__ uint16_t fp8_alu(uint8_t b) {
  return (uint16_t)(((b & 0x80) << 8) | ((b & 0x7F) << 7));
}
__device__ __forceinline__ uint32_t fp8_pair_alu(uint32_t w) {
  return (uint32_t)fp8_alu((uint8_t)w) | ((uint32_t)fp8_alu((uint8_t)(w >> 8)) << 16);
}
__device__ __forceinline__ uint32_t fp8_pair_lut(const __half* sl, uint32_t w) {
  return (uint32_t)__half_as_ushort(sl[w & 0xFF]) |
         ((uint32_t)__half_as_ushort(sl[(w >> 8) & 0xFF]) << 16);
}

// ---------------- fp8 block-128 decode GEMV ----------------
template <int W, int MS, bool USE_LUT>
__global__ void fp8_warp(const half* __restrict__ A, const uint8_t* __restrict__ B,
                         const __half* __restrict__ lut, half* __restrict__ C,
                         int M, int k, int perRow) {
  __shared__ __half sl[256];
  const int warpId = threadIdx.x >> 5, laneId = threadIdx.x & 31;
  const int st = blockIdx.x * W + warpId;
  if (USE_LUT) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sl[i] = lut[i];
    __syncthreads();
  }
  if (st >= k) return;
  const float magic = exp2f(8.0f);
  const int numBlocks = (M >= 0 ? 4096 : 0) / 128;  // m is fixed at 4096 here
  const uint8_t* baseB = B + (size_t)st * perRow;
  float acc[MS];
#pragma unroll
  for (int x = 0; x < MS; x++) acc[x] = 0.f;
  for (int blk = 0; blk < numBlocks; blk++) {
    const uint8_t* blkData = baseB + (size_t)blk * 132;
    const float blkScale = *(const float*)(blkData + 128);
    const int localOff = laneId * 4;
    const int i = blk * 128 + localOff;
    const uint32_t bb = *(const uint32_t*)(blkData + localOff);
    uint32_t b0, b1;
    if (USE_LUT) { b0 = fp8_pair_lut(sl, bb); b1 = fp8_pair_lut(sl, bb >> 16); }
    else         { b0 = fp8_pair_alu(bb);       b1 = fp8_pair_alu(bb >> 16); }
#pragma unroll
    for (int x = 0; x < MS; x++) {
      if (x < M) {
        const uint2 ra = *reinterpret_cast<const uint2*>(A + (size_t)x * 4096 + i);
        const half2 p = __hadd2(__hmul2(*reinterpret_cast<const half2*>(&ra.x),
                                        *reinterpret_cast<const half2*>(&b0)),
                                __hmul2(*reinterpret_cast<const half2*>(&ra.y),
                                        *reinterpret_cast<const half2*>(&b1)));
        acc[x] += (__half2float(p.x) + __half2float(p.y)) * blkScale;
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

template <int MS, bool USE_LUT>
__global__ void fp8_tree(const half* __restrict__ A, const uint8_t* __restrict__ B,
                         const __half* __restrict__ lut, half* __restrict__ out,
                         int M, int N, int K, int64_t w_stride) {
  extern __shared__ float red[];
  __shared__ __half sl[256];
  const int n = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
  if (USE_LUT) {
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
    const uint32_t w0 = USE_LUT ? fp8_pair_lut(sl, wa) : fp8_pair_alu(wa);
    const uint32_t w1 = USE_LUT ? fp8_pair_lut(sl, wa >> 16) : fp8_pair_alu(wa >> 16);
#pragma unroll
    for (int m = 0; m < MS; ++m) {
      if (m < M) {
        const uint32_t* arow = ap + (int64_t)m * (K4 * 2);
        acc[m] += (dot2(w0, arow[2 * i], 0.f) + dot2(w1, arow[2 * i + 1], 0.f)) * scale;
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

// ---------------- dense fp16 GEMV ----------------
union h8 { uint4 in; __half2 o2[4]; };
template <int TP, int PART>
__global__ void dense_lane_fma(const half* __restrict__ A, const half* __restrict__ B,
                               half* __restrict__ C, int m, int k) {
  __shared__ float sdata[PART][TP];
  const unsigned tid = threadIdx.x;
  const int p = blockIdx.x;
  const half* __restrict__ baseB = B + (size_t)p * m;
  float acc[PART];
#pragma unroll
  for (int x = 0; x < PART; x++) acc[x] = 0.f;
  h8 rb, ra;
  for (int i = tid * 8; i < m; i += TP * 8) {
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
  for (unsigned s = TP / 2; s > 0; s >>= 1) {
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

// uint4 loads + dot2 (compile-time PART)
template <int TP, int PART>
__global__ void dense_u4_dot2(const half* __restrict__ A, const half* __restrict__ B,
                              half* __restrict__ C, int m, int k) {
  __shared__ float sdata[PART][TP];
  const unsigned tid = threadIdx.x;
  const int p = blockIdx.x;
  const half* __restrict__ baseB = B + (size_t)p * m;
  float acc[PART];
#pragma unroll
  for (int x = 0; x < PART; x++) acc[x] = 0.f;
  const uint4* __restrict__ bv = reinterpret_cast<const uint4*>(baseB);
  const int m8 = m >> 3;
  for (int i = tid; i < m8; i += TP) {
    const uint4 w4 = bv[i];
#pragma unroll
    for (int x = 0; x < PART; x++) {
      const uint4 a4 = reinterpret_cast<const uint4*>(A + (size_t)x * m)[i];
      acc[x] = dot2(w4.x, a4.x, acc[x]);
      acc[x] = dot2(w4.y, a4.y, acc[x]);
      acc[x] = dot2(w4.z, a4.z, acc[x]);
      acc[x] = dot2(w4.w, a4.w, acc[x]);
    }
  }
#pragma unroll
  for (int x = 0; x < PART; x++) sdata[x][tid] = acc[x];
  __syncthreads();
  for (unsigned s = TP / 2; s > 0; s >>= 1) {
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

// vendored shape: dword loads + dot2, M either runtime or template
template <int MS, bool EXACT>
__global__ void dense_vendored(const uint32_t* __restrict__ xp, const uint32_t* __restrict__ wp,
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
      for (int m = 0; m < MS; ++m)
        if (EXACT || m < M) red[m * nt + t] += red[m * nt + t + off];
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

// MS slot the real launchers pick for a runtime M
static int slot(int M) { return M <= 1 ? 1 : (M <= 4 ? 4 : 8); }

int main() {
  const int N = 4096, K = 4096, K2 = K / 2;
  const int perRow = K + 4 * (K / 128);
  half *dA, *dC; uint8_t* dWb; half* dWf; uint32_t* dWu; __half* dLut;
  hipMalloc(&dA, (size_t)8 * K * sizeof(half));
  hipMalloc(&dWf, (size_t)N * K * sizeof(half));
  hipMalloc(&dWu, (size_t)N * K * sizeof(half));
  hipMalloc(&dWb, (size_t)N * perRow);
  hipMalloc(&dC, (size_t)8 * N * sizeof(half));
  hipMalloc(&dLut, 256 * sizeof(__half));
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> u8(0, 255);
  std::normal_distribution<float> dist(0.f, 0.05f);
  std::vector<half> hA((size_t)8 * K), hWf((size_t)N * K);
  for (auto& v : hA) v = __float2half_rn(dist(rng) * 4.f);
  for (auto& v : hWf) v = __float2half_rn(dist(rng));
  std::vector<uint8_t> hWb((size_t)N * perRow, 0);
  for (int r = 0; r < N; ++r) {
    uint8_t* row = hWb.data() + (size_t)r * perRow;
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
  hipMemcpy(dWf, hWf.data(), hWf.size() * sizeof(half), hipMemcpyHostToDevice);
  hipMemcpy(dWu, dWf, (size_t)N * K * sizeof(half), hipMemcpyDeviceToDevice);
  hipMemcpy(dWb, hWb.data(), hWb.size(), hipMemcpyHostToDevice);
  hipMemcpy(dLut, hLut.data(), 256 * sizeof(__half), hipMemcpyHostToDevice);

  const double bytesDense = (double)N * K * 2.0;
  const double bytesFp8 = (double)N * perRow;
  printf("== dense fp16 GEMV, N=%d K=%d, weight = %.1f MiB ==\n", N, K, bytesDense / 1048576.0);
  printf("%-40s %-3s %-9s %-9s\n", "variant (nt=256)", "M", "ms", "GB/s");
  for (int M = 1; M <= 8; M *= 2) {
    const int s = slot(M);
    char nm[80];
#define DENSE_CASE(fn, label)                                                        \
  do {                                                                               \
    snprintf(nm, sizeof(nm), "%s", label);                                           \
    double ms = bench([&] {                                                          \
      switch (M) {                                                                   \
        case 1: fn<256, 1><<<N, 256>>>(dA, dWf, dC, K, N); break;                          \
        case 2: fn<256, 2><<<N, 256>>>(dA, dWf, dC, K, N); break;                          \
        case 4: fn<256, 4><<<N, 256>>>(dA, dWf, dC, K, N); break;                          \
        default: fn<256, 8><<<N, 256>>>(dA, dWf, dC, K, N); break;                         \
      }                                                                              \
    });                                                                              \
    printf("%-40s %-3d %-9.4f %-9.1f\n", nm, M, ms, bytesDense / (ms * 1e6));          \
  } while (0)
    DENSE_CASE(dense_lane_fma, "FastLLM: uint4 + fp32 lane fma");
    DENSE_CASE(dense_u4_dot2, "hybrid:   uint4 + dot2");
    snprintf(nm, sizeof(nm), "vendored: dword + dot2, exact-M");
    double ms = bench([&] {
      switch (M) {
        case 1: dense_vendored<1, true><<<N, 256, 1 * 256 * 4>>>(reinterpret_cast<const uint32_t*>(dA), dWu, dC, M, N, K2); break;
        case 2: dense_vendored<2, true><<<N, 256, 2 * 256 * 4>>>(reinterpret_cast<const uint32_t*>(dA), dWu, dC, M, N, K2); break;
        case 4: dense_vendored<4, true><<<N, 256, 4 * 256 * 4>>>(reinterpret_cast<const uint32_t*>(dA), dWu, dC, M, N, K2); break;
        default: dense_vendored<8, true><<<N, 256, 8 * 256 * 4>>>(reinterpret_cast<const uint32_t*>(dA), dWu, dC, M, N, K2); break;
      }
    });
    printf("%-40s %-3d %-9.4f %-9.1f\n", nm, M, ms, bytesDense / (ms * 1e6));
    snprintf(nm, sizeof(nm), "vendored: dword + dot2, runtime-M (shipped)");
    ms = bench([&] {
      switch (s) {
        case 1: dense_vendored<1, false><<<N, 256, 1 * 256 * 4>>>(reinterpret_cast<const uint32_t*>(dA), dWu, dC, M, N, K2); break;
        case 4: dense_vendored<4, false><<<N, 256, 4 * 256 * 4>>>(reinterpret_cast<const uint32_t*>(dA), dWu, dC, M, N, K2); break;
        default: dense_vendored<8, false><<<N, 256, 8 * 256 * 4>>>(reinterpret_cast<const uint32_t*>(dA), dWu, dC, M, N, K2); break;
      }
    });
    printf("%-40s %-3d %-9.4f %-9.1f\n", nm, M, ms, bytesDense / (ms * 1e6));
    printf("\n");
#undef DENSE_CASE
  }

  printf("== fp8 block-128 decode GEMV, N=%d K=%d (2x2) ==\n", N, K);
  printf("%-40s %-3s %-9s %-9s\n", "variant (nt=256)", "M", "ms", "GB/s");
  for (int M : {1, 2, 4, 8}) {
    const int s = slot(M);
    struct V { const char* nm; int kind; bool lut; };
    const V vs[4] = {
        {"warp-per-row + ALU  (FastLLM)", 0, false},
        {"warp-per-row + LUT", 1, true},
        {"CTA-stride+tree + ALU", 2, false},
        {"CTA-stride+tree + LUT (vendored)", 3, true}};
    for (const V& v : vs) {
      double ms = bench([&] {
        if (v.kind < 2) {
          const int W = 8;
          switch (s) {
            case 1:
              if (v.lut) fp8_warp<W, 1, true><<<(K + W - 1) / W, 256>>>(dA, dWb, dLut, dC, M, N, perRow);
              else fp8_warp<W, 1, false><<<(K + W - 1) / W, 256>>>(dA, dWb, dLut, dC, M, N, perRow);
              break;
            case 4:
              if (v.lut) fp8_warp<W, 4, true><<<(K + W - 1) / W, 256>>>(dA, dWb, dLut, dC, M, N, perRow);
              else fp8_warp<W, 4, false><<<(K + W - 1) / W, 256>>>(dA, dWb, dLut, dC, M, N, perRow);
              break;
            default:
              if (v.lut) fp8_warp<W, 8, true><<<(K + W - 1) / W, 256>>>(dA, dWb, dLut, dC, M, N, perRow);
              else fp8_warp<W, 8, false><<<(K + W - 1) / W, 256>>>(dA, dWb, dLut, dC, M, N, perRow);
              break;
          }
        } else {
          const size_t smem = (size_t)s * 256 * 4;
          switch (s) {
            case 1:
              if (v.lut) fp8_tree<1, true><<<N, 256, smem>>>(dA, dWb, dLut, dC, M, N, K, perRow);
              else fp8_tree<1, false><<<N, 256, smem>>>(dA, dWb, dLut, dC, M, N, K, perRow);
              break;
            case 4:
              if (v.lut) fp8_tree<4, true><<<N, 256, smem>>>(dA, dWb, dLut, dC, M, N, K, perRow);
              else fp8_tree<4, false><<<N, 256, smem>>>(dA, dWb, dLut, dC, M, N, K, perRow);
              break;
            default:
              if (v.lut) fp8_tree<8, true><<<N, 256, smem>>>(dA, dWb, dLut, dC, M, N, K, perRow);
              else fp8_tree<8, false><<<N, 256, smem>>>(dA, dWb, dLut, dC, M, N, K, perRow);
              break;
          }
        }
      });
      printf("%-40s %-3d %-9.4f %-9.1f\n", v.nm, M, ms, bytesFp8 / (ms * 1e6));
    }
    printf("\n");
  }
  return 0;
}
