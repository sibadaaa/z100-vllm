// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <torch/all.h>

#include <optional>
#include <tuple>

// FP8 (W8A8) GEMM/GEMV for gfx906 (Vega20 / Hygon Z100).
//
// gfx906 has no fp8 conversion instruction and no MFMA/WMMA, so this kernel
// emulates FP8 with fp16 hardware: fp8 -> fp16 through a 256-entry LDS table
// (`ds_read_u16`, exact for e4m3fn and e5m2) followed by `v_dot2_f32_f16`
// with fp32 accumulation.  Weights are consumed **in their checkpoint layout**
// ([N, K], one byte per element); nothing is dequantized, transposed or
// materialized into fp16.
//
// See csrc/rocm/fp8_emu_gemm.cu for the layout contract and provenance.
//
// Every `*_meta` below mirrors the entry above it for fake-tensor propagation
// (`torch.compile`): same argument list, output shape/dtype only, no kernel.
//
// The decode entry points choose their kernel internally (per-tensor GEMV, the
// streaming slice GEMV, or the exact-M tiled GEMM) from the runtime M and the
// shape; `VLLM_DCU_FP8_GEMV_STREAM` / `..._GEMV_MAX_M` / `..._DECODE_CFG`
// override that choice without a rebuild.

// Legacy per-tensor/per-channel decode path (M <= 8): one block per output
// column, LDS tree reduction.  `a_s`/`w_s` may hold 1 element (per-tensor) or
// M/N elements.
torch::Tensor fp8_emu_gemv(torch::Tensor a, torch::Tensor w, torch::Tensor a_s,
                           torch::Tensor w_s, torch::Tensor lut,
                           std::optional<torch::Tensor> bias,
                           at::ScalarType out_dtype, int64_t nthreads);

// Prefill path (any M): BM x BN register tile, BK = 32 double-buffered LDS.
// `cfg` selects the tile: 0 = auto, 1..4 = explicit.
torch::Tensor fp8_emu_gemm(torch::Tensor a, torch::Tensor w, torch::Tensor a_s,
                           torch::Tensor w_s, torch::Tensor lut,
                           std::optional<torch::Tensor> bias,
                           at::ScalarType out_dtype, int64_t cfg);

torch::Tensor fp8_emu_gemv_meta(torch::Tensor a, torch::Tensor w,
                                torch::Tensor a_s, torch::Tensor w_s,
                                torch::Tensor lut,
                                std::optional<torch::Tensor> bias,
                                at::ScalarType out_dtype, int64_t nthreads);

torch::Tensor fp8_emu_gemm_meta(torch::Tensor a, torch::Tensor w,
                                torch::Tensor a_s, torch::Tensor w_s,
                                torch::Tensor lut,
                                std::optional<torch::Tensor> bias,
                                at::ScalarType out_dtype, int64_t cfg);

// Block-scaled variants (FP8 checkpoint with `weight_scale_inv` shaped
// [cdiv(N, block_n), cdiv(K, block_k)] and dynamic per-token-group activations):
//
//   out[m, n] = sum_kb (sum_{k in kb} a[m,k] * w[n,k]) * a_s[m, kb] * w_s[nb, kb]
//
// `w` is [N, K] with stride(1) == 1 (it may be padded along K by
// process_fp8_weight_block_strategy); `a_s` is [M, cdiv(K, block_k)]; `w_s` is
// [cdiv(N, block_n), cdiv(K, block_k)], both float32.  `block_k` must divide K.
torch::Tensor fp8_emu_gemv_block(torch::Tensor a, torch::Tensor w,
                                 torch::Tensor a_s, torch::Tensor w_s,
                                 torch::Tensor lut,
                                 std::optional<torch::Tensor> bias,
                                 at::ScalarType out_dtype, int64_t nthreads,
                                 int64_t block_n, int64_t block_k);

// S23 / O5: activation quantization fused into the block-scaled path.  `a` is
// the *unquantized* activation (fp16/bf16), `w_s` the block-scale matrix.
// block_k must be 128 (the quantizer group).  The per-token-group quantizer
// runs inside the decode tile (one launch, `y_s` in LDS) or, for the
// stream/large-M routes or K/block_k > 64, in one extra launch feeding the
// existing kernel.  Returns `out` only; `_quant_x` also returns the
// `(x_q, x_s)` witness for the bit-exact gate -- on the fused-tile route the
// witness is emitted by the same GEMM launch, on the fallback routes by the
// standalone quantizer the GEMM consumes.
torch::Tensor fp8_emu_gemm_block_quant(
    torch::Tensor a, torch::Tensor w, torch::Tensor w_s, torch::Tensor lut,
    std::optional<torch::Tensor> bias, at::ScalarType out_dtype,
    int64_t nthreads, int64_t cfg, int64_t block_n, int64_t block_k, double eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fp8_emu_gemm_block_quant_x(torch::Tensor a, torch::Tensor w, torch::Tensor w_s,
                           torch::Tensor lut, std::optional<torch::Tensor> bias,
                           at::ScalarType out_dtype, int64_t nthreads,
                           int64_t cfg, int64_t block_n, int64_t block_k,
                           double eps);

torch::Tensor fp8_emu_gemm_block_quant_meta(
    torch::Tensor a, torch::Tensor w, torch::Tensor w_s, torch::Tensor lut,
    std::optional<torch::Tensor> bias, at::ScalarType out_dtype,
    int64_t nthreads, int64_t cfg, int64_t block_n, int64_t block_k, double eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fp8_emu_gemm_block_quant_x_meta(torch::Tensor a, torch::Tensor w,
                                torch::Tensor w_s, torch::Tensor lut,
                                std::optional<torch::Tensor> bias,
                                at::ScalarType out_dtype, int64_t nthreads,
                                int64_t cfg, int64_t block_n, int64_t block_k,
                                double eps);

// Block-scaled tiled GEMM (prefill range; the decode range is routed to the
// stream GEMV above when its geometry fits).  Same layout contract as the
// block-scaled section above; `cfg` selects the tile out of the block-scaled
// set (see the host-side mapping in fp8_emu_gemm.cu, 0 = auto).
torch::Tensor fp8_emu_gemm_block(torch::Tensor a, torch::Tensor w,
                                 torch::Tensor a_s, torch::Tensor w_s,
                                 torch::Tensor lut,
                                 std::optional<torch::Tensor> bias,
                                 at::ScalarType out_dtype, int64_t cfg,
                                 int64_t block_n, int64_t block_k);

torch::Tensor fp8_emu_gemv_block_meta(torch::Tensor a, torch::Tensor w,
                                      torch::Tensor a_s, torch::Tensor w_s,
                                      torch::Tensor lut,
                                      std::optional<torch::Tensor> bias,
                                      at::ScalarType out_dtype, int64_t nthreads,
                                      int64_t block_n, int64_t block_k);

torch::Tensor fp8_emu_gemm_block_meta(torch::Tensor a, torch::Tensor w,
                                      torch::Tensor a_s, torch::Tensor w_s,
                                      torch::Tensor lut,
                                      std::optional<torch::Tensor> bias,
                                      at::ScalarType out_dtype, int64_t cfg,
                                      int64_t block_n, int64_t block_k);

// W8A16: `a` is fp16 [M, K] and is **never quantized**; only the weight stays
// fp8 [N, K] with fp32 block scales.  Same block-scaled kernel family as
// `fp8_emu_gemm_block`, minus the A-side LUT widening and minus the per-token
// activation scale (there is no `a_s` at all).  `cfg` selects a tile out of the
// W8A16 set (see the host-side mapping in fp8_emu_gemm.cu; 0 = auto rule),
// `nthreads` sizes the decode GEMV.  K must be a multiple of 8 and of
// `block_k`, and `block_k` a multiple of 32.
torch::Tensor fp8_emu_gemm_block_w8a16(
    torch::Tensor a, torch::Tensor w, torch::Tensor w_s, torch::Tensor lut,
    std::optional<torch::Tensor> bias, at::ScalarType out_dtype,
    int64_t nthreads, int64_t cfg, int64_t block_n, int64_t block_k);

torch::Tensor fp8_emu_gemm_block_w8a16_meta(
    torch::Tensor a, torch::Tensor w, torch::Tensor w_s, torch::Tensor lut,
    std::optional<torch::Tensor> bias, at::ScalarType out_dtype,
    int64_t nthreads, int64_t cfg, int64_t block_n, int64_t block_k);

// S45 N2a: W8A16 M==1 GEMV with the SiluAndMul activation folded into the
// wholea_m1 whole-A staging.  `a` is the gate_up output [1, 2K] (g|u halves);
// requires the wholea W8A16 arm (VLLM_DCU_FP8_GEMV_WA=1, WA_L2 off, the
// streaming shape gate) and fails loudly otherwise.
torch::Tensor fp8_emu_gemm_block_w8a16_smul(
    torch::Tensor a, torch::Tensor w, torch::Tensor w_s, torch::Tensor lut,
    std::optional<torch::Tensor> bias, at::ScalarType out_dtype,
    int64_t nthreads, int64_t block_n, int64_t block_k);

torch::Tensor fp8_emu_gemm_block_w8a16_smul_meta(
    torch::Tensor a, torch::Tensor w, torch::Tensor w_s, torch::Tensor lut,
    std::optional<torch::Tensor> bias, at::ScalarType out_dtype,
    int64_t nthreads, int64_t block_n, int64_t block_k);

// S40 B1: fp16 dense GEMV in the streaming geometry (the lm_head shape's
// decode kernel).  fp16 operands only; M == 1, N >= 2048, K % 128 == 0;
// nthreads must be 256 (rows = 4, one warp per row, RW = 1).  NOT
// bit-identical to the bf16_emu_gemv dot2 route (different accumulation
// order) -- numeric gate is max|delta| <= 3e-4 + the S29 logprob board
// (docs/perf/data/s40-b0-verdict.md).
torch::Tensor fp16_gemv_stream_m1(torch::Tensor x, torch::Tensor w,
                                  std::optional<torch::Tensor> bias,
                                  int64_t nthreads);

torch::Tensor fp16_gemv_stream_m1_meta(torch::Tensor x, torch::Tensor w,
                                       std::optional<torch::Tensor> bias,
                                       int64_t nthreads);

// S103 WP-D: the same streaming geometry for 1 <= M <= 8 tokens.  One pass
// over the [N, K] fp16 weight serves every token of the step (M = 1 keeps
// fp16_gemv_stream_m1; M >= 2 is where the old routing read the head about
// three times).
torch::Tensor fp16_gemv_stream_mn(torch::Tensor x, torch::Tensor w,
                                  std::optional<torch::Tensor> bias,
                                  int64_t nthreads);

torch::Tensor fp16_gemv_stream_mn_meta(torch::Tensor x, torch::Tensor w,
                                       std::optional<torch::Tensor> bias,
                                       int64_t nthreads);

// S103 WP-E: pin the streaming GEMV A/B arm for the rest of this process:
// rows/nt (stream_block_select geometry), cpl (W lane width in uint4),
// chains (dot2 chain grouping, M >= 2), pk (fp16-pair MAC, M >= 2).  -1 =
// auto (env/default).  Probe-sweep convenience: one .so, many geometries,
// no rebuild.
void set_gemv_arm(int64_t rows, int64_t nt, int64_t cpl, int64_t chains,
                  int64_t pk);

// Materialize one layer's fp8 weight (times its block scales) into fp16,
// keeping the [N, K] row order so the caller can hand `out.t()` to a row-major
// GEMM.  In-place on `out`; no allocation, so the buffer can be reused across
// layers (the prefill router owns it).
void fp8_dequant_to_fp16_out(torch::Tensor out, torch::Tensor wq,
                             torch::Tensor ws, torch::Tensor lut,
                             int64_t block_n, int64_t block_k);

