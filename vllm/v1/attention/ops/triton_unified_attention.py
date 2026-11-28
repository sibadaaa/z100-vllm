# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Authors:
#  - Burkhard Ringlein <ngl@zurich.ibm.com>
#  - Jan van Lunteren <jvl@zurich.ibm.com>
#  - Chih-Chieh Yang <chih.chieh.yang@ibm.com>
#  - Thomas Parnell <tpa@zurich.ibm.com>

import os
from functools import lru_cache

import torch

from vllm.logger import init_logger
import vllm.envs as envs
from vllm.v1.kv_cache_interface import KVQuantMode


def vllm_is_batch_invariant() -> bool:
    return bool(envs.VLLM_BATCH_INVARIANT)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)
is_batch_invariant = vllm_is_batch_invariant()
float8_info = torch.finfo(current_platform.fp8_dtype())

# gfx906 decode scheduling knobs, migrated from the legacy attention op path.
# On gfx906 the tuning applies unconditionally; the env var is only an
# emergency kill switch for debugging.
ENABLE_GFX906_ATTN_SCHED_TUNING = os.getenv(
    "VLLM_GFX906_TRITON_ATTN_TUNING", "1"
).lower() in {"1", "true", "yes", "on"}

# Route tuned prefill shapes through the split-KV (3D) kernel on gfx906.
# Independent switch so prefill can be routed independently of the decode
# policy. Opt-in: kernel-level interleaved A/B shows the split-KV kernel
# ~8-9% faster than the 2D kernel at 4k-16k serving shapes, but attention is
# only a fraction of prefill wall time, so the end-to-end gain measured on a
# 27B head-256/GQA6 model was ~1% at 4k and ~2% at 16k tokens. The path also
# costs up to ~0.4 GiB of lazily allocated fp32 segment workspace at the
# default chunk size. Only applies to plain causal attention (no sliding
# window, sinks, alibi, softcap, qq-bias, mm-prefix or fused fp8 output) on
# the tuned head-256/GQA6 shape, and never during CUDA-graph capture (the
# workspace is allocated lazily on first use).
ENABLE_GFX906_ATTN_PREFILL_3D = os.getenv(
    "VLLM_GFX906_TRITON_ATTN_PREFILL_3D", "0"
).lower() in {"1", "true", "yes", "on"}

# Upper bound for split-KV segments the decode policy may request. The
# backend sizes its softmax segment buffers with this value on gfx906.
# S36 W3 (docs/perf/data/s36-w3-sweep-*.txt): the kernel is
# parallelism-starved below 128 at long ctx (batch-1 decode grid=(1,1,SEGS):
# the block count IS the segment count); 32/64 segments regress 64k +10%.
# S37 A1 ABAB (docs/perf/data/s37-w3-abab-adjudication.txt): 256 vs 128 at
# 48-token sampling, A->B->A->B interleaved across four instances -- 128k
# ITL p50 41.8 vs 44.9 ms (-6.8%, both A sides -7.1/-6.5%) with no ctx
# regressing (16k/32k/64k -2.4/-2.7/-2.6%, all same direction), so the
# shipped default moves to 256.  Rollback: set the env or revert this line
# to "128"; buffers follow capacity (256 costs ~+17 MiB/card).
GFX906_MAX_DECODE_SEGMENTS = int(
    os.environ.get("VLLM_GFX906_ATTN_DECODE_SEG_MAX") or "256")

# Query-length ceiling up to which a forward pass is treated as decode-shaped.
# Speculative decoding verifies k+1 tokens per request in one step, so the
# k=2 MTP configuration used in production arrives here with max_seqlen_q == 3.
# Such a step scans the whole KV cache for a handful of query tokens, exactly
# like decode; classifying it as prefill (the old `max_seqlen_q > 1` test) sent
# it to the unsplit 2D kernel, whose grid collapses to one CTA per
# (sequence, kv head) and serializes the entire context scan: 16 full-attention
# layers * (18.9 ms - 0.9 ms) of pure loss at 32k, on every decode step.
# True prefill batches (chunked prefill) stay well above this ceiling.
GFX906_VERIFY_MAX_QUERY_LEN = 8

# Kill switch for the decode-shaped routing above; 0 restores the historical
# `max_seqlen_q > 1 == prefill` classification.
ENABLE_GFX906_ATTN_VERIFY_3D = os.getenv(
    "VLLM_GFX906_ATTN_VERIFY_3D", "1"
).lower() in {"1", "true", "yes", "on"}

# Split-KV segments for the gfx906 prefill 3D path. Prefill already fills the
# GPU with q-block x kv-head CTAs; a small fixed split balances the causal
# load skew between early and late query blocks. Historical sweeps over
# segments {2,4,8,16} at 4k-16k serving shapes put 2 and 4 within ~1% of
# each other (8+ regress). T4 (runs/hipopt-20261018/work/attn-prefill/)
# re-swept the long-context shapes this path can reach once gated on
# GFX906_PREFILL_3D_MIN_CTX: segments=4 is the shipped long-path default and
# only applies when VLLM_GFX906_TRITON_ATTN_PREFILL_3D=1 is set explicitly.
# VLLM_GFX906_ATTN_PREFILL_SEGMENTS=2 reproduces the historical S22 arm and
# halves the fp32 segment workspace (relevant at gpu_memory_utilization=0.95).


def _gfx906_env_int(name: str, default: int) -> int:
    """Read an integer tuning knob, falling back to `default` (S22)."""
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else default


# S22 prefill tuning knobs. The defaults reproduce the swept configuration
# (BLOCK_M 32 / TILE 32 / 4 warps / 1 stage / 2 segments) exactly, so the
# engine is unchanged unless one of these is set; they exist so the constants
# can be A/B'd without editing this file between arms.
# See tools/dcu/s22_attn_prefill_probe.py for the measurements.
GFX906_PREFILL_BLOCK_M_OVERRIDE = _gfx906_env_int(
    "VLLM_GFX906_ATTN_PREFILL_BLOCK_M", 0
)
GFX906_PREFILL_TILE_OVERRIDE = _gfx906_env_int("VLLM_GFX906_ATTN_PREFILL_TILE", 0)
GFX906_PREFILL_WARPS = _gfx906_env_int("VLLM_GFX906_ATTN_PREFILL_WARPS", 4)
GFX906_PREFILL_STAGES = _gfx906_env_int("VLLM_GFX906_ATTN_PREFILL_STAGES", 1)
GFX906_PREFILL_SEGMENTS = _gfx906_env_int("VLLM_GFX906_ATTN_PREFILL_SEGMENTS", 4)
GFX906_PREFILL_3D_WARPS = _gfx906_env_int("VLLM_GFX906_ATTN_PREFILL_3D_WARPS", 4)
GFX906_PREFILL_3D_STAGES = _gfx906_env_int("VLLM_GFX906_ATTN_PREFILL_3D_STAGES", 1)
# Minimum KV context length for the prefill split-KV path. The S22 controlled
# arms show the 3D path is a large win on long prefills (p32k TTFT 178.6 ->
# 169.1 s, -5.3%) but a large loss on short ones (c1 1429-token prefill
# 2612 -> 3376 ms per iteration), so the new default keeps the win only above
# 16K and leaves short contexts on the 2D path. This route is still opt-in:
# nothing changes unless VLLM_GFX906_TRITON_ATTN_PREFILL_3D=1 is set. Setting
# this knob to 0 explicitly restores the historical behaviour (3D whenever
# the switch is on); raising it past 16384 narrows the gate further.
GFX906_PREFILL_3D_MIN_CTX = _gfx906_env_int(
    "VLLM_GFX906_ATTN_PREFILL_3D_MIN_CTX", 16384
)
# PREFILL-LCTX (S56) WP2: fp16 segment workspace for the prefill split-KV
# path (segm_output 184 -> 92 MB at the 7488-token chunk, halving the write +
# reduce read round trip). segm_max/segm_expsum stay fp32 (log-sum-exp
# statistics); the producer store and reduce_segments both follow the buffer
# dtype. Acceptance gate: fp32-reference |d| <= 1e-3 (WP2 discipline) -- the
# merge weights cancel the expsum factor, so the fp16 rounding lands on the
# same order as the final fp16 output cast. Default off.
GFX906_PREFILL_SEGM_FP16 = os.getenv(
    "VLLM_GFX906_ATTN_PREFILL_SEGM_FP16", "0"
).lower() in {"1", "true", "yes", "on"}

# S114 WP-3: fp16 segment workspace for the decode/verify split-KV path. The
# decode segment round trip (producer write + reduce read of
# [rows, num_query_heads, segments, head]) dominates decode attention traffic
# below mid context: with the shipped TP2 shape (12 q heads/rank, 256-segment
# capacity) it is 6 MiB at rows=1 and 24 MiB at rows=4 against 2-16 MiB of KV
# scan at 2k-16k. Halving it is a 13-37% traffic cut at ctx 2k-16k
# (.s114/segm_math_tp2.py). segm_max/segm_expsum stay fp32 (log-sum-exp
# statistics); the producers and reduce_segments both follow the buffer dtype,
# and the HIP inner loops already carry a `segm_fp16` store path (S56 WP2).
# Acceptance gate: fp32-buffer reference |d| <= 1e-3 -- the merge weights
# cancel the expsum factor, so the fp16 rounding lands on the same order as
# the final fp16 output cast. Default off = bit-identical to the fp32
# workspace.
GFX906_DECODE_SEGM_FP16 = os.getenv(
    "VLLM_GFX906_ATTN_DECODE_SEGM_FP16", "0"
).lower() in {"1", "true", "yes", "on"}

# S24 L3.1 decode/verify scheduling overrides (0 = module heuristic).  The
# kernel-level scan (.s24/probes/l31_verify_scan.py, 180 rows, service down)
# measured the shipped heuristics at 15-16 GB/s logical KV bandwidth on the
# verify shape (M=8, head 256/GQA6); BLOCK_M=16 (2 query tokens per q-block,
# halving KV re-reads) is -45~-52% at every context, and warps=2 is -29~-68%
# for M=1.  E2E gate before promoting: 32k ITL -10% with 512/8k no-regression.
GFX906_DECODE_BLOCK_M_OVERRIDE = _gfx906_env_int(
    "VLLM_GFX906_ATTN_DECODE_BLOCK_M", 0
)
GFX906_DECODE_WARPS = _gfx906_env_int("VLLM_GFX906_ATTN_DECODE_WARPS", 0)
GFX906_DECODE_SEGMENTS = _gfx906_env_int("VLLM_GFX906_ATTN_DECODE_SEGMENTS", 0)

# S53 stage-D decode pipeline knobs (all default to the pre-S53 behavior).
# The 3D decode kernel streams its KV scan through a per-CTA serial loop of
# 16-token tiles: block id gather -> K/V address -> K/V load -> dot, with no
# overlap between iterations (num_stages hard-wired to 1). The S53-ATTN
# offline ledger (.s53/attn_decode_bandwidth.py, docs/perf/data/
# s53-attn-bandwidth.txt) measured ~60 GB/s effective KV bandwidth at 128k,
# ~235 MB/s per CTA -- latency-bound, not capacity-bound -- and env-level
# segment/BLOCK_M arms were all flat or worse, which authorizes these
# code-level, offline-microbenched variants. Each is a single variable:
#
# - VLLM_GFX906_ATTN_DECODE_STAGES: num_stages for the decode 3D launch
#   (0/1 = historical single-stage; 2+ lets the pipeliner overlap the next
#   tile's loads with the current tile's dots).
# - VLLM_GFX906_ATTN_DECODE_PREFETCH_BT: issue the next tile's block-table
#   ids one tile ahead inside the loop, removing the gather->address->load
#   serialization (D1 in z100-s53-attn-bandwidth.md).
# - VLLM_GFX906_ATTN_DECODE_LINEAR_BT: the caller guarantees every sequence's
#   block table is the identity mapping (phys = first_block + page_idx), so
#   one scalar load replaces the per-tile gather (D2). Production callers
#   must only set this when the KV allocator's contiguity is actually
#   guaranteed; the S53 microbench sets it because its table is arange().
# - VLLM_GFX906_ATTN_DECODE_TILE: TILE_SIZE override for the decode 3D
#   launch (0 = heuristic, 16 for the tuned shape). Larger tiles put more
#   KV bytes in flight per iteration at the cost of fewer, fatter CTAs.
GFX906_DECODE_STAGES = _gfx906_env_int("VLLM_GFX906_ATTN_DECODE_STAGES", 0)
GFX906_DECODE_PREFETCH_BT = os.getenv(
    "VLLM_GFX906_ATTN_DECODE_PREFETCH_BT", "0"
).lower() in {"1", "true", "yes", "on"}
GFX906_DECODE_LINEAR_BT = os.getenv(
    "VLLM_GFX906_ATTN_DECODE_LINEAR_BT", "0"
).lower() in {"1", "true", "yes", "on"}
GFX906_DECODE_TILE_OVERRIDE = _gfx906_env_int("VLLM_GFX906_ATTN_DECODE_TILE", 0)

# S53 P1: merged-verify decode kernel (kernel_unified_attention_3d_mq2). Off by
# default; when set, a verify-shaped single-sequence forward whose q-tile count
# is exactly 2 (e.g. MTP k=2 verify, max_seqlen_q=3, BLOCK_M=16/BLOCK_Q=2) runs
# one CTA per (kv_head, segment) covering both q-tiles, halving the 2x KV wire
# duplication of the split kernel. Only the supported subset is routed there
# (see the guard at the launch site); everything else keeps the 3D kernel.
GFX906_DECODE_MERGE_QTILES = os.getenv(
    "VLLM_GFX906_ATTN_DECODE_MERGE_QTILES", "0"
).lower() in {"1", "true", "yes", "on"}

# S53-ATTN WP4: route the tuned-shape decode split-KV launch through the HIP
# inner-loop rebuild (csrc/rocm/attnd_inner.hip) instead of
# kernel_unified_attention_3d. Default off. When on, only the supported
# subset is routed (gates at the launch site mirror the kernel's TORCH_CHECKs:
# num_seqs 1, causal, fp16 Q/K/V, head 256, block_size % 16 == 0 (B832: the
# production hybrid page is 832 tokens, K|V packed per token), BLOCK_M 16 /
# BLOCK_Q 2 / GQA6, 16-byte-aligned KV strides, no sinks/alibi/softcap/
# qq-bias/sliding-window/mm-prefix; per-tensor KV descales fold exactly
# inside the kernel); everything else keeps the Triton path bit-for-bit.
# reduce_segments and the segm_* buffers are shared unchanged. Rollback:
# unset the env or set it to 0 (kernel file itself is inert without callers).
# Read live at every dispatch so A/B arms can flip it per forward (the read
# is a single getenv, ~0.3 us against 50 ms decode steps); the first build of
# this knob was import-time, which made process-wide A/B harnesses compare
# the HIP kernel against itself.
def _decode_hip_inner_env() -> bool:
    return os.getenv("VLLM_GFX906_ATTN_DECODE_HIP_INNER", "0").lower() in {
        "1", "true", "yes", "on"}

# PREFILL-LCTX (S56) WP3: route the long-context prefill split-KV launch
# through the same HIP inner-loop kernel the S53-ATTN decode path uses
# (csrc/rocm/attnd_inner.hip). The kernel is q_len-generic (causal bound =
# ctx + qpos is built in, the B832 page walk is stride-parameterized, the
# segment buffers share the Triton 3D contract) and the prefill grid
# (q_len/2, 1, segments) is ~30x the verify shape, so the CTA-residency
# ceiling that capped decode at 2.13x does not apply. Default off; read live
# at every dispatch for per-forward A/B, same as the decode knob.
def _prefill_hip_inner_env() -> bool:
    return os.getenv("VLLM_GFX906_ATTN_PREFILL_HIP_INNER", "0").lower() in {
        "1", "true", "yes", "on"}


# S130 L2.5: route a MULTI-sequence prefill step through the same int8-KV HIP
# inner loop, one slice per row, then reduce once over the step. The kernel
# stays single-sequence (no `.so` rebuild): it reads q_len/seq_len/block_table
# from element 0, so handing it row-local slices is address-equivalent to
# calling it on the row alone -- bitwise, per `runs/s130-row-hip-inner/`.
# Independent switch from the single-row gate above so the two can be A/B'd.
def _prefill_row_hip_env() -> bool:
    return os.getenv("VLLM_GFX906_ATTN_PREFILL_ROW_HIP", "0").lower() in {
        "1", "true", "yes", "on"}

# S68 WP-A1: merge_qtok CTA form -- one CTA covers 16 query TOKENS of one q
# head (grid.y = nq), each lane keeps its full Q row in registers for the
# segment. The flag is read by the C++ dispatch itself (live getenv, so
# stale bindings keep the exact pre-S68 ABI); the Python-side helper below
# exists only for diagnostics/gate tests to see the same condition.
def _prefill_merge_qtok_env() -> bool:
    return os.getenv("VLLM_GFX906_ATTN_PREFILL_MERGE_QTOK", "0").lower() in {
        "1", "true", "yes", "on"}

# S28: extend the small-q decode routing beyond the tuned target shape
# (head 256/GQA6) to the DFlash2 draft tower (head 128/GQA4, 5 sliding-2048
# layers).  At its 7-token block draft the draft ran the unsplit 2D kernel
# with grid (2, 2, 1) -- 4 CTAs serially scanning up to 2048 window tokens
# each, 1234 us/call x 5 layers (graph-A trace); the 3D split-KV path turns
# that into (4, 2, 64) CTAs.  Kill switch: 0 restores the draft's 2D path.
ENABLE_GFX906_ATTN_VERIFY_3D_DRAFT = os.getenv(
    "VLLM_GFX906_ATTN_VERIFY_3D_DRAFT", "1"
).lower() in {"1", "true", "yes", "on"}

# Lazily grown workspace for the prefill split-KV path. Unlike the decode
# segment buffers (sized for the decode batch threshold and provided by the
# backend), prefill needs one row per scheduled token, so the workspace is
# allocated on first use and grown to the largest batch seen. Allocation
# happens outside CUDA-graph capture only, and never runs before KV-cache
# profiling (the profiling forward passes attention metadata as None).
_prefill_segm_state: dict | None = None


def _prefill_segment_buffers(
    num_tokens: int,
    num_query_heads: int,
    num_segments: int,
    headdim_padded: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    global _prefill_segm_state
    rows = triton.next_power_of_2(num_tokens)
    dtype = torch.float16 if GFX906_PREFILL_SEGM_FP16 else torch.float32
    st = _prefill_segm_state
    if (
        st is None
        or st["rows"] < rows
        or st["heads"] != num_query_heads
        or st["segs"] != num_segments
        or st["dim"] != headdim_padded
        or st["device"] != device
        or st["dtype"] != dtype
    ):
        _prefill_segm_state = {
            "rows": rows,
            "heads": num_query_heads,
            "segs": num_segments,
            "dim": headdim_padded,
            "device": device,
            "dtype": dtype,
            "output": torch.empty(
                (rows, num_query_heads, num_segments, headdim_padded),
                dtype=dtype,
                device=device,
            ),
            "max": torch.empty(
                (rows, num_query_heads, num_segments),
                dtype=torch.float32,
                device=device,
            ),
            "expsum": torch.empty(
                (rows, num_query_heads, num_segments),
                dtype=torch.float32,
                device=device,
            ),
        }
        st = _prefill_segm_state
    return st["output"], st["max"], st["expsum"]


@lru_cache(maxsize=1)
def _is_gfx906_rocm() -> bool:
    capability = current_platform.get_device_capability()
    return (
        current_platform.is_rocm()
        and capability is not None
        and capability.major == 9
        and capability.minor == 0
    )


def _gfx906_sched_tuning_enabled() -> bool:
    return ENABLE_GFX906_ATTN_SCHED_TUNING and _is_gfx906_rocm()


def _hip_inner_layout_mismatch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_kv_heads: int,
    head_size: int,
    segm_output: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kvint8: bool = False,
) -> str | None:
    """First layout/stride/type condition that keeps a dispatch off the HIP path.

    The HIP inner-loop gates are long conjunctions; a mismatch silently swaps
    the kernel (attn is ~2x slower on the Triton path, e2e 1-2%). Shape-class
    misses (batch size, dtype, head count, capture) are expected and stay
    quiet; this reports only the layout/stride/type conditions, which no
    intended workload changes but a refactor easily can. Evaluated off the hot
    path, only when the gate already returned False with the env on.

    Args:
        kvint8: report the int8-KV gate instead of the fp16 one (S106). Both
            siblings receive the same (blk, slot, nkv, hs) cache view, but the
            int8 cache packs a per-(token, head) fp32 scale into the padded
            content dim, so its kernel resolves nkv from dim 2 and the token
            stride from dim 1 rather than demanding `stride(2) == head_size`.

    Returns:
        The name of the first failing condition, or None when they all hold.

    """
    checks = [
        ("q_stride2", q.stride(2) == 1),
        ("q_stride1", q.stride(1) == head_size),
        ("k_stride3", k.stride(3) == 1),
        ("v_stride3", v.stride(3) == 1),
    ]
    if kvint8:
        # the int8 kernel's host sniff (`slot_dim2`) needs the slot axis on
        # dim 1 and the kv-head axis on dim 2 to resolve the cache correctly
        checks += [
            ("slot_axis", k.size(1) >= 16 and v.size(1) == k.size(1)),
            ("head_axis", k.size(2) == num_kv_heads and v.size(2) == k.size(2)),
        ]
    else:
        checks += [
            ("k_head_stride", num_kv_heads == 1 or k.stride(2) == head_size),
            ("v_head_stride", num_kv_heads == 1 or v.stride(2) == head_size),
        ]
    align = 4 if kvint8 else 8
    checks += [
        ("k_token_stride_min", k.stride(1) >= head_size),
        ("k_token_stride_align8", k.stride(1) % align == 0),
        ("v_token_stride_eq_k", v.stride(1) == k.stride(1)),
        ("k_page_stride_align8", k.stride(0) % align == 0),
        ("v_page_stride_eq_k", v.stride(0) == k.stride(0)),
        ("block_table_int32", block_table.dtype == torch.int32),
        ("seqused_k_int32", seqused_k.dtype == torch.int32),
        ("cu_seqlens_q_int32", cu_seqlens_q.dtype == torch.int32),
        ("segm_output_dtype",
         segm_output.dtype in (torch.float32, torch.float16)),
        ("segm_output_stride3", segm_output.stride(3) == 1),
        ("segm_output_stride2", segm_output.stride(2) == head_size),
    ]
    for name, ok in checks:
        if not ok:
            return name
    return None


def _hip_inner_available() -> bool:
    """Whether the S53-ATTN HIP inner-loop op is present and usable.

    The op lives in the _rocm_C extension (csrc/rocm/attnd_inner.hip); older
    deployments of the .so simply lack it, in which case every forward stays
    on the Triton path.
    """
    if not _is_gfx906_rocm():
        return False
    try:
        return hasattr(torch.ops._rocm_C, "gfx906_attnd_decode_inner")
    except (AttributeError, RuntimeError):
        return False


def _kvint8_inner_available() -> bool:
    """Whether the S81 int8-KV HIP inner loop is present in this .so.

    Lives in csrc/rocm/attnd_inner_kvint8.hip; a rollback to an older .so
    drops every int8 forward back onto the Triton path with the dequant
    branch, so the feature degrades instead of hard-failing.
    """
    if not _is_gfx906_rocm():
        return False
    try:
        return hasattr(torch.ops._rocm_C, "gfx906_attnd_decode_inner_kvint8")
    except (AttributeError, RuntimeError):
        return False


def _kvint8_inner_gate(
    q, k, v, num_kv_heads, head_size, block_size, block_table, seqused_k,
    cu_seqlens_q, segm_output, num_seqs, causal, capturing_ok,
    row_split: bool = False,
) -> bool:
    """Shape/layout gate for the int8-KV HIP inner loop.

    Mirrors the kernel's TORCH_CHECKs; anything else stays on the Triton path
    (which now dequantizes per-token-head tiles itself).

    row_split lifts the `num_seqs == 1` requirement for the S130 call site that
    invokes the same kernel once per row with row-local views. Everything the
    kernel reads from element 0 of a tensor must then be sliced per row by the
    caller; the layout conditions below are unchanged because the step tensors
    keep the same strides as a lone call.
    """
    return (
        causal
        and (num_seqs == 1 or row_split)
        and head_size == 256
        and block_size >= 16
        and block_size % 16 == 0
        and (q.shape[1] // num_kv_heads) == 6
        and q.dtype == torch.float16
        and k.dtype == torch.int8
        and v.dtype == torch.int8
        and q.stride(2) == 1
        and q.stride(1) == head_size
        # S113 WP-5.2: the kernel addresses Q as [token, head, dim] with a
        # per-token stride of num_query_heads * head_size; a padded outer
        # stride (a sliced batch) would read neighbouring tokens' rows.
        and q.stride(0) == q.shape[1] * head_size
        and k.stride(3) == 1
        and v.stride(3) == 1
        and k.stride(1) % 4 == 0
        and v.stride(1) == k.stride(1)
        and k.stride(0) % 4 == 0
        and v.stride(0) == k.stride(0)
        and block_table.dtype == torch.int32
        and seqused_k.dtype == torch.int32
        and cu_seqlens_q.dtype == torch.int32
        and segm_output.dtype in (torch.float32, torch.float16)
        and segm_output.stride(3) == 1
        and segm_output.stride(2) == head_size
        and capturing_ok
        and _kvint8_inner_available()
    )


def _kvint8_prefill_multi_row(
    q, k, v, k_scale_cache, v_scale_cache, block_table, seqused_k,
    cu_seqlens_q, segm_output, segm_max, segm_expsum, out, softmax_scale,
    num_segments, out_stride_0, out_stride_1, block_table_stride, head_size,
    num_query_heads, block_q, out_scale_inv, use_fp8, cu_seqlens_q_cpu=None,
):
    """Run the int8-KV HIP inner loop once per row of a multi-row prefill step.

    Each row gets `q[r0:r1]`, `block_table[r:r+1]`, `seqused_k[r:r+1]` and
    `cu_seqlens_q[r:r+2]` -- views whose data_ptr is the row's own first
    element, which is exactly what the single-row call receives when the step
    has one row. The segment slices start at the row's first token because the
    kernel addresses `segm_*` by the row-local token index (`token_abs` starts
    at 0; it never reads `cu_query_lens[0]`).

    Args:
        q: [num_tokens, num_query_heads, head_size] fp16 step queries.
        k: int8 KV page view, [num_blocks, nkv, block_size, 2*(hs+pad)].
        v: int8 KV page view, same layout as `k`.
        k_scale_cache: fp32 [num_blocks, block_size, nkv] K scales.
        v_scale_cache: fp32 [num_blocks, block_size, nkv] V scales.
        block_table: [num_seqs, max_blocks] int32, row r is sequence r.
        seqused_k: [num_seqs] int32 per-row (computed + scheduled) length.
        cu_seqlens_q: [num_seqs + 1] int32 token offsets; row r is [r0, r1).
        segm_output: step-sized segment output workspace, slices per row.
        segm_max: step-sized segment max workspace, slices per row.
        segm_expsum: step-sized segment expsum workspace, slices per row.
        out: [num_tokens, num_query_heads, head_size] step output.
        softmax_scale: 1/sqrt(head_size) (or the layer's scale).
        num_segments: split-KV segments (GFX906_PREFILL_SEGMENTS).
        out_stride_0: row stride of `out`.
        out_stride_1: head stride of `out`.
        block_table_stride: row stride of `block_table`.
        head_size: per-head dimension (256 on the tuned shape).
        num_query_heads: query heads per rank.
        block_q: query tokens per block, for the reduce grid.
        out_scale_inv: reciprocal scale for fused fp8 output.
        use_fp8: whether `out` is fp8 and needs the scale applied.
        cu_seqlens_q_cpu: optional host copy of `cu_seqlens_q`. Row offsets are
            needed as Python integers for the views; reading them off the GPU
            copy would sync the stream once per row per layer.

    Returns:
        None. `out` holds all rows on return.

    Notes:
        `reduce_segments` derives its read mask as
        `act_num_segments = cdiv(seq_len, cdiv(seq_len, segments*TILE_SIZE)*TILE_SIZE)`.
        The HIP kernel tiles at kTile = 16, so reducing at TILE_SIZE 32 (the
        Triton 3D producer's tile) drops the tail segments for
        17 <= seq_len <= 288, where the two tilings disagree. TILE_SIZE=16 makes
        them agree for every seq_len (checked exhaustively up to 200k) and
        selects the same segment set on every longer shape, so nothing that was
        valid before changes.

    """
    if cu_seqlens_q_cpu is not None:
        starts = cu_seqlens_q_cpu.tolist()[:len(seqused_k) + 1]
    else:
        starts = cu_seqlens_q[:len(seqused_k) + 1].tolist()
    for r in range(len(seqused_k)):
        r0, r1 = int(starts[r]), int(starts[r + 1])
        if r1 <= r0:
            continue
        torch.ops._rocm_C.gfx906_attnd_decode_inner_kvint8(
            segm_output[r0:r1],
            segm_max[r0:r1],
            segm_expsum[r0:r1],
            q[r0:r1],
            k,
            v,
            k_scale_cache,
            v_scale_cache,
            block_table[r:r + 1],
            seqused_k[r:r + 1],
            cu_seqlens_q[r:r + 2],
            softmax_scale,
            num_segments,
            True,
            # tps_hint 0 keeps the trip count on the device: the kernel derives
            # it from THIS row's seq_len, which is what a lone call does.
            0,
            segm_output.shape[2],
        )
    reduce_segments[(q.shape[0], num_query_heads)](
        output_ptr=out,
        segm_output_ptr=segm_output,
        segm_max_ptr=segm_max,
        segm_expsum_ptr=segm_expsum,
        seq_lens_ptr=seqused_k,
        num_seqs=len(seqused_k),
        num_query_heads=num_query_heads,
        out_scale_inv=out_scale_inv,
        output_stride_0=out_stride_0,
        output_stride_1=out_stride_1,
        block_table_stride=block_table_stride,
        TILE_SIZE=16,
        HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
        query_start_len_ptr=cu_seqlens_q,
        BLOCK_Q=block_q,
        NUM_SEGMENTS_PER_SEQ=num_segments,
        SEG_STRIDE=segm_output.shape[2],
        SEG_ARANGE=triton.next_power_of_2(segm_output.shape[2]),
        USE_FP8=use_fp8,
    )


def gfx906_decode_segments_capacity() -> int:
    """Segment-buffer capacity the backend should allocate on this platform."""
    return GFX906_MAX_DECODE_SEGMENTS if _gfx906_sched_tuning_enabled() else 0


def gfx906_decode_segm_dtype() -> torch.dtype:
    """Dtype of the decode segment output workspace (S114 WP-3).

    Only the gfx906 split-KV scheduling sizes the decode workspace by a
    capacity policy; every other platform keeps the historical fp32 workspace
    regardless of the knob. Only the partial-output rows are halved; the
    log-sum-exp statistics (segm_max / segm_expsum) stay fp32 in every arm.
    """
    if GFX906_DECODE_SEGM_FP16 and _gfx906_sched_tuning_enabled():
        return torch.float16
    return torch.float32


def _decode_num_warps(head_size: int, max_seqlen_k: int) -> int:
    # Wide-head decodes keep 4 warps busy once the KV scan is long enough;
    # short contexts run faster with 2 warps on gfx906.
    if GFX906_DECODE_WARPS:
        return GFX906_DECODE_WARPS
    if head_size > 128 and max_seqlen_k >= 1536:
        return 4
    return 2


def _decode_block_m(head_size: int, num_queries_per_kv: int) -> int | None:
    # GQA6 with 256-dim heads: one query token spans exactly 6 rows, so an
    # 8-row block covers a single token without padding a second one.
    if GFX906_DECODE_BLOCK_M_OVERRIDE:
        return GFX906_DECODE_BLOCK_M_OVERRIDE
    if head_size == 256 and num_queries_per_kv == 6:
        return 8
    # S28: DFlash2 draft shape (8qh/2kvh per rank, head 128, GQA4): 16 rows
    # = exactly 4 tokens x 4 rows (no padding), so a q-block re-reads the
    # KV window only twice (BLOCK_M=8 would re-read it four times).
    if head_size == 128 and num_queries_per_kv == 4:
        return 16
    return None


def _prefill_block_m(head_size: int, num_queries_per_kv: int) -> int | None:
    # GQA6 with 256-dim heads: a 32-row block spans 5 query tokens (30 of 32
    # rows carry work) and reuses each K/V tile across them, versus only 2
    # tokens per 16-row block. Sweeps over BLOCK_M/TILE/num_warps/num_stages
    # at 4k-16k prefill shapes favor 32/32/4/1 uniformly on gfx906.
    if head_size == 256 and num_queries_per_kv == 6:
        return GFX906_PREFILL_BLOCK_M_OVERRIDE or 32
    return None


def _num_query_blocks(num_query_tokens: int, num_seqs: int, block_q: int) -> int:
    # Exact block count for single-sequence batches. For multiple sequences,
    # retain the mapping gaps expected by find_seq_idx and use the safe
    # upper bound without realizing query_lens on the CPU.
    if num_seqs == 1:
        return (num_query_tokens + block_q - 1) // block_q
    return num_query_tokens // block_q + num_seqs


def gfx906_small_q_decode(
    max_seqlen_q: int,
    segm_buffers_ready: bool,
    tuned_decode_shape: int | None,
    sched_tuning: bool,
) -> bool:
    """Whether a >1 query-length forward is still decode-shaped on gfx906.

    A speculative-decoding verify pass carries k+1 query tokens but scans the
    whole KV cache once, so it belongs on the split-KV decode path. Only the
    tuned decode shape is rerouted, which keeps every other model on the
    historical `max_seqlen_q > 1 implies prefill` classification.
    """
    return (
        sched_tuning
        and max_seqlen_q > 1
        and ENABLE_GFX906_ATTN_VERIFY_3D
        and segm_buffers_ready
        and tuned_decode_shape is not None
        and max_seqlen_q <= GFX906_VERIFY_MAX_QUERY_LEN
    )


def _decode_num_segments(
    max_seqlen_k: int,
    num_query_blocks: int,
    num_kv_heads: int,
    num_queries_per_kv: int,
) -> int:
    # Keep short-context decode at 16 segments, but increase split-KV
    # parallelism on gfx906 once the KV scan is large enough to amortize
    # the extra reduction work.
    if GFX906_DECODE_SEGMENTS:
        return GFX906_DECODE_SEGMENTS
    if max_seqlen_k < 2048:
        return 16

    base_grid_size = max(num_query_blocks * num_kv_heads, 1)
    target_grid_size = 1024 if num_queries_per_kv <= 2 else 512
    if max_seqlen_k >= 8192:
        target_grid_size = max(target_grid_size, 1024)
    if max_seqlen_k >= 16384 and num_queries_per_kv == 1:
        target_grid_size = 2048
    if max_seqlen_k >= 24576:
        target_grid_size = 4096 if num_queries_per_kv == 1 else 2048

    segments = (target_grid_size + base_grid_size - 1) // base_grid_size
    return min(GFX906_MAX_DECODE_SEGMENTS,
               max(16, triton.next_power_of_2(segments)))


def _per_token_head_kwargs(k_scale_cache, v_scale_cache):
    """Kernel kwargs for the per-(token, head) KV scale caches (S81).

    Both kernels take the pointers plus their strides; when the caches are
    absent the constexpr flips the branch off and Triton drops the params.
    """
    if k_scale_cache is None or v_scale_cache is None:
        return {
            "k_scale_cache_ptr": None,
            "v_scale_cache_ptr": None,
            "stride_ks_blk": 0,
            "stride_ks_slot": 0,
            "stride_ks_head": 0,
            "stride_vs_blk": 0,
            "stride_vs_slot": 0,
            "stride_vs_head": 0,
            "USE_PER_TOKEN_HEAD_SCALES": False,
        }
    return {
        "k_scale_cache_ptr": k_scale_cache,
        "v_scale_cache_ptr": v_scale_cache,
        "stride_ks_blk": k_scale_cache.stride(0),
        "stride_ks_slot": k_scale_cache.stride(1),
        "stride_ks_head": k_scale_cache.stride(2),
        "stride_vs_blk": v_scale_cache.stride(0),
        "stride_vs_slot": v_scale_cache.stride(1),
        "stride_vs_head": v_scale_cache.stride(2),
        "USE_PER_TOKEN_HEAD_SCALES": True,
    }


@triton.jit
def cdiv_fn(x, y):
    return (x + y - 1) // y


@triton.jit
def apply_softcap(S, x):
    Sdiv = S / x
    p1 = tl.exp(Sdiv)
    p2 = tl.exp(-Sdiv)
    return x * (p1 - p2) / (p1 + p2)


@triton.jit
def find_seq_idx(
    query_start_len_ptr,
    target_idx,
    num_seqs,
    BLOCK_Q: tl.constexpr,
    use_q_block_mode: tl.constexpr,
):
    left: tl.int32 = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = tl.load(query_start_len_ptr + mid)
        mid_val = val // BLOCK_Q + mid if use_q_block_mode else val

        if mid_val <= target_idx:
            left = mid + 1
        else:
            right = mid

    return left - 1


@triton.jit
def kernel_unified_attention_2d(
    output_ptr,  # [num_tokens, num_query_heads, head_size]
    query_ptr,  # [num_tokens, num_query_heads, head_size]
    key_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    value_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    sink_ptr,  # [num_query_heads]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    alibi_slopes_ptr,  # [num_query_heads]
    qq_bias_ptr,  # [num_query_tokens, num_query_tokens]
    scale,  # float32
    k_scale,  # float32
    v_scale,  # float32
    out_scale,  # float32
    softcap,  # float32
    # Per-(token, head) KV scales (int8_per_token_head only). Loaded tile-wise
    # inside the loop so the K/V tiles can stay in their int8 storage form.
    k_scale_cache_ptr,
    v_scale_cache_ptr,
    stride_ks_blk: tl.int64,
    stride_ks_slot: tl.int64,
    stride_ks_head: tl.int64,
    stride_vs_blk: tl.int64,
    stride_vs_slot: tl.int64,
    stride_vs_head: tl.int64,
    USE_PER_TOKEN_HEAD_SCALES: tl.constexpr,
    num_query_heads: tl.constexpr,  # int
    num_queries_per_kv: tl.constexpr,  # int
    block_table_stride: tl.int64,  # int
    query_stride_0: tl.int64,  # int
    query_stride_1: tl.int64,  # int, should be equal to head_size
    output_stride_0: tl.int64,  # int
    output_stride_1: tl.int64,  # int, should be equal to head_size
    qq_bias_stride_0: tl.int64,  # int
    BLOCK_SIZE: tl.constexpr,  # int
    TILE_SIZE: tl.constexpr,  # int must be power of 2
    HEAD_SIZE: tl.constexpr,  # int
    HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    USE_ALIBI_SLOPES: tl.constexpr,  # bool
    USE_ALIBI_SQRT: tl.constexpr,  # bool
    USE_QQ_BIAS: tl.constexpr,  # bool
    USE_SOFTCAP: tl.constexpr,  # bool
    USE_SINKS: tl.constexpr,  # bool
    SLIDING_WINDOW: tl.constexpr,  # int
    CAUSAL: tl.constexpr,  # bool
    USE_MM_PREFIX: tl.constexpr,  # bool
    MAX_MM_RANGES: tl.constexpr,  # int
    mm_prefix_range_ptr,  # [num_seqs] - prefix length for each sequence
    stride_k_cache_0: tl.int64,  # int
    stride_k_cache_1: tl.int64,  # int
    stride_k_cache_2: tl.int64,  # int
    stride_k_cache_3: tl.constexpr,  # int
    stride_v_cache_0: tl.int64,  # int
    stride_v_cache_1: tl.int64,  # int
    stride_v_cache_2: tl.int64,  # int
    stride_v_cache_3: tl.constexpr,  # int
    query_start_len_ptr,  # [num_seqs+1]
    BLOCK_Q: tl.constexpr,  # int
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,  # int
    USE_FP8: tl.constexpr,  # bool
    FP8_MIN: tl.constexpr = float8_info.min,
    FP8_MAX: tl.constexpr = float8_info.max,
):
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)

    seq_idx = find_seq_idx(
        query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, True
    )

    q_block_start_idx = tl.load(query_start_len_ptr + seq_idx) // BLOCK_Q + seq_idx

    q_block_local_idx = q_block_global_idx - q_block_start_idx

    cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx)
    cur_batch_in_all_stop_index = tl.load(query_start_len_ptr + seq_idx + 1)

    cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_offset = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )

    dim_mask = tl.where(offs_d < HEAD_SIZE, 1, 0).to(tl.int1)
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)

    # Q : (BLOCK_M, HEAD_SIZE_PADDED)
    Q = tl.load(
        query_ptr + query_offset,
        mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
        other=0.0,
    )

    block_table_offset = seq_idx * block_table_stride

    if not USE_SINKS:
        M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    else:
        M = tl.load(
            sink_ptr + query_offset_1,
            mask=query_mask_1,
            other=float("-inf"),
        ).to(dtype=tl.float32)

    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)

    # sequence len for this particular sequence
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    # context length for this particular sequences
    context_len = seq_len - cur_batch_query_len

    # alibi slope for this head
    if USE_ALIBI_SLOPES:
        alibi_slope = tl.load(
            alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0
        )

    # query-query attention bias
    if USE_QQ_BIAS:
        qq_bias_row_ptrs = (
            qq_bias_ptr + query_pos[:, None] * qq_bias_stride_0
        )  # shape: [BLOCK_M]

    # compute the length of the longest sequence prefix spanned by any
    # query token in the current q_block (q_block_local_idx)
    if CAUSAL:
        max_seq_prefix_len = (
            context_len
            + q_block_local_idx * BLOCK_Q
            + (BLOCK_M - 1) // num_queries_per_kv
            + 1
        )
        if USE_MM_PREFIX:
            # image bidirectional attention ranges require a full range
            # including q_block padding to make sure doc mask is correct
            max_seq_prefix_len = tl.maximum(max_seq_prefix_len, seq_len)
        else:
            # adjust for potential padding in the last q_block by considering
            # the actual sequence length
            max_seq_prefix_len = tl.minimum(max_seq_prefix_len, seq_len)
    else:
        # Bidirectional attention: every query can reach every key, including
        # the query block's own (later) positions.
        max_seq_prefix_len = seq_len

    # calculate the number of tiles that need to be processed to
    # cover the longest sequence prefix (due to causal masking, tiles beyond
    # this prefix can be skipped)
    num_tiles = cdiv_fn(max_seq_prefix_len, TILE_SIZE)

    # ---- Sliding-window tile pruning --------------------
    # Default: keep previous global behavior
    tile_start = 0
    tile_end = num_tiles
    # TODO(Isotr0py): sliding window pruning with image bidirectional mask
    if SLIDING_WINDOW > 0 and not USE_MM_PREFIX:
        # Query rows covered by this Q-block
        qpos_lo = q_block_local_idx * BLOCK_Q
        qpos_hi = tl.minimum(
            qpos_lo + (BLOCK_M - 1) // num_queries_per_kv,
            cur_batch_query_len - 1,
        )
        # For sliding window, each query position q can only attend to
        # keys in the range [q_abs - SLIDING_WINDOW + 1, q_abs] (causal) or
        # [q_abs - SLIDING_WINDOW + 1, q_abs + SLIDING_WINDOW - 1]
        # (bidirectional), where q_abs = context_len + q
        # The union of allowed key positions for this Q-block is:
        # [context_len + qpos_lo - SLIDING_WINDOW + 1, context_len + qpos_hi]
        # extended by SLIDING_WINDOW - 1 when attention is bidirectional.
        first_allowed_key = context_len + qpos_lo - SLIDING_WINDOW + 1
        last_allowed_key = (
            context_len + qpos_hi
            if CAUSAL
            else context_len + qpos_hi + SLIDING_WINDOW - 1
        )
        # Convert to tile indices and clamp
        tile_start = tl.maximum(0, first_allowed_key // TILE_SIZE)
        tile_end = tl.minimum((last_allowed_key // TILE_SIZE) + 1, num_tiles)

    # iterate through tiles (now limited to the sliding window range)
    for j in range(tile_start, tile_end):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
        ).to(tl.int64)

        v_offset = (
            physical_block_idx[:, None] * stride_v_cache_0
            + kv_head_idx * stride_v_cache_2
            + offs_d[None, :] * stride_v_cache_3
            + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
        )

        k_offset = (
            physical_block_idx[None, :] * stride_k_cache_0
            + kv_head_idx * stride_k_cache_2
            + offs_d[:, None] * stride_k_cache_3
            + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
        )

        # K : (HEAD_SIZE, TILE_SIZE)
        K_load = tl.load(
            key_cache_ptr + k_offset,
            mask=dim_mask[:, None] & tile_mask[None, :],
            other=0.0,
        )

        if USE_PER_TOKEN_HEAD_SCALES:
            # int8_per_token_head: a per-(token, head) fp32 scale rides along
            # with each K/V row, so the tile is dequantized here and the dot
            # sees plain fp16 like every other path.
            ks_idx = (
                physical_block_idx * stride_ks_blk
                + (seq_offset % BLOCK_SIZE) * stride_ks_slot
                + kv_head_idx * stride_ks_head
            )
            k_tok_scale = tl.load(
                k_scale_cache_ptr + ks_idx, mask=tile_mask, other=0.0
            ).to(tl.float32)
            K = (K_load.to(tl.float32) * k_tok_scale[None, :]).to(Q.dtype)
        elif K_load.dtype.is_fp8():
            if Q.dtype.is_fp8():
                K = K_load
            else:
                K = (K_load.to(tl.float32) * tl.load(k_scale)).to(Q.dtype)
        else:
            # A drafter can run its own dtype (e.g. bf16 DFlash behind an fp16
            # target) while its KV cache keeps the run's cache dtype; cast to
            # the query dtype so tl.dot sees matching operands.
            K = K_load if K_load.dtype == Q.dtype else K_load.to(Q.dtype)

        # V : (TILE_SIZE, HEAD_SIZE)
        V_load = tl.load(
            value_cache_ptr + v_offset,
            mask=dim_mask[None, :] & tile_mask[:, None],
            other=0.0,
        )

        if USE_PER_TOKEN_HEAD_SCALES:
            vs_idx = (
                physical_block_idx * stride_vs_blk
                + (seq_offset % BLOCK_SIZE) * stride_vs_slot
                + kv_head_idx * stride_vs_head
            )
            v_tok_scale = tl.load(
                v_scale_cache_ptr + vs_idx, mask=tile_mask, other=0.0
            ).to(tl.float32)
            V = (V_load.to(tl.float32) * v_tok_scale[:, None]).to(Q.dtype)
        elif V_load.dtype.is_fp8():
            if Q.dtype.is_fp8():
                V = V_load
            else:
                V = (V_load.to(tl.float32) * tl.load(v_scale)).to(Q.dtype)
        else:
            V = V_load if V_load.dtype == Q.dtype else V_load.to(Q.dtype)

        # Compute attention mask: causal by default (key <= query)
        query_abs_pos = context_len + query_pos[:, None]
        if CAUSAL:
            seq_mask = seq_offset[None, :] <= query_abs_pos
        else:
            # Bidirectional (DFlash drafter blocks): every valid key is
            # visible, then the sliding window below narrows it. Keys past the
            # end of the sequence must stay masked -- their K/V tiles load as
            # zeros, so they would otherwise collect probability mass.
            seq_mask = seq_offset[None, :] < seq_len

        # Apply sliding window to base mask BEFORE mm_prefix OR.
        # Order must match FlexAttention: (causal AND sliding_window) OR mm_prefix
        if SLIDING_WINDOW > 0:
            if CAUSAL:
                seq_mask = seq_mask & (
                    (query_abs_pos - seq_offset) < SLIDING_WINDOW
                )
            else:
                seq_mask = seq_mask & (
                    tl.abs(query_abs_pos - seq_offset) < SLIDING_WINDOW
                )

        # PrefixLM: extend mask with bidirectional ranges for multimodal tokens.
        # Applied AFTER sliding window so mm_prefix ranges override SW restriction.
        if USE_MM_PREFIX:
            for i in range(MAX_MM_RANGES):
                range_start = tl.load(
                    mm_prefix_range_ptr + seq_idx * MAX_MM_RANGES * 2 + i * 2
                )
                range_end = tl.load(
                    mm_prefix_range_ptr + seq_idx * MAX_MM_RANGES * 2 + i * 2 + 1
                )

                is_valid = range_start < range_end
                q_in_range = (
                    (query_abs_pos >= range_start)
                    & (query_abs_pos <= range_end)
                    & is_valid
                )
                k_in_range = (
                    (seq_offset[None, :] >= range_start)
                    & (seq_offset[None, :] <= range_end)
                    & is_valid
                )
                seq_mask |= q_in_range & k_in_range

        # S : (BLOCK_M, TILE_SIZE)
        S = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)

        S += scale * tl.dot(Q, K)

        if USE_SOFTCAP:
            S = apply_softcap(S, softcap)

        S = tl.where(
            query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf")
        )

        if USE_ALIBI_SLOPES:
            if USE_ALIBI_SQRT:
                relative_pos = seq_offset - (context_len + query_pos[:, None])
                alibi_offset = tl.where(
                    relative_pos <= 0,
                    -tl.sqrt((-relative_pos).to(tl.float32)),
                    0.0,
                )
            else:
                alibi_offset = seq_offset - context_len
            S += alibi_slope[:, None] * alibi_offset

        if USE_QQ_BIAS:
            # compute key positions relative to query section
            key_rel_pos = seq_offset - context_len  # shape: [BLOCK_SIZE]
            # load bias only for keys that correspond to queries
            is_query_key = key_rel_pos >= 0 and key_rel_pos < qq_bias_stride_0
            qq_bias = tl.load(
                qq_bias_row_ptrs + key_rel_pos[None, :],
                mask=is_query_key[None, :],  # avoid OOB for context keys
                other=0.0,
            )
            S += qq_bias

        # compute running maximum
        # m_j : (BLOCK_M,)
        m_j = tl.maximum(M, tl.max(S, axis=1))

        # For sliding window there's a chance the max is -inf due to masking of
        # the entire row. In this case we need to set m_j 0 to avoid NaN
        m_j = tl.where(m_j > float("-inf"), m_j, 0.0)

        # P : (BLOCK_M, TILE_SIZE)
        P = tl.exp(S - m_j[:, None])

        # l_j : (BLOCK_M,)
        l_j = tl.sum(P, axis=1)

        # alpha : (BLOCK_M, )
        alpha = tl.exp(M - m_j)

        # acc : (BLOCK_M, HEAD_SIZE_PADDED)
        acc = acc * alpha[:, None]

        # update constants
        L = L * alpha + l_j
        M = m_j

        if SLIDING_WINDOW:
            qpos_lo = q_block_local_idx * BLOCK_Q
            V = tl.where(
                (context_len + qpos_lo - seq_offset[:, None]) < SLIDING_WINDOW, V, 0.0
            )

        # acc : (BLOCK_M, HEAD_SIZE_PADDED)
        acc += tl.dot(P.to(V.dtype), V)

    # epilogue
    acc = acc / L[:, None]
    if USE_FP8:
        acc = acc * tl.load(out_scale)
        acc = tl.clamp(acc, FP8_MIN, FP8_MAX)

    output_offset = (
        query_offset_0[:, None] * output_stride_0
        + query_offset_1[:, None] * output_stride_1
        + offs_d[None, :]
    )

    tl.store(
        output_ptr + output_offset,
        acc,
        mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
    )


@triton.jit
def kernel_unified_attention_3d(
    segm_output_ptr,
    # [num_tokens, num_query_heads, num_segments, head_size_padded]
    segm_max_ptr,  # [num_tokens, num_query_heads, num_segments]
    segm_expsum_ptr,  # [num_tokens, num_query_heads, num_segments]
    query_ptr,  # [num_tokens, num_query_heads, head_size]
    key_cache_ptr,  # [num_blks, num_kv_heads, head_size // x, blk_size, x]
    value_cache_ptr,  # [num_blks, num_kv_heads, head_size, blk_size]
    sink_ptr,  # [num_query_heads]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    alibi_slopes_ptr,  # [num_query_heads]
    qq_bias_ptr,  # [num_query_tokens, num_query_tokens]
    scale,  # float32
    k_scale,  # float32
    v_scale,  # float32
    softcap,  # float32
    # Per-(token, head) KV scales (int8_per_token_head only). Loaded tile-wise
    # inside the loop so the K/V tiles can stay in their int8 storage form.
    k_scale_cache_ptr,
    v_scale_cache_ptr,
    stride_ks_blk: tl.int64,
    stride_ks_slot: tl.int64,
    stride_ks_head: tl.int64,
    stride_vs_blk: tl.int64,
    stride_vs_slot: tl.int64,
    stride_vs_head: tl.int64,
    USE_PER_TOKEN_HEAD_SCALES: tl.constexpr,
    num_query_heads: tl.constexpr,  # int
    num_queries_per_kv: tl.constexpr,  # int
    block_table_stride: tl.int64,  # int
    query_stride_0: tl.int64,  # int
    query_stride_1: tl.int64,  # int, should be equal to head_size
    qq_bias_stride_0: tl.int64,  # int
    BLOCK_SIZE: tl.constexpr,  # int
    TILE_SIZE: tl.constexpr,  # int, must be power of 2
    HEAD_SIZE: tl.constexpr,  # int
    HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    USE_ALIBI_SLOPES: tl.constexpr,  # bool
    USE_ALIBI_SQRT: tl.constexpr,  # bool
    USE_QQ_BIAS: tl.constexpr,  # bool
    USE_SOFTCAP: tl.constexpr,  # bool
    USE_SINKS: tl.constexpr,  # bool
    SLIDING_WINDOW: tl.constexpr,  # int
    CAUSAL: tl.constexpr,  # bool
    stride_k_cache_0: tl.int64,  # int
    stride_k_cache_1: tl.int64,  # int
    stride_k_cache_2: tl.int64,  # int
    stride_k_cache_3: tl.constexpr,  # int
    stride_v_cache_0: tl.int64,  # int
    stride_v_cache_1: tl.int64,  # int
    stride_v_cache_2: tl.int64,  # int
    stride_v_cache_3: tl.constexpr,  # int
    query_start_len_ptr,  # [num_seqs+1]
    BLOCK_Q: tl.constexpr,  # int
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,  # int
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,  # int, ACTIVE segments
    SEG_STRIDE: tl.constexpr,  # int, segment dim of the buffers; when the
    # buffers are sized by a capacity policy (gfx906 decode 256) this exceeds
    # NUM_SEGMENTS_PER_SEQ and the producer address math must use it (S113).
    USE_MM_PREFIX: tl.constexpr,  # bool
    MAX_MM_RANGES: tl.constexpr,  # int
    mm_prefix_range_ptr,  # [num_seqs] - prefix length for each sequence
    PREFETCH_BLOCK_IDS: tl.constexpr,  # bool, S53 D1 next-tile bt prefetch
    LINEAR_BLOCK_TABLE: tl.constexpr,  # bool, S53 D2 identity block table
):
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2)

    seq_idx = find_seq_idx(
        query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, True
    )

    q_block_start_idx = tl.load(query_start_len_ptr + seq_idx) // BLOCK_Q + seq_idx

    q_block_local_idx = q_block_global_idx - q_block_start_idx

    cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx)
    cur_batch_in_all_stop_index = tl.load(query_start_len_ptr + seq_idx + 1)

    cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return

    # sequence len for this particular sequence
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    # number of segments for this particular sequence
    num_segments = NUM_SEGMENTS_PER_SEQ
    seg_stride_c: tl.constexpr = (
        SEG_STRIDE if SEG_STRIDE > 0 else NUM_SEGMENTS_PER_SEQ
    )
    tiles_per_segment = cdiv_fn(seq_len, num_segments * TILE_SIZE)

    if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_offset = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )

    dim_mask = tl.where(offs_d < HEAD_SIZE, 1, 0).to(tl.int1)
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)

    # Q : (BLOCK_M, HEAD_SIZE_PADDED)
    Q = tl.load(
        query_ptr + query_offset,
        mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
        other=0.0,
    )

    block_table_offset = seq_idx * block_table_stride

    if USE_SINKS:
        if segm_idx == 0:
            M = tl.load(
                sink_ptr + query_offset_1,
                mask=query_mask_1,
                other=float("-inf"),
            ).to(dtype=tl.float32)
        else:
            M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    else:
        M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)

    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)

    # context length for this particular sequences
    context_len = seq_len - cur_batch_query_len

    # alibi slope for this head
    if USE_ALIBI_SLOPES:
        alibi_slope = tl.load(
            alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0
        )

    # query-query attention bias
    if USE_QQ_BIAS:
        qq_bias_row_ptrs = (
            qq_bias_ptr + query_pos[:, None] * qq_bias_stride_0
        )  # shape: [BLOCK_M]

    if CAUSAL:
        max_seq_prefix_len = (
            context_len
            + q_block_local_idx * BLOCK_Q
            + (BLOCK_M - 1) // num_queries_per_kv
            + 1
        )
        # adjust for potential padding in the last q_block by considering the
        # actual sequence length
        max_seq_prefix_len = tl.minimum(max_seq_prefix_len, seq_len)
    else:
        # Bidirectional attention: every query can reach every key, including
        # the query block's own (later) positions.
        max_seq_prefix_len = seq_len

    # calculate the number of tiles that need to be processed to
    # cover the longest sequence prefix (due to causal masking, tiles beyond
    # this prefix can be skipped)
    num_tiles = cdiv_fn(max_seq_prefix_len, TILE_SIZE)

    # ---- Sliding-window tile pruning --------------------
    # Default: keep previous global behavior
    tile_start = 0
    tile_end = num_tiles
    # TODO(Isotr0py): sliding window pruning with image bidirectional mask
    if SLIDING_WINDOW > 0 and not USE_MM_PREFIX:
        # Query rows covered by this Q-block
        qpos_lo = q_block_local_idx * BLOCK_Q
        qpos_hi = tl.minimum(
            qpos_lo + (BLOCK_M - 1) // num_queries_per_kv,
            cur_batch_query_len - 1,
        )
        # For sliding window, each query position q can only attend to
        # keys in the range [q_abs - SLIDING_WINDOW + 1, q_abs] (causal) or
        # [q_abs - SLIDING_WINDOW + 1, q_abs + SLIDING_WINDOW - 1]
        # (bidirectional), where q_abs = context_len + q
        # The union of allowed key positions for this Q-block is:
        # [context_len + qpos_lo - SLIDING_WINDOW + 1, context_len + qpos_hi]
        # extended by SLIDING_WINDOW - 1 when attention is bidirectional.
        first_allowed_key = context_len + qpos_lo - SLIDING_WINDOW + 1
        last_allowed_key = (
            context_len + qpos_hi
            if CAUSAL
            else context_len + qpos_hi + SLIDING_WINDOW - 1
        )
        # Convert to tile indices and clamp
        tile_start = tl.maximum(0, first_allowed_key // TILE_SIZE)
        tile_end = tl.minimum((last_allowed_key // TILE_SIZE) + 1, num_tiles)

    # iterate through tiles (now limited to the sliding window range)
    j_lo = max(segm_idx * tiles_per_segment, tile_start)
    j_hi = min((segm_idx + 1) * tiles_per_segment, tile_end)

    if PREFETCH_BLOCK_IDS:
        # S53 D1: the baseline loop serializes gather -> address -> K/V load
        # -> dot per tile. Issue the next tile's block ids before the current
        # tile's K/V work so the gather latency overlaps with that work; the
        # loop body then never waits on a table read it just triggered.
        seq_offset_0 = j_lo * TILE_SIZE + offs_t
        phys = tl.load(
            block_tables_ptr + block_table_offset + seq_offset_0 // BLOCK_SIZE
        ).to(tl.int64)

    if LINEAR_BLOCK_TABLE:
        # S53 D2: identity block table -- one scalar read pins the segment's
        # base physical block; every later page is base + relative index, so
        # the per-tile gather disappears entirely.
        phys_base = tl.load(
            block_tables_ptr + block_table_offset + j_lo * TILE_SIZE // BLOCK_SIZE
        ).to(tl.int64)
        phys_base_rel = j_lo * TILE_SIZE // BLOCK_SIZE

    for j in range(j_lo, j_hi):
        if PREFETCH_BLOCK_IDS:
            seq_offset_next = (j + 1) * TILE_SIZE + offs_t
            phys_next = tl.load(
                block_tables_ptr
                + block_table_offset
                + seq_offset_next // BLOCK_SIZE,
                mask=(seq_offset_next < max_seq_prefix_len) & ((j + 1) < j_hi),
                other=0,
            ).to(tl.int64)

        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        if LINEAR_BLOCK_TABLE:
            physical_block_idx = (
                phys_base + seq_offset // BLOCK_SIZE - phys_base_rel
            )
        elif PREFETCH_BLOCK_IDS:
            physical_block_idx = phys
            phys = phys_next
        else:
            physical_block_idx = tl.load(
                block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
            ).to(tl.int64)

        v_offset = (
            physical_block_idx[:, None] * stride_v_cache_0
            + kv_head_idx * stride_v_cache_2
            + offs_d[None, :] * stride_v_cache_3
            + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
        )

        k_offset = (
            physical_block_idx[None, :] * stride_k_cache_0
            + kv_head_idx * stride_k_cache_2
            + offs_d[:, None] * stride_k_cache_3
            + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
        )

        # K : (HEAD_SIZE, TILE_SIZE)
        K_load = tl.load(
            key_cache_ptr + k_offset,
            mask=dim_mask[:, None] & tile_mask[None, :],
            other=0.0,
        )

        if USE_PER_TOKEN_HEAD_SCALES:
            # int8_per_token_head: a per-(token, head) fp32 scale rides along
            # with each K/V row, so the tile is dequantized here and the dot
            # sees plain fp16 like every other path.
            ks_idx = (
                physical_block_idx * stride_ks_blk
                + (seq_offset % BLOCK_SIZE) * stride_ks_slot
                + kv_head_idx * stride_ks_head
            )
            k_tok_scale = tl.load(
                k_scale_cache_ptr + ks_idx, mask=tile_mask, other=0.0
            ).to(tl.float32)
            K = (K_load.to(tl.float32) * k_tok_scale[None, :]).to(Q.dtype)
        elif K_load.dtype.is_fp8():
            if Q.dtype.is_fp8():
                K = K_load
            else:
                K = (K_load.to(tl.float32) * tl.load(k_scale)).to(Q.dtype)
        else:
            # A drafter can run its own dtype (e.g. bf16 DFlash behind an fp16
            # target) while its KV cache keeps the run's cache dtype; cast to
            # the query dtype so tl.dot sees matching operands.
            K = K_load if K_load.dtype == Q.dtype else K_load.to(Q.dtype)

        # V : (TILE_SIZE, HEAD_SIZE)
        V_load = tl.load(
            value_cache_ptr + v_offset,
            mask=dim_mask[None, :] & tile_mask[:, None],
            other=0.0,
        )

        if USE_PER_TOKEN_HEAD_SCALES:
            vs_idx = (
                physical_block_idx * stride_vs_blk
                + (seq_offset % BLOCK_SIZE) * stride_vs_slot
                + kv_head_idx * stride_vs_head
            )
            v_tok_scale = tl.load(
                v_scale_cache_ptr + vs_idx, mask=tile_mask, other=0.0
            ).to(tl.float32)
            V = (V_load.to(tl.float32) * v_tok_scale[:, None]).to(Q.dtype)
        elif V_load.dtype.is_fp8():
            if Q.dtype.is_fp8():
                V = V_load
            else:
                V = (V_load.to(tl.float32) * tl.load(v_scale)).to(Q.dtype)
        else:
            V = V_load if V_load.dtype == Q.dtype else V_load.to(Q.dtype)

        # Compute attention mask: causal by default (key <= query)
        query_abs_pos = context_len + query_pos[:, None]
        if CAUSAL:
            seq_mask = seq_offset[None, :] <= query_abs_pos
        else:
            # Bidirectional (DFlash drafter blocks): every valid key is
            # visible, then the sliding window below narrows it. Keys past the
            # end of the sequence must stay masked -- their K/V tiles load as
            # zeros, so they would otherwise collect probability mass.
            seq_mask = seq_offset[None, :] < seq_len

        # Apply sliding window to base mask BEFORE mm_prefix OR.
        # Order must match FlexAttention: (causal AND sliding_window) OR mm_prefix
        if SLIDING_WINDOW > 0:
            if CAUSAL:
                seq_mask = seq_mask & (
                    (query_abs_pos - seq_offset) < SLIDING_WINDOW
                )
            else:
                seq_mask = seq_mask & (
                    tl.abs(query_abs_pos - seq_offset) < SLIDING_WINDOW
                )

        # PrefixLM: extend mask with bidirectional ranges for multimodal tokens.
        # Applied AFTER sliding window so mm_prefix ranges override SW restriction.
        if USE_MM_PREFIX:
            for i in range(MAX_MM_RANGES):
                range_start = tl.load(
                    mm_prefix_range_ptr + seq_idx * MAX_MM_RANGES * 2 + i * 2
                )
                range_end = tl.load(
                    mm_prefix_range_ptr + seq_idx * MAX_MM_RANGES * 2 + i * 2 + 1
                )

                is_valid = range_start < range_end
                q_in_range = (
                    (query_abs_pos >= range_start)
                    & (query_abs_pos <= range_end)
                    & is_valid
                )
                k_in_range = (
                    (seq_offset[None, :] >= range_start)
                    & (seq_offset[None, :] <= range_end)
                    & is_valid
                )
                seq_mask |= q_in_range & k_in_range

        # S : (BLOCK_M, TILE_SIZE)
        S = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
        S += scale * tl.dot(Q, K)

        if USE_SOFTCAP:
            S = apply_softcap(S, softcap)

        S = tl.where(
            query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf")
        )

        if USE_ALIBI_SLOPES:
            if USE_ALIBI_SQRT:
                relative_pos = seq_offset - (context_len + query_pos[:, None])
                alibi_offset = tl.where(
                    relative_pos <= 0,
                    -tl.sqrt((-relative_pos).to(tl.float32)),
                    0.0,
                )
            else:
                alibi_offset = seq_offset - context_len
            S += alibi_slope[:, None] * alibi_offset

        if USE_QQ_BIAS:
            # compute key positions relative to query section
            key_rel_pos = seq_offset - context_len  # shape: [BLOCK_SIZE]
            # load bias only for keys that correspond to queries
            is_query_key = key_rel_pos >= 0 and key_rel_pos < qq_bias_stride_0
            qq_bias = tl.load(
                qq_bias_row_ptrs + key_rel_pos[None, :],
                mask=is_query_key[None, :],  # avoid OOB for context keys
                other=0.0,
            )
            S += qq_bias

        # compute running maximum
        # m_j : (BLOCK_M,)
        m_j = tl.maximum(M, tl.max(S, axis=1))

        # For sliding window there's a chance the max is -inf due to masking of
        # the entire row. In this case we need to set m_j 0 to avoid NaN
        m_j = tl.where(m_j > float("-inf"), m_j, 0.0)

        # P : (BLOCK_M, TILE_SIZE,)
        P = tl.exp(S - m_j[:, None])

        # l_j : (BLOCK_M,)
        l_j = tl.sum(P, axis=1)

        # alpha : (BLOCK_M, )
        alpha = tl.exp(M - m_j)

        # acc : (BLOCK_M, HEAD_SIZE_PADDED)
        acc = acc * alpha[:, None]

        # update constants
        L = L * alpha + l_j
        M = m_j

        if SLIDING_WINDOW:
            qpos_lo = q_block_local_idx * BLOCK_Q
            V = tl.where(
                (context_len + qpos_lo - seq_offset[:, None]) < SLIDING_WINDOW, V, 0.0
            )

        # acc : (BLOCK_M, HEAD_SIZE_PADDED)
        acc += tl.dot(P.to(V.dtype), V)

    segm_output_offset = (
        query_offset_0[:, None].to(tl.int64)
        * (num_query_heads * seg_stride_c * HEAD_SIZE_PADDED)
        + query_offset_1[:, None] * (seg_stride_c * HEAD_SIZE_PADDED)
        + segm_idx * HEAD_SIZE_PADDED
        + tl.arange(0, HEAD_SIZE_PADDED)[None, :]
    )
    tl.store(
        segm_output_ptr + segm_output_offset,
        acc,
        mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
    )
    segm_offset = (
        query_offset_0.to(tl.int64) * (num_query_heads * seg_stride_c)
        + query_offset_1 * seg_stride_c
        + segm_idx
    )
    tl.store(segm_max_ptr + segm_offset, M, mask=query_mask_0 & query_mask_1)
    tl.store(segm_expsum_ptr + segm_offset, L, mask=query_mask_0 & query_mask_1)


@triton.jit
def kernel_unified_attention_3d_mq2(
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    scale,
    q_len,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    SEG_STRIDE: tl.constexpr,
):
    """S53 P1: single-CTA merged verify kernel (2 q-tiles, shared KV tiles).

    kernel_unified_attention_3d with max_seqlen_q=3/BLOCK_Q=2 splits the verify
    into 2 q-block CTAs per segment, each scanning the same KV tiles -> 2x wire
    traffic, and the S53-ATTN replica measured the aggregate capped at
    ~110-120 GB/s regardless of CTA count (segments 64/128/256 arms), so the
    duplication is the only recoverable byte source. This kernel gives one CTA
    both q-tiles of the (single-sequence) verify: per KV tile it loads K/V once
    and runs the two 16-row dots sequentially, halving traffic with no padded
    MMA rows (unlike BLOCK_M=32, which pads 3 tokens into 32 rows and lost).
    Per-q-tile math (mask order, exp, reductions, L init = 1.0) is kept
    instruction-identical to kernel_unified_attention_3d so segm outputs stay
    bit-parity. Supported subset only (see the launch guard in
    unified_attention): num_seqs == 1, causal, no sinks/alibi/qq-bias/mm-prefix/
    softcap/sliding-window/scales, KV dtype == query dtype.
    """
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2)

    seq_len = tl.load(seq_lens_ptr)
    context_len = seq_len - q_len
    seg_stride_c: tl.constexpr = (
        SEG_STRIDE if SEG_STRIDE > 0 else NUM_SEGMENTS_PER_SEQ
    )
    tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
    if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    dim_mask = tl.where(offs_d < HEAD_SIZE, 1, 0).to(tl.int1)

    # Per-q-tile row mapping, identical to kernel_unified_attention_3d.
    query_pos_0 = 0 * BLOCK_Q + offs_m // num_queries_per_kv
    query_pos_1 = 1 * BLOCK_Q + offs_m // num_queries_per_kv
    query_offset_1_0 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_offset_1_1 = query_offset_1_0
    qm0_0 = tl.where(query_pos_0 < q_len, 1, 0).to(tl.int1)
    qm0_1 = tl.where(query_pos_1 < q_len, 1, 0).to(tl.int1)
    qm1 = tl.where(query_offset_1_0 < num_query_heads, 1, 0).to(tl.int1)

    Q0 = tl.load(
        query_ptr
        + query_pos_0[:, None] * query_stride_0
        + query_offset_1_0[:, None] * query_stride_1
        + offs_d[None, :],
        mask=dim_mask[None, :] & qm0_0[:, None] & qm1[:, None],
        other=0.0,
    )
    Q1 = tl.load(
        query_ptr
        + query_pos_1[:, None] * query_stride_0
        + query_offset_1_1[:, None] * query_stride_1
        + offs_d[None, :],
        mask=dim_mask[None, :] & qm0_1[:, None] & qm1[:, None],
        other=0.0,
    )

    block_table_offset = 0 * block_table_stride  # num_seqs == 1

    M0 = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    M1 = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    L0 = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    L1 = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)

    max_seq_prefix_len = tl.minimum(
        context_len + BLOCK_Q + (BLOCK_M - 1) // num_queries_per_kv + 1,
        seq_len,
    )
    num_tiles = cdiv_fn(max_seq_prefix_len, TILE_SIZE)
    j_lo = segm_idx * tiles_per_segment
    j_hi = tl.minimum((segm_idx + 1) * tiles_per_segment, num_tiles)

    for j in range(j_lo, j_hi):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
        ).to(tl.int64)

        v_offset = (
            physical_block_idx[:, None] * stride_v_cache_0
            + kv_head_idx * stride_v_cache_2
            + offs_d[None, :] * stride_v_cache_3
            + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
        )
        k_offset = (
            physical_block_idx[None, :] * stride_k_cache_0
            + kv_head_idx * stride_k_cache_2
            + offs_d[:, None] * stride_k_cache_3
            + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
        )

        K = tl.load(
            key_cache_ptr + k_offset,
            mask=dim_mask[:, None] & tile_mask[None, :],
            other=0.0,
        )
        V = tl.load(
            value_cache_ptr + v_offset,
            mask=dim_mask[None, :] & tile_mask[:, None],
            other=0.0,
        )

        # q-tile 0
        S0 = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
        S0 += scale * tl.dot(Q0, K)
        seq_mask_0 = (context_len + query_pos_0[:, None]) >= seq_offset[None, :]
        S0 = tl.where(qm1[:, None] & qm0_0[:, None] & seq_mask_0, S0, float("-inf"))
        m_j0 = tl.maximum(M0, tl.max(S0, axis=1))
        m_j0 = tl.where(m_j0 > float("-inf"), m_j0, 0.0)
        P0 = tl.exp(S0 - m_j0[:, None])
        l_j0 = tl.sum(P0, axis=1)
        alpha0 = tl.exp(M0 - m_j0)
        acc0 = acc0 * alpha0[:, None]
        L0 = L0 * alpha0 + l_j0
        M0 = m_j0
        acc0 += tl.dot(P0.to(V.dtype), V)

        # q-tile 1
        S1 = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
        S1 += scale * tl.dot(Q1, K)
        seq_mask_1 = (context_len + query_pos_1[:, None]) >= seq_offset[None, :]
        S1 = tl.where(qm1[:, None] & qm0_1[:, None] & seq_mask_1, S1, float("-inf"))
        m_j1 = tl.maximum(M1, tl.max(S1, axis=1))
        m_j1 = tl.where(m_j1 > float("-inf"), m_j1, 0.0)
        P1 = tl.exp(S1 - m_j1[:, None])
        l_j1 = tl.sum(P1, axis=1)
        alpha1 = tl.exp(M1 - m_j1)
        acc1 = acc1 * alpha1[:, None]
        L1 = L1 * alpha1 + l_j1
        M1 = m_j1
        acc1 += tl.dot(P1.to(V.dtype), V)

    segm_row_0 = query_pos_0
    segm_row_1 = query_pos_1
    segm_output_offset_0 = (
        segm_row_0[:, None].to(tl.int64)
        * (num_query_heads * seg_stride_c * HEAD_SIZE_PADDED)
        + query_offset_1_0[:, None] * (seg_stride_c * HEAD_SIZE_PADDED)
        + segm_idx * HEAD_SIZE_PADDED
        + tl.arange(0, HEAD_SIZE_PADDED)[None, :]
    )
    segm_output_offset_1 = (
        segm_row_1[:, None].to(tl.int64)
        * (num_query_heads * seg_stride_c * HEAD_SIZE_PADDED)
        + query_offset_1_1[:, None] * (seg_stride_c * HEAD_SIZE_PADDED)
        + segm_idx * HEAD_SIZE_PADDED
        + tl.arange(0, HEAD_SIZE_PADDED)[None, :]
    )
    tl.store(
        segm_output_ptr + segm_output_offset_0,
        acc0,
        mask=dim_mask[None, :] & qm0_0[:, None] & qm1[:, None],
    )
    tl.store(
        segm_output_ptr + segm_output_offset_1,
        acc1,
        mask=dim_mask[None, :] & qm0_1[:, None] & qm1[:, None],
    )
    segm_offset_0 = (
        segm_row_0.to(tl.int64) * (num_query_heads * seg_stride_c)
        + query_offset_1_0 * seg_stride_c
        + segm_idx
    )
    segm_offset_1 = (
        segm_row_1.to(tl.int64) * (num_query_heads * seg_stride_c)
        + query_offset_1_1 * seg_stride_c
        + segm_idx
    )
    tl.store(segm_max_ptr + segm_offset_0, M0, mask=qm0_0 & qm1)
    tl.store(segm_max_ptr + segm_offset_1, M1, mask=qm0_1 & qm1)
    tl.store(segm_expsum_ptr + segm_offset_0, L0, mask=qm0_0 & qm1)
    tl.store(segm_expsum_ptr + segm_offset_1, L1, mask=qm0_1 & qm1)


@triton.jit
def reduce_segments(
    output_ptr,  # [num_tokens, num_query_heads, head_size]
    segm_output_ptr,
    # [num_tokens, num_query_heads, max_num_segments, head_size]
    segm_max_ptr,  # [num_tokens, num_query_heads, max_num_segments]
    segm_expsum_ptr,  # [num_tokens, num_query_heads, max_num_segments]
    seq_lens_ptr,  # [num_seqs]
    num_seqs,  # int
    num_query_heads: tl.constexpr,  # int
    out_scale_inv,  # float32
    output_stride_0: tl.int64,  # int
    output_stride_1: tl.int64,  # int, should be equal to head_size
    block_table_stride: tl.int64,  # int
    TILE_SIZE: tl.constexpr,  # int
    HEAD_SIZE: tl.constexpr,  # int, must be power of 2
    HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    query_start_len_ptr,  # [num_seqs+1]
    BLOCK_Q: tl.constexpr,  # int
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,  # int, ACTIVE segments
    USE_FP8: tl.constexpr,  # bool
    SEG_STRIDE: tl.constexpr,  # int, segment dim of the buffers; when the
    # buffers are sized by a capacity policy (e.g. gfx906 decode 256) this
    # exceeds NUM_SEGMENTS_PER_SEQ and the address math must use it.
    # 0 (default) = buffers are sized exactly NUM_SEGMENTS_PER_SEQ.
    SEG_ARANGE: tl.constexpr,  # int, next_power_of_2(SEG_STRIDE); the host
    # passes it because tl.arange needs a power-of-2 bound.
    FP8_MIN: tl.constexpr = float8_info.min,
    FP8_MAX: tl.constexpr = float8_info.max,
):
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)

    seq_idx = find_seq_idx(
        query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False
    )

    # sequence len for this particular sequence
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    # number of segments for this particular sequence
    num_segments = NUM_SEGMENTS_PER_SEQ
    SEG_STRIDE_C: tl.constexpr = SEG_STRIDE
    SEG_ARANGE_C: tl.constexpr = SEG_ARANGE
    tiles_per_segment = cdiv_fn(seq_len, num_segments * TILE_SIZE)

    # create masks for subsequent loads; tl.arange needs a power-of-2 range,
    # so the host passes SEG_ARANGE = next_pow2(SEG_STRIDE); everything else
    # masks by NUM_SEGMENTS_PER_SEQ / act_num_segments.
    act_num_segments = cdiv_fn(seq_len, tiles_per_segment * TILE_SIZE)
    seg_idx = tl.arange(0, SEG_ARANGE_C)
    segm_mask = (seg_idx < NUM_SEGMENTS_PER_SEQ) & (
        seg_idx < tl.full([SEG_ARANGE], act_num_segments, dtype=tl.int32)
    )
    dim_mask = tl.where(tl.arange(0, HEAD_SIZE_PADDED) < HEAD_SIZE, 1, 0).to(tl.int1)

    # load segment maxima
    segm_offset = (
        query_token_idx.to(tl.int64) * (num_query_heads * SEG_STRIDE_C)
        + query_head_idx * SEG_STRIDE_C
        + seg_idx
    )
    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    overall_max = tl.max(segm_max)

    # load and rescale segment exp sums
    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    segm_expsum = segm_expsum * tl.exp(segm_max - overall_max)
    overall_expsum = tl.sum(segm_expsum)

    # load, rescale, and add segment attention outputs
    segm_output_offset = (
        query_token_idx.to(tl.int64)
        * (num_query_heads * SEG_STRIDE_C * HEAD_SIZE_PADDED)
        + query_head_idx * (SEG_STRIDE_C * HEAD_SIZE_PADDED)
        + seg_idx[:, None] * HEAD_SIZE_PADDED
        + tl.arange(0, HEAD_SIZE_PADDED)[None, :]
    )
    segm_output = tl.load(
        segm_output_ptr + segm_output_offset,
        mask=segm_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )
    segm_output *= tl.exp(segm_max - overall_max)[:, None]
    acc_sum = tl.sum(segm_output, axis=0)
    # safely divide by overall_expsum, returning 0.0 if overall_expsum is 0
    acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)

    if USE_FP8:
        acc = acc * tl.load(out_scale_inv)
        acc = tl.clamp(acc, FP8_MIN, FP8_MAX)

    # write result
    output_offset = (
        query_token_idx * output_stride_0
        + query_head_idx * output_stride_1
        + tl.arange(0, HEAD_SIZE_PADDED)
    )
    tl.store(output_ptr + output_offset, acc, mask=dim_mask)


def _is_gemma3_attention(head_size: int, sliding_window: int) -> bool:
    """Detect Gemma3 models via unique (head_size, sliding_window) signature.

    Gemma3 models are the only ones using sliding_window=1024 with
    head_size 128 (27B) or 256 (1B, 4B, 12B). Other SWA models use
    different window sizes (Mistral=4096, Phi-3=2047).
    """
    return sliding_window == 1024 and head_size in (128, 256)


def _get_tile_size(
    head_size: int,
    sliding_window: int,
    element_size: int,
    is_prefill: bool,
) -> int:
    """Select tile size with Gemma3-specific optimization.

    For Gemma3, use 32 for both prefill and decode to better utilize
    the larger head dimension (128/256). For other models, use
    the default vLLM behavior.
    """
    if _is_gemma3_attention(head_size, sliding_window):
        # Gemma3: use 32 for decode (default is 16)
        return 32

    # Default behavior
    if is_prefill:
        return 32
    return 16 if element_size >= 2 else 32


def unified_attention(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    causal,
    window_size,
    block_table,
    softcap,
    q_descale,
    k_descale,
    v_descale,
    seq_threshold_3D=None,
    num_par_softmax_segments=None,
    softmax_segm_output=None,
    softmax_segm_max=None,
    softmax_segm_expsum=None,
    alibi_slopes=None,
    output_scale=None,
    qq_bias=None,
    # Optional tensor for sinks
    sinks=None,
    # Optional tensor for prefix lengths (PrefixLM support)
    mm_prefix_range=None,
    use_alibi_sqrt=False,
    # The upstream triton_attn backend passes these newer knobs by keyword.
    # This gfx906 fork implements none of the features behind them yet;
    # accept them for call compatibility and fail loudly when a run
    # actually requests one (see the guard at the top of the body).
    rswa_prefix_lens=None,
    rswa_window: int | None = None,
    kv_quant_mode: KVQuantMode = KVQuantMode.NONE,
    k_scale_cache=None,  # [num_blocks, block_size, num_kv_heads] float32
    v_scale_cache=None,  # [num_blocks, block_size, num_kv_heads] float32
    chunk_lookback: int = -1,
    # Tensor-descriptor loads (Intel Xe2/Xe3) are numerics-neutral; this
    # fork never uses tensor descriptors, so the flag is accepted and
    # ignored.
    use_td: bool = False,
    # Gemma4 mm_prefix + sliding-window clamping is not implemented here.
    mm_prefix_clamp_sliding_window: bool = False,
    # Host copy of cu_seqlens_q. Only the S130 row-wise prefill split needs it
    # (it slices per-row views, which are host-side index arithmetic); every
    # other path ignores it, and None falls back to a device->host read.
    cu_seqlens_q_cpu: torch.Tensor | None = None,
):
    if not causal:
        logger.info_once(
            "gfx906 unified attention: running the bidirectional (non-causal) "
            "path for a drafter."
        )
    if not causal and os.environ.get("VLLM_GFX906_ATTN_FORCE_CAUSAL") == "1":
        # A/B arm: force the DFlash drafter's bidirectional block attention onto
        # the causal path, to quantify how much of the acceptance length comes
        # from real non-causal masking.
        logger.warning_once(
            "gfx906 unified attention: forcing non-causal requests onto the "
            "causal path (VLLM_GFX906_ATTN_FORCE_CAUSAL=1)."
        )
        causal = True
    assert q_descale is None, "Q scales not supported"

    # S81: int8_per_token_head KV caches are supported (tile-wise dequant with
    # the per-(token, head) scales, plus the HIP int8 inner loop for the tuned
    # shape). The other per-token-head / INT4 / R-SWA / chunked paths remain
    # unimplemented in this fork.
    use_per_token_head_scales = kv_quant_mode == KVQuantMode.INT8_PER_TOKEN_HEAD
    if use_per_token_head_scales:
        assert k_scale_cache is not None and v_scale_cache is not None, (
            "int8_per_token_head needs k_scale_cache / v_scale_cache"
        )
    if (
        rswa_prefix_lens is not None
        or rswa_window is not None
        or chunk_lookback != -1
        or mm_prefix_clamp_sliding_window
        or (
            (k_scale_cache is not None or v_scale_cache is not None)
            and not use_per_token_head_scales
        )
        or kv_quant_mode
        not in (KVQuantMode.NONE, KVQuantMode.FP8_PER_TENSOR,
                KVQuantMode.INT8_PER_TOKEN_HEAD)
    ):
        # Per-tensor FP8 needs no new plumbing: its scales arrive through
        # the k_descale / v_descale args above, as before the refactor.
        raise NotImplementedError(
            "The gfx906 Triton unified-attention fork does not implement "
            "R-SWA, chunked attention, INT4 KV caches, or "
            f"mm-prefix sliding-window clamping (kv_quant_mode={kv_quant_mode}, "
            f"chunk_lookback={chunk_lookback}, rswa_window={rswa_window})."
        )

    if sinks is not None:
        assert sinks.shape[0] == q.shape[1], "Sinks must be num_query_heads size"

    use_mm_prefix = False
    max_mm_ranges = 0
    if mm_prefix_range is not None:
        if mm_prefix_range.ndim == 3:
            use_mm_prefix = True
            max_mm_ranges = mm_prefix_range.shape[1]
        else:
            raise ValueError(
                f"Unsupported mm_prefix_range shape: {mm_prefix_range.shape}"
            )

    use_alibi_slopes = alibi_slopes is not None
    use_qq_bias = qq_bias is not None

    block_size = v.shape[1]
    num_seqs = len(seqused_k)
    num_query_heads = q.shape[1]
    num_kv_heads = k.shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    head_size = q.shape[2]

    gfx906_sched = _gfx906_sched_tuning_enabled()

    tuned_decode_shape = _decode_block_m(head_size, num_queries_per_kv)
    segm_buffers_ready = (
        seq_threshold_3D is not None
        and num_par_softmax_segments is not None
        and softmax_segm_output is not None
        and softmax_segm_max is not None
        and softmax_segm_expsum is not None
    )
    # Decode and a speculative-decoding verify pass both scan the whole KV
    # cache for a handful of query tokens, so both must stay decode-shaped.
    # Restricted to the tuned decode shape so every other model keeps the
    # pre-existing routing.
    small_q_decode = gfx906_small_q_decode(
        max_seqlen_q, segm_buffers_ready, tuned_decode_shape, gfx906_sched
    )
    if (
        small_q_decode
        and head_size != 256
        and not ENABLE_GFX906_ATTN_VERIFY_3D_DRAFT
    ):
        # S28 kill switch: non-target shapes (the draft tower) keep the
        # historical 2D path when the draft-side extension is switched off.
        small_q_decode = False
    decode_block_m = (
        tuned_decode_shape
        if gfx906_sched and (max_seqlen_q == 1 or small_q_decode)
        else None
    )
    prefill_block_m = (
        _prefill_block_m(head_size, num_queries_per_kv)
        if gfx906_sched and max_seqlen_q > 1 and not small_q_decode
        else None
    )
    BLOCK_M = decode_block_m or prefill_block_m or (
        16 if num_queries_per_kv <= 16 else triton.next_power_of_2(num_queries_per_kv)
    )
    BLOCK_Q = BLOCK_M // num_queries_per_kv

    # Ideally we would launch with kernel with:
    # \sum_i[ceil(query_len[i] / BLOCK_Q)] blocks.
    # However, it is slow to realize the query_lens on cpu.
    # Instead we use upper-bound:
    # \sum_i[ceil(query_len[i] / BLOCK_Q)]
    #   <= \sum_i[floor(query_len[i] / BLOCK_Q) + 1]
    #    = \sum_i[floor(query_len[i] / BLOCK_Q)] + num_seqs
    #   <= floor(\sum_i(query_len[i]) / BLOCK_Q) + num_seqs
    #    = floor(q.shape[0] / BLOCK_Q) + num_seqs
    if gfx906_sched:
        total_num_q_blocks = _num_query_blocks(q.shape[0], num_seqs, BLOCK_Q)
    else:
        total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs

    # Tile sizes for prefill and decode. Gemma3 models use optimized values.
    # Note: tile size must be at least 32 for fp8 (element_size == 1).
    sliding_window_val = 1 + window_size[0] if window_size[0] >= 0 else 0
    TILE_SIZE_PREFILL = _get_tile_size(
        head_size,
        sliding_window_val,
        q.element_size(),
        is_prefill=True,
    )
    if GFX906_PREFILL_TILE_OVERRIDE:
        TILE_SIZE_PREFILL = GFX906_PREFILL_TILE_OVERRIDE
    TILE_SIZE_DECODE = _get_tile_size(
        head_size,
        sliding_window_val,
        q.element_size(),
        is_prefill=False,
    )
    if GFX906_DECODE_TILE_OVERRIDE:
        TILE_SIZE_DECODE = GFX906_DECODE_TILE_OVERRIDE

    def _launch_split_kv(
        segm_output,
        segm_max,
        segm_expsum,
        num_segments,
        tile_size,
        num_warps,
        num_stages=1,
        prefetch_bt=False,
        linear_bt=False,
    ):
        kernel_unified_attention_3d[
            (total_num_q_blocks, num_kv_heads, num_segments)
        ](
            segm_output_ptr=segm_output,
            segm_max_ptr=segm_max,
            segm_expsum_ptr=segm_expsum,
            query_ptr=q,
            key_cache_ptr=k,
            value_cache_ptr=v,
            sink_ptr=sinks,
            block_tables_ptr=block_table,
            seq_lens_ptr=seqused_k,
            alibi_slopes_ptr=alibi_slopes,
            qq_bias_ptr=qq_bias,
            scale=softmax_scale,
            k_scale=k_descale,
            v_scale=v_descale,
            softcap=softcap,
            num_query_heads=num_query_heads,
            num_queries_per_kv=num_queries_per_kv,
            block_table_stride=block_table.stride(0),
            query_stride_0=q.stride(0),
            query_stride_1=q.stride(1),
            qq_bias_stride_0=qq_bias.stride(0) if use_qq_bias else 0,
            BLOCK_SIZE=block_size,
            TILE_SIZE=tile_size,
            HEAD_SIZE=head_size,
            HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
            USE_ALIBI_SLOPES=use_alibi_slopes,
            USE_ALIBI_SQRT=use_alibi_sqrt,
            USE_QQ_BIAS=use_qq_bias,
            USE_SOFTCAP=(softcap > 0),
            USE_SINKS=(sinks is not None),
            USE_MM_PREFIX=use_mm_prefix,
            MAX_MM_RANGES=max_mm_ranges,
            mm_prefix_range_ptr=mm_prefix_range,
            SLIDING_WINDOW=(1 + window_size[0]),
            CAUSAL=causal,
            stride_k_cache_0=k.stride(0),
            stride_k_cache_1=k.stride(1),
            stride_k_cache_2=k.stride(2),
            stride_k_cache_3=k.stride(3),
            stride_v_cache_0=v.stride(0),
            stride_v_cache_1=v.stride(1),
            stride_v_cache_2=v.stride(2),
            stride_v_cache_3=v.stride(3),
            **_per_token_head_kwargs(k_scale_cache, v_scale_cache),
            query_start_len_ptr=cu_seqlens_q,
            BLOCK_Q=BLOCK_Q,
            num_seqs=num_seqs,
            BLOCK_M=BLOCK_M,
            NUM_SEGMENTS_PER_SEQ=num_segments,
            SEG_STRIDE=segm_output.shape[2],
            # num_warps=None keeps the Triton defaults on non-gfx906 platforms
            **(
                {"num_warps": num_warps, "num_stages": num_stages}
                if num_warps
                else {}
            ),
            PREFETCH_BLOCK_IDS=prefetch_bt,
            LINEAR_BLOCK_TABLE=linear_bt,
        )
        reduce_segments[(q.shape[0], num_query_heads)](
            output_ptr=out,
            segm_output_ptr=segm_output,
            segm_max_ptr=segm_max,
            segm_expsum_ptr=segm_expsum,
            seq_lens_ptr=seqused_k,
            num_seqs=num_seqs,
            num_query_heads=num_query_heads,
            out_scale_inv=1 / output_scale if output_scale is not None else 1.0,
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            block_table_stride=block_table.stride(0),
            TILE_SIZE=tile_size,
            HEAD_SIZE=head_size,
            HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
            query_start_len_ptr=cu_seqlens_q,
            BLOCK_Q=BLOCK_Q,
            NUM_SEGMENTS_PER_SEQ=num_segments,
            SEG_STRIDE=segm_output.shape[2],
                SEG_ARANGE=triton.next_power_of_2(segm_output.shape[2]),
            USE_FP8=output_scale is not None,
        )

    # gfx906: run tuned-shape prefill through the split-KV (3D) kernel. The
    # path is restricted to plain causal attention so the swept configuration
    # (BLOCK_M 32 / TILE 32 / 4 warps / 1 stage / segments=4 above 16K) is the
    # only one exercised, and is disabled under CUDA-graph capture because the
    # segment workspace cannot be allocated inside a capture. `max_seqlen_k` is
    # the per-step end position (computed tokens + scheduled tokens), so with
    # chunked prefill the first chunks below the 16K gate stay on the 2D path.
    use_prefill_3d = (
        ENABLE_GFX906_ATTN_PREFILL_3D
        and max_seqlen_k >= GFX906_PREFILL_3D_MIN_CTX
        and gfx906_sched
        and prefill_block_m is not None
        # A verify-shaped forward (1 < max_seqlen_q <= GFX906_VERIFY_MAX_QUERY_LEN)
        # belongs to the decode split-KV path when the backend allocated its
        # segment buffers. If it did not (e.g. VLLM_GFX906_ATTN_VERIFY_3D=0),
        # keep the historical 2D routing instead of silently reclassifying a
        # verify pass as a long prefill once PREFILL_3D is switched on.
        and not (1 < max_seqlen_q <= GFX906_VERIFY_MAX_QUERY_LEN)
        and sliding_window_val == 0
        and not use_mm_prefix
        and not use_qq_bias
        and not use_alibi_slopes
        and sinks is None
        and softcap == 0
        and output_scale is None
        and not is_batch_invariant
        and not torch.cuda.is_current_stream_capturing()
    )

    if use_prefill_3d:
        num_segments = GFX906_PREFILL_SEGMENTS
        logger.info_once(
            "gfx906 prefill split-KV(3D) enabled: first max_seqlen_k="
            f"{max_seqlen_k} >= {GFX906_PREFILL_3D_MIN_CTX}, "
            f"segments={num_segments}"
        )
        segm_output, segm_max, segm_expsum = _prefill_segment_buffers(
            q.shape[0],
            num_query_heads,
            num_segments,
            triton.next_power_of_2(head_size),
            q.device,
        )
        # PREFILL-LCTX (S56) WP3: HIP inner-loop bypass for the single-sequence
        # long-context prefill. The gate list mirrors the kernel's TORCH_CHECKs
        # and the decode-side use_hip_inner checks (stride/type/layout); the
        # decode BLOCK_M/BLOCK_Q conditions are intentionally absent -- the
        # kernel's grid (ceil(q_len/2), kv_heads, segments) is q_len-generic.
        # Anything that differs falls through to the Triton 3D launch
        # unchanged, and reduce_segments is shared by both producers.
        # S81: int8_per_token_head prefill runs the same split-KV shape but on
        # the int8 (v_dot4) inner loop, which reads K/V straight out of the
        # quantized page. The Triton 3D kernel below is the fallback (it
        # dequantizes tile-wise itself).
        # S130 L2.5: the kernel is single-sequence by construction (it reads
        # q_len from cu_query_lens[1]-cu_query_lens[0] and seq_len from
        # seq_lens[0], and indexes block_tables from element 0), but every
        # tensor it reads for one row is a contiguous slice of the step's own
        # tensor: q[token range], block_table[r:r+1], seqused_k[r:r+1],
        # cu_seqlens_q[r:r+2]. Calling it once per row and reducing once over
        # the step therefore reproduces the single-row economics exactly
        # (spike: bitwise equal to per-row single calls, 0.3-2.2% overhead on
        # 4-8 row steps) instead of paying the Triton 3D price on every
        # multi-row prefill step. Off by default; see S130 WP2/WP3.
        multi_row_hip = (
            use_per_token_head_scales
            and num_seqs > 1
            and _prefill_row_hip_env()
            and _kvint8_inner_gate(
                q, k, v, num_kv_heads, head_size, block_size, block_table,
                seqused_k, cu_seqlens_q, segm_output, num_seqs, causal,
                not torch.cuda.is_current_stream_capturing(), row_split=True,
            )
        )
        if multi_row_hip:
            logger.info_once(
                "gfx906 int8-KV prefill row-wise inner loop enabled (S130 "
                "L2.5): head=%d, block_size=%d, segments=%d",
                head_size, block_size, num_segments)
            _kvint8_prefill_multi_row(
                q, k, v, k_scale_cache, v_scale_cache, block_table, seqused_k,
                cu_seqlens_q, segm_output, segm_max, segm_expsum, out,
                softmax_scale, num_segments, out.stride(0), out.stride(1),
                block_table.stride(0), head_size, num_query_heads, BLOCK_Q,
                1 / output_scale if output_scale is not None else 1.0,
                output_scale is not None,
                cu_seqlens_q_cpu=cu_seqlens_q_cpu,
            )
            return
        if use_per_token_head_scales and _kvint8_inner_gate(
            q, k, v, num_kv_heads, head_size, block_size, block_table,
            seqused_k, cu_seqlens_q, segm_output, num_seqs, causal,
            not torch.cuda.is_current_stream_capturing(),
        ):
            logger.info_once(
                "gfx906 int8-KV prefill inner loop enabled: head=%d, "
                "block_size=%d, segments=%d", head_size, block_size,
                num_segments)
            torch.ops._rocm_C.gfx906_attnd_decode_inner_kvint8(
                segm_output,
                segm_max,
                segm_expsum,
                q,
                k,
                v,
                k_scale_cache,
                v_scale_cache,
                block_table,
                seqused_k,
                cu_seqlens_q,
                softmax_scale,
                num_segments,
                True,
                # S113 WP-2: only the RUNTIME seq_len may pick the segment trip
                # count. Under capture max_seqlen_k is a fixed bucket, and a
                # graph replayed at another seq_len would otherwise scan a
                # pinned (too short) prefix of the KV cache.
                0
                if torch.cuda.is_current_stream_capturing()
                else (max_seqlen_k + num_segments * 16 - 1)
                // (num_segments * 16),
                segm_output.shape[2],
            )
            reduce_segments[(q.shape[0], num_query_heads)](
                output_ptr=out,
                segm_output_ptr=segm_output,
                segm_max_ptr=segm_max,
                segm_expsum_ptr=segm_expsum,
                seq_lens_ptr=seqused_k,
                num_seqs=num_seqs,
                num_query_heads=num_query_heads,
                out_scale_inv=1 / output_scale if output_scale is not None else 1.0,
                output_stride_0=out.stride(0),
                output_stride_1=out.stride(1),
                block_table_stride=block_table.stride(0),
                TILE_SIZE=TILE_SIZE_PREFILL,
                HEAD_SIZE=head_size,
                HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
                query_start_len_ptr=cu_seqlens_q,
                BLOCK_Q=BLOCK_Q,
                NUM_SEGMENTS_PER_SEQ=num_segments,
                SEG_STRIDE=segm_output.shape[2],
                SEG_ARANGE=triton.next_power_of_2(segm_output.shape[2]),
                USE_FP8=output_scale is not None,
            )
            return
        use_prefill_hip_inner = (
            _prefill_hip_inner_env()
            and causal
            and num_seqs == 1
            and q.shape[0] >= 16
            and kv_quant_mode == KVQuantMode.NONE
            and q.dtype == torch.float16
            and k.dtype == q.dtype
            and v.dtype == q.dtype
            and head_size == 256
            and block_size >= 16
            and block_size % 16 == 0
            and num_queries_per_kv == 6
            and q.stride(2) == 1
            and q.stride(1) == head_size
            and k.stride(3) == 1
            and v.stride(3) == 1
            # Single-KV-head ranks leave the head stride degenerate; the
            # hybrid cache packs K|V per token.
            and (num_kv_heads == 1 or k.stride(2) == head_size)
            and (num_kv_heads == 1 or v.stride(2) == head_size)
            and k.stride(1) >= head_size
            and k.stride(1) % 8 == 0
            and v.stride(1) == k.stride(1)
            and k.stride(0) % 8 == 0
            and v.stride(0) == k.stride(0)
            and block_table.dtype == torch.int32
            and seqused_k.dtype == torch.int32
            and cu_seqlens_q.dtype == torch.int32
            and segm_output.dtype in (torch.float32, torch.float16)
            and segm_output.stride(3) == 1
            and segm_output.stride(2) == head_size
            and not torch.cuda.is_current_stream_capturing()
            and _hip_inner_available()
        )
        if use_prefill_hip_inner:
            torch.ops._rocm_C.gfx906_attnd_decode_inner(
                segm_output,
                segm_max,
                segm_expsum,
                q,
                k,
                v,
                block_table,
                seqused_k,
                cu_seqlens_q,
                softmax_scale,
                num_segments,
                True,
                # Compile-time trip-count hint (buckets inside the op).
                # S113 WP-2: pinned only when the hint follows the runtime
                # seq_len; under graph capture it must stay dynamic.
                0
                if torch.cuda.is_current_stream_capturing()
                else (max_seqlen_k + num_segments * 16 - 1)
                // (num_segments * 16),
                k_descale,
                v_descale,
                segm_output.shape[2],
            )
            reduce_segments[(q.shape[0], num_query_heads)](
                output_ptr=out,
                segm_output_ptr=segm_output,
                segm_max_ptr=segm_max,
                segm_expsum_ptr=segm_expsum,
                seq_lens_ptr=seqused_k,
                num_seqs=num_seqs,
                num_query_heads=num_query_heads,
                out_scale_inv=1 / output_scale if output_scale is not None else 1.0,
                output_stride_0=out.stride(0),
                output_stride_1=out.stride(1),
                block_table_stride=block_table.stride(0),
                TILE_SIZE=TILE_SIZE_PREFILL,
                HEAD_SIZE=head_size,
                HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
                query_start_len_ptr=cu_seqlens_q,
                BLOCK_Q=BLOCK_Q,
                NUM_SEGMENTS_PER_SEQ=num_segments,
                SEG_STRIDE=segm_output.shape[2],
                SEG_ARANGE=triton.next_power_of_2(segm_output.shape[2]),
                USE_FP8=output_scale is not None,
            )
            return
        if _prefill_hip_inner_env():
            # The env asked for the HIP kernel but the gate refused it. Layout
            # misses are never intended, so surface them once instead of
            # silently paying the ~2x Triton kernel (H1, S62). S106: report
            # against the sibling gate that could have run here.
            _mismatch = _hip_inner_layout_mismatch(
                q, k, v, num_kv_heads, head_size, segm_output,
                block_table, seqused_k, cu_seqlens_q,
                kvint8=use_per_token_head_scales,
            )
            if _mismatch is not None:
                logger.info_once(
                    "gfx906 prefill HIP inner loop skipped: layout condition "
                    f"'{_mismatch}' does not hold; falling back to the Triton "
                    "3D kernel."
                )
        _launch_split_kv(
            segm_output,
            segm_max,
            segm_expsum,
            num_segments,
            TILE_SIZE_PREFILL,
            GFX906_PREFILL_3D_WARPS,
            GFX906_PREFILL_3D_STAGES,
        )
        return

    # Launch the 2D kernel if
    # 1. No intermediate tiled softmax buffers for the 3D kernel have been allocated, or
    # 2. The batch includes at least one prefill request, or
    # 3. The number of sequences exceeds the configured threshold, or
    # 4. Batch invariance is enabled
    # A small-query-length verify pass is decode-shaped (see small_q_decode), so
    # it is deliberately not treated as "a prefill request" here.
    if (
        seq_threshold_3D is None
        or num_par_softmax_segments is None
        or softmax_segm_output is None
        or softmax_segm_max is None
        or softmax_segm_expsum is None
        or (max_seqlen_q > 1 and not small_q_decode)
        or num_seqs > seq_threshold_3D
        # The segment buffers hold softmax_segm_output.shape[0] token rows
        # and the 3D/reduce kernels index them by token; a step with more
        # tokens than rows would write past them (VMFault). Route those to
        # the 2D kernel instead.
        or q.shape[0] > softmax_segm_output.shape[0]
        or is_batch_invariant
    ):
        kernel_unified_attention_2d[
            (
                total_num_q_blocks,
                num_kv_heads,
            )
        ](
            output_ptr=out,
            query_ptr=q,
            key_cache_ptr=k,
            value_cache_ptr=v,
            sink_ptr=sinks,
            block_tables_ptr=block_table,
            seq_lens_ptr=seqused_k,
            alibi_slopes_ptr=alibi_slopes,
            qq_bias_ptr=qq_bias,
            scale=softmax_scale,
            k_scale=k_descale,
            v_scale=v_descale,
            out_scale=1 / output_scale if output_scale is not None else 1.0,
            softcap=softcap,
            num_query_heads=num_query_heads,
            num_queries_per_kv=num_queries_per_kv,
            block_table_stride=block_table.stride(0),
            query_stride_0=q.stride(0),
            query_stride_1=q.stride(1),
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            qq_bias_stride_0=qq_bias.stride(0) if use_qq_bias else 0,
            BLOCK_SIZE=block_size,
            TILE_SIZE=TILE_SIZE_PREFILL,
            HEAD_SIZE=head_size,
            HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
            USE_ALIBI_SLOPES=use_alibi_slopes,
            USE_ALIBI_SQRT=use_alibi_sqrt,
            USE_QQ_BIAS=use_qq_bias,
            USE_SOFTCAP=(softcap > 0),
            USE_SINKS=(sinks is not None),
            USE_MM_PREFIX=use_mm_prefix,
            MAX_MM_RANGES=max_mm_ranges,
            mm_prefix_range_ptr=mm_prefix_range,
            SLIDING_WINDOW=(1 + window_size[0]),
            CAUSAL=causal,
            stride_k_cache_0=k.stride(0),
            stride_k_cache_1=k.stride(1),
            stride_k_cache_2=k.stride(2),
            stride_k_cache_3=k.stride(3),
            stride_v_cache_0=v.stride(0),
            stride_v_cache_1=v.stride(1),
            stride_v_cache_2=v.stride(2),
            stride_v_cache_3=v.stride(3),
            **_per_token_head_kwargs(k_scale_cache, v_scale_cache),
            query_start_len_ptr=cu_seqlens_q,
            BLOCK_Q=BLOCK_Q,
            num_seqs=num_seqs,
            BLOCK_M=BLOCK_M,
            USE_FP8=output_scale is not None,
            **(
                # tuned prefill shapes run 4 warps; everything else (incl. the
                # decode fallback through the 2D kernel) keeps 2 warps
                (
                    {
                        "num_warps": GFX906_PREFILL_WARPS,
                        "num_stages": GFX906_PREFILL_STAGES,
                    }
                    if prefill_block_m
                    else {"num_warps": 2, "num_stages": 1}
                )
                if gfx906_sched
                else {}
            ),
        )
    else:
        # gfx906: scale split-KV parallelism with the decode batch shape and
        # context length instead of the fixed default, bounded by the segment
        # buffers allocated by the backend.
        num_segments = num_par_softmax_segments
        if gfx906_sched and softmax_segm_output is not None:
            num_segments = min(
                _decode_num_segments(
                    max_seqlen_k,
                    total_num_q_blocks,
                    num_kv_heads,
                    num_queries_per_kv,
                ),
                softmax_segm_output.shape[2],
            )
        qtiles = (max_seqlen_q + BLOCK_Q - 1) // BLOCK_Q
        use_mq2 = (
            GFX906_DECODE_MERGE_QTILES
            and gfx906_sched
            and num_seqs == 1
            and causal
            and sliding_window_val == 0
            and not use_mm_prefix
            and not use_qq_bias
            and not use_alibi_slopes
            and sinks is None
            and softcap == 0
            and output_scale is None
            and k_descale is None
            and v_descale is None
            and kv_quant_mode == KVQuantMode.NONE
            and k.dtype == q.dtype
            and not is_batch_invariant
            and qtiles == 2
        )
        if use_mq2:
            kernel_unified_attention_3d_mq2[
                (1, num_kv_heads, num_segments)
            ](
                segm_output_ptr=softmax_segm_output,
                segm_max_ptr=softmax_segm_max,
                segm_expsum_ptr=softmax_segm_expsum,
                query_ptr=q,
                key_cache_ptr=k,
                value_cache_ptr=v,
                block_tables_ptr=block_table,
                seq_lens_ptr=seqused_k,
                scale=softmax_scale,
                q_len=q.shape[0],
                num_query_heads=num_query_heads,
                num_queries_per_kv=num_queries_per_kv,
                block_table_stride=block_table.stride(0),
                query_stride_0=q.stride(0),
                query_stride_1=q.stride(1),
                BLOCK_SIZE=block_size,
                TILE_SIZE=TILE_SIZE_DECODE,
                HEAD_SIZE=head_size,
                HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
                stride_k_cache_0=k.stride(0),
                stride_k_cache_1=k.stride(1),
                stride_k_cache_2=k.stride(2),
                stride_k_cache_3=k.stride(3),
                stride_v_cache_0=v.stride(0),
                stride_v_cache_1=v.stride(1),
                stride_v_cache_2=v.stride(2),
                stride_v_cache_3=v.stride(3),
                BLOCK_M=BLOCK_M,
                BLOCK_Q=BLOCK_Q,
                NUM_SEGMENTS_PER_SEQ=num_segments,
                SEG_STRIDE=softmax_segm_output.shape[2],
                **(
                    {"num_warps": _decode_num_warps(head_size, max_seqlen_k),
                     "num_stages": (
                         GFX906_DECODE_STAGES
                         if gfx906_sched and GFX906_DECODE_STAGES
                         else 1
                     )}
                    if gfx906_sched
                    else {}
                ),
            )
            reduce_segments[(q.shape[0], num_query_heads)](
                output_ptr=out,
                segm_output_ptr=softmax_segm_output,
                segm_max_ptr=softmax_segm_max,
                segm_expsum_ptr=softmax_segm_expsum,
                seq_lens_ptr=seqused_k,
                num_seqs=num_seqs,
                num_query_heads=num_query_heads,
                out_scale_inv=1 / output_scale if output_scale is not None else 1.0,
                output_stride_0=out.stride(0),
                output_stride_1=out.stride(1),
                block_table_stride=block_table.stride(0),
                TILE_SIZE=TILE_SIZE_DECODE,
                HEAD_SIZE=head_size,
                HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
                query_start_len_ptr=cu_seqlens_q,
                BLOCK_Q=BLOCK_Q,
                NUM_SEGMENTS_PER_SEQ=num_segments,
                SEG_STRIDE=softmax_segm_output.shape[2],
                SEG_ARANGE=triton.next_power_of_2(softmax_segm_output.shape[2]),
                USE_FP8=output_scale is not None,
            )
            return
        # S53-ATTN WP4: HIP inner-loop rebuild for the tuned decode shape.
        # B832 (user adjudication B of the fp8 close-out): any block_size
        # multiple of 16 (the hybrid-cache production page is 832 tokens,
        # K|V packed per token), and per-tensor KV descales are accepted --
        # the kernel folds k_descale into the softmax scale and v_descale
        # into the segment-end accumulator (exact scalars; for the fp16 KV
        # path the backend always passes 1.0-expanded views, so production
        # arithmetic is bit-identical to the descale-free form). The gate
        # list mirrors the kernel's TORCH_CHECKs; anything else falls
        # through to the Triton 3D kernel unchanged.
        # S81: decode (and MTP verify, which is decode-shaped) on the int8 KV
        # cache goes through the int8 inner loop when the layout matches.
        use_kvint8_inner = (
            _decode_hip_inner_env()
            and gfx906_sched
            and sliding_window_val == 0
            and not use_mm_prefix
            and not use_qq_bias
            and not use_alibi_slopes
            and sinks is None
            and softcap == 0
            and output_scale is None
            and BLOCK_M == 16
            and BLOCK_Q == 2
            and num_queries_per_kv == 6
            # S106: an int8_per_token_head cache reaches this dispatch as the
            # backend's (blk, slot, nkv, hs+pad) view (triton_attn.py::
            # _pth_key_value_caches transposes the cache head/slot axes), so
            # dim 2 is the head axis and stride(2) is the PAGE-sized head
            # stride -- never head_size. The old `stride(2) == head_size`
            # tests only held for the fp16 (blk, slot, nkv, hs) form and kept
            # every TP2 (nkv=2) int8 decode on the Triton 3D path. The kernel's
            # host sniff (attnd_inner_kvint8.hip `slot_dim2`) resolves this
            # same view as nkv=size(2), token_stride=stride(1),
            # head_stride=stride(2), block_size=size(1) whenever dim 1 is the
            # large (>=16, gated below) slot axis; the stride/alignment
            # conditions that make that addressing safe live in
            # _kvint8_inner_gate.
            and k.size(1) == block_size
            and v.size(1) == block_size
            and softmax_segm_output.stride(3) == 1
            and not is_batch_invariant
            and _kvint8_inner_gate(
                q, k, v, num_kv_heads, head_size, block_size, block_table,
                seqused_k, cu_seqlens_q, softmax_segm_output, num_seqs, causal,
                True,
            )
        )
        if use_kvint8_inner:
            logger.info_once(
                "gfx906 int8-KV decode inner loop enabled: head=%d, "
                "block_size=%d, segments=%d", head_size, block_size,
                num_segments)
            torch.ops._rocm_C.gfx906_attnd_decode_inner_kvint8(
                softmax_segm_output,
                softmax_segm_max,
                softmax_segm_expsum,
                q,
                k,
                v,
                k_scale_cache,
                v_scale_cache,
                block_table,
                seqused_k,
                cu_seqlens_q,
                softmax_scale,
                num_segments,
                True,
                # S113 WP-2: dynamic trip count under graph capture (see the
                # prefill-side note above).
                0
                if torch.cuda.is_current_stream_capturing()
                else (max_seqlen_k + num_segments * 16 - 1)
                // (num_segments * 16),
                softmax_segm_output.shape[2],
            )
            reduce_segments[(q.shape[0], num_query_heads)](
                output_ptr=out,
                segm_output_ptr=softmax_segm_output,
                segm_max_ptr=softmax_segm_max,
                segm_expsum_ptr=softmax_segm_expsum,
                seq_lens_ptr=seqused_k,
                num_seqs=num_seqs,
                num_query_heads=num_query_heads,
                out_scale_inv=1 / output_scale if output_scale is not None else 1.0,
                output_stride_0=out.stride(0),
                output_stride_1=out.stride(1),
                block_table_stride=block_table.stride(0),
                TILE_SIZE=TILE_SIZE_DECODE,
                HEAD_SIZE=head_size,
                HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
                query_start_len_ptr=cu_seqlens_q,
                BLOCK_Q=BLOCK_Q,
                NUM_SEGMENTS_PER_SEQ=num_segments,
                SEG_STRIDE=softmax_segm_output.shape[2],
                SEG_ARANGE=triton.next_power_of_2(softmax_segm_output.shape[2]),
                USE_FP8=output_scale is not None,
            )
            return
        use_hip_inner = (
            _decode_hip_inner_env()
            and gfx906_sched
            and num_seqs == 1
            and causal
            and sliding_window_val == 0
            and not use_mm_prefix
            and not use_qq_bias
            and not use_alibi_slopes
            and sinks is None
            and softcap == 0
            and output_scale is None
            and kv_quant_mode == KVQuantMode.NONE
            and q.dtype == torch.float16
            and k.dtype == q.dtype
            and v.dtype == q.dtype
            and head_size == 256
            and block_size >= 16
            and block_size % 16 == 0
            and BLOCK_M == 16
            and BLOCK_Q == 2
            and num_queries_per_kv == 6
            and q.stride(2) == 1
            and q.stride(1) == head_size
            and k.stride(3) == 1
            and v.stride(3) == 1
            # Single-KV-head ranks leave the head stride degenerate, and the
            # hybrid cache packs K|V per token (token stride = 2 * head).
            and (num_kv_heads == 1 or k.stride(2) == head_size)
            and (num_kv_heads == 1 or v.stride(2) == head_size)
            and k.stride(1) >= head_size
            and k.stride(1) % 8 == 0
            and v.stride(1) == k.stride(1)
            and k.stride(0) % 8 == 0
            and v.stride(0) == k.stride(0)
            and block_table.dtype == torch.int32
            and seqused_k.dtype == torch.int32
            and cu_seqlens_q.dtype == torch.int32
            # S114 WP-3: the kernel sniffs the workspace dtype and has an fp16
            # store path (S56 WP2), so the fp16 decode arm keeps the inner
            # loop instead of falling back to the Triton 3D producer.
            and softmax_segm_output.dtype in (torch.float32, torch.float16)
            and softmax_segm_output.stride(3) == 1
            and softmax_segm_output.stride(2) == head_size
            and not is_batch_invariant
            and _hip_inner_available()
        )
        if use_hip_inner:
            torch.ops._rocm_C.gfx906_attnd_decode_inner(
                softmax_segm_output,
                softmax_segm_max,
                softmax_segm_expsum,
                q,
                k,
                v,
                block_table,
                seqused_k,
                cu_seqlens_q,
                softmax_scale,
                num_segments,
                True,
                # Exp E: compile-time trip-count hint (buckets inside the op).
                # S113 WP-2: dynamic under graph capture (see prefill note).
                0
                if torch.cuda.is_current_stream_capturing()
                else (max_seqlen_k + num_segments * 16 - 1)
                // (num_segments * 16),
                k_descale,
                v_descale,
                softmax_segm_output.shape[2],
            )
            reduce_segments[(q.shape[0], num_query_heads)](
                output_ptr=out,
                segm_output_ptr=softmax_segm_output,
                segm_max_ptr=softmax_segm_max,
                segm_expsum_ptr=softmax_segm_expsum,
                seq_lens_ptr=seqused_k,
                num_seqs=num_seqs,
                num_query_heads=num_query_heads,
                out_scale_inv=1 / output_scale if output_scale is not None else 1.0,
                output_stride_0=out.stride(0),
                output_stride_1=out.stride(1),
                block_table_stride=block_table.stride(0),
                TILE_SIZE=TILE_SIZE_DECODE,
                HEAD_SIZE=head_size,
                HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
                query_start_len_ptr=cu_seqlens_q,
                BLOCK_Q=BLOCK_Q,
                NUM_SEGMENTS_PER_SEQ=num_segments,
                SEG_STRIDE=softmax_segm_output.shape[2],
                SEG_ARANGE=triton.next_power_of_2(softmax_segm_output.shape[2]),
                USE_FP8=output_scale is not None,
            )
            return
        if _decode_hip_inner_env() and gfx906_sched:
            # See the prefill-side note above (H1, S62). S106: the int8-KV
            # dispatch above owns the int8 cache view; report against the gate
            # that actually ran so the diagnostic stays meaningful.
            _mismatch = _hip_inner_layout_mismatch(
                q, k, v, num_kv_heads, head_size, softmax_segm_output,
                block_table, seqused_k, cu_seqlens_q,
                kvint8=use_per_token_head_scales,
            )
            if _mismatch is not None:
                logger.info_once(
                    "gfx906 decode HIP inner loop skipped: layout condition "
                    f"'{_mismatch}' does not hold; falling back to the Triton "
                    "3D kernel."
                )
        _launch_split_kv(
            softmax_segm_output,
            softmax_segm_max,
            softmax_segm_expsum,
            num_segments,
            TILE_SIZE_DECODE,
            _decode_num_warps(head_size, max_seqlen_k) if gfx906_sched else None,
            num_stages=(
                GFX906_DECODE_STAGES if gfx906_sched and GFX906_DECODE_STAGES else 1
            ),
            prefetch_bt=GFX906_DECODE_PREFETCH_BT and gfx906_sched,
            linear_bt=GFX906_DECODE_LINEAR_BT and gfx906_sched,
        )
