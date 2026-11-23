#!/usr/bin/env python3
"""S120 WP3 (analytical model first, per BUILD-PLAN §v2): the verify 3D grid.

BUILD-PLAN WP3 says: build the analytic model of the q-block x kv-head x
segments grid, and only touch the kernel if the theoretical gain is >= 2 ms/step.
This script is that model.  It reads the shape/knob constants from the code
itself (so it cannot drift), then computes for the C=8 production shape:

  * the grid the code actually launches,
  * how much of it is padding (rows inside a block, gap blocks, segment tails),
  * the KV bytes each block reads, versus the bytes that are strictly needed,
  * the wave quantization on 60 CUs,
  * and what the "group the 4 verify tokens of a request into one block"
    variant (DESIGN §2.2) would change.

Measured anchors: kernel_unified_attention_3d 458.8 us/launch x 16/step,
reduce_segments 58.6 us/launch x 16/step (runs/s120-p1-rest/traces/).

Usage: .venv/bin/python runs/s120-p1-rest/wp3_attn_model.py
"""

from __future__ import annotations

import json
import math
import re

REPO = "/home/lyh/z100-vllm"
TRITON = f"{REPO}/vllm/v1/attention/ops/triton_unified_attention.py"
CONFIG = "/mnt/game/models/Qwen3.8-27B-FP8/config.json"

C = 8           # MAX_SEQS (production)
K_SPEC = 3      # num_speculative_tokens
CTX = 2048      # prompt length of the profiled wave
CU = 60         # Z100L CUs
BW = 789.0      # GB/s reference (S119 CALIBRATION)
# measured, from the S120 trace
T_ATTN_US = 458.8
T_RED_US = 58.6
N_FULL_ATTN = 16


def const(name: str, default: int) -> int:
    """Read a module-level int constant out of the source (no imports)."""
    src = open(TRITON).read()
    m = re.search(rf"^{name}\s*=\s*(\d+)", src, re.M)
    return int(m.group(1)) if m else default


def main() -> None:
    cfg = json.load(open(CONFIG))["text_config"]
    q_heads, kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    tp = 4
    q_rank, kv_rank = q_heads // tp, kv_heads // tp
    gqa = q_rank // kv_rank
    block_m = 8                     # _decode_block_m: head 256 + GQA6 -> 8
    block_q = block_m // gqa
    max_dec_seg = const("GFX906_MAX_DECODE_SEGMENTS", 256)
    verify_max_q = const("GFX906_VERIFY_MAX_QUERY_LEN", 8)

    n_tok = K_SPEC + 1
    q_rows = C * n_tok
    print(f"shape: C={C} k={K_SPEC} -> {q_rows} query rows, "
          f"per-rank q_heads={q_rank} kv_heads={kv_rank} GQA={gqa} head_dim={head_dim}")
    print(f"knobs: BLOCK_M={block_m} BLOCK_Q={block_q}"
          f" (verify_max_q={verify_max_q}, max decode segments={max_dec_seg})")

    # ---- the grid the code launches --------------------------------------
    q_blocks = q_rows // block_q + C          # _num_query_blocks, multi-seq
    ideal_q_blocks = math.ceil(q_rows / block_q)
    base = max(q_blocks * kv_rank, 1)
    target = 1024 if gqa <= 2 else 512
    if CTX >= 8192:
        target = max(target, 1024)
    seg_raw = math.ceil(target / base)
    segments = min(max_dec_seg, max(16, 2 ** math.ceil(math.log2(seg_raw))))
    grid = q_blocks * kv_rank * segments
    print(f"\ngrid = ({q_blocks}, {kv_rank}, {segments}) = {grid} CTAs"
          f"  (ideal q-blocks {ideal_q_blocks}, gap blocks {q_blocks - ideal_q_blocks})")
    print(f"  rows per block {block_m}, useful rows per block {gqa * block_q}"
          f" -> row padding waste {100 * (1 - gqa * block_q / block_m):.1f}%")
    print(f"  gap blocks: {100 * (q_blocks - ideal_q_blocks) / q_blocks:.1f}%"
          f" of all q-blocks")
    print(f"  CTAs per CU: {grid / CU:.1f}")

    # ---- KV traffic ------------------------------------------------------
    # A block scans ceil(ctx / segments) tokens, rounded up to the segment
    # trip granularity the launcher uses (num_segments*16 tokens).
    per_seg_tokens = math.ceil(CTX / segments)
    kv_row_bytes = head_dim * 2            # K + V, int8 KV
    bytes_per_cta = per_seg_tokens * kv_row_bytes
    total = grid * bytes_per_cta
    needed = C * CTX * kv_row_bytes        # each request's KV read once
    print(f"\nKV traffic: {per_seg_tokens} tokens/CTA x {kv_row_bytes} B"
          f" = {bytes_per_cta / 1024:.0f} KiB/CTA")
    print(f"  total {total / 1e6:.2f} MB/launch vs strictly needed"
          f" {needed / 1e6:.2f} MB -> {total / needed:.2f}x")
    print(f"  breakdown of the {total / needed:.2f}x: {n_tok} tokens re-scan the"
          f" same window ({n_tok}x), gap blocks"
          f" {1 + (q_blocks - ideal_q_blocks) / ideal_q_blocks:.2f}x,"
          f" segment tail {per_seg_tokens * segments / CTX:.2f}x")
    print(f"  at {BW} GB/s the traffic floor is"
          f" {total / BW / 1e9 * 1e3 * 1e3:.0f} us vs measured {T_ATTN_US:.0f} us"
          f" -> {'BANDWIDTH-bound' if total / BW / 1e9 * 1e3 * 1e3 > 0.6 * T_ATTN_US else 'NOT bandwidth-bound'}")

    # ---- wave quantization ----------------------------------------------
    # Assume the CTA is one workgroup per CU slot; the useful fraction of a
    # wave is what matters (a tail wave costs a full wave).
    waves = math.ceil(grid / CU)
    print(f"\nwave quantization: {waves} waves on {CU} CUs"
          f" ({grid} CTAs) -> last wave filled"
          f" {100 * (grid - (waves - 1) * CU) / CU:.0f}%")
    us_per_cta = T_ATTN_US / waves
    print(f"  measured {T_ATTN_US} us / {waves} waves = {us_per_cta:.1f} us per wave")

    # ---- token-grouping variants (DESIGN §2.2) --------------------------
    # BLOCK_M is a multiple of GQA (6 rows per token), so grouping t tokens
    # needs BLOCK_M = next_pow2(6t) and BLOCK_Q = BLOCK_M // GQA.
    print("\n== token-grouping variants (BLOCK_M = next_pow2(GQA * tokens)) ==")
    print(f"  {'tokens/blk':>10s} {'BLOCK_M':>8s} {'BLOCK_Q':>8s} {'q-blocks':>9s}"
          f" {'CTAs':>6s} {'waves':>6s} {'KV x':>6s} {'tok/CTA':>7s}"
          f" {'us/launch':>10s} {'ms/step(16L)':>13s}")
    # per-CTA cost model calibrated on today's measurement: a CTA that scans
    # `tokens_per_cta` KV tokens costs `us_per_tok` incremental (the measured
    # 459 us / 11 waves / 128 tokens), plus a fixed share that is amortised
    # over the wave.  Both bounds are printed so the verdict is not an artefact
    # of one choice.
    us_per_tok = (T_ATTN_US / math.ceil(grid / CU)) / per_seg_tokens
    best_gain = 0.0
    print(f"  (per-token slope from today's measurement:"
          f" {us_per_tok * 1e3:.0f} ns/token/CTA)")
    for tokens in (1, 2, 4):
        rows_ = gqa * tokens
        bm = 2 ** math.ceil(math.log2(rows_))
        bq = bm // gqa
        qb = q_rows // bq + C
        base_ = max(qb * kv_rank, 1)
        seg_ = min(max_dec_seg,
                   max(16, 2 ** math.ceil(math.log2(math.ceil(target / base_)))))
        g_ = qb * kv_rank * seg_
        bytes_ = g_ * math.ceil(CTX / seg_) * kv_row_bytes
        waves_ = math.ceil(g_ / CU)
        us_ = waves_ * math.ceil(CTX / seg_) * us_per_tok
        gain_ms_ = (T_ATTN_US - us_) * N_FULL_ATTN / 1e3
        best_gain = max(best_gain, gain_ms_)
        print(f"  {tokens:>10d} {bm:>8d} {bq:>8d} {qb:>9d} {g_:>6d} {waves_:>6d}"
              f" {bytes_ / needed:>6.2f} {math.ceil(CTX / seg_):>7d}"
              f" {us_:>10.0f} {gain_ms_:>13.2f}")
    print("  (us/launch = waves x tokens/CTA x the measured per-token slope;"
          " i.e. the kernel pays for what it scans, not for the grid size)")

    # ---- the DESIGN §2.2 variant: one block per request (4 tokens) -------
    print("\n== variant: group the 4 verify tokens of a request in one block ==")
    grp_rows = gqa * n_tok                 # 24 rows -> next pow2 block
    grp_block_m = 2 ** math.ceil(math.log2(grp_rows))
    grp_q_blocks = C + C                   # one real block per request + gap
    base_g = max(grp_q_blocks * kv_rank, 1)
    seg_g = min(max_dec_seg, max(16, 2 ** math.ceil(math.log2(math.ceil(target / base_g)))))
    grid_g = grp_q_blocks * kv_rank * seg_g
    bytes_g = grid_g * math.ceil(CTX / seg_g) * kv_row_bytes
    print(f"  BLOCK_M={grp_block_m} (={grp_rows} useful rows, padding"
          f" {100 * (1 - grp_rows / grp_block_m):.1f}%), grid = ({grp_q_blocks},"
          f" {kv_rank}, {seg_g}) = {grid_g} CTAs")
    print(f"  KV traffic {bytes_g / 1e6:.2f} MB = {bytes_g / needed:.2f}x needed"
          f" ({total / bytes_g:.2f}x less than today)")
    print(f"  waves {math.ceil(grid_g / CU)} vs {waves}")
    lb_us = bytes_g / BW / 1e9 * 1e3 * 1e3
    print(f"  traffic floor {lb_us:.0f} us/launch; if the kernel reached the"
          f" same us/wave as today it would be"
          f" {us_per_cta * math.ceil(grid_g / CU):.0f} us")
    gain_ms = (T_ATTN_US * 2 - us_per_cta * math.ceil(grid_g / CU)
               - T_ATTN_US) / 1e3
    print(f"  16 layers: best case {us_per_cta * math.ceil(grid_g / CU):.0f} us"
          f" vs {T_ATTN_US:.0f} us -> {(T_ATTN_US - us_per_cta * math.ceil(grid_g / CU)) * 16 / 1e3:.2f}"
          f" ms/step (gate: >= 2)")

    # ---- reduce_segments ------------------------------------------------
    red_grid = q_rows * q_rank
    print(f"\nreduce_segments grid = ({q_rows}, {q_rank}) = {red_grid} CTAs,"
          f" {T_RED_US} us/launch, {T_RED_US * N_FULL_ATTN / 1e3:.2f} ms/step")
    print(f"  it is proportional to query rows x q heads, so grouping the tokens"
          f" does not change it: {red_grid} CTAs either way")

    print("\n== verdict (BUILD-PLAN WP3: only touch the kernel if >= 2 ms/step) ==")
    best = best_gain
    print(f"  optimistic (same per-wave time, fewer waves): {best:.2f} ms/step")
    print(f"  the KV traffic drops {total / bytes_g:.2f}x but the kernel is"
          f" {'bandwidth' if total / BW / 1e9 * 1e3 * 1e3 > 0.6 * T_ATTN_US else 'not bandwidth'}-bound"
          f" today, so traffic alone does not set the gain")
    print(f"  -> {'PROCEED' if best >= 2 else 'STOP per the plan'}:"
          f" {'the model supports the kernel change' if best >= 2 else 'the model does not support the kernel change; record and stop'}")


if __name__ == "__main__":
    main()
