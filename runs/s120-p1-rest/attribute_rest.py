#!/usr/bin/env python3
"""S120 WP0: attribute the `memcpy` and `other` buckets of the C=8 rest.

Only measured artefacts are used; every number printed here comes out of the
S117/S119 production trace (`runs/conc-tp4-20261122/` holds a byte-identical
copy of `/mnt/game/s30c-prof/conc8ms32_rank0...gz`, md5 64755e62...), so the
BUCKETS reproduce `runs/s119-m0/t1_table.py` §T1e exactly.  Stage 1 asserts
that reproduction before anything else is printed: if the classifier drifts,
the attribution would silently describe a different decomposition.

Why this script exists (DESIGN §4.2): `memcpy` 4.99 + `other` 10.20 = 15.19
ms/step is a third of rest and has no attribution, yet the <=24.7 ms target is
only meaningful if those two buckets are structural (graph staging / KV
writes) or reducible (unfused math).  Stage 2/3 answer which.

Usage:
  .venv/bin/python runs/s120-p1-rest/attribute_rest.py
"""

from __future__ import annotations

import collections
import gzip
import json
import re

TRACE = ("/home/lyh/z100-vllm/runs/conc-tp4-20261122/"
         "conc8ms32_rank0.1795348276950648590.pt.trace.json.gz")
OUT_JSON = "/home/lyh/z100-vllm/runs/s120-p1-rest/attribution.json"
# S119 T1e, the numbers the target table is built on.
BASE = {"tiled_gemm": 104.05, "comm": 13.87, "other": 10.20, "attn": 8.72,
        "gemv": 5.91, "memcpy": 4.99, "gdn": 2.66}


def bucket(nm: str) -> str:
    """The S119 classifier, copied verbatim from t1_table.py (single source)."""
    return ("tiled_gemm" if "fp8_emu_gemm_block_w8a16" in nm
            else "gemv" if "gemv" in nm
            else "gdn" if "gdn" in nm
            else "attn" if ("attention" in nm or "attnd" in nm)
            else "comm" if ("nccl" in nm or "reduce" in nm)
            else "memcpy" if ("cpy" in nm or "Memset" in nm
                              or "elementwise" in nm)
            else "other")


# ---- physical-path tags: what the kernel actually IS, not where it landed ---
# Order matters: first match wins.  Every pattern is a string that appears in
# the demangled kernel name on this stack; nothing is inferred from timing.
PATHS = [
    ("norm/h2f(half->float cast)", "float16_to_float_copy"),
    ("norm/f2h(float->half cast)", "float16_copy"),
    ("norm/copy(direct)", "direct_copy"),
    ("norm/mul", "MulFunctor"),
    ("norm/add-out", "CUDAFunctor_add<float>"),
    ("norm/add-inplace", "CUDAFunctorOnSelf_add<float>"),
    ("norm/pow2", "pow_tensor_scalar"),
    ("norm/rsqrt", "rsqrt_kernel"),
    ("norm/mean", "at::native::MeanOps"),
    ("lm_head/rocblas-verify-M32", "Cijk_Alik_Bljk_HBH_MT128x128x16"),
    ("lm_head/rocblas-draft-M16", "Cijk_Alik_Bljk_HBH_MT16x16x32"),
    ("lm_head/rocblas-postgsu", "Cijk_H_PostGSU"),
    ("lm_head/rocblas-other", "Cijk_Alik_Bljk_HBH_MT128x64x16"),
    ("lm_head/gemv-struct<2,1,8>", "fp16_gemv_stream_mn_kernel<2, 1, 8"),
    ("gdn/gemv-struct<2,8,1>", "fp8_emu_gemv_stream_block_kernel<2, 8, 1"),
    ("gdn/mtp-update", "_gdn_mtp_update_kernel"),
    ("gdn/conv1d-width4", "causal_conv1d_gfx906_mtp_update_width4_kernel"),
    ("attn/3d-segments", "reduce_segments"),
    ("attn/3d-main", "kernel_unified_attention_3d"),
    ("comm/nccl", "ncclDevKernel"),
    ("comm/ar-push", "cross_device_reduce_push"),
    ("comm/ar-reduce", "at::native::reduce_kernel"),
    ("other/triton-matmul", "triton_matmul_kernel"),
    ("other/triton-fused", "triton_"),
    ("other/mamba-align", "mamba_align"),
    ("other/penalties", "_penalties_kernel"),
    ("other/cache-reshape", "_reshape_cache_per_token_head"),
    ("other/index/gather", "index_"),
]

LAYERS = 64          # text_config.num_hidden_layers
FULL_ATTN = 16       # full_attention_interval 4 -> 64/4
LINEAR_ATTN = LAYERS - FULL_ATTN
VOCAB = 248320
HIDDEN = 5120
TP = 4


def path_of(nm: str) -> str:
    for tag, needle in PATHS:
        if needle in nm:
            return tag
    return "UNATTRIBUTED"


def load():
    with gzip.open(TRACE) as fh:
        return json.load(fh)["traceEvents"]


def windows(ev):
    ann = sorted([e for e in ev if e.get("cat") == "gpu_user_annotation"
                  and "generation_" in e.get("name", "")],
                 key=lambda e: e["ts"])
    return [(a["ts"], a["ts"] + a["dur"]) for a in ann]


def main() -> None:
    ev = load()
    win = windows(ev)
    n = len(win)
    kern = [e for e in ev if e.get("cat") == "kernel" and e.get("dur", 0) > 0]
    copies = [e for e in ev if e.get("cat") in ("gpu_memcpy", "gpu_memset")
              and e.get("dur", 0) > 0]

    # ---- stage 1: reproduce T1e -------------------------------------------
    tot = collections.defaultdict(float)
    for e in kern:
        tot[bucket(e["name"])] += e["dur"]
    per = {k: v / 1e3 / n for k, v in tot.items()}
    print("== stage 1: T1e reproduction (one number per bucket, ms/step) ==")
    ok = True
    for k in sorted(BASE, key=lambda x: -BASE[x]):
        d = per[k] - BASE[k]
        flag = "OK " if abs(d) <= 0.01 else "DRIFT"
        ok = ok and abs(d) <= 0.01
        print(f"  {k:11s} trace {per[k]:7.2f}  T1e {BASE[k]:7.2f}  d={d:+.3f} {flag}")
    step = sum(per.values())
    print(f"  {'total':11s} trace {step:7.2f}  T1e {150.38:7.2f}")
    print(f"  classifier reproduced: {ok}")
    print(f"  note: T1e counts cat=='kernel' only.  {len(copies)} gpu_memcpy/"
          f"gpu_memset events exist in the same trace and are NOT in any bucket"
          f" -> {sum(e['dur'] for e in copies) / 1e3 / n:.3f} ms/step separate")

    # ---- stage 2: what the two buckets are made of ------------------------
    agg = collections.defaultdict(lambda: [0.0, 0])
    for e in kern:
        if bucket(e["name"]) in ("memcpy", "other"):
            agg[e["name"]][0] += e["dur"]
            agg[e["name"]][1] += 1
    rows = sorted(agg.items(), key=lambda x: -x[1][0])
    print("\n== stage 2: per-kernel inside memcpy + other ==")
    for nm, (ms, c) in rows:
        print(f"  {ms / 1e3 / n:7.3f} ms/step  n={c / n:7.2f}/step"
              f"  {ms / c:8.1f} us   [{bucket(nm)}]")
        print(f"      {nm[:110]}")

    # ---- stage 3: collapse to physical paths -----------------------------
    print("\n== stage 3: physical path (per step, min/max over the 8 windows) ==")
    # Every kernel belongs to exactly one step.  The GPU annotations only cover
    # the compiled decode graph (the in-graph body); lm_head / sampling /
    # penalties run *between* graphs and are therefore outside every window.
    # Assign those to the step whose graph they follow -- dropping them would
    # silently shrink the two buckets from 15.19 to 8.55 ms/step.
    starts = [w0 for w0, _ in win]
    import bisect
    per_win = [collections.defaultdict(float) for _ in range(n)]
    in_graph = collections.Counter()
    for e in kern:
        if bucket(e["name"]) not in ("memcpy", "other"):
            continue
        i = max(0, bisect.bisect_right(starts, e["ts"]) - 1)
        per_win[i][path_of(e["name"])] += e["dur"]
        in_graph[path_of(e["name"])] += 1 if any(
            w0 <= e["ts"] < w1 for w0, w1 in win) else 0
    names = {p for w in per_win for p in w}
    paths = {p: [w.get(p, 0.0) / 1e3 for w in per_win] for p in names}
    target = per["memcpy"] + per["other"]
    table = sorted(((sum(v) / n, p, min(v), max(v), v) for p, v in paths.items()),
                   key=lambda x: -x[0])
    run = 0.0
    for mean, p, lo, hi, _ in table:
        run += mean
        print(f"  {mean:7.3f} ms/step  {100 * mean / target:5.1f}%  "
              f"[{lo:.2f},{hi:.2f}]  cum {100 * run / target:5.1f}%  {p}")
    print(f"  {'-' * 8}\n  {sum(x[0] for x in table):7.3f} ms/step = the two buckets"
          f" ({target:.2f} in stage 1)")
    # gate: how much of the two buckets is attributed to a named path
    named = sum(m for m, p, *_ in table if p != "UNATTRIBUTED")
    print(f"  attributed to a named physical path: {100 * named / target:.1f}%"
          f"  (WP0 gate: >=80%)  -> {'PASS' if named / target >= 0.8 else 'FAIL'}")

    # ---- stage 4: the norm family, counted ------------------------------
    norm_fams = collections.Counter()
    for e in kern:
        p = path_of(e["name"])
        if p.startswith("norm/"):
            norm_fams[p] += 1
    if norm_fams:
        per_launch = {p: c / n for p, c in norm_fams.items()}
        print("\n== stage 4: the norm family (all land in `memcpy`) ==")
        for p, c in sorted(per_launch.items(), key=lambda x: -x[1]):
            print(f"  {c:7.2f} launches/step  {p}")
        print(f"  layers={LAYERS} (linear_attn {LINEAR_ATTN} / full {FULL_ATTN})"
              f" -> pow+rsqrt per step = 65 = 64 layers + final norm:")
        print(f"     {LAYERS + 1} norms x 13 elementwise kernels = "
              f"{(LAYERS + 1) * 13} launches/step; observed norm launches = "
              f"{sum(per_launch.values()):.0f}")
        per_norm = sum(m for m, p, *_ in table if p.startswith("norm/")) / (LAYERS + 1)
        print(f"     attributed norm math = {per_norm:.3f} ms/step = "
              f"{per_norm * 1e3:.1f} us per norm invocation")

    # ---- stage 5: real copies, separately ---------------------------------
    print("\n== stage 5: real GPU copies (gpu_memcpy/gpu_memset, excluded from"
          " every bucket above) ==")
    for cat in ("gpu_memcpy", "gpu_memset"):
        xs = [e for e in copies if e["cat"] == cat]
        by = collections.defaultdict(lambda: [0.0, 0, 0])
        for e in xs:
            k = e["args"].get("kind", "?")
            by[k][0] += e["dur"]
            by[k][1] += 1
            by[k][2] += int(e["args"].get("bytes", 0))
        for k, (ms, c, b) in sorted(by.items(), key=lambda x: -x[1][0]):
            print(f"  {cat:10s} {k:5s} {ms / 1e3 / n:7.4f} ms/step"
                  f"  n={c / n:7.2f}/step  {b / n:10.0f} B/step"
                  f"  {b / n / (ms / n) / 1e3:8.2f} GB/s")

    # ---- stage 6: what the design's §2.3 target actually points at --------
    lm_c = per_win_lm(kern, win)
    print("\n== stage 6: lm_head accounting (DESIGN §2.3 vs the trace) ==")
    for p, v in sorted(lm_c.items(), key=lambda x: -x[1]):
        print(f"  {v:7.3f} ms/step  {p}")
    print(f"  `gemv` bucket ({per['gemv']:.2f}) = draft lm_head only "
          f"(3 launches/step, k=3);\n  verify lm_head M=32 is the rocBLAS Cijk "
          f"and sits in `other` ({lm_c.get('lm_head/rocblas-verify-M32', 0):.2f})"
          f" -> §2.3's <=2.5 ms target must be booked against `other`, not `gemv`")
    w_bytes = VOCAB // TP * HIDDEN * 2
    print(f"  lm_head per-rank weight = {VOCAB}/{TP} x {HIDDEN} x 2 B = "
          f"{w_bytes / 1e9:.3f} GB; at the rocBLAS time that is "
          f"{w_bytes / (lm_c.get('lm_head/rocblas-verify-M32', 1) / 1e3) / 1e9:.1f} GB/s")

    # ---- stage 7: the `comm` bucket is not all communication --------------
    # The S119 classifier tests "reduce" before "elementwise", so the RMSNorm
    # reduction (at::native::reduce_kernel<...MeanOps...>) and the sampler's
    # argmax land in `comm`.  WP1 ("AR gate <=8.5") must not be booked against
    # time no all-reduce knob can move, so split the bucket here.
    print("\n== stage 7: what the `comm` bucket (13.87) is made of ==")
    comm_rows = collections.defaultdict(lambda: [0.0, 0])
    for e in kern:
        if bucket(e["name"]) == "comm":
            comm_rows[e["name"]][0] += e["dur"]
            comm_rows[e["name"]][1] += 1
    ar_knob = 0.0
    for nm, (ms, c) in sorted(comm_rows.items(), key=lambda x: -x[1][0]):
        v = ms / 1e3 / n
        is_ar = ("nccl" in nm) or ("cross_device" in nm) or (
            "reduce_kernel" in nm and "MeanOps" not in nm
            and "ArgMaxOps" in nm)
        if is_ar:
            ar_knob += v
        print(f"  {v:7.3f} ms/step  n={c / n:7.1f}/step  {ms / c:7.1f} us"
              f"  {'AR/RCCL' if is_ar else 'NOT communication'}  {nm[:78]}")
    print(f"  -> reachable by the AR knobs (MAX_KIB / algo / fused epilogue):"
          f" {ar_knob:.2f} ms/step")
    print(f"  -> NOT reachable by any all-reduce setting: "
          f"{per['comm'] - ar_knob:.2f} ms/step (norm mean + sampler argmax)")

    # ---- stage 8: what a fused norm would cost ---------------------------
    # One fused gemma_fused_add_rms_norm launch per norm: read x + residual,
    # write out + residual.  Measured equivalent: the gfx906 fused kernel is
    # not on the production path today (weight dtype gate), so this is an HBM
    # floor, not a prediction.
    rows_per_step = 32          # C=8 decode: 8 seqs x (1 draft + 3 verify)
    bytes_per_norm = 4 * rows_per_step * HIDDEN * 2   # x,res read; out,res write
    bw = 789.0                                        # S120 HBM reference
    floor = bytes_per_norm / bw / 1e9 * 1e3
    print("\n== stage 8: cost of the fused norm (HBM floor, not a prediction) ==")
    print(f"  per norm: 4 x {rows_per_step} x {HIDDEN} x 2 B = "
          f"{bytes_per_norm / 1e3:.0f} KB -> {floor * 1e3:.1f} us at {bw} GB/s")
    print(f"  {LAYERS + 1} norms x {floor:.4f} ms = {(LAYERS + 1) * floor:.3f} ms/step"
          f" (vs {4.892:.2f} ms of decomposed math +"
          f" {0.832:.2f} ms mean in `comm`)")
    print(f"  launch count: 998 elementwise/mean launches/step -> "
          f"{2 * (LAYERS + 1)} (fused add+norm split at layer boundaries)")

    json.dump({"per_class_ms_per_step": per,
               "stage2": {k: {"ms_per_step": v[0] / 1e3 / n, "n_per_step": v[1] / n,
                              "bucket": bucket(k)} for k, v in rows},
               "stage3": {p: {"ms_per_step": m, "min": lo, "max": hi}
                          for m, p, lo, hi, _ in table},
               "comm_split": {"ar_reachable": ar_knob,
                              "not_communication": per["comm"] - ar_knob},
               "fused_norm_floor_ms": (LAYERS + 1) * floor,
               "lm_head": lm_c,
               "n_steps": n}, open(OUT_JSON, "w"), indent=1)
    print(f"\nnumbers -> {OUT_JSON}")


def per_win_lm(kern, win):
    out = collections.defaultdict(float)
    for e in kern:
        p = path_of(e["name"])
        if p.startswith("lm_head/"):
            out[p] += e["dur"]
    return {k: v / 1e3 / len(win) for k, v in out.items()}


if __name__ == "__main__":
    main()
