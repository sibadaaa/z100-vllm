"""S126 WP0+WP1 verdict: bucket the trace's tiled launches to shapes, weight them
by real layer counts, and apply the design's kill line.

Two independent censuses are printed so they can be checked against each other:

* ``window``  -- S125's method: the annotated (draft) window and the gap that
  follows it (verify), attributed per step.  It drops launches that fall just
  outside an annotation, so it under-counts (94.1 vs 104.1 ms/step).
* ``wholetrace`` -- every tiled launch in the trace divided by the number of
  engine steps.  No boundary loss; this is the number the verdict uses.

The bucket -> shape map is corroborated by *counts*: a per-step bucket count
must equal the layer count that owns it (64 MLP gate_up, 64 down_proj, 48 GDN
fused in_proj_qkvz, 64 row-parallel out_proj, 16 full-attention qkv).

Usage:
    .venv/bin/python docs/perf/data/s126/wp1_verdict.py
"""

from __future__ import annotations

import collections
import glob
import gzip
import json
import re

TRACE = sorted(glob.glob(
    "runs/conc-tp4-20261122/conc8ms32_rank0.*.pt.trace.json.gz"))[0]
TILED = "fp8_emu_gemm_block_w8a16_kernel"
# trace bucket (us, rounded to 25) -> (shape label, owning layers/step, N, K)
# The 275/300 pair is a genuine ambiguity: the measured auto times are 297 us
# (fused qkv, 3584x5120) and 307 us (down, 5120x4352), i.e. 10 us apart on
# 25 us bins, so a few launches per step cross the boundary (counts land at
# 12-16 and 64-69).  Both keep auto, so the verdict is insensitive -- the counts
# are only corroboration, never weights.
BUCKETS = {
    825: ("gate_up", 64, 8704, 5120),
    300: ("down_mlp", 64, 5120, 4352),
    350: ("gdn_qkvz", 48, 4096, 5120),
    100: ("out_proj", 64, 5120, 1536),
    275: ("qkv_fused", 16, 3584, 5120),
}
# M=32 auto (us) and cfg1 (BK32), from the interleaved A/B on 9 rounds
# (docs/perf/data/s126/wp1_gateup_ab.txt).  The single-pass matrix
# (wp1_matrix.txt) gives 823.0/616.3 = 1.335x for gate_up -- identical; the
# two/three-pass numbers (829.5/627.4 = 1.322x) are the one that drifted, which
# is why the decisive cell is measured interleaved.
AUTO_US = {"gate_up": 823.2, "down_mlp": 307.1, "gdn_qkvz": 361.9,
           "out_proj": 113.4, "qkv_fused": 297.2}
CFG1_US = {"gate_up": 616.6, "down_mlp": 307.1, "gdn_qkvz": 362.0,
           "out_proj": 113.4, "qkv_fused": 295.9}
GATE = 1.20      # per-shape gate from the design §4
KILL = 1.15      # weighted face gate from the design §6


def main() -> None:
    with gzip.open(TRACE) as f:
        d = json.load(f)
    ev = d["traceEvents"] if isinstance(d, dict) else d
    kern = sorted((e for e in ev if e.get("cat") == "kernel"),
                  key=lambda e: e["ts"])
    wins = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev
                  if e.get("cat") == "user_annotation"
                  and e.get("name", "").startswith("execute_context"))
    steps = []
    for i, (a, b) in enumerate(wins):
        end = wins[i + 1][0] if i + 1 < len(wins) else (
            kern[-1]["ts"] + kern[-1]["dur"])
        steps.append((a, b, end))
    n = len(steps)

    def bucket(dur: float) -> int:
        b = int(dur // 25 * 25)
        return b if b in BUCKETS else min(BUCKETS, key=lambda k: abs(k - dur))

    # --- window census (S125 method) -------------------------------------
    win = {}
    for tag, lo_i, hi_i in (("draft", 0, 1), ("verify", 1, 2)):
        us = collections.Counter()
        for a, b, end in steps:
            lo, hi = (a, b) if lo_i == 0 else (b, end)
            for e in kern:
                if lo <= e["ts"] < hi and TILED in e["name"]:
                    us[BUCKETS[bucket(e["dur"])][0]] += e["dur"]
        win[tag] = {k: v / 1e3 / n for k, v in us.items()}
        print(f"[window:{tag:6s}] " +
              "  ".join(f"{k}={v:6.2f}" for k, v in sorted(win[tag].items())) +
              f"   total={sum(win[tag].values()):6.2f} ms/step")

    # --- whole-trace census ----------------------------------------------
    us = collections.Counter()
    cnt = collections.Counter()
    for e in kern:
        if TILED in e["name"]:
            lab = BUCKETS[bucket(e["dur"])][0]
            us[lab] += e["dur"]
            cnt[lab] += 1
    whole = {k: v / 1e3 / n for k, v in us.items()}
    print(f"\n[whole {n} steps]")
    face = 0.0
    for lab, v in sorted(whole.items(), key=lambda kv: -kv[1]):
        layers = BUCKETS[[k for k in BUCKETS if BUCKETS[k][0] == lab][0]][1]
        per_step = cnt[lab] / n
        print(f"  {lab:9s} {per_step:7.2f} launches/step "
              f"(expect {layers:3d})  {v:6.2f} ms/step "
              f"({100 * v / sum(whole.values()):4.1f}%)")
        face += v
    print(f"  face total = {face:.2f} ms/step   "
          f"(window method said {sum(win['draft'].values()) + sum(win['verify'].values()):.2f})")

    # --- routed face (per-shape gate >= 1.20x) ---------------------------
    print("\n[routing: only shapes with a >=1.20x measured gain change tile]")
    routed = 0.0
    saved = 0.0
    for lab, v in whole.items():
        gain = AUTO_US[lab] / CFG1_US[lab]
        if gain >= GATE:
            routed += v / gain
            saved += v - v / gain
            print(f"  {lab:9s} cfg1 {gain:.3f}x  {v:6.2f} -> {v / gain:6.2f} "
                  f"ms/step  [ROUTE]")
        else:
            routed += v
            print(f"  {lab:9s} cfg1 {gain:.3f}x  {v:6.2f} -> {v:6.2f} "
                  f"ms/step  [KEEP]")
    print(f"  routed face = {routed:.2f} ms/step  {face / routed:.4f}x  "
          f"save {saved:.2f} ms/step")
    margin = face / routed - KILL
    verdict = ("PASS (enter WP2)" if margin > 0.005 else
               "HIT (stop)" if margin < -0.005 else
               "DEAD HEAT -- inside the +-0.005 measurement band")
    print(f"  kill line {KILL:.2f}x -> {verdict}  (margin {margin:+.4f}x)")

    # --- step-level projection (C=8 anchor from runs/conc-tp4-20261122) ---
    step_ms, tps = 149.31, 148.34
    new_step = step_ms - saved
    print(f"\n[C=8 projection, same methodology] step {step_ms:.2f} -> "
          f"{new_step:.2f} ms ({100 * (new_step / step_ms - 1):+.1f}%), "
          f"agg {tps:.1f} -> {tps * step_ms / new_step:.1f} tok/s "
          f"({100 * (step_ms / new_step - 1):+.1f}%)")


if __name__ == "__main__":
    main()
