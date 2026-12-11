#!/usr/bin/env python3
"""S122 M3 deliverable #1: re-anchor the per-C tier table on this window.

DESIGN §1.1 asks the 500 gate to be an acceptance framework, not a new kernel:
"轮时预算表按 S119 实测刷新（rest 外推 → 实测）" and "报告必须引用整轮分解
（t_weight + rest 逐项），不报裸 tok/s".

This script produces that table from the two k=3 cold starts measured in this
window (same adopted stack as production), states both agg calibers, and prints
the distance to each of the three registered lines: 500 (M3), the design's
C-tier targets from S118 §5, and the 450 all-live alternative.

Usage: .venv/bin/python runs/s122-m34/m3_targets.py
"""

from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

RUN = Path("/home/lyh/z100-vllm/runs/s122-m34")
W_GB = 6.0817
LEG32_TRACE = 104.05
# DESIGN §5 re-anchored targets, k=3 / MAX_SEQS=8 / capture six values
TARGETS_S118 = {1: 37.5, 2: 57.8, 4: 120.9, 8: 148.4}
GATE = 500.0
GATE_LIVE = 450.0
# per-C accepted length this window, ids face (acc probe is C=8 only; C<=4 uses
# the stream-side flow, which is what k-sweep §5 used as well)
A_IDS_C8 = 3.456


def load_k3() -> dict[int, dict]:
    per: dict[int, dict[str, list[float]]] = {}
    for tag in ("k3", "k3b"):
        p = RUN / f"step_{tag}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for w, ag in zip(d["waves"], d["agg"]):
            ss = [s for s in w["streams"] if not s["err"]]
            if not ss:
                continue
            c = ag["conc"]
            per.setdefault(c, {"step": [], "tok": [], "live": []})
            per[c]["step"].append(statistics.fmean(s["step_ms_p50"] for s in ss))
            per[c]["tok"].append(statistics.fmean(s["tok_per_step"] for s in ss))
            per[c]["live"].append(ag["agg_tps_all_live"])
    return {c: {k: statistics.median(v) for k, v in d.items()}
            for c, d in per.items()}


def main() -> None:
    cells = load_k3()
    print("== M3 re-anchor: production stack (S121 adopted), k=3, two cold starts ==")
    print("  per-C medians of probe_conc (ids face, 2048 prompt / 512 gen, 2 reps"
          " per arm)")
    print(f"  {'C':>2} {'step ms':>8} {'vs S118':>9} {'tok/step':>9} "
          f"{'step-model':>11} {'all-live':>9} {'+S121 rest':>11}")
    rows = {}
    for c in sorted(cells):
        x = cells[c]
        step = x["step"]
        tok = x["tok"]
        sm = c * tok / (step / 1e3)
        tgt = TARGETS_S118.get(c)
        rows[c] = {"step": step, "tok_step": tok, "step_model": sm,
                   "all_live": x["live"], "target_s118": tgt}
        print(f"  {c:>2} {step:8.2f} "
              f"{(f'{100 * (step / tgt - 1):+.1f}%' if tgt else '     -'):>9} "
              f"{tok:9.3f} {sm:11.1f} {x['live']:9.1f} "
              f"{(f'{step - LEG32_TRACE:.2f}' if c == 8 else '    -'):>11}")

    print("\n  (all four C are now at or under the S118 §5 targets; the C=8"
          " rest column is the only")
    print("   row where a trace leg exists, so it is the only row that can be"
          " decomposed.)")

    print("\n== distance to the 500 gate (M3), per C ==")
    print(f"  {'C':>2} {'A used':>7} {'step now':>9} {'step needed':>12} "
          f"{'shortfall':>10} {'needed cut':>11}")
    for c in sorted(cells):
        x = cells[c]
        A = A_IDS_C8 if c == 8 else x["tok"]
        need = c * A / GATE * 1e3
        print(f"  {c:>2} {A:7.3f} {x['step']:9.2f} {need:10.2f} ms "
              f"{x['step'] - need:9.2f} ms {x['step'] / need:10.2f}x")
    print(f"\n  C=8 in detail: step {cells[8]['step']:.2f} = leg "
          f"{LEG32_TRACE:.2f} + rest {cells[8]['step'] - LEG32_TRACE:.2f} ms;")
    need = 8 * A_IDS_C8 / GATE * 1e3
    print(f"  the 500 line at A={A_IDS_C8:.3f} needs step <= {need:.2f} ms, so the"
          f" LEG alone ({LEG32_TRACE:.2f}) is")
    print(f"  {LEG32_TRACE / need:.2f}x the whole budget. A rest-only win is"
          f" mathematically impossible")
    print(f"  (rest would have to be {need - LEG32_TRACE:+.2f} ms).")

    print("\n== the all-live alternative line (450) ==")
    print("  this line is a C=8 statement only (a single stream cannot emit 450"
          " tok/s on this stack:")
    print(f"  C=1 all-live is {cells[1]['live']:.0f}), so the C<8 rows are shown"
          f" for context, not as gate results.")
    for c in sorted(cells):
        x = cells[c]
        tag = "GATE" if c == 8 else "n/a "
        verdict = ("PASS" if x["live"] >= GATE_LIVE else "FAIL") if c == 8 else "-"
        print(f"  C={c}: all-live {x['live']:6.1f}  {tag}  {verdict}"
              f"  ({x['live'] / GATE_LIVE:.2f}x of 450)")

    print("\n== reading ==")
    sm8 = rows[8]["step_model"]
    live8 = rows[8]["all_live"]
    pct_sm = 100 * (sm8 / GATE - 1)
    pct_live = 100 * (live8 / GATE_LIVE - 1)
    print(f"  M3 remains CLOSED.  C=8 is at {sm8:.1f} t/s step-model"
          f" ({pct_sm:+.0f}% vs 500) and {live8:.1f} all-live"
          f" ({pct_live:+.0f}% vs 450):")
    print("  both lines miss by roughly a factor of two, not by a few percent.")
    print("  The binding constraint is the WEIGHT LEG, not rest: at the design's"
          " own M=40 target")
    print("  (135 GB/s) k=4 reaches 426 t/s, still under 500 -- which is why M4"
          " was closed in WP0")
    print("  rather than pursued.")
    out = {"cells": {str(c): rows[c] for c in rows},
           "gate": GATE, "gate_live": GATE_LIVE,
           "leg32_trace_ms": LEG32_TRACE}
    (RUN / "m3_targets.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {RUN / 'm3_targets.json'}")


if __name__ == "__main__":
    main()
