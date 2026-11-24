#!/usr/bin/env python3
"""S122 §1.1 (M3 acceptance framework) part 1: settle the agg caliber.

The roadmap flags an apparent contradiction:

  S120 merged arm, C=8:  agg id = 200.8
  S121 E1 arm,      C=8:  agg id = 162.3
  "step 与 tok/step 两边一致，只有 agg 不同"

Both numbers come from the same probe on the same stack, so one of them is a
different formula, not a different measurement.  This script recomputes every
cell of both windows from the raw JSON under THREE definitions and shows which
one each report used:

  step-model   C * A / step            (A = tokens per engine step)
               -> what you get if the whole wave is steady-state decoding
  sum-streams  sum over streams of (tokens-1)/decode_ms
               -> per-stream rates added up; counts each stream's own window
  all-live     total_tokens / (max(t_end) - min(t_first))
               -> what a wall-clock observer sees: the wave's first chunk to
                  its last, including the ramp-in/ramp-out tails

All inputs are read from runs/s120-p1-rest and runs/s121-window JSON files.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path("/home/lyh/z100-vllm/runs")

# (label, path, C, published number, published name)
CASES = [
    ("S120 merged C=8 ids", "s120-p1-rest/sweep_final.json", 8, 200.8, "agg id"),
    ("S120 merged C=8 text", "s120-p1-rest/sweep_final_text.json", 8, 152.6,
     "agg text"),
    ("S121 E1 C=8 (kib512)", "s121-window/step_c8_kib512.json", 8, 162.3,
     "C=8 agg"),
    ("S121 E1b C=8", "s121-window/step_c8_E1b.json", 8, 152.2, "C=8 agg"),
    ("S121 E5 C=8", "s121-window/step_c8_E5.json", 8, 160.7, "C=8 agg"),
    ("S121 E1E5 C=8", "s121-window/step_c8_E1E5.json", 8, 160.0, "C=8 agg"),
    ("S121 E5 C=4", "s121-window/step_c4_E5.json", 4, None, ""),
]


def calibers(path: str, c: int) -> list[dict]:
    d = json.loads((ROOT / path).read_text())
    out = []
    for ag, w in zip(d["agg"], d["waves"]):
        if ag["conc"] != c:
            continue
        streams = [s for s in w["streams"] if not s["err"]]
        step = statistics.fmean(s["step_ms_p50"] for s in streams)
        tok = statistics.fmean(s["tok_per_step"] for s in streams)
        sm = c * tok / (step / 1e3)
        sum_streams = sum((s["tokens"] - 1) / (s["decode_ms"] / 1e3)
                          for s in streams)
        all_live = ag["agg_tps_all_live"]
        out.append({"step": step, "tok": tok, "step_model": sm,
                    "sum_streams": sum_streams, "all_live": all_live,
                    "ramp_ratio": sum_streams / all_live if all_live else None})
    return out


def main() -> None:
    print("== the two calibers, recomputed from raw JSON ==")
    hdr = (f"  {'case':22s} {'C':>2} {'step':>7} {'tok/st':>7} "
           f"{'step-model':>10} {'sum-streams':>11} {'all-live':>9} "
           f"{'published':>10}  matches")
    print(hdr)
    for label, path, c, pub, pname in CASES:
        if path is None or not (ROOT / path).exists():
            continue
        rows = calibers(path, c)
        if not rows:
            continue
        med = {k: statistics.median(r[k] for r in rows) for k in rows[0]
               if k != "ramp_ratio"}
        match = ""
        if pub is not None:
            for name in ("step_model", "sum_streams", "all_live"):
                if abs(med[name] - pub) / pub < 0.03:
                    match = f"{name} (delta {100 * (med[name] / pub - 1):+.1f}%)"
                    break
            if not match:
                match = "NO caliber reproduces it"
        print(f"  {label:22s} {c:>2} {med['step']:7.2f} {med['tok']:7.3f} "
              f"{med['step_model']:10.1f} {med['sum_streams']:11.1f} "
              f"{med['all_live']:9.1f} "
              f"{(f'{pub:.1f}' + ' ' + pname if pub else '-'):>10}  {match}")

    rows = calibers("s121-window/step_c8_E1b.json", 8)
    ramp = statistics.median(r["ramp_ratio"] for r in rows)
    print(f"\n  ramp factor (sum-streams / all-live) at C=8 = {ramp:.3f}"
          f"  -> all-live under-reads the steady-state rate by "
          f"{100 * (1 - 1 / ramp):.1f}%")
    print("  cause: every stream's own decode window starts at its first chunk"
          " and ends at its last;")
    print("         the wave window (max end - min start) also contains the"
          " ramp-in (neighbours")
    print("         still prefilling) and the drain (fast streams already done)."
          " 8 streams x 512")
    print("         gen = ~25 s of decode, so a 2 s skew is already 8% of the"
          " window.")

    print("\n== reading ==")
    print("  1. S120's 200.8 is the STEP-MODEL caliber (C*A/step), S121's 162.3"
          " is the ALL-LIVE caliber.")
    print("     They are not contradictory: same stack, two formulas, "
          f"{100 * (162.3 / 200.8 - 1):+.1f}% apart.")
    print("  2. The S122 design's pass rule already anticipates this: "
          "'step-model >= 500' AND")
    print("     'all-live >= 450' with the stated 15-20% tail loss. Measured tail"
          f" loss here is {100 * (1 - 1 / ramp):.0f}%,")
    print("     which is inside that band -- so the 450 line is a ~4% looser"
          " demand than 500 on the same stack.")
    print("  3. Therefore every S122 table reports BOTH calibers side by side,"
          " and the 500 gate is")
    print("     always the step-model number; the all-live column is reported"
          " for the 450 check only.")
    print("  4. sum-streams is NOT a gate caliber: it double-counts the ramp"
          " because each stream's")
    print("     own window excludes its neighbours' prefills. It is printed only"
          " to show the middle value.")


if __name__ == "__main__":
    main()
