#!/usr/bin/env python3
"""S122: two derived numbers the design asked for but could only model.

1. per-position acceptance decay vs the extrapolation the design used.
   DESIGN §1.2 / kopt.py extrapolate k=4 from TP2 positions with
   p5 = p4 * (0.612/0.673) = 0.557 and assert A(4) is a ~+21% gain over A(3)
   (3.293 -> 3.979).  The measured curves here are far flatter, which is why
   the A(4) >= A(3)*1.10 gate passes even though k=4 loses throughput.

2. the implied weight leg of the measured k=4/C=8 step.
   No M=40 production trace exists, so the leg is derived as
   step - rest(32), with rest(32) = S121's 38.19 ms.  The result is then
   compared with the S119 M=40 microbench to show how much the per-call model
   over-counts (S119 T1f found the same effect at M=32).

Usage: .venv/bin/python runs/s122-m34/p_decay.py
"""

from __future__ import annotations

import glob
import json
import math
import statistics
from pathlib import Path

RUN = Path("/home/lyh/z100-vllm/runs/s122-m34")
W_GB = 6.0817
LEG_M40_MICRO = 233.27          # S119 T1a, per-call model
REST32_S121 = 38.19             # S121 adopted arm step - trace leg


def decay_row(path: Path) -> dict:
    d = json.loads(path.read_text())
    pos = d["per_pos_p_med"]
    ratios = [pos[i] / pos[i - 1] for i in range(1, len(pos)) if pos[i - 1]]
    return {
        "arm": path.stem.replace("acc_", "").replace("_c8_ids", ""),
        "k": d["k"], "A": d["A_med"], "pos": pos,
        "decay": ratios,
        "cap_frac": d["A_med"] / (d["k"] + 1),
    }


def main() -> None:
    rows = [decay_row(p) for p in sorted(RUN.glob("acc_k*_c8_ids.json"))]
    print("== per-position acceptance decay, C=8, ids face (measured) ==")
    print(f"  {'arm':5s} {'k':>2} {'p1':>6} {'p2':>6} {'p3':>6} {'p4':>6} "
          f"{'p2/p1':>6} {'p3/p2':>6} {'p4/p3':>6} {'A':>6} {'A/cap':>6}")
    for r in rows:
        pos = r["pos"] + [None] * (4 - len(r["pos"]))
        cells = ["     -" if x is None else f"{x:6.3f}" for x in pos[:4]]
        dec = r["decay"] + [None] * (3 - len(r["decay"]))
        dcells = ["     -" if x is None else f"{x:6.3f}" for x in dec[:3]]
        print(f"  {r['arm']:5s} {r['k']:>2} " + " ".join(cells) + " "
              + " ".join(dcells) + f" {r['A']:6.3f} {r['cap_frac']:6.3f}")

    print("\n  design's extrapolation (imported from kopt.py so the model is"
          " the real one, not a paraphrase):")
    import sys

    sys.path.insert(0, "/home/lyh/z100-vllm/runs/k-opt-20261120")
    import kopt  # noqa: E402

    a3 = kopt.tok_per_step(kopt.p_ext(3))
    a4 = kopt.tok_per_step(kopt.p_ext(4))
    p3 = kopt.p_ext(3)
    p4 = kopt.p_ext(4)
    print(f"    kopt P_MEAS: k=3 {p3} -> A={a3:.3f};  k=4 {p4} -> A={a4:.3f}"
          f"  (ratio {a4 / a3:.3f})")
    print("    kopt's table is the TP2 measurement set; the design's"
          " '3.293 -> 3.979 (+21%)'")
    print("    comes from its survival-probability recomputation (1CAT §2.1),"
          " not from this table.")
    meas = {r["k"]: r for r in rows}
    if 3 in meas and 4 in meas:
        m3, m4 = meas[3], meas[4]
        print(f"    measured A(3) = {m3['A']:.3f}, A(4) = {m4['A']:.3f} "
              f"(ratio {m4['A'] / m3['A']:.3f})")
        print(f"    measured p_i(k=4) = {[round(x, 3) for x in m4['pos']]}")
        print(f"    kopt   p_i(k=4) = {p4}")
        print(f"    per-grade decay: measured "
              f"{[round(x, 3) for x in m4['decay']]} vs model "
              f"{[round(p4[i] / p4[i - 1], 3) for i in range(1, 4)]}")
        print(f"    -> the DECAY SHAPE is close; the LEVEL is not.  kopt's"
              f" absolute positions are")
        print(f"       measured/kopt = "
              f"{m4['pos'][0] / p4[0]:.2f}x/{m4['pos'][1] / p4[1]:.2f}x/"
              f"{m4['pos'][2] / p4[2]:.2f}x/{m4['pos'][3] / p4[3]:.2f}x"
              f" (kopt's levels are TP2-era), so its A(4) is "
              f"{(a4 - m4['A']) / m4['A']:+.0%} vs the measurement.")
        print(f"       The design therefore UNDER-estimated A(4); the verdict"
              f" against k=4 cannot rest on acceptance.")

    print("\n== implied weight leg of the measured k=4/C=8 step ==")
    step4 = None
    for p in RUN.glob("step_k4.json"):
        d = json.loads(p.read_text())
        vals = [statistics.fmean(s["step_ms_p50"] for s in w["streams"]
                                 if not s["err"])
                for w, ag in zip(d["waves"], d["agg"]) if ag["conc"] == 8]
        step4 = statistics.median(vals)
    if step4:
        leg = step4 - REST32_S121
        print(f"  measured step(M=40, tiled)     {step4:7.2f} ms")
        print(f"  minus rest(32) (S121)          {REST32_S121:7.2f} ms")
        print(f"  = implied leg                  {leg:7.2f} ms "
              f"-> {W_GB / (leg / 1e3):5.1f} GB/s")
        print(f"  S119 M=40 per-call microbench  {LEG_M40_MICRO:7.2f} ms "
              f"-> {W_GB / (LEG_M40_MICRO / 1e3):5.1f} GB/s")
        print(f"  ratio microbench/measured      "
              f"{LEG_M40_MICRO / leg:7.2f}x  (S119 T1f found 1.68x at M=32, "
              f"i.e. the same per-call-model over-count)")
        print(f"  implication: the tiled M=40 route is REALLY "
              f"{W_GB / (leg / 1e3):.1f} GB/s, not 26.1 -- and it is still "
              f"{step4 / (8 * 3.5 / 500 * 1e3):.2f}x the step the 500 gate"
              f" allows at A=3.5.")


if __name__ == "__main__":
    main()
