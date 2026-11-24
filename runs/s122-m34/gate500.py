#!/usr/bin/env python3
"""S122 WP3: the 500 gate, per k arm, on both agg calibers.

Pre-registered rules (DESIGN §1.1 / §2):

  M3 gate   C=8 step-model >= 500 tok/s AND all-live >= 450 tok/s, with the
            round decomposed into (weight leg + rest) that sums to the step.
  caliber   step-model = C * A / step, where A is the mean accepted length
            (1 + accepted/drafts) measured on the SAME lifecycle;
            all-live = the probe's wall window (see agg_caliber.py).
  noise     a single cold start can drift ~10% (S118 §4c), so every absolute
            number here is reported with its rep count and spread, and any
            A/B statement is made only between arms measured in this window.

Inputs: runs/s122-m34/step_k*.json (probe_conc, ids face, gen=512, 2 reps) and
        runs/s122-m34/acc_k*_c8_*.json (accept_probe).

Usage: .venv/bin/python runs/s122-m34/gate500.py
"""

from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

RUN = Path("/home/lyh/z100-vllm/runs/s122-m34")
W_GB = 6.0817   # S119 ledger caliber (7 fp8 shapes; heads live in rest)
LEG_TRACE_M32 = 104.05       # S119 T1b, trace caliber (260 calls/step)
GATE_SM = 500.0
GATE_LIVE = 450.0
# arm tag -> k.  k2c ran --no-acc (step only) and is a mechanism control, so it
# has no acceptance probe to pair with; it is listed for completeness.
ARMS = {"k2": 2, "k2b": 2, "k2c": 2, "k3": 3, "k3b": 3, "k4": 4, "k4s20": 4}
# arms that were run with --no-acc: step only, no acceptance probe.  They are
# mechanism controls (k2c proves the capture-rounding effect), not gate arms, so
# they are kept OUT of the 500-gate table rather than silently scored with a
# flow-side A.
NOACC = {"k2c"}


def load(p: str) -> dict:
    return json.loads((RUN / p).read_text())


def step_cells(path: Path) -> dict[int, dict]:
    d = json.loads(path.read_text())
    per_c: dict[int, list] = {}
    for w, ag in zip(d["waves"], d["agg"]):
        streams = [s for s in w["streams"] if not s["err"]]
        if not streams:
            continue
        per_c.setdefault(ag["conc"], []).append({
            "step": statistics.fmean(s["step_ms_p50"] for s in streams),
            "tok_stream": statistics.fmean(s["tok_per_step"] for s in streams),
            "all_live": ag["agg_tps_all_live"],
            "sum_streams": ag["agg_tps_sum_streams"],
            "err": ag["n_err"],
        })
    return {c: {
        "step": statistics.median(x["step"] for x in v),
        "step_all": [x["step"] for x in v],
        "tok_stream": statistics.median(x["tok_stream"] for x in v),
        "all_live": statistics.median(x["all_live"] for x in v),
        "all_live_all": [x["all_live"] for x in v],
        "sum_streams": statistics.median(x["sum_streams"] for x in v),
        "n": len(v),
        "err": sum(x["err"] for x in v),
    } for c, v in per_c.items()}


def acc_A(k: str, face: str) -> tuple[float | None, float | None]:
    p = RUN / f"acc_{k}_c8_{face}.json"
    if not p.exists():
        return None, None
    d = json.loads(p.read_text())
    return d.get("A_med"), d.get("A_spread")


def main() -> None:
    arms = sorted(RUN.glob("step_k*.json"))
    if not arms:
        raise SystemExit("no step_*.json yet")

    print("== WP3 step table (probe_conc ids face, gen=512, per-C medians) ==")
    print(f"  {'arm':6s} {'C':>2} {'step':>7} {'spread':>14} {'tok/st':>7} "
          f"{'step-model':>10} {'all-live':>9} {'sum-str':>8} {'err':>3}")
    cells: dict[str, dict[int, dict]] = {}
    for p in arms:
        arm = p.stem.replace("step_", "")
        c = step_cells(p)
        cells[arm] = c
        for conc in sorted(c):
            x = c[conc]
            sm = conc * x["tok_stream"] / (x["step"] / 1e3)
            spread = max(x["step_all"]) - min(x["step_all"])
            print(f"  {arm:6s} {conc:>2} {x['step']:7.2f} {spread:14.2f} "
                  f"{x['tok_stream']:7.3f} {sm:10.1f} {x['all_live']:9.1f} "
                  f"{x['sum_streams']:8.1f} {x['err']:>3}")

    print("\n== WP3 C=8 500 gate (A from the same lifecycle's acceptance probe) ==")
    print("  (k2c is excluded: it ran --no-acc as the capture-rounding control;"
          " see §6 of the result doc)")
    print(f"  {'arm':6s} {'A(ids)':>7} {'A(text)':>8} {'step':>7} "
          f"{'step-model':>11} {'all-live':>9}  {'M3 (SM>=500 & live>=450)':>26}")
    verdicts = {}
    for arm in cells:
        if 8 not in cells[arm] or arm in NOACC:
            continue
        x = cells[arm][8]
        a_ids, s_ids = acc_A(arm, "ids")
        a_txt, _ = acc_A(arm, "text")
        # a step-only arm has no A: fall back to its own flow, and say so later
        A = a_ids or x["tok_stream"]
        sm = 8 * A / (x["step"] / 1e3)
        ok = sm >= GATE_SM and x["all_live"] >= GATE_LIVE
        verdicts[arm] = {"A_ids": a_ids, "A_text": a_txt, "step": x["step"],
                         "step_model": sm, "all_live": x["all_live"],
                         "m3_pass": ok}
        print(f"  {arm:6s} {(a_ids or 0):7.3f} {(a_txt or 0):8.3f} "
              f"{x['step']:7.2f} {sm:11.1f} {x['all_live']:9.1f}  "
              f"{'PASS' if ok else 'FAIL':>26}")

    print("\n== round decomposition (only where the leg has a measured trace) ==")
    # The leg is only known for the M=32 verify batch: S119 T1b's trace-caliber
    # 104.05 ms.  k=2/C=8 is M=24 and k=4/C=8 is M=40 -- both leave the split
    # route (8 < M <= 16), and only M=32 has a production trace, so subtracting
    # it from those arms would produce a fake "rest".
    for arm in sorted(cells):
        x8 = cells[arm].get(8)
        if not x8:
            continue
        k = ARMS.get(arm)
        m = (k + 1) * 8 if k else None
        if m != 32:
            print(f"  {arm}: step {x8['step']:.2f} ms at M={m} -- NOT decomposable"
                  f" here (no trace at this row count);")
            print(f"        M=32 is the only row count with a production trace "
                  f"caliber (S119 T1b).")
            continue
        leg = LEG_TRACE_M32
        rest = x8["step"] - leg
        print(f"  {arm}: step {x8['step']:.2f} = leg {leg:.2f} (M=32 trace, "
              f"S119) + rest {rest:.2f}")
        print(f"        leg BW implied {W_GB / (leg / 1e3):.1f} GB/s; "
              f"rest share {100 * rest / x8['step']:.1f}%")
        for target in (GATE_SM, GATE_LIVE):
            a_ids = verdicts.get(arm, {}).get("A_ids") or x8["tok_stream"]
            need = 8 * a_ids / target * 1e3
            short = x8["step"] - need
            print(f"        for {target:.0f} t/s (step-model, A={a_ids:.3f}): "
                  f"step <= {need:.2f} ms (currently {short:+.2f} ms, i.e. "
                  f"{x8['step'] / need:.2f}x)")
            if target == GATE_SM:
                print(f"        -- and the leg alone is {leg:.2f} ms, "
                      f"{leg / need:.2f}x the whole step budget: the 500 gate "
                      f"cannot be reached by touching rest at all.")

    print("\n== per-C tier table under the gate caliber (best arm) ==")
    best = max(verdicts, key=lambda a: verdicts[a]["step_model"]) if verdicts else None
    if best:
        print(f"  best arm: {best}")
        print(f"  {'C':>2} {'step':>7} {'A(ids)':>7} {'step-model':>11} "
              f"{'all-live':>9} {'500 needs step':>15}")
        for conc in sorted(cells[best]):
            x = cells[best][conc]
            A = verdicts[best]["A_ids"] if conc == 8 and verdicts[best]["A_ids"] \
                else x["tok_stream"]
            sm = conc * A / (x["step"] / 1e3)
            need = conc * A / GATE_SM * 1e3
            print(f"  {conc:>2} {x['step']:7.2f} {A:7.3f} {sm:11.1f} "
                  f"{x['all_live']:9.1f} {need:13.2f} ms")

    out = RUN / "gate500.json"
    out.write_text(json.dumps(verdicts, indent=1) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
