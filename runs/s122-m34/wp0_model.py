#!/usr/bin/env python3
"""S122 WP0: the M=40 instantiation decision (BUILD-PLAN WP0).

Pre-registered rule (DESIGN §2): if the predicted net benefit of instantiating
an M=40 kernel is below +5%, record "do not instantiate" and collapse the item
to the M3 acceptance plus the static-k rescan.

Everything used here is an existing measurement; nothing in this file is a new
measurement:
  W_rank            6.0817 GB/rank/step   runs/conc-tp4-20261122/weight_bytes.py
  leg(M), rest(M)   S119 T1a/T1b, TP4 direct-kernel microbench (2 reps)
  step(C=8)         142.24 ms, S121 adopted arm
  rest(32)          38.19 ms = S121 step - S119 trace leg
  single-pass BW    S117 WP0/WP1: M=8 rows=8 nt=512 -> 215 GB/s probe
                    (181 GB/s production caliber, /1.188), M=16 MS16 arm
                    -> 117.5 GB/s probe (98.9 GB/s production)
  hardware          DRAM 789 GB/s, LDS 11.09 TB/s (S117 WP0 probe)

Sections
  1 both agg calibers, so no gate is stated in the wrong unit
  2 k=4/C=8 break-even: the M=40 bandwidth that matches / beats k=3
  3 the 500 gate restated as a bandwidth requirement (the decisive one)
  4 what the M=40 bandwidth would have to be, against the family's own
    measured BW-vs-M curve
  5 capacity / LDS / register feasibility of the M=40 geometry
  6 the pre-registered decision
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

RUNS = Path("/home/lyh/z100-vllm/runs")
RUN = RUNS / "s122-m34"

W_GB = 6.0817                 # S119 ledger caliber: the 7 fp8 linear shapes
PEAK_DRAM = 789.0             # GB/s, S117 WP0 probe
LDS_BW = 11_090.0             # GB/s, S117 WP0 probe
LDS_CAP_KIB = 56              # kStreamSmemCap
PROBE_TO_PROD = 1.188         # S117 §1.3 calibration, measured

LEG = {4: 23.05, 8: 38.43, 16: 80.94, 24: 172.77, 32: 174.81, 40: 233.27}
BW_TILED = {8: 134.5, 16: 37.6, 24: 35.2, 32: 34.8, 40: 26.1}
# S117 single-pass measurements, production caliber (probe / 1.188)
BW_SP_M8 = 215.0 / PROBE_TO_PROD
BW_SP_M16 = 117.5 / PROBE_TO_PROD

S121 = {"step": 142.24, "tok": 3.512, "live": 152.2, "rest32": 38.19,
        "leg32_trace": 104.05}
GATE_SM = 500.0
A4_MEAS = 4.433               # this window, C=8 ids face (acceptance_report)
A3_WINDOW = 3.456             # this window, C=8 ids face


def line(ch="=") -> None:
    print(ch * 78)


def step_for_bw(bw: float, rest: float = S121["rest32"]) -> float:
    return W_GB / bw * 1e3 + rest


def tiers() -> None:
    line()
    print("1. per-C tier table, S121 adopted anchors, BOTH agg calibers")
    line()
    print(f"  {'C':>2} {'step ms':>8} {'tok/step':>9} {'step-model':>11} "
          f"{'all-live':>9} {'500 needs step':>15}")
    for c, step, tok, live in ((1, 36.66, 3.931, 102.3),
                               (2, 57.77, 3.916, 135.9),
                               (4, 102.57, 3.547, 117.0),
                               (8, S121["step"], S121["tok"], S121["live"])):
        print(f"  {c:>2} {step:8.2f} {tok:9.3f} {c * tok / (step / 1e3):11.1f} "
              f"{live:9.1f} {c * tok / GATE_SM * 1e3:13.2f} ms")
    sm8 = 8 * S121["tok"] / (S121["step"] / 1e3)
    print(f"\n  C=8: step-model {sm8:.1f} vs all-live {S121['live']:.1f} "
          f"({100 * (S121['live'] / sm8 - 1):+.1f}%: the wave's ramp in/out)")
    print(f"  rest(32) = {S121['step']:.2f} - {S121['leg32_trace']:.2f} = "
          f"{S121['rest32']:.2f} ms (S119 had 44.91)")
    print("  S120's 200.8 is the step-model caliber, S121's 162.3 the all-live"
          " caliber;")
    print("  see agg_caliber.py -- both reproduce exactly, so neither was a"
          " measurement error.")


def k4_breakeven() -> dict:
    line()
    print("2. k=4/C=8 (M=40) break-even vs k=3/C=8 (M=32)")
    line()
    print(f"  measured A this window: A3={A3_WINDOW:.3f}, A4={A4_MEAS:.3f} "
          f"(ratio {A4_MEAS / A3_WINDOW:.3f}); rest held at rest(32)="
          f"{S121['rest32']:.2f} ms")
    print(f"  {'scenario':34s} {'A4/A3':>6} {'step budget':>12} "
          f"{'leg40 budget':>13} {'BW40 needed':>12}")
    rows = {}
    for name, a4 in (("A4 = A3 (no acceptance gain)", A3_WINDOW),
                     ("A4 = A3*1.10 (design's gate)", A3_WINDOW * 1.10),
                     (f"A4 = {A4_MEAS:.3f} (measured, ids)", A4_MEAS)):
        ratio = a4 / A3_WINDOW
        step4 = S121["step"] * ratio          # same tok/s as k=3
        leg4 = step4 - S121["rest32"]
        bw = W_GB / (leg4 / 1e3)
        rows[name] = {"A4": a4, "step4": step4, "leg4": leg4, "bw": bw}
        print(f"  {name:34s} {ratio:6.3f} {step4:9.2f} ms {leg4:10.2f} ms "
              f"{bw:9.1f} GB/s")
    be = S121["step"] * (A4_MEAS / A3_WINDOW)
    be_bw = W_GB / ((be - S121["rest32"]) / 1e3)
    g5 = be / 1.05
    g5_bw = W_GB / ((g5 - S121["rest32"]) / 1e3)
    print(f"\n  with the measured A4={A4_MEAS:.3f}:")
    print(f"    break-even with k=3: step4 <= {be:.2f} ms -> leg40 <= "
          f"{be - S121['rest32']:.2f} ms -> BW40 >= {be_bw:.1f} GB/s")
    print(f"    +5% net-benefit gate: step4 <= {g5:.2f} ms -> leg40 <= "
          f"{g5 - S121['rest32']:.2f} ms -> BW40 >= {g5_bw:.1f} GB/s")
    return {"step4_be": be, "be_bw": be_bw, "g5_bw": g5_bw}


def bw_for_500() -> None:
    line()
    print("3. the 500 gate restated as a WEIGHT-LEG BANDWIDTH requirement")
    line()
    print(f"  step budget = 8*A/{GATE_SM:.0f}; leg budget = step - rest; "
          f"BW = {W_GB:.4f} GB / leg")
    print(f"  {'scenario':30s} {'A':>6} {'rest':>6} {'step budget':>12} "
          f"{'leg budget':>11} {'BW needed':>10}")
    for name, a, rest in (
            ("k=3, measured A3", A3_WINDOW, S121["rest32"]),
            ("k=3, A=3.512 (S121)", 3.512, S121["rest32"]),
            ("k=3, A=3.512, rest=24.7", 3.512, 24.7),
            ("k=3, A=3.512, rest=10.0", 3.512, 10.0),
            ("k=4, measured A4", A4_MEAS, S121["rest32"]),
            ("k=4, measured A4, rest=24.7", A4_MEAS, 24.7),
            ("k=4, measured A4, rest=10.0", A4_MEAS, 10.0),
            ("k=4, A4 cap=5.0, rest=10.0", 5.0, 10.0)):
        step = 8 * a / GATE_SM * 1e3
        leg = step - rest
        bw = W_GB / (leg / 1e3) if leg > 0 else float("inf")
        print(f"  {name:30s} {a:6.3f} {rest:6.2f} {step:9.2f} ms "
              f"{leg:8.2f} ms {bw:7.1f} GB/s")
    step3 = 8 * A3_WINDOW / GATE_SM * 1e3
    print(f"\n  at k=3 with the measured rest(32)={S121['rest32']:.2f} ms, the"
          f" ENTIRE step budget ({step3:.2f} ms)")
    print(f"  is {S121['leg32_trace'] / step3:.2f}x smaller than the measured"
          f" M=32 weight leg alone ({S121['leg32_trace']:.2f} ms),")
    leg_bw_today = W_GB / (S121["leg32_trace"] / 1e3)
    rest_need = step3 - S121["leg32_trace"]
    print(f"  at k=3, keeping the measured leg, rest would have to be "
          f"{rest_need:+.1f} ms -- i.e. negative,")
    print(f"  which is impossible.  rest work alone therefore cannot deliver "
          f"500 at k=3.")
    print(f"  even rest=10 ms leaves a {W_GB / ((step3 - 10) / 1e3):.0f} GB/s leg "
          f"requirement ({W_GB / ((step3 - 10) / 1e3) / leg_bw_today:.1f}x "
          f"today's {leg_bw_today:.1f} GB/s):")
    print(f"  the k=3 gate needs BOTH a ~2.3x leg and a "
          f"{S121['rest32'] / 10:.1f}x rest cut at the same time.")
    print(f"  at k=4 the leg budget is "
          f"{8 * A4_MEAS / GATE_SM * 1e3 - S121['rest32']:.2f} ms "
          f"= {W_GB / ((8 * A4_MEAS / GATE_SM * 1e3 - S121['rest32']) / 1e3):.0f}"
          f" GB/s at today's rest, and even the absolute")
    print(f"  cap A4=5.0 with rest cut to 10 ms still needs "
          f"{W_GB / ((8 * 5.0 / GATE_SM * 1e3 - 10) / 1e3):.0f} GB/s.")
    print(f"  for reference the design's own M=40 microbench gate was >=135"
          f" GB/s, which yields "
          f"{8 * A4_MEAS / (step_for_bw(135) / 1e3):.0f} t/s -- still under 500.")


def family_curve(g5_bw: float) -> dict:
    line()
    print("4. what M=40 bandwidth the +5% gate needs, vs the family's own"
          " measured curve")
    line()
    print(f"  single-pass, production caliber (probe/{PROBE_TO_PROD}, S117"
          f" §1.3):")
    print(f"    M=8  rows=8 nt=512   {BW_SP_M8:6.1f} GB/s  (probe 215.0)")
    print(f"    M=16 MS16 RW2        {BW_SP_M16:6.1f} GB/s  (probe 117.5,"
          f" gate was >=150 -> judged negative)")
    decay = BW_SP_M16 / BW_SP_M8
    print(f"  decay per doubling of M = {decay:.3f} "
          f"({BW_SP_M8:.1f} -> {BW_SP_M16:.1f} over one doubling)")
    print(f"\n  extrapolating that decay (the only measured trend in this"
          f" family):")
    print(f"    {'M':>3} {'predicted GB/s':>15} {'step (rest 38.19)':>18} "
          f"{'agg at A4':>11}")
    preds = {}
    for m in (16, 24, 32, 40):
        bw = BW_SP_M16 * decay ** math.log2(m / 16)
        step = step_for_bw(bw)
        agg = 8 * A4_MEAS / (step / 1e3)
        preds[m] = {"bw": bw, "step": step, "agg": agg}
        print(f"    {m:>3} {bw:15.1f} {step:15.2f} ms {agg:11.0f} t/s")
    p40 = preds[40]
    base = 8 * A3_WINDOW / (S121["step"] / 1e3)
    print(f"\n  at M=40 that extrapolation predicts {p40['bw']:.1f} GB/s -> "
          f"step {p40['step']:.2f} ms -> {p40['agg']:.0f} t/s at A4={A4_MEAS:.3f}")
    print(f"  vs k=3 measured this window: {base:.0f} t/s -> net "
          f"{100 * (p40['agg'] / base - 1):+.1f}%")
    print(f"  the +5% gate needs {g5_bw:.1f} GB/s; the extrapolation is "
          f"{g5_bw / p40['bw']:.2f}x short of it.")
    print(f"  (even the design's own 135 GB/s target only gives "
          f"{8 * A4_MEAS / (step_for_bw(135) / 1e3):.0f} t/s = "
          f"{100 * (8 * A4_MEAS / (step_for_bw(135) / 1e3) / base - 1):+.0f}%)")
    return {"decay_per_doubling": decay, "m40_bw": p40["bw"],
            "m40_step": p40["step"], "m40_agg": p40["agg"],
            "k3_agg_window": base}


def feasibility(g5_bw: float) -> dict:
    line()
    print("5. M=40 geometry feasibility (capacity / LDS balance / registers)")
    line()
    print("  5a. LDS capacity: the staged A window is M rows x 2 KiB fp16 per"
          " slice")
    print(f"      {'slice':>6} {'M=40 window':>12} {'cap':>8}  verdict")
    cap_ok = {}
    for s in (1024, 512, 256):
        win = 40 * 2 * s / 1024
        cap_ok[s] = win <= LDS_CAP_KIB
        print(f"      {s:>6} {win:10.0f} KiB {LDS_CAP_KIB:6d} KiB  "
              f"{'fits' if cap_ok[s] else 'DOES NOT FIT'}")
    print("      -> slice=1024 (S117 main-select) is impossible at M=40;"
          " slice=512 fits and costs")
    print("         +20-30% instructions (uint2 loads, S117 §5 risk table).")

    print("\n  5b. LDS:DRAM balance: sustaining B GB/s of weights costs 2M/RW * B"
          " of LDS,")
    print(f"      so the LDS ceiling on weight BW is {LDS_BW:.0f}/(2M/RW):")
    print(f"      {'RW':>3} {'2M/RW':>7} {'LDS ceiling':>12} {'acc/lane':>9}"
          f"  verdict at the {g5_bw:.1f} GB/s gate")
    for rw in (1, 2, 4):
        ceil = LDS_BW / (2 * 40 / rw)
        print(f"      {rw:>3} {2 * 40 / rw:7.0f} {ceil:9.0f} GB/s {rw * 40:9d}"
              f"  {'clear (' + f'{ceil / g5_bw:.1f}x' + ')' if ceil > g5_bw else 'BELOW gate'}")
    print("      -> LDS bandwidth is NOT the binding constraint at ~46 GB/s;"
          " it only binds near")
    print(f"         DRAM peak (2M/RW <= {LDS_BW / PEAK_DRAM:.1f} needs"
          f" RW >= {math.ceil(80 / (LDS_BW / PEAK_DRAM))}).  That is a"
          f" correction to the")
    print("         S117 'LDS wall' reading: the wall is about peak-BW"
          " ambition, not about this gate.")

    print("\n  5c. registers: acc = RW*M fp32 accumulators per lane")
    print(f"      {'RW':>3} {'acc':>4} {'S117 measured analogue':>24}"
          f" {'blk/CU outlook':>16}")
    for rw in (1, 2, 4):
        acc = rw * 40
        if rw == 1:
            note, occ = "M=16 RW=1 was acc 16", "could hold 2-4"
        elif rw == 2:
            note, occ = "M=32 RW=2 acc 64 -> VGPR ~92", "1-2"
        else:
            note, occ = "no analogue above acc 64", "likely 1"
        print(f"      {rw:>3} {acc:>4} {note:>24} {occ:>16}")
    print("      -> acc=40 (RW=1) is the only point inside the band S117"
          " actually measured (32-64);")
    print("         RW>=2 puts 80+ accumulators/lane, past anything measured on"
          " this stack.")
    print("\n  5d. summary of the pass:")
    print(f"      capacity:  needs slice=512 (M=40 at slice=1024 is "
          f"{'impossible' if not cap_ok[1024] else 'ok'})")
    print("      LDS:       not binding at 46 GB/s")
    print("      registers: only RW=1 (acc 40) is inside the measured band")
    print("      unknown:   whether RW=1/slice=512 can reach 46 GB/s -- the"
          " M=16 analogue was")
    print(f"                 {BW_SP_M16:.0f} GB/s at acc 16, and the decay above"
          f" says {BW_SP_M16 * (BW_SP_M16 / BW_SP_M8) ** math.log2(40 / 16):.0f}"
          f" GB/s at M=40.")
    return {"cap_ok": {str(k): v for k, v in cap_ok.items()}}


def decision(be: dict, fam: dict) -> dict:
    line()
    print("6. WP0 decision (pre-registered: <+5% predicted net benefit -> do"
          " not instantiate)")
    line()
    a4 = A4_MEAS
    step_tiled = LEG[40] + S121["rest32"]
    tok_tiled = 8 * a4 / (step_tiled / 1e3)
    print(f"  measured M=40 route today (tiled, S119 per-call model): step "
          f"{step_tiled:.1f} ms -> {tok_tiled:.0f} t/s at A4={a4:.3f}"
          f"  ({100 * (tok_tiled / fam['k3_agg_window'] - 1):+.0f}% vs k=3)")
    print(f"  predicted M=40 with a kernel matching the family's BW-vs-M trend: "
          f"{fam['m40_bw']:.1f} GB/s -> {fam['m40_agg']:.0f} t/s"
          f"  ({100 * (fam['m40_agg'] / fam['k3_agg_window'] - 1):+.1f}% vs k=3)")
    print(f"  the +5% gate needs {be['g5_bw']:.1f} GB/s; the trend gives "
          f"{fam['m40_bw']:.1f} GB/s ({be['g5_bw'] / fam['m40_bw']:.2f}x short).")
    print("\n  VERDICT: DO NOT instantiate M=40.  Reasons, strongest first:")
    print(f"   1. it cannot serve M3 at all.  The 500 gate at k=4 needs "
          f"{be['g5_bw']:.0f}+ GB/s and even")
    print(f"      A4=5.0 with rest=10 needs a leg that implies "
          f"{W_GB / ((8 * 5.0 / GATE_SM * 1e3 - 10) / 1e3):.0f} GB/s.  The"
          f" design's own M=40")
    print(f"      gate (135 GB/s) lands at "
          f"{8 * a4 / (step_for_bw(135) / 1e3):.0f} t/s: still under 500.  So"
          f" M=40 could only")
    print("      ever be a C=8 throughput item, never an M3 enabler;")
    print(f"   2. the predicted net benefit is {100 * (fam['m40_agg'] / fam['k3_agg_window'] - 1):+.1f}%,"
          f" under the pre-registered +5%: the family's")
    print(f"      own measured decay ({fam['decay_per_doubling']:.3f}x per"
          f" doubling) extrapolates to {fam['m40_bw']:.0f} GB/s at M=40;")
    print("   3. the only register-feasible geometry (RW=1, acc=40) needs"
          " slice=512 and has no")
    print("      measured analogue above acc 64; every larger-RW variant is"
          " outside the measured band.")
    print("\n  -> M4 therefore collapses to two cheap measurements, both done in"
          " this window:")
    print("     (a) A(4) on the real prompt faces (WP1) as the acceptance"
          " falsifier;")
    print("     (b) the k=4/C=8 step (WP3) as the direct throughput verdict.")
    print("     No kernel work, no capture-set change, no .so change.")
    return {
        "pre_registered_verdict": "no_instantiation",
        "break_even_bw_gbs": round(be["be_bw"], 1),
        "gate5_bw_gbs": round(be["g5_bw"], 1),
        "family_decay_per_doubling": round(fam["decay_per_doubling"], 3),
        "predicted_m40_bw_gbs": round(fam["m40_bw"], 1),
        "predicted_m40_agg": round(fam["m40_agg"], 1),
        "measured_k3_agg": round(fam["k3_agg_window"], 1),
        "predicted_net_vs_k3_pct": round(
            100 * (fam["m40_agg"] / fam["k3_agg_window"] - 1), 1),
        "tiled_m40_step_ms": round(step_tiled, 1),
        "tiled_m40_agg": round(tok_tiled, 1),
    }


def measured_recheck() -> dict:
    """After WP3 the k=4 arm exists, so the per-call-model prediction can be
    checked against a real service step.  This does not change the verdict; it
    records how far the S119 per-call model over-counts at M=40, the same
    effect S119 T1f found at M=32 (1.68x)."""
    p = RUN / "step_k4.json"
    if not p.exists():
        return {"available": False}
    d = json.loads(p.read_text())
    vals = [statistics.fmean(s["step_ms_p50"] for s in w["streams"] if not s["err"])
            for w, ag in zip(d["waves"], d["agg"]) if ag["conc"] == 8]
    step = statistics.median(vals)
    leg = step - S121["rest32"]
    bw = W_GB / (leg / 1e3)
    be = S121["step"] * (A4_MEAS / A3_WINDOW)
    be_bw = W_GB / ((be - S121["rest32"]) / 1e3)
    g5 = be / 1.05
    g5_bw = W_GB / ((g5 - S121["rest32"]) / 1e3)
    net = 100 * ((8 * A4_MEAS / (step / 1e3)) /
                 (8 * A3_WINDOW / (S121["step"] / 1e3)) - 1)
    line()
    print("7. post-measurement recheck (this window's own k=4 arm)")
    line()
    print(f"  measured step(k=4, C=8, tiled M=40) {step:7.2f} ms   (WP0 per-call"
          f" model said {LEG[40] + S121['rest32']:.1f})")
    print(f"  implied leg                          {leg:7.2f} ms -> "
          f"{bw:5.1f} GB/s  (microbench {BW_TILED[40]:.1f}, ratio"
          f" {LEG[40] / leg:.2f}x)")
    print(f"  honest break-even at A4={A4_MEAS:.3f}       {be_bw:7.1f} GB/s;"
          f" +5% gate {g5_bw:.1f} GB/s")
    print(f"  -> real shortfall {g5_bw / bw:.2f}x (per-call model would have"
          f" said {g5_bw / BW_TILED[40]:.2f}x); net at C=8 {net:+.1f}%.")
    print("  verdict unchanged.")
    return {"available": True, "measured_step_ms": round(step, 2),
            "implied_leg_ms": round(leg, 2), "implied_bw_gbs": round(bw, 1),
            "breakeven_bw_gbs": round(be_bw, 1),
            "gate5_bw_gbs": round(g5_bw, 1),
            "shortfall_x": round(g5_bw / bw, 2),
            "net_at_c8_pct": round(net, 1)}


def main() -> None:
    tiers()
    be = k4_breakeven()
    bw_for_500()
    fam = family_curve(be["g5_bw"])
    feas = feasibility(be["g5_bw"])
    out = decision(be, fam)
    out["feasibility"] = feas
    out["measured_recheck"] = measured_recheck()
    p = RUN / "wp0_decision.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
