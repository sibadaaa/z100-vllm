#!/usr/bin/env python3
"""S123 WP0: refresh the M5 necessary-condition budgets with S121/S122 anchors.

**FP8-only (v3, 2026-11-24).**  NVFP4 was removed from the chain by decision, so
every row here uses the fp8 weight leg.  That makes two statements sharper than
they were in v2:

  * 2000 t/s becomes *provably* impossible, not "possible only with NVFP4":
    its budget leaves a leg of 5.82 ms = 1044 GB/s = 132% of DRAM peak.
  * The surviving lever is rest only (D4); there is no quantization escape.

Every input is a measurement already on disk; nothing is re-timed.  The script
answers one question honestly: **what would 800 / 1000 / 1408 / 2000 t/s
require, given what this stack actually measures today?**

Anchors (source in brackets):
  W_leg      6.0817 GB/rank  fp8 linear minus `mtp.*` (runs/conc-tp4-20261122/
             weight_bytes.py: whole checkpoint 24.699 GB fp8, mtp 0.372 GB)
  roof       790 GB/s        DRAM, S117 WP0 probe
  leg(M=32)  104.05 ms       trace caliber, S119 T1b  -> 58.4 GB/s
  leg(M=40)  199.67 ms       S122 k=4 arm (step 237.86 - rest 38.19) -> 30.5 GB/s
  rest       38.19 ms        S121 adopted arm (step 142.24 - leg 104.05)
  A(k)       k=2 2.602 / k=3 3.456 / k=4 4.433   S122 measured (/metrics, ids C=8)
             k=7 5.9 is 1Cat self-report, NOT measured here

The output is a *necessary-condition* table: the rest budget that remains after
a leg at X% of roof.  Negative means the leg alone already exceeds the step
budget, i.e. the target is impossible for that (k, rest) pair no matter how good
any other component is.

Usage:
    .venv/bin/python docs/design/z100/s123-m5-chain/calc_chain.py
"""

import math

C8 = 8
ROOF = 790.0                          # GB/s, S117 WP0 probe
W_LEG = 6.0817                        # GB/rank, fp8 linear minus mtp
LEG32 = 104.05                        # ms, S119 T1b trace
LEG40 = 237.86 - 38.19                # ms, S122 k=4 arm
REST = 38.19                          # ms, S121 adopted
A = {2: 2.602, 3: 3.456, 4: 4.433, 7: 5.9}
A_SRC = {2: "S122 实测", 3: "S122 实测", 4: "S122 实测",
         7: "1Cat 自报（未复现）"}
M = {k: C8 * (k + 1) for k in A}

# measured single-pass weight bandwidth, production caliber
BW_M8 = 181.0                         # S117 (probe 215.0 / 1.188)
BW_M16 = 98.9                         # S117 (probe 117.5 / 1.188)
DECAY = BW_M16 / BW_M8                # per doubling of M
BW_M40 = W_LEG * 1000 / LEG40
TARGETS = (800, 1000, 1408, 2000)


def budget(target: float, k: int) -> float:
    """Whole-step budget in ms for C=8 at this target and accepted length."""
    return C8 * A[k] / target * 1000.0


def leg_at(pct_roof: float) -> float:
    """ms for the fp8 leg if the kernel hit pct_roof of DRAM peak."""
    return W_LEG * 1000 / (ROOF * pct_roof / 100.0)


def leg_ms_for(bw: float) -> float:
    return W_LEG * 1000 / bw


def main() -> None:
    print("=" * 78)
    print("1. anchors: weight caliber and today's leg bandwidth (FP8 only)")
    print("=" * 78)
    print(f"  W_leg      {W_LEG:.4f} GB/rank  (fp8 linear minus mtp)")
    print(f"  leg@roof   {W_LEG * 1000 / ROOF:.2f} ms at {ROOF:.0f} GB/s")
    print(f"  today M=32 {LEG32:.2f} ms = {W_LEG * 1000 / LEG32:.1f} GB/s "
          f"({100 * W_LEG * 1000 / LEG32 / ROOF:.1f}% roof)")
    print(f"  today M=40 {LEG40:.2f} ms = {BW_M40:.1f} GB/s "
          f"({100 * BW_M40 / ROOF:.1f}% roof)   [S122 k=4 arm]")
    print(f"  rest       {REST:.2f} ms  [S121 adopted]")
    print("  NVFP4: REMOVED from the chain (v3) -- no quantization escape.")

    print()
    print("=" * 78)
    print("2. A(k): design values vs S122 measurements")
    print("=" * 78)
    design = {2: 2.718, 3: 3.293, 4: 3.979}
    for k, d in design.items():
        m = A[k]
        print(f"  k={k}: design {d:.3f} -> measured {m:.3f} "
              f"({100 * (m - d) / d:+.1f}%)  [{A_SRC[k]}]")
    print(f"  k=7: {A[7]:.3f}  [{A_SRC[7]}] -- D1/DFlash2 only, and D1 is closed")

    print()
    print("=" * 78)
    print("3. step budget vs the rest floor (the decisive table)")
    print("=" * 78)
    print(f"  {'k':>2} {'M':>3} {'A':>6} {'800 预算':>10} {'1408 预算':>10} "
          f"{'2000 预算':>10} {'1408 预算−rest':>15}")
    for k in (2, 3, 4, 7):
        print(f"  {k:>2} {M[k]:>3} {A[k]:6.3f} {budget(800, k):8.2f}ms "
              f"{budget(1408, k):8.2f}ms {budget(2000, k):8.2f}ms "
              f"{budget(1408, k) - REST:+13.2f}ms")
    print(f"\n  rest floor = {REST:.2f} ms [S121 adopted]")
    print("  every 1408 row is NEGATIVE: today's rest alone exceeds the budget.")
    print(f"  even k=7 leaves only {budget(1408, 7) - REST:+.2f} ms -- and D1 (M=64)")
    print("  is closed (see section 6), so k=7 is not a live option anyway.")

    print()
    print("=" * 78)
    print("4. rest budget left by a leg at X% of roof (fp8)")
    print("=" * 78)
    for target in (800, 1408, 2000):
        print(f"  --- {target} t/s ---")
        print(f"  {'k':>2} {'预算':>9} | " +
              " | ".join(f"腿@{p}%roof" for p in (100, 50, 25)) + " | 现状腿")
        for k in (2, 3, 4, 7):
            b = budget(target, k)
            cells = [f"{b - leg_at(p):+9.2f}" for p in (100, 50, 25)]
            now_leg = LEG32 if k == 3 else (LEG40 if k == 4 else None)
            now = f"{b - now_leg:+9.2f}" if now_leg else "      n/a"
            print(f"  {k:>2} {b:8.2f}ms | " + " | ".join(cells) + f" | {now}")
        print()

    print("=" * 78)
    print("5. required leg bandwidth at a given rest (FP8, M=32 / k=3)")
    print("=" * 78)
    print(f"  {'target':>6} {'预算':>9} | " +
          " | ".join(f"{'rest=' + str(r):>17}" for r in (8.0, 12.0, 24.7, 38.19)))
    for t in TARGETS:
        b = budget(t, 3)
        cells = []
        for r in (8.0, 12.0, 24.7, 38.19):
            leg = b - r
            if leg <= 0:
                cells.append(f"{'预算已用尽':>17}")
            else:
                bw = W_LEG * 1000 / leg
                cells.append(f"{bw:8.1f} ({100 * bw / ROOF:3.0f}%)")
        print(f"  {t:>6} {b:8.2f}ms | " + " | ".join(cells))
    print("\n  2000 needs 1044 GB/s at rest=8 -- 132% of DRAM peak: IMPOSSIBLE in fp8.")
    print("  That is the whole reason NVFP4 existed; with it removed, 2000 is closed.")

    print()
    print("=" * 78)
    print("6. D1 (DFlash2, M=64) falsifier: the family's own bandwidth decay")
    print("=" * 78)
    print(f"  measured decay per doubling of M = {DECAY:.3f} "
          f"({BW_M8:.1f} -> {BW_M16:.1f} GB/s)")
    pred40 = BW_M16 * DECAY ** math.log2(40 / 16)
    print(f"  check against S122's M=40 arm: {BW_M16:.1f} x {DECAY:.3f}^"
          f"log2(40/16) = {pred40:.1f} GB/s vs measured {BW_M40:.1f}")
    print(f"    => the 0.546/doubling line OVER-predicts by "
          f"{100 * pred40 / BW_M40 - 100:.0f}%: the real decay is STEEPER.")
    fit = (BW_M40 / BW_M16) ** (1 / math.log2(40 / 16))
    print(f"    fitted decay from the two measured points (M=16, M=40) = {fit:.3f}/doubling")
    print("    both are used below; the steeper (fitted) one is the honest default.")
    fit = (BW_M40 / BW_M16) ** (1 / math.log2(40 / 16))
    for m in (40, 48, 56, 64):
        bw_opt = BW_M40 * DECAY ** math.log2(m / 40)
        bw_fit = BW_M40 * fit ** math.log2(m / 40)
        print(f"    M={m}: {bw_fit:5.1f} GB/s (fitted) | {bw_opt:5.1f} (optimistic) "
              f"-> leg {W_LEG * 1000 / bw_fit:7.1f} | {W_LEG * 1000 / bw_opt:7.1f} ms")
    leg64 = W_LEG * 1000 / (BW_M40 * fit ** math.log2(64 / 40))
    print(f"\n  D1 needs M=64: extrapolated leg {leg64:.0f} ms")
    for t in (800, 1000, 1408):
        b = budget(t, 7)
        print(f"    {t}@k=7 step budget {b:6.2f} ms -> leg is {leg64 / b:5.1f}x the budget")
    print(f"  even at the best bandwidth ever measured ({BW_M8:.1f} GB/s, an M=8 "
          f"number that does not transfer to M=64):")
    print(f"    leg {leg_ms_for(BW_M8):.2f} ms -> 800@k=7 leaves "
          f"{budget(800, 7) - leg_ms_for(BW_M8):+.2f} ms for rest")

    print()
    print("=" * 78)
    print("7. realizable ceiling: leg bandwidth ladder (rest taken at 8 ms)")
    print("=" * 78)
    print(f"  {'leg GB/s':>9} {'%roof':>6} {'leg ms':>8} {'step':>8} "
          f"{'tok/s':>7}   source")
    ladder = [
        (58.4, "measured: M=32 trace leg (S119 T1b)"),
        (98.9, "measured: M=16 MS16 RW2 (S117)"),
        (135.0, "S117 research gate (never reached)"),
        (181.0, "measured: M=8 rows=8 nt=512 (best single-pass ever)"),
        (225.0, "S117 research gate (never reached)"),
        (311.0, "S117 research gate (never reached)"),
        (395.0, "50% roof (assumed ceiling)"),
        (790.0, "100% roof (physical limit)"),
    ]
    for bw, src in ladder:
        leg = leg_ms_for(bw)
        step = leg + 8.0
        print(f"  {bw:9.1f} {100 * bw / ROOF:5.1f}% {leg:7.2f} {step:7.2f} "
              f"{C8 * A[3] * 1000 / step:7.0f}  {src}")
    print("\n  => the best step this stack could plausibly reach is "
          f"{leg_ms_for(BW_M8) + 8:.1f} ms")
    print(f"     = {C8 * A[3] * 1000 / (leg_ms_for(BW_M8) + 8):.0f} tok/s at k=3, "
          f"i.e. {100 * (C8 * A[3] * 1000 / (leg_ms_for(BW_M8) + 8)) / 1408:.0f}% of 1408.")

    print()
    print("=" * 78)
    print("8. target thresholds at rest=8 (what each target would demand)")
    print("=" * 78)
    for t in TARGETS:
        b = budget(t, 3)
        leg = b - 8.0
        if leg <= 0:
            print(f"  {t}: budget {b:6.2f} ms < rest 8 -- impossible regardless")
            continue
        bw = W_LEG * 1000 / leg
        print(f"  {t}: budget {b:6.2f} ms -> leg <= {leg:6.2f} ms = "
              f"{bw:7.1f} GB/s ({100 * bw / ROOF:5.1f}% roof)")

    print()
    print("=" * 78)
    print("9. D3 (2 x TP2) structural ceiling")
    print("=" * 78)
    c4_step = 102.47          # S122 k3b, C=4
    c4_agg = 4 * 3.547 * 1000 / c4_step
    print("  2 engines x C=2 = 4 concurrent streams on ONE host.")
    print(f"  this stack's measured C=4 agg (S122 k3b, step-model) = {c4_agg:.1f} tok/s")
    print("  TP2 legs carry 2x the bytes/rank of TP4, so 2 x TP2 C=2 cannot beat")
    print("  the TP4 C=4 number by much.  Multi-host is out of scope (PCIe only).")
    for t in TARGETS:
        print(f"    {t}: needs ~{t / c4_agg:.0f} hosts of this shape")

    print()
    print("=" * 78)
    print("10. what the surviving levers are worth (all measured)")
    print("=" * 78)
    print(f"  rest {REST:.2f} ms = {100 * REST / (REST + LEG32):.1f}% of the C=8 step "
          f"{REST + LEG32:.2f} ms")
    print("    S120 cut it 44.91 -> 38.19; S121's MAX_KIB=512 absorbed another")
    print("    4.05 ms/step of norm decomposition into the AR fused tail.")
    print(f"    D4's target 8-12 ms is a further -{REST - 12:.1f} ms = "
          f"{100 * (REST - 12) / (REST + LEG32):.1f}% of the step.")
    print(f"  leg  {LEG32:.2f} ms at {W_LEG * 1000 / LEG32:.1f} GB/s "
          f"({100 * W_LEG * 1000 / LEG32 / ROOF:.1f}% roof)")
    print("    THIS is the binding constraint: rest can at best take the step")
    print(f"    from {REST + LEG32:.1f} to {LEG32 + 8:.1f} ms ({C8 * A[3] * 1000 / (LEG32 + 8):.0f} tok/s).")
    print("  cheap wins unrelated to M5:")
    print("    lm_head M-tiled GEMM: takes back the +3.99 ms/step that")
    print("      SMALLM=rocblas currently pays at M=16 (S121 trace), and can beat")
    print("      the triton path -- the only cheap positive on the table.")
    print("    SMALLM rule n<=4096: +1.09 ms @C=4 (S121 trace calibers).")


if __name__ == "__main__":
    main()
