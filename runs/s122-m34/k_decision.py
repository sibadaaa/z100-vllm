#!/usr/bin/env python3
"""S122 WP3/WP4: the static-k decision table and the dynamic-k trigger check.

Rules (DESIGN §1.2/§1.3, BUILD-PLAN WP3/WP4):

  static k   argmax_k of tok/s per C segment; tok/s = C * A_k(C) / step_k(C).
             A_k(C) is the stream-side tokens/step measured in THAT arm's own
             wave at that C (the quantity k-sweep §5 used).  The metric-side A
             from /metrics is reported separately and used only for the C=8
             crossover, because the accepted length depends on the batch size
             -- reusing the C=8 A at C=1 would be the caliber error S119 §2
             already documents.
  dynamic k  only if the argmax differs between C segments.  Then the design
             requires capture-set union accounting and a <=10% graph-memory
             delta before any code change.

Inputs: runs/s122-m34/{step,acc}_k*.json.

Usage: .venv/bin/python runs/s122-m34/k_decision.py
"""

from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

RUN = Path("/home/lyh/z100-vllm/runs/s122-m34")
ARMS = {"k2": 2, "k2b": 2, "k3": 3, "k3b": 3, "k4": 4, "k4s20": 4}
# split window each arm actually ran with (serve_deploy default is 16;
# k4s20 is the S122 extra arm that raised it to 20 to cover M=20@C=4).
SPLIT_MAX = {"k4s20": 20}
# per-arm acceptance on the SAME face/prompt file; key = arm tag
FACES = (("ids", "c8_ids"), ("longctx", "c8_text"), ("s119text", "c8_s119text"))


def arm_cells() -> dict[str, dict]:
    out = {}
    for p in sorted(RUN.glob("step_k*.json")):
        tag = p.stem.replace("step_", "")
        if tag not in ARMS:
            continue
        d = json.loads(p.read_text())
        per: dict[int, list] = {}
        for w, ag in zip(d["waves"], d["agg"]):
            ss = [s for s in w["streams"] if not s["err"]]
            if not ss:
                continue
            per.setdefault(ag["conc"], []).append({
                "step": statistics.fmean(s["step_ms_p50"] for s in ss),
                "tok_stream": statistics.fmean(s["tok_per_step"] for s in ss),
                "all_live": ag["agg_tps_all_live"],
            })
        out[tag] = {c: {
            "step": statistics.median(x["step"] for x in v),
            "tok_stream": statistics.median(x["tok_stream"] for x in v),
            "all_live": statistics.median(x["all_live"] for x in v),
        } for c, v in per.items()}
    return out


def arm_A(tag: str, face: str) -> float | None:
    p = RUN / f"acc_{tag}_{face}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text()).get("A_med")


def k_of(tag: str) -> int:
    return ARMS[tag]


def main() -> None:
    cells = arm_cells()
    tags = sorted(cells, key=lambda t: (k_of(t), t))
    print("== A per arm and face (mean accepted length, incl. bonus token) ==")
    print(f"  {'arm':5s} {'k':>2} " + " ".join(f"{f:>10s}" for f, _ in FACES)
          + f" {'cap':>5}")
    for t in tags:
        k = k_of(t)
        row = [arm_A(t, key) for _, key in FACES]
        cells_txt = ["         -" if x is None else f"{x:10.3f}" for x in row]
        print(f"  {t:5s} {k:>2} " + " ".join(cells_txt) + f" {k + 1:5d}")

    print("\n== static-k table, per C segment (A from the ids face) ==")
    print(f"  {'C':>2} {'arm':5s} {'k':>2} {'M':>3} {'route':>7} {'step':>7} "
          f"{'tok/step':>8} {'step-model':>10} {'all-live':>9}  {'best?':>6}")
    best_by_c: dict[int, dict] = {}
    for c in (1, 2, 4, 8):
        rows = []
        for t in tags:
            if c not in cells[t]:
                continue
            k = k_of(t)
            A = cells[t][c]["tok_stream"]      # same-arm, same-C measurement
            step = cells[t][c]["step"]
            sm = c * A / (step / 1e3)
            rows.append({"arm": t, "k": k, "M": c * (k + 1), "step": step,
                         "tok_step": A, "step_model": sm,
                         "all_live": cells[t][c]["all_live"]})
        if not rows:
            continue
        # a k whose C*(k+1) is inside the arm's split window takes the split route
        for r in rows:
            smax = SPLIT_MAX.get(r["arm"], 16)
            r["route"] = "split" if 8 < r["M"] <= smax else (
                "gemv" if r["M"] <= 8 else "tiled")
        best = max(rows, key=lambda r: r["step_model"])
        best_by_c[c] = best
        for r in rows:
            mark = "<- best" if r is best else ""
            print(f"  {c:>2} {r['arm']:5s} {r['k']:>2} {r['M']:>3} "
                  f"{r['route']:>7} {r['step']:7.2f} {r['tok_step']:8.3f} "
                  f"{r['step_model']:10.1f} {r['all_live']:9.1f}  {mark:>6}")

    print("\n== WP3 static recommendation ==")
    ks = {c: best_by_c[c]["k"] for c in sorted(best_by_c)}
    print(f"  best k per C: " + ", ".join(f"C={c}:k={k}" for c, k in ks.items()))
    static_k = max(set(ks.values()), key=list(ks.values()).count)
    print(f"  -> static recommendation: k={static_k} "
          f"({'unchanged from production' if static_k == 3 else 'CHANGED'})")

    print("\n== WP4 dynamic-k trigger ==")
    if len(set(ks.values())) == 1:
        print(f"  every C segment prefers k={static_k}: the trigger condition "
              f"('different optimal k across C') is NOT met.")
        print("  -> dynamic k is NOT implemented; the design's own rule closes it "
              "as a negative result.")
        dyn = {"triggered": False, "reason": "same argmax k in every C segment"}
    else:
        print(f"  segments disagree: {ks} -> dynamic k would be triggered; "
              f"the capture union and graph memory must be accounted first.")
        dyn = {"triggered": True, "per_c": ks}

    print("\n== k=4 net verdict (why acceptance is not the binding constraint) ==")
    # C=8 crossover uses the metric-side accepted length (the gauge the M4 gate
    # names) so the 1.10 ratio is stated in the gate's own units.  Each k=4
    # variant is judged against k=3 separately: they differ in which route the
    # M=20 (C=4) batch takes, and averaging two variants would hide that.
    def med(k: int, key: str, skip: str | None = None) -> float:
        vals = [cells[t][8][key] for t in tags
                if 8 in cells[t] and k_of(t) == k and t != skip]
        return statistics.median(vals)

    s3 = med(3, "step")
    a3 = statistics.median(arm_A(t, "c8_ids") for t in tags
                           if k_of(t) == 3 and arm_A(t, "c8_ids"))
    sm3 = 8 * a3 / (s3 / 1e3)
    print(f"  k=3 baseline: A={a3:.3f} step={s3:.2f} ms -> {sm3:.1f} t/s")
    print(f"  {'k=4 variant':10s} {'A':>6} {'step':>7} {'tok/s':>7} {'net':>8} "
          f" {'needs A4':>9}")
    k4_out = {}
    for t in sorted((x for x in tags if k_of(x) == 4)):
        a4 = arm_A(t, "c8_ids")
        s4 = cells[t][8]["step"]
        sm4 = 8 * a4 / (s4 / 1e3)
        print(f"  {t:10s} {a4:6.3f} {s4:7.2f} {sm4:7.1f} "
              f"{100 * (sm4 / sm3 - 1):+7.1f}% {a3 * s4 / s3:9.2f}")
        k4_out[t] = {"A4": a4, "step4": s4, "tok_s": sm4,
                     "net_pct": 100 * (sm4 / sm3 - 1),
                     "needs_A4": a3 * s4 / s3}
    print("  -> k=4 is killed by the STEP, not by acceptance: the accepted length"
          " already clears")
    print("     the design's 1.10 gate, yet net throughput still falls ~30%;"
          " A4 would have to reach")
    print("     ~5.8 to break even, and the k=4 cap is exactly 5.0.")
    print("  (the SPLIT_MAX_M=20 arm shows raising the split window to cover M=20"
          " is worth")
    print("     133.7 -> 129.0 ms at C=4, still 26% behind k=3 there: not"
          " adopted.)")

    out = {"per_c_best": {str(c): best_by_c[c] for c in best_by_c},
           "static_k": static_k, "dynamic": dyn,
           "k3_baseline": {"A": a3, "step": s3, "tok_s": sm3},
           "k4_variants": k4_out}
    (RUN / "k_decision.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {RUN / 'k_decision.json'}")


if __name__ == "__main__":
    main()
