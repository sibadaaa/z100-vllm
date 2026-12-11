"""S127 WP2 verdict: recompute every claim from the raw service JSONs.

Reads wp2_{base,gate}_r*.json + prof/summary.json and prints the pre-registered
gates (design §5): C=8 save >= 6.0 ms/step with one direction, C=1/C=2 sentinel
bitwise, C=4 within +-1.0 ms.  Nothing here is typed in by hand.

Usage:  .venv/bin/python docs/perf/data/s127/wp2_verdict.py
"""

from __future__ import annotations

import glob
import json
import statistics

D = "/home/lyh/z100-vllm/docs/perf/data/s127"
GATE_SAVE = 6.0
GATE_C4 = 1.0


def main() -> None:
    base = [json.load(open(p)) for p in sorted(glob.glob(f"{D}/wp2_base_r*.json"))]
    gate = [json.load(open(p)) for p in sorted(glob.glob(f"{D}/wp2_gate_r*.json"))]
    b8 = [x["c8"]["agg"]["mean_step_p50_ms"] for x in base]
    g8 = [x["c8"]["agg"]["mean_step_p50_ms"] for x in gate]
    b4 = [x["c4"]["agg"]["mean_step_p50_ms"] for x in base]
    g4 = [x["c4"]["agg"]["mean_step_p50_ms"] for x in gate]
    bt = [x["c8"]["agg"]["agg_tps_all_live"] for x in base]
    gt = [x["c8"]["agg"]["agg_tps_all_live"] for x in gate]

    print(f"[C=8] base {[round(v, 2) for v in b8]}")
    print(f"      gate {[round(v, 2) for v in g8]}")
    bm, gm = statistics.median(b8), statistics.median(g8)
    save = bm - gm
    print(f"      medians {bm:.2f} -> {gm:.2f} ms/step  save {save:.2f} "
          f"({100 * save / bm:.2f}%)  gain {bm / gm:.4f}x")
    print(f"      step-model tok/s base {bm and 8 * statistics.median([x['c8']['agg']['mean_tok_per_step'] for x in base]) / bm * 1000:.1f}"
          f"  gate {8 * statistics.median([x['c8']['agg']['mean_tok_per_step'] for x in gate]) / gm * 1000:.1f}")
    print(f"      all-live tok/s base {[round(v, 1) for v in bt]} med "
          f"{statistics.median(bt):.1f}")
    print(f"                    gate {[round(v, 1) for v in gt]} med "
          f"{statistics.median(gt):.1f}  (+{100 * (statistics.median(gt) / statistics.median(bt) - 1):.1f}%)")
    worst = min(b - g for b in b8 for g in g8)
    print(f"      worst-case pair save {worst:.2f} ms/step  "
          f"gate(>={GATE_SAVE}) {'PASS' if worst >= GATE_SAVE else 'FAIL'}")

    print(f"[C=4] base {[round(v, 2) for v in b4]} med {statistics.median(b4):.2f}")
    print(f"      gate {[round(v, 2) for v in g4]} med {statistics.median(g4):.2f}"
          f"  delta {statistics.median(g4) - statistics.median(b4):+.2f} ms  "
          f"gate(|d|<={GATE_C4}) "
          f"{'PASS' if abs(statistics.median(g4) - statistics.median(b4)) <= GATE_C4 else 'FAIL'}")

    print("[sentinels] C=1/C=2 greedy md5, base vs gate")
    ok = True
    for c in ("c1", "c2"):
        b = [m for x in base if c in x["sentinel"]
             for w in x["sentinel"][c] for m in w["md5"]]
        g = [m for x in gate if c in x["sentinel"]
             for w in x["sentinel"][c] for m in w["md5"]]
        same = sorted(set(b)) == sorted(set(g)) and len(set(b)) == len(set(b))
        ok &= same
        print(f"      {c}: base {sorted(set(b))}")
        print(f"           gate {sorted(set(g))}  identical={same}")
    print(f"      sentinel gate {'PASS' if ok else 'FAIL'}")

    prof = json.load(open(f"{D}/prof/summary.json"))
    fb = prof["s127base"]["face_ms_per_step"]
    fg = prof["s127gate"]["face_ms_per_step"]
    print(f"[trace] w8a16 face {fb:.2f} -> {fg:.2f} ms/step  "
          f"save {fb - fg:.2f} ({100 * (fb - fg) / fb:.2f}%)  "
          f"gain {fb / fg:.4f}x")
    print(f"[trace] base tiles { {k: round(v['n']/prof['s127base']['steps'], 1) for k, v in prof['s127base']['by'].items()} }")
    print(f"[trace] gate tiles { {k: round(v['n']/prof['s127gate']['steps'], 1) for k, v in prof['s127gate']['by'].items()} }")
    print(f"\n[VERDICT] main gate (>= {GATE_SAVE} ms/step, one direction): "
          f"{'PASS' if worst >= GATE_SAVE else 'FAIL'}  |  sentinels "
          f"{'PASS' if ok else 'FAIL'}  |  C=4 "
          f"{'PASS' if abs(statistics.median(g4) - statistics.median(b4)) <= GATE_C4 else 'FAIL'}")


if __name__ == "__main__":
    main()
