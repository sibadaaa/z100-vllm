#!/usr/bin/env python3
"""S119 T3: cache-root decision under the pre-registered rule.

Rule (BUILD-PLAN WP4, written before the data was taken):
  |med(g2) - med(fresh)| < 2 * max(intra-round spread)  -> no conclusion,
  production root stays.
Also reports the cold-start durations as the only measurable proxy for the
"133 GB scan" hypothesis.
"""

from __future__ import annotations

import json
import re
import statistics

RUN = "/home/lyh/z100-vllm/runs/s119-m0"


def round_stats(name: str, path: str) -> dict:
    d = json.load(open(path))
    steps = [a["mean_step_p50_ms"] for a in d["agg"]]
    toks = [a["mean_tok_per_step"] for a in d["agg"]]
    return {
        "name": name,
        "n": len(steps),
        "steps": steps,
        "med": statistics.median(steps),
        "spread": max(steps) - min(steps),
        "rel_spread": (max(steps) - min(steps)) / statistics.median(steps),
        "tok_med": statistics.median(toks),
        "tok": toks,
    }


def cold_starts() -> list[tuple[str, int]]:
    out = []
    for line in open(f"{RUN}/wp4_roots.log", encoding="utf-8"):
        m = re.search(r"cold start (\d+)s", line)
        if m:
            out.append(("cold", int(m.group(1))))
    return out


def verify_log_roots() -> list[str]:
    return [ln.strip() for ln in open(f"{RUN}/wp4_roots.log", encoding="utf-8")
            if ln.startswith("[wp4] root ->")]


def main() -> None:
    g2a = round_stats("g2a", f"{RUN}/root_g2a.json")
    fresh = round_stats("fresh", f"{RUN}/root_fresh.json")
    g2b = round_stats("g2b", f"{RUN}/root_g2b.json")

    print("== T3 rounds (C=4, 2048in/512out, 3 reps each, one lifecycle) ==")
    for r in (g2a, fresh, g2b):
        print(f"  {r['name']:5s} n={r['n']} step {r['steps'][0]:.2f}/"
              f"{r['steps'][1]:.2f}/{r['steps'][2]:.2f} ms  med {r['med']:.2f}"
              f"  intra-round spread {r['spread']:.2f} ms "
              f"({100 * r['rel_spread']:.3f}%)  tok/step med {r['tok_med']:.3f}")

    diff = abs(g2a["med"] - fresh["med"])
    gate = 2 * max(g2a["spread"], fresh["spread"])
    rel = diff / g2a["med"] * 100
    print("\n== pre-registered rule ==")
    print(f"  |med(g2) - med(fresh)| = {diff:.2f} ms ({rel:.3f}%)")
    print(f"  2 x max(intra-round spread) = {gate:.2f} ms")
    verdict = ("NO CONCLUSION -> production root stays g2"
               if diff < gate else "SEPARATED -> report, decision belongs to S122/user")
    print(f"  verdict: {verdict}")

    starts = cold_starts()
    # g2b is the closing control: the root is back to g2, so it must land on
    # the g2a median again; if it does, the 0.13 ms g2/fresh difference is not a
    # root effect (it is smaller than the restart-to-restart repeatability too).
    print("\n== g2 repeatability across the two g2 rounds (same root) ==")
    rep = abs(g2a["med"] - g2b["med"])
    print(f"  g2a med {g2a['med']:.2f} vs g2b med {g2b['med']:.2f} = "
          f"{rep:.2f} ms ({100 * rep / g2a['med']:.3f}%)")
    print(f"  g2/fresh difference {diff:.2f} ms vs g2/g2 repeatability "
          f"{rep:.2f} ms -> "
          f"{'root effect is inside the noise' if diff <= max(rep, gate) else 'root effect larger than g2/g2 noise'}")

    print("\n== cold-start proxy (the only measurable form of the 133 GB scan) ==")
    for i, (_, secs) in enumerate(starts, 1):
        print(f"  start {i}: {secs} s")
    if starts:
        vals = [s for _, s in starts]
        print(f"  spread {min(vals)}-{max(vals)} s = "
              f"{100 * (max(vals) / min(vals) - 1):.1f}%")
    print("\n== root transitions recorded in the log ==")
    for ln in verify_log_roots():
        print("  " + ln)

    print("\n== sanity: is the fresh round really reading a different root? ==")
    print("  the two medians differ by "
          f"{diff:.2f} ms while the intra-round spreads are "
          f"{g2a['spread']:.2f}/{fresh['spread']:.2f} ms, and the cold-start "
          f"times differ by "
          f"{(starts[1][1] - starts[0][1]) if len(starts) > 1 else 0} s "
          "(a cold root must rebuild the compile cache; a warm one must not)")


if __name__ == "__main__":
    main()
