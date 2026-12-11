"""S127 WP2: one measurement block on ONE arm (the service is single-tenant).

Two service arms cannot coexist on the same 4 cards (TP4 x 0.85 util), so the
A/B is run as alternating blocks: each block is a fresh cold start of one arm
with its own env, measures, and exits.  The driver shell pairs the blocks.

Usage:
    .venv/bin/python docs/perf/data/s127/wp2_block.py \
        --base http://127.0.0.1:8010 --arm base --round 0 \
        --c8-gen 384 --c4-gen 384 --out docs/perf/data/s127/wp2_base_r0.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys

sys.path.insert(0, "/home/lyh/z100-vllm/runs/conc-tp4-20261122")
from probe_conc import run_wave, agg_metrics  # noqa: E402


def wave(base: str, conc: int, gen: int, seed0: int) -> dict:
    w = run_wave(base, conc, 2048, gen, seed0)
    ag = agg_metrics(w)
    mds = [s["text_md5"] for s in w["streams"]]
    steps = [s["step_ms_p50"] for s in w["streams"] if s["step_ms_p50"]]
    return {
        "conc": conc, "gen": gen, "seed0": seed0, "agg": ag,
        "md5": mds,
        "md5_join": hashlib.md5("".join(mds).encode()).hexdigest(),
        "step_ms_p50_streams": steps,
        "step_ms_p50_mean": statistics.fmean(steps) if steps else None,
        "errors": w["errors"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--fp", default="")
    ap.add_argument("--gate", default="")
    ap.add_argument("--c8-gen", type=int, default=384)
    ap.add_argument("--c4-gen", type=int, default=384)
    ap.add_argument("--sentinels", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    res = {"arm": a.arm, "round": a.round, "fp": a.fp, "gate": a.gate,
           "base": a.base, "sentinel": {}, "c8": None, "c4": None}
    if a.sentinels:
        for c, seed in ((1, 5000), (2, 6000)):
            waves = [wave(a.base, c, 64, seed + r * 1000) for r in range(2)]
            res["sentinel"][f"c{c}"] = waves
            mds = [m for w in waves for m in w["md5"]]
            print(f"[{a.arm}] C={c} sentinel md5={mds} "
                  f"step={[round(w['step_ms_p50_mean'], 2) for w in waves]}",
                  flush=True)
    res["c8"] = wave(a.base, 8, a.c8_gen, 7300 + a.round * 100)
    ag = res["c8"]["agg"]
    print(f"[{a.arm}] r{a.round} C=8 step_p50={ag['mean_step_p50_ms']:.2f} ms "
          f"tok/s={ag['agg_tps_all_live']:.1f} "
          f"tok/step={ag['mean_tok_per_step']:.3f} "
          f"tpot={ag['mean_tpot_ms']:.2f} md5={res['c8']['md5_join'][:8]}",
          flush=True)
    res["c4"] = wave(a.base, 4, a.c4_gen, 8300 + a.round * 100)
    ag = res["c4"]["agg"]
    print(f"[{a.arm}] r{a.round} C=4 step_p50={ag['mean_step_p50_ms']:.2f} ms "
          f"tok/s={ag['agg_tps_all_live']:.1f} md5={res['c4']['md5_join'][:8]}",
          flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
