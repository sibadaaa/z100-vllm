"""S126 WP0: PMC counters for the M=32 tiled arm, collected into one table.

Reads the per-shape ``xprof`` captures under ``docs/perf/data/s126/xprof/``
(produced by ``wp0_xprof.sh``) and prints the fields the design's H-occ test
needs: waves (grid / 60 CU), GPUBusy, MemUnitBusy, FetchSize+WriteSize,
effective bandwidth, VGPR/SGPR/LDS and VALUUtilization.

Usage:
    .venv/bin/python docs/perf/data/s126/wp0_counters.py
"""

from __future__ import annotations

import collections
import glob
import os
import re
import statistics

PAT = "docs/perf/data/s126/xprof/*/results.txt"
# V100-class LDS per CU on gfx906 is 64 KiB; 60 CUs (measured with rocminfo).
CU = 60


def main() -> None:
    print(f"{'shape':16s} {'grid.x':>7s} {'CTA':>5s} {'waves':>5s} {'dur us':>8s} "
          f"{'MB':>7s} {'GB/s':>6s} {'GPUBusy':>7s} {'MemBusy':>7s} "
          f"{'L2hit':>5s} {'VGPR':>4s} {'LDS':>6s} {'VALU%':>5s}")
    for path in sorted(glob.glob(PAT)):
        name = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            txt = f.read()
        rows = re.split(r"^dispatch\[", txt, flags=re.M)[1:]
        vals = []
        for r in rows:
            def num(key, cast=float):
                m = re.search(rf"{key} ?\(([-0-9.eE+]+)\)", r)
                return cast(m.group(1)) if m else None
            m = re.search(r"grd\((\d+),", r)
            grid = int(m.group(1)) if m else 0
            b = re.search(r"begin_ns\((\d+)\), end_ns\((\d+)\)", r)
            dur = (int(b.group(2)) - int(b.group(1))) / 1e3 if b else 0.0
            vals.append(dict(
                grid=grid, dur=dur,
                gpu=num("GPUBusy"), mem=num("MemUnitBusy"),
                fetch=num("FetchSize"), write=num("WriteSize"),
                l2=num("L2CacheHit"), valu=num("VALUUtilization"),
                vgpr=int(re.search(r"vgpr\((\d+)\)", r).group(1)),
                lds=int(re.search(r"lds\((\d+)\)", r).group(1)),
            ))
        # A capture can hold more than one shape when the substring matches two
        # entries (``down_mlp`` also matches ``down_mlp_rowpar``); keep the
        # largest grid group and take medians inside it (adjacent-dispatch
        # counter bleed makes means unsafe).
        groups = collections.defaultdict(list)
        for v in vals:
            groups[v["grid"]].append(v)
        grid, vals = max(groups.items(), key=lambda kv: len(kv[1]))
        cta = grid // 256          # threads per CTA = 256 in every W8A16 tile
        med = {k: statistics.median([v[k] for v in vals if v[k] is not None])
               for k in ("dur", "gpu", "mem", "fetch", "write", "l2", "valu")}
        vgpr, lds = vals[0]["vgpr"], vals[0]["lds"]
        mib = (med["fetch"] + med["write"]) / 1024.0
        gbs = (med["fetch"] + med["write"]) * 1024 / (med["dur"] * 1e-6) / 1e9
        print(f"{name:16s} {grid:7d} {cta:5d} {cta / CU:5.2f} {med['dur']:8.1f} "
              f"{mib:7.2f} {gbs:6.1f} {med['gpu']:7.0f} {med['mem']:7.0f} "
              f"{med['l2']:5.0f} {vgpr:4d} {lds:6d} {med['valu']:5.0f}")


if __name__ == "__main__":
    main()
