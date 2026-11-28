"""S127 WP2: kernel-level attribution of the service A/B (why 14.7 ms/step).

Both arms' C=8 traces (8 annotated steps each, same seed/wave) are bucketed by
the W8A16 tile instantiation, which is the only thing the gate changes.

Usage:
    .venv/bin/python docs/perf/data/s127/wp2_trace.py
"""

from __future__ import annotations

import collections
import glob
import gzip
import json
import statistics

PROF = "/home/lyh/z100-vllm/docs/perf/data/s127/prof"


def tile(name: str) -> str:
    """``<BK, BM, BN, TM, TN>`` of a w8a16 instantiation (or '' for others)."""
    i = name.find("<")
    return name[i:i + 22].split(", c10")[0] if i >= 0 else ""


def load(tag: str) -> dict:
    path = glob.glob(f"{PROF}/{tag}_rank0.*.trace.json.gz")[0]
    d = json.load(gzip.open(path))
    ev = [e for e in d["traceEvents"]
          if e.get("cat") == "kernel" and e.get("dur", 0) > 0]
    ann = sorted((e for e in d["traceEvents"]
                  if e.get("cat") == "gpu_user_annotation"
                  and "generation_" in e.get("name", "")), key=lambda e: e["ts"])
    w8 = [e for e in ev if "w8a16" in e["name"]]
    by: dict[str, list[int]] = collections.defaultdict(list)
    for e in w8:
        by[tile(e["name"])].append(e["dur"])
    return {"path": path, "n_steps": len(ann), "n_kernel": len(ev), "by": by}


def main() -> None:
    res = {}
    for tag in ("s127base", "s127gate"):
        r = load(tag)
        res[tag] = r
        steps = r["n_steps"]
        print(f"== {tag}  steps={steps} kernels={r['n_kernel']}")
        for k, v in sorted(r["by"].items(), key=lambda kv: -sum(kv[1])):
            print(f"   cfg{k:22s} n={len(v):5d} ({len(v)/steps:6.1f}/step) "
                  f"mean {statistics.fmean(v):7.1f} us  "
                  f"total {sum(v)/1e3/steps:7.2f} ms/step")
        tot = sum(sum(v) for v in r["by"].values()) / 1e3 / steps
        print(f"   face total {tot:.2f} ms/step")
        r["face_ms_per_step"] = tot

    b, g = res["s127base"]["face_ms_per_step"], res["s127gate"]["face_ms_per_step"]
    print(f"\nface {b:.2f} -> {g:.2f} ms/step  save {b - g:.2f} ms "
          f"({100 * (b - g) / b:.2f}%)  gain {b / g:.4f}x")
    # Per-tile roll-up check: every cfg2 launch (65/step) became cfg1.
    nb = {k: len(v) / res["s127base"]["n_steps"]
          for k, v in res["s127base"]["by"].items()}
    ng = {k: len(v) / res["s127gate"]["n_steps"]
          for k, v in res["s127gate"]["by"].items()}
    print(f"launches/step base={ {k: round(v,1) for k, v in nb.items()} }")
    print(f"launches/step gate={ {k: round(v,1) for k, v in ng.items()} }")
    with open(f"{PROF}/summary.json", "w") as fh:
        json.dump({t: {"path": r["path"], "steps": r["n_steps"],
                       "face_ms_per_step": r["face_ms_per_step"],
                       "by": {k: {"n": len(v), "mean_us": statistics.fmean(v),
                                  "total_ms_per_step":
                                      sum(v) / 1e3 / r["n_steps"]}
                              for k, v in r["by"].items()}}
                   for t, r in res.items()}, fh, indent=1)


if __name__ == "__main__":
    main()
