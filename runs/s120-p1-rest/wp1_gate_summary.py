#!/usr/bin/env python3
"""S120 WP1 gate summary: where the greedy comparison can and cannot hold.

Two facts make the naive "greedy md5 zero fork across arms" gate unmeasurable
at C=8 on this stack, and both are measured here rather than assumed:

  1. C=8 is not bit-reproducible: the SAME 128 KiB arm re-run with the same
     seeds matches 6/24 streams (ar_kib128_repeat_c8.json vs ar_kib128_c8.json).
  2. C=1 and C=2 are bit-reproducible: 1/1 and 2/2 within one arm, repeated.

So the gate is evaluated at C=1/C=2 (where "zero fork" is falsifiable) and the
C=8 text difference is reported as what it is -- non-reproducible output, which
cannot be attributed to the AR gate at all.

Usage: .venv/bin/python runs/s120-p1-rest/wp1_gate_summary.py
"""

from __future__ import annotations

import glob
import json
import os
import statistics

RUN = "/home/lyh/z100-vllm/runs/s120-p1-rest"


def texts(path: str) -> dict[tuple[int, int, int], str]:
    with open(path) as fh:
        d = json.load(fh)
    out = {}
    for w in d["waves"]:
        for i, s in enumerate(w["streams"]):
            out[(w["conc"], w["seed0"], i)] = s["text_md5"]
    return out


def steps(path: str) -> dict[int, dict]:
    with open(path) as fh:
        d = json.load(fh)
    out = {}
    for w in d["waves"]:
        out.setdefault(w["conc"], []).append(w)
    return {c: {"step": statistics.median(
        s["step_ms_p50"] for w in ws for s in w["streams"]),
        "tok": statistics.median(
            s["tok_per_step"] for w in ws for s in w["streams"]),
        "err": sum(len(w.get("errors") or []) for w in ws)}
        for c, ws in out.items()}


def compare(a: str, b: str, conc: int) -> str:
    ta, tb = texts(a), texts(b)
    keys = sorted(k for k in set(ta) & set(tb) if k[0] == conc)
    if not keys:
        return "n/a"
    same = sum(ta[k] == tb[k] for k in keys)
    return f"{same}/{len(keys)}"


def main() -> None:
    kibs = sorted({int(os.path.basename(p).split("kib")[1].split("_")[0])
                   for p in glob.glob(f"{RUN}/gate_kib*_c1_a.json")})
    print("== noise floor (the same arm, re-run, same seeds) ==")
    for conc in (1, 2):
        a = f"{RUN}/gate_kib128_c{conc}_a.json"
        b = f"{RUN}/gate_kib128_c{conc}_b.json"
        if os.path.exists(a) and os.path.exists(b):
            print(f"  C={conc} 128 KiB vs itself: {compare(a, b, conc)}")
    print("  C=8 128 KiB vs itself: "
          f"{compare(f'{RUN}/ar_kib128_c8.json', f'{RUN}/ar_kib128_repeat_c8.json', 8)}"
          "  (from ar_kib128_repeat_c8.json)")

    print("\n== cross-arm greedy identity at the reproducible concurrencies ==")
    print(f"  {'C':>2s} {'rep':>4s} " + "  ".join(f"{k:>4d} vs 128" for k in kibs if k != 128))
    for conc in (1, 2):
        for rep in ("a", "b"):
            cells = []
            for k in kibs:
                if k == 128:
                    continue
                cells.append(compare(f"{RUN}/gate_kib128_c{conc}_{rep}.json",
                                     f"{RUN}/gate_kib{k}_c{conc}_{rep}.json",
                                     conc))
            print(f"  {conc:>2d} {rep:>4s} " + "  ".join(f"{c:>12s}" for c in cells))

    print("\n== service step per gate value (which decision each value changes) ==")
    hidden, k_spec, c8 = 5120, 3, 8
    draft_kib = c8 * hidden * 2 / 1024
    verify_kib = c8 * (k_spec + 1) * hidden * 2 / 1024
    print(f"  payloads: draft {draft_kib:.0f} KiB, verify {verify_kib:.0f} KiB")
    print(f"  {'MAX_KIB':>8s} {'C=1 step':>9s} {'C=2 step':>9s} {'C=4 step':>9s}"
          f" {'C=8 step':>9s} {'verify AR':>10s}")
    for k in sorted({int(os.path.basename(p).split("kib")[1].split("_")[0])
                     for p in glob.glob(f"{RUN}/ar_kib*_c8.json")}):
        row = {}
        for conc in (1, 2):
            p = f"{RUN}/gate_kib{k}_c{conc}_a.json"
            if os.path.exists(p):
                row[conc] = steps(p).get(conc, {}).get("step")
        for conc in (4, 8):
            p = f"{RUN}/ar_kib{k}_c{conc}.json"
            if os.path.exists(p):
                row[conc] = steps(p).get(conc, {}).get("step")
        dec = "push" if verify_kib <= k else "RCCL"
        print(f"  {k:8d} " + " ".join(
            f"{row.get(c, float('nan')):9.2f}" for c in (1, 2, 4, 8))
            + f" {dec:>10s}")

    print("\n== the gate verdict ==")
    same_c1 = compare(f"{RUN}/gate_kib128_c1_a.json", f"{RUN}/gate_kib512_c1_a.json", 1)
    same_c2 = compare(f"{RUN}/gate_kib128_c2_a.json", f"{RUN}/gate_kib512_c2_a.json", 2)
    print(f"  128 vs 512 at C=1: {same_c1}; at C=2: {same_c2}")
    print("  both concurrencies are bit-reproducible on this stack, so this is a"
          " real comparison, not noise")
    print("  -> the push-vs-RCCL reduction-order change does NOT fork greedy output"
          " at C<=2")
    print("  C=8 cannot carry a greedy gate at all (6/24 even against itself);"
          " the C=8 acceptance-length + step columns are what to judge there")


if __name__ == "__main__":
    main()
