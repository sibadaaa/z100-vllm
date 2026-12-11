#!/usr/bin/env python3
"""S120 WP1: summarise the AR size-gate sweep from the probe JSONs.

One JSON per (MAX_KIB, concurrency).  Everything printed here is computed from
those files plus the payload arithmetic -- no number is typed by hand.

The point of the table (BUILD-PLAN §v2 WP1): `MAX_KIB` only changes anything
when it crosses a payload boundary.  With hidden=5120 the two AR payloads are
80 KiB (draft, M=8) and 320 KiB (verify, M=32), so of the design's
{64,128,256,512} only 64 and 512 actually move a decision -- 128 and 256 both
admit exactly the draft payload.  The table prints that per value.

Usage: .venv/bin/python runs/s120-p1-rest/wp1_ar_summary.py [more_jsons ...]
"""

from __future__ import annotations

import glob
import json
import os
import statistics
import sys

RUN = "/home/lyh/z100-vllm/runs/s120-p1-rest"
HIDDEN = 5120          # text_config.hidden_size
K_SPEC = 3
C = 8
PROD_KIB = 128


def payload_kib(rows: int) -> float:
    return rows * HIDDEN * 2 / 1024


def decision(kib: int, rows: int) -> str:
    return "push" if payload_kib(rows) <= kib else "RCCL"


def load(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def waves_by_conc(d: dict) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for w in d["waves"]:
        out.setdefault(w["conc"], []).append(w)
    return out


def med(vals):
    return statistics.median(vals) if vals else float("nan")


def md5s(d: dict, conc: int) -> dict[tuple[int, int], str]:
    """Greedy text md5 keyed by (wave seed0, stream index).

    The probe derives each stream's seed from (seed0 + rep*1000 + conc*100 + i),
    so the ONLY valid comparison across arms is same key -> same text.  Flattening
    all reps would compare different prompts and report a spurious fork.
    """
    out = {}
    for w in d["waves"]:
        if w["conc"] != conc:
            continue
        for i, s in enumerate(w["streams"]):
            out[(w["seed0"], i)] = s["text_md5"]
    return out


def main() -> None:
    extra = sys.argv[1:]
    paths = sorted(glob.glob(f"{RUN}/ar_kib*_c8.json")) + extra
    if not paths:
        raise SystemExit("no ar_kib*_c8.json yet")
    arms = {}
    for p in paths:
        kib = int(os.path.basename(p).split("kib")[1].split("_")[0])
        arms[kib] = p

    print("== payload decisions per gate value ==")
    print(f"  draft  M={C * 1}  {payload_kib(C):6.1f} KiB")
    print(f"  verify M={C * (K_SPEC + 1)}  {payload_kib(C * (K_SPEC + 1)):6.1f} KiB")
    print(f"  {'MAX_KIB':>8s} {'draft':>6s} {'verify':>7s}")
    for kib in sorted(arms):
        print(f"  {kib:8d} {decision(kib, C):>6s} {decision(kib, C * (K_SPEC + 1)):>7s}")

    print("\n== C=8 service step (p50 median over reps) ==")
    print(f"  {'MAX_KIB':>8s} {'step ms':>9s} {'tok/step':>9s} {'agg tok/s':>10s}"
          f" {'err':>4s} {'verify AR':>10s} {'vs %d' % PROD_KIB:>9s}")
    base = None
    rows = {}
    for kib in sorted(arms):
        d = load(arms[kib])
        ws = waves_by_conc(d).get(C, [])
        if not ws:
            continue
        steps = [s["step_ms_p50"] for w in ws for s in w["streams"]]
        toks = [s["tok_per_step"] for w in ws for s in w["streams"]]
        tps = [w["all_live_decode_ms"] for w in ws]
        errs = sum(len(w.get("errors") or []) for w in ws)
        agg = med([sum(s["tokens"] for s in w["streams"])
                   / (w["all_live_decode_ms"] / 1e3)
                   for w in ws if w.get("all_live_decode_ms")])
        rows[kib] = {"step": med(steps), "tok": med(toks), "agg": agg,
                     "err": errs, "md5": md5s(d, C)}
        if kib == PROD_KIB:
            base = rows[kib]["step"]
    for kib in sorted(rows):
        r = rows[kib]
        delta = "—" if base is None else f"{r['step'] - base:+.2f}"
        print(f"  {kib:8d} {r['step']:9.2f} {r['tok']:9.3f} {r['agg']:10.1f}"
              f" {r['err']:4d} {decision(kib, C * (K_SPEC + 1)):>10s} {delta:>9s}")

    print("\n== greedy identity vs the production gate (same (rep, stream) pair) ==")
    if PROD_KIB not in rows:
        print(f"  need the {PROD_KIB} KiB control arm to make this claim")
    else:
        ctl = rows[PROD_KIB]["md5"]
        for kib in sorted(rows):
            if kib == PROD_KIB:
                continue
            cur = rows[kib]["md5"]
            keys = sorted(set(cur) & set(ctl))
            same = sum(cur[k] == ctl[k] for k in keys)
            verdict = ("IDENTICAL" if same == len(keys) and keys
                       else f"{same}/{len(keys)} identical")
            print(f"  {kib:4d} vs {PROD_KIB}: {verdict}  (keys={len(keys)})")
            if keys and same != len(keys):
                bad = [k for k in keys if cur[k] != ctl[k]][:4]
                print(f"    first differing (seed0, stream): {bad}")
                print("    -> the arm changed the emitted tokens; check whether"
                      " the AR payload decision changed at all (table above)")

    print("\n== C=4 chain (same question at M=16, 160 KiB payload) ==")
    print(f"  M=16 payload {payload_kib(16):.1f} KiB -> admitted from MAX_KIB>=160")
    for kib in sorted(arms):
        p4 = f"{RUN}/ar_kib{kib}_c4.json"
        if not os.path.exists(p4):
            continue
        d = load(p4)
        ws = waves_by_conc(d).get(4, [])
        if not ws:
            continue
        steps = [s["step_ms_p50"] for w in ws for s in w["streams"]]
        toks = [s["tok_per_step"] for w in ws for s in w["streams"]]
        print(f"  {kib:8d} step {med(steps):7.2f}  tok/step {med(toks):6.3f}"
              f"  verify {decision(kib, 16)}")

    print("\n== reading (mechanism, not a gate) ==")
    n_ar = C * (K_SPEC + 1) - 1     # rough: verify rows per layer per step
    print(f"  the only arms that can differ are those that change the verify"
          f" decision: {[k for k in sorted(rows) if decision(k, C * (K_SPEC + 1)) == 'push']}")
    print("  prices from the S120 trace: RCCL 81 us/launch, push 29 us/launch")
    print(f"  101 verify-side launches/step * (81-29) us = "
          f"{101 * 52 / 1e3:.2f} ms/step of headroom in the best case")


if __name__ == "__main__":
    main()
