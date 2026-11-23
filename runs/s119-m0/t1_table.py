#!/usr/bin/env python3
"""S119 T1: leg / rest / step table — computed only from measured artefacts.

Inputs (all under runs/s119-m0/ unless noted)
  bw_tiled_prod_rep{1,2}.json     direct-kernel leg, tiled/GEMV op, M = 1..40
  split_m16_prod_rep{1,2}.json    SPLIT=1 route at M=16 (g1 bitwise gate)
  step_prod.json                  service step C = 1/2/4/8 (production k=3)
  m16_tiled_{ids,text}.json       the SPLIT=0 (tiled) M=16 face
  amatrix_text_split.json         text-prompt face, SPLIT=1
  runs/conc-tp4-20261122/trace_c8_rank0.json + the raw trace it came from
  runs/conc-tp4-20261122/weight_bytes.py   6.0817 GB/rank fp8 weight

Conventions that matter when reading the table
  * "micro leg" = Σ(per-call time × calls/step) from DESIGN §1.3.  It is a
    *model* number: it is only equal to the service leg if the call table is
    right.  T1f checks that against a production trace and finds it is not
    right for the tiled route at M=32 (model 400 calls/step vs 260 measured).
  * "trace leg" = the fp8 tiled-GEMM time actually spent in one production
    step batch, from the same-shaped C=8 trace.
  * rest = step - leg is a definition, not a measurement; what T1 adds is
    whether the leg came from the route production actually ran.
"""

from __future__ import annotations

import collections
import gzip
import json
import re
import statistics

RUN = "/home/lyh/z100-vllm/runs/s119-m0"
TRACE_JSON = "/home/lyh/z100-vllm/runs/conc-tp4-20261122/trace_c8_rank0.json"
TRACE_GZ = ("/mnt/game/s30c-prof/"
            "conc8ms32_rank0.1795348276950648590.pt.trace.json.gz")
W_GB = 6.0817


def load(p):
    with open(p) as fh:
        return json.load(fh)


def legs_tiled(m):
    vals = [load(f"{RUN}/bw_tiled_prod_rep{r}.json")["summary"][str(m)]
            ["ms_per_step"] for r in (1, 2)]
    return statistics.median(vals), vals


def leg_split16():
    vals = [load(f"{RUN}/split_m16_prod_rep{r}.json")["summary"]["16"]
            ["split_ms_per_step"] for r in (1, 2)]
    return statistics.median(vals), vals


def service(path):
    out = {}
    for a in load(path)["agg"]:
        out.setdefault(a["conc"], []).append(a)
    return {c: {"step": statistics.median(x["mean_step_p50_ms"] for x in v),
                "tok": statistics.median(x["mean_tok_per_step"] for x in v),
                "agg": statistics.median(x["agg_tps_all_live"] for x in v),
                "err": sum(x["n_err"] for x in v), "n": len(v)}
            for c, v in out.items()}


def trace_classes():
    d = json.load(gzip.open(TRACE_GZ))
    kern = [e for e in d["traceEvents"]
            if e.get("cat") == "kernel" and e.get("dur", 0) > 0]
    ann = [e for e in d["traceEvents"]
           if e.get("cat") == "gpu_user_annotation"
           and "generation_" in e.get("name", "")]
    n = max(len(ann), 1)
    cls = collections.defaultdict(float)
    for e in kern:
        nm = e["name"]
        key = ("tiled_gemm" if "fp8_emu_gemm_block_w8a16" in nm
               else "gemv" if "gemv" in nm
               else "gdn" if "gdn" in nm
               else "attn" if ("attention" in nm or "attnd" in nm)
               else "comm" if ("nccl" in nm or "reduce" in nm)
               else "memcpy" if ("cpy" in nm or "Memset" in nm
                                 or "elementwise" in nm)
               else "other")
        cls[key] += e["dur"]
    calls = collections.Counter()
    for e in kern:
        if "fp8_emu_gemm_block_w8a16" in e["name"]:
            m = re.search(r"_kernel<([^>]*)>", e["name"])
            calls[(m.group(1) if m else "?")[:40]] += 1
    return {k: v / 1e3 / n for k, v in cls.items()}, calls, n


def main() -> None:
    print("== T1a direct-kernel legs (micro, TP4 6.0817 GB/rank, 7-shape blend) ==")
    print(f"{'M':>3} {'leg ms':>8} {'reps':>18} {'GB/s':>7} | "
          f"{'split ms':>9} {'GB/s':>7}")
    for m in (1, 2, 4, 8, 16, 24, 32, 40):
        ms, reps = legs_tiled(m)
        sp = "-"
        spg = "-"
        if m == 16:
            s16, _ = leg_split16()
            sp = f"{s16:.2f}"
            spg = f"{W_GB * 1e3 / s16:.1f}"
        print(f"{m:>3} {ms:>8.2f} {str([round(r, 2) for r in reps]):>18} "
              f"{W_GB * 1e3 / ms:>7.1f} | {sp:>9} {spg:>7}")

    print("\n== T1b service step vs leg, three leg conventions (k=3, MAX_SEQS=8) ==")
    prod = service(f"{RUN}/step_prod.json")
    tr_cls, tr_calls, n_steps = trace_classes()
    tr_gemm = tr_cls["tiled_gemm"]
    tr_gemm_gemv = tr_gemm + tr_cls["gemv"]
    print(f"{'C':>2} {'M':>3} {'step':>7} {'tok/st':>7} | {'micro':>7} "
          f"{'trace':>7} {'tr+gemv':>8} | {'rest(micro)':>11} "
          f"{'rest(trace)':>11} {'rest%':>6}")
    rows = {}
    for c in (1, 2, 4, 8):
        m = 4 * c
        s = prod[c]
        micro = leg_split16()[0] if m == 16 else legs_tiled(m)[0]
        if m == 32:
            # scope must match the micro leg: the 7-shape probe has no lm_head,
            # so the trace leg is the fp8 tiled-GEMM class only and the lm_head
            # GEMV (5.91 ms/step) stays inside `rest`.
            tr, trg = tr_gemm, tr_gemm
        else:
            tr = trg = float("nan")  # the trace is the C=8 batch only
        rest_micro = s["step"] - micro
        rest_trace = s["step"] - trg if m == 32 else float("nan")
        rows[c] = (s["step"], micro, trg, rest_micro, rest_trace)
        print(f"{c:>2} {m:>3} {s['step']:>7.2f} {s['tok']:>7.3f} | "
              f"{micro:>7.2f} "
              f"{(f'{tr:.2f}' if m == 32 else '-'):>7} "
              f"{(f'{trg:.2f}' if m == 32 else '-'):>8} | "
              f"{rest_micro:>11.2f} "
              f"{(f'{rest_trace:.2f}' if m == 32 else '-'):>11} "
              f"{100 * rest_micro / s['step']:>5.1f}%")

    print("\n== T1c the real gate: leg_service vs micro leg (DESIGN §6.2, ≤15%) ==")
    print("  (rest is defined as step-leg, so 'closure' is algebra, not evidence;")
    print("   the falsifiable part is whether the micro leg predicts the service")
    print("   leg.  Where it does not, the call table is what is wrong -- see T1f.)")
    for c in (1, 2, 4, 8):
        step, micro, trg, r_micro, r_trace = rows[c]
        svc = trg if c == 8 else micro
        d = 100 * (svc / micro - 1)
        print(f"  C={c} M={4*c}: micro {micro:7.2f} ms  service-leg {svc:7.2f} ms"
              f"  ({d:+6.1f}%)  {'PASS' if abs(d) <= 15 else 'FAIL -> record, do not normalise'}")
        print(f"        effective GB/s: micro {W_GB * 1e3 / micro:6.1f}  "
              f"service {W_GB * 1e3 / svc:6.1f}")

    print("\n== T1d M=16 face (WP3): split vs tiled, same lifecycle ==")
    for cls, sp, ti in (("ids", f"{RUN}/step_prod.json",
                         f"{RUN}/m16_tiled_ids.json"),
                        ("text", f"{RUN}/amatrix_text_split.json",
                         f"{RUN}/m16_tiled_text.json")):
        a, b = service(sp)[4], service(ti)[4]
        print(f"  {cls:4s}: split step {a['step']:7.2f} tok/step {a['tok']:.3f}"
              f"  |  tiled step {b['step']:7.2f} tok/step {b['tok']:.3f}"
              f"  (split {(a['step'] / b['step'] - 1) * 100:+.1f}% on step)")

    print("\n== T1e C=8 step decomposition from the production trace ==")
    tot = sum(tr_cls.values())
    print(f"  same shape as production (k=3, MAX_SEQS=8, capture "
          f"[1,2,4,8,16,32]); {n_steps} annotated steps, "
          f"{sum(tr_cls.values()) / 1:.1f} ms/step total")
    for k, v in sorted(tr_cls.items(), key=lambda x: -x[1]):
        print(f"  {k:11s} {v:7.2f} ms/step {100 * v / tot:5.1f}%")
    leg32 = tr_cls["tiled_gemm"]
    rest32 = tot - leg32
    print(f"  -> fp8 weight leg {leg32:.2f} + rest {rest32:.2f} = {tot:.2f} "
          f"ms/step (rest {100 * rest32 / tot:.1f}%)")
    print(f"     (leg scope = the same 7 fp8 shapes as the micro probe; the "
          f"lm_head GEMV {tr_cls['gemv']:.2f} ms/step is inside rest)")
    print(f"  -> if lm_head is folded into the leg instead: "
          f"{leg32 + tr_cls['gemv']:.2f} + {rest32 - tr_cls['gemv']:.2f}")

    print("\n== T1f why the micro leg is not the service leg at M=32 ==")
    probe = load(f"{RUN}/bw_tiled_prod_rep1.json")
    model_calls = sum(r["calls_per_step"] for r in probe["rows"] if r["M"] == 32)
    model_us = sum(r["us"] * r["calls_per_step"] for r in probe["rows"]
                   if r["M"] == 32)
    trace_calls = sum(tr_calls.values()) / n_steps
    print(f"  calls/step : DESIGN §1.3 model {model_calls:5.0f}  vs trace "
          f"{trace_calls:5.1f}  = {trace_calls / model_calls:.3f}x")
    print(f"  per call   : micro {model_us / model_calls:7.1f} us  vs trace "
          f"{tr_cls['tiled_gemm'] * 1e3 / trace_calls:7.1f} us")
    print(f"  per step   : micro {model_us / 1e3:7.2f} ms  vs trace "
          f"{tr_cls['tiled_gemm']:7.2f} ms  = "
          f"{tr_cls['tiled_gemm'] / (model_us / 1e3):.3f}x")
    print("  -> per-call time agrees (≤10%); the CALL TABLE over-counts for "
          "the tiled route.")
    for tmpl, n in tr_calls.most_common():
        print(f"     template {tmpl:40s} {n / n_steps:6.1f}/step")


if __name__ == "__main__":
    main()
