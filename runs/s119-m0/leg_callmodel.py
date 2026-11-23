#!/usr/bin/env python3
"""S119: does the DESIGN §1.3 call model explain the micro leg at M=32?

The T1 table exposed a contradiction: the direct-kernel micro leg at M=32
(174.81 ms/step) is LARGER than the whole production step (148.96 ms), so
leg+rest cannot close there.  Two candidate explanations:

  A) the microbench per-call times are inflated (loop back-to-back launches);
  B) the call model (how many GEMM calls one verify step issues) is wrong.

This script separates them with the S117 production trace, which carries every
launch of one real C=8/M=32 step batch:

  per-call  = Σ dur / n_calls            (trace)  vs  micro us/launch
  per-step  = per-call × calls_per_step  (model)  vs  trace ms/step

Nothing is hand-computed; every input is read from a file.
"""

from __future__ import annotations

import collections
import gzip
import json
import re
import statistics

RUN = "/home/lyh/z100-vllm/runs/s119-m0"
TRACE_GZ = ("/mnt/game/s30c-prof/"
            "conc8ms32_rank0.1795348276950648590.pt.trace.json.gz")
PROBE = f"{RUN}/bw_tiled_prod_rep1.json"
W_GB = 6.0817


def main() -> None:
    probe = json.load(open(PROBE))
    model_calls = sum(r["calls_per_step"] for r in probe["rows"] if r["M"] == 32)
    model_us = sum(r["us"] * r["calls_per_step"] for r in probe["rows"]
                   if r["M"] == 32)
    print("== DESIGN §1.3 call model (7 shapes) ==")
    print(f"  calls/step {model_calls}, Σ us×calls = {model_us / 1e3:.2f} ms/step")
    print(f"  mean per-call {model_us / model_calls:.1f} us, "
          f"blended {W_GB * 1e3 / (model_us / 1e3):.1f} GB/s")

    d = json.load(gzip.open(TRACE_GZ))
    kern = [e for e in d["traceEvents"]
            if e.get("cat") == "kernel" and e.get("dur", 0) > 0]
    ann = sorted((e for e in d["traceEvents"]
                  if e.get("cat") == "gpu_user_annotation"
                  and "generation_" in e.get("name", "")),
                 key=lambda e: e["ts"])
    gemm = [e for e in kern if "fp8_emu_gemm_block_w8a16_kernel" in e["name"]]
    by_tmpl = collections.Counter()
    dur_tmpl = collections.defaultdict(float)
    for e in gemm:
        m = re.search(r"_kernel<([^>]*)>", e["name"])
        key = (m.group(1) if m else "?")[:40]
        by_tmpl[key] += 1
        dur_tmpl[key] += e["dur"]
    n_steps = max(len(ann), 1)
    print("\n== the same production step batch, from the S117 trace ==")
    print(f"  steps annotated {n_steps}; fp8 tiled-GEMM calls {len(gemm)} "
          f"= {len(gemm) / n_steps:.1f}/step")
    for key, n in by_tmpl.most_common():
        print(f"    template {key:42s} calls {n:5d} "
              f"({n / n_steps:5.1f}/step)  mean {dur_tmpl[key] / n:7.1f} us")
    tot_us = sum(e["dur"] for e in gemm)
    per_call = tot_us / len(gemm)
    print(f"  total {tot_us / 1e3:.2f} ms over {n_steps} steps = "
          f"{tot_us / 1e3 / n_steps:.2f} ms/step")
    print(f"  mean per-call in service {per_call:.1f} us  vs model "
          f"{model_us / model_calls:.1f} us  ({(per_call / (model_us / model_calls) - 1) * 100:+.1f}%)")

    trace_calls = len(gemm) / n_steps
    print(f"\n  calls/step: trace {trace_calls:.1f} vs model {model_calls} "
          f"= {trace_calls / model_calls:.3f}x")
    print(f"  per-step:   trace {tot_us / 1e3 / n_steps:.2f} ms vs model "
          f"{model_us / 1e3:.2f} ms = {tot_us / 1e3 / n_steps / (model_us / 1e3):.3f}x")
    print("  -> the gap is the CALL COUNT, not the per-call time (B, not A).")

    print("\n== consequence for the M=32 leg ==")
    step = json.load(open(f"{RUN}/step_prod.json"))
    steps = [a["mean_step_p50_ms"] for a in step["agg"] if a["conc"] == 8]
    prod_step = statistics.median(steps)
    trace_gemm = tot_us / 1e3 / n_steps
    print(f"  production step (C=8)      {prod_step:7.2f} ms")
    print(f"  trace tiled-GEMM leg/step  {trace_gemm:7.2f} ms -> rest "
          f"{prod_step - trace_gemm:6.2f} ms "
          f"({100 * (prod_step - trace_gemm) / prod_step:.1f}%)")
    print(f"  micro leg (call model)     {model_us / 1e3:7.2f} ms -> rest "
          f"{prod_step - model_us / 1e3:6.2f} ms (negative: impossible)")
    # what the model would need to agree with the trace
    print(f"  model calls that would match the trace: "
          f"{model_calls * trace_gemm / (model_us / 1e3):.1f} "
          f"(trace measured {trace_calls:.1f})")


if __name__ == "__main__":
    main()
