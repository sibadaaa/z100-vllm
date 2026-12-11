"""S125 WP0 truth table: which kernel does each M actually launch?

The design (s125 §2) reasons from a *read* of the dispatch chain.  This script
turns that reasoning into a measurement on the shipped extension: it calls the
production W8A16 block op at every M in the decode window and records the real
kernel names from a torch profiler capture (no service boot needed, one GPU).

Recorded per M:
  kernel name(s) launched          -> which arm M maps to
  per-launch wall time (us)        -> the cost side of the truth table
  N, K, W bytes -> effective GB/s

Usage:
    .s125/run.sh <arm.so> 0 .venv/bin/python .s125/truth_table.py
"""

from __future__ import annotations

import json
import os
from collections import Counter

import torch

SHAPES = [  # (label, N, K) per-rank TP4 production layer shapes
    ("gate_up", 8704, 5120),
    ("qkv", 2048, 5120),
    ("down", 1280, 4352),
    ("o_proj", 1280, 1536),
]
MS = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 32]
OUT = "docs/perf/data/s125/wp0_truth_table.json"


def main():
    import vllm  # noqa: F401
    import vllm._rocm_C  # noqa: F401
    from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import (
        _device_lut, _fp8_emu_mm_block_w8a16_impl,
    )
    print("[truth_table] env in effect:",
          {k: os.getenv(k) for k in (
              "VLLM_DCU_FP8_GEMV_STREAM", "VLLM_DCU_FP8_GEMV_STREAM_ROWS",
              "VLLM_DCU_FP8_GEMV_ROWS_HI", "VLLM_DCU_FP8_GEMV_M1",
              "VLLM_DCU_FP8_GEMV_WA", "VLLM_DCU_FP8_GEMV_MAX_M",
              "VLLM_DCU_FP8_GEMV_SPLIT", "VLLM_DCU_FP8_W8A16")})

    lut = _device_lut(torch.float8_e4m3fn, torch.device("cuda"))
    bn, bk = 128, 128
    rows = []
    for label, N, K in SHAPES:
        nkb = K // bk
        w = torch.randint(0, 126, (N, K), device="cuda", dtype=torch.uint8)
        w = w.view(torch.float8_e4m3fn)
        w_s = (torch.rand(N // bn, nkb, device="cuda") * 0.02 + 1e-3).float()
        for M in MS:
            a = (torch.randn(M, K, device="cuda") * 0.5).to(torch.float16)
            op = torch.ops._rocm_C.fp8_emu_gemm_block_w8a16
            direct = ("op", )

            def run():
                return op(a, w, w_s, lut, None, torch.float16, 256, 0, bn, bk)

            def run_py():
                # the layer call site: this is where the S117b split lives, so
                # M = 9..16 shows up here as several GEMV launches
                return _fp8_emu_mm_block_w8a16_impl(
                    a, w, w_s, lut, None, torch.float16, 256, 0, bn, bk)

            for _ in range(10):
                run()
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                for _ in range(20):
                    run()
                torch.cuda.synchronize()
            names = Counter()
            us = Counter()
            for e in prof.key_averages():
                if e.self_device_time_total <= 0:
                    continue
                names[e.key] += e.count
                us[e.key] += e.self_device_time_total
            # keep the fp8/gemv kernels; the profiler may also list memsets
            kern = {k: (v, us[k] / max(1, v)) for k, v in names.items()
                    if "gemv" in k or "gemm_block" in k}
            if not kern:
                kern = {k: (v, us[k] / max(1, v)) for k, v in names.items()}
            for k, (n, per_us) in sorted(kern.items(), key=lambda kv: -kv[1][1]):
                rows.append(dict(shape=label, N=N, K=K, M=M, via="op",
                                 launches_over_20=n,
                                 us_per_launch=round(per_us, 1),
                                 w_mib=round(N * K / 1048576, 1)))
                print(f"  {label:8s} N={N:<5d} K={K:<5d} M={M:2d} [op] "
                      f"{per_us:9.1f} us  x{n:<3d} {k[:96]}")
            if M > 8:
                for _ in range(10):
                    run_py()
                torch.cuda.synchronize()
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof2:
                    for _ in range(20):
                        run_py()
                    torch.cuda.synchronize()
                for e in prof2.key_averages():
                    if e.self_device_time_total <= 0:
                        continue
                    if "gemv" not in e.key and "gemm_block" not in e.key:
                        continue
                    rows.append(dict(shape=label, N=N, K=K, M=M, via="python",
                                     launches_over_20=e.count,
                                     us_per_launch=round(
                                         e.self_device_time_total / e.count, 1),
                                     w_mib=round(N * K / 1048576, 1)))
                    print(f"  {label:8s} N={N:<5d} K={K:<5d} M={M:2d} [py] "
                          f"{e.self_device_time_total / e.count:9.1f} us "
                          f"x{e.count:<3d} {e.key[:96]}")
        print()

    os.makedirs("docs/perf/data/s125", exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"[truth_table] wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
