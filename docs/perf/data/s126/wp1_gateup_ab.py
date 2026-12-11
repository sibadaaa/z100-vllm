"""S126 WP1 decisive cell: gate_up (8704 x 5120) M=32, auto vs cfg1/cfg5.

The whole routed face hinges on this one gain: with it, the face clears the
1.15x kill line by a hair or misses it, and the two tiles that matter (auto =
BK64/32x64, cfg1/cfg5 = BK32/32x64 | BK64/8x64) differ only in BK and the M
blocking.  So it is measured with interleaved A/B rounds (drift cancels) and
reported as median + spread, not one number.

Usage:
    VLLM_DCU_FP8_GEMV_MAX_M=1 .venv/bin/python \
        docs/perf/data/s126/wp1_gateup_ab.py
"""

from __future__ import annotations

import os
import statistics

import torch

SHAPES = [
    ("gate_up", 8704, 5120),
    # controls: same BK change on the other verify-face shapes
    ("down_mlp", 5120, 4352),
    ("qkv", 3072, 5120),
]
BN = BK = 128
M = 32
ROUNDS = 9
IT = 60


def bench(fn, it=IT, warm=15) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(it):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / it * 1e3


def main() -> None:
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "2")
    import vllm  # noqa: F401
    import vllm._rocm_C  # noqa: F401
    from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import (
        _device_lut,
    )

    lut = _device_lut(torch.float8_e4m3fn, torch.device("cuda"))
    op = torch.ops._rocm_C.fp8_emu_gemm_block_w8a16
    for label, N, K in SHAPES:
        w = torch.randint(0, 126, (N, K), device="cuda", dtype=torch.uint8)
        w = w.view(torch.float8_e4m3fn)
        w_s = (torch.rand((N + BN - 1) // BN, K // BK, device="cuda") * 0.02
               + 1e-3).float()
        a = (torch.randn(M, K, device="cuda") * 0.5).to(torch.float16)
        runs = {0: [], 1: [], 5: []}
        for r in range(ROUNDS):
            order = [0, 1, 5] if r % 2 == 0 else [5, 1, 0]
            for cfg in order:
                runs[cfg].append(bench(
                    lambda cfg=cfg: op(a, w, w_s, lut, None, torch.float16,
                                       256, cfg, BN, BK)))
        med = {c: statistics.median(v) for c, v in runs.items()}
        spread = {c: (max(v) - min(v)) / med[c] * 100 for c, v in runs.items()}
        print(f"{label:9s} N={N:<5d} K={K:<5d} M={M}  "
              f"auto={med[0]:7.1f}us  cfg1={med[1]:7.1f}us  cfg5={med[5]:7.1f}us"
              f"   gain(cfg1)={med[0] / med[1]:.3f}x  "
              f"gain(cfg5)={med[0] / med[5]:.3f}x   "
              f"spread auto/cfg1 = {spread[0]:.1f}%/{spread[1]:.1f}%")
        del w, w_s, a
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
