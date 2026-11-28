"""S126 WP1: cfg choice map for the M in (16, 32] verify window.

The S126 design guessed cfg4 (BN32) would win on the skinny shapes and left
gate_up (N=8704) on cfg2.  The WP0 atlas says otherwise, so this sweep maps the
choice over N at the two production K values (5120 MLP/attention input, 4352
down_proj input, 1536 row-parallel output) and fits the N/K thresholds the
python gate needs.

Usage:
    VLLM_DCU_FP8_GEMV_MAX_M=1 .venv/bin/python \
        docs/perf/data/s126/wp1_cfg_map.py
"""

from __future__ import annotations

import json
import os

import torch

CFGS = [("auto", 0), ("cfg1", 1), ("cfg2", 36), ("cfg3", 37), ("cfg4", 38)]
M = 32
BN = BK = 128
OUT = "docs/perf/data/s126/wp1_cfg_map.json"


def bench(fn, it=100, warm=20) -> float:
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
    grid = [
        (5120, [128, 256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584,
                4096, 4352, 5120, 6144, 8704, 12288]),
        (4352, [256, 512, 1024, 1280, 2048, 3072, 4352, 5120]),
        (1536, [256, 512, 1024, 1280, 2048, 3072, 4352, 5120]),
    ]
    rows = []
    for K, Ns in grid:
        print(f"\n=== K={K} M={M}")
        for N in Ns:
            w = torch.randint(0, 126, (N, K), device="cuda", dtype=torch.uint8)
            w = w.view(torch.float8_e4m3fn)
            w_s = (torch.rand((N + BN - 1) // BN, K // BK, device="cuda")
                   * 0.02 + 1e-3).float()
            a = (torch.randn(M, K, device="cuda") * 0.5).to(torch.float16)
            out = {}
            for cname, cfg in CFGS:
                def run(cfg=cfg):
                    return op(a, w, w_s, lut, None, torch.float16, 256, cfg,
                              BN, BK)
                out[cname] = bench(run)
            best = min(out, key=out.get)
            rows.append(dict(K=K, N=N, M=M, best=best,
                             **{k: round(v, 1) for k, v in out.items()}))
            print(f"  N={N:<5d} CTA64={(N + 63) // 64:<4d} " +
                  " ".join(f"{c}={out[c]:8.1f}" for c in out) +
                  f"  best={best} {out['auto'] / out[best]:.3f}x")
            del w, w_s, a
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"\n[s126] wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
