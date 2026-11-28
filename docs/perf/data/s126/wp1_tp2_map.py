"""S126 WP0/WP1: the two boundary measurements the routing rule depends on.

1. ``N cliff``: cfg4 (BN32) halves the per-CTA K chain but also halves BN, so
   its 1.8x only holds while the CTAs fit in one wave (60 CUs).  This sweeps N
   finely to find the crossing.
2. ``TP2 shapes``: production is TP=2 (serve_deploy.sh TP default), where the
   per-rank N is 2x the TP4 numbers used for the face weights.  Same cfg1
   (BK32) arm on those shapes.

Usage:
    VLLM_DCU_FP8_GEMV_MAX_M=1 .venv/bin/python \
        docs/perf/data/s126/wp1_tp2_map.py
"""

from __future__ import annotations

import os

import torch

BN = BK = 128
M = 32
# (label, N, K) per rank; TP4 = the trace's per-rank shapes, TP2 = production's
SHAPES = [
    ("tp4 gate_up", 8704, 5120),
    ("tp4 down_mlp", 5120, 4352),
    ("tp4 qkv_fused", 3584, 5120),
    ("tp2 gate_up", 17408, 5120),
    ("tp2 down_mlp", 8704, 4352),
    ("tp2 q_proj", 6144, 5120),
    ("tp2 o_proj", 10240, 1536),
]
NS = [256, 512, 1024, 1280, 1536, 1792, 1920, 2048, 2176, 2304, 2560, 3072]


def bench(fn, it=80, warm=15) -> float:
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

    def time_cfg(N, K, cfgs):
        w = torch.randint(0, 126, (N, K), device="cuda", dtype=torch.uint8)
        w = w.view(torch.float8_e4m3fn)
        w_s = (torch.rand((N + BN - 1) // BN, K // BK, device="cuda") * 0.02
               + 1e-3).float()
        a = (torch.randn(M, K, device="cuda") * 0.5).to(torch.float16)
        r = {c: bench(lambda c=c: op(a, w, w_s, lut, None, torch.float16, 256,
                                     c, BN, BK))
             for c in cfgs}
        del w, w_s, a
        torch.cuda.empty_cache()
        return r

    print(f"== 1. cfg4 (BN32) N cliff, K=5120 M={M}")
    print(f"{'N':>6s} {'CTA32':>6s} {'waves':>6s} {'auto':>8s} {'cfg1':>8s} "
          f"{'cfg4':>8s} {'cfg4gain':>8s}")
    for N in NS:
        r = time_cfg(N, 5120, (0, 1, 38))
        cta = -(-N // 32)
        print(f"{N:6d} {cta:6d} {cta / 60:6.2f} {r[0]:8.1f} {r[1]:8.1f} "
              f"{r[38]:8.1f} {r[0] / r[38]:8.2f}x")

    print(f"\n== 2. TP4 vs TP2 per-rank shapes, M={M}")
    print(f"{'shape':14s} {'N':>6s} {'K':>5s} {'auto':>8s} {'cfg1':>8s} "
          f"{'cfg2':>8s} {'cfg1 gain':>10s}")
    for label, N, K in SHAPES:
        r = time_cfg(N, K, (0, 1, 36))
        print(f"{label:14s} {N:6d} {K:5d} {r[0]:8.1f} {r[1]:8.1f} "
              f"{r[36]:8.1f} {r[0] / r[1]:9.3f}x")


if __name__ == "__main__":
    main()
