"""S126 WP1 gates that WP0 could not answer from the trace alone.

1. Are the existing tiles *bitwise* identical to auto?  Every W8A16 tile folds
   its accumulator at the `block_k` window (128 in production), so changing BK
   should not move a single bit.  If true, routing needs no numeric sign-off.
2. Does S125's split-4xMS8 arm stay a valid reference on the REAL per-rank
   shapes?  (S125 measured it on its synthetic four.)
3. What is the split-K upper bound?  N is nearly invariant in time below ~2
   waves, so K-parallelism is the only untested lever; a python chunked launch
   plus a fp32 sum is a close bound on what a fused split-K kernel could do.

Usage:
    VLLM_DCU_FP8_GEMV_MAX_M=1 .venv/bin/python \
        docs/perf/data/s126/wp1_side_gates.py
"""

from __future__ import annotations

import os

import torch

SHAPES = [
    ("gate_up", 8704, 5120),
    ("down_mlp", 5120, 4352),
    ("gdn_qkvz", 4096, 5120),
    ("o_proj", 5120, 1536),
    ("q_proj", 3072, 5120),
]
BN = BK = 128
M = 32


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
    print("1) bitwise parity vs auto (block_k=128):")
    print("2) S125 split-4xMS8 vs tiled auto")
    print("3) split-K bound (python chunks + fp32 sum)")
    for label, N, K in SHAPES:
        w = torch.randint(0, 126, (N, K), device="cuda", dtype=torch.uint8)
        w = w.view(torch.float8_e4m3fn)
        w_s = (torch.rand((N + BN - 1) // BN, K // BK, device="cuda") * 0.02
               + 1e-3).float()
        a = (torch.randn(M, K, device="cuda") * 0.5).to(torch.float16)
        base = op(a, w, w_s, lut, None, torch.float16, 256, 0, BN, BK)
        eq = {c: torch.equal(base, op(a, w, w_s, lut, None, torch.float16, 256,
                                     c, BN, BK))
              for c in (1, 5, 36, 38)}

        def split4():
            parts = [op(a[s:s + 8], w, w_s, lut, None, torch.float16, 256, 0,
                        BN, BK) for s in range(0, M, 8)]
            return torch.cat(parts, dim=0)

        def tiled():
            return op(a, w, w_s, lut, None, torch.float16, 256, 0, BN, BK)

        t_tiled = bench(tiled)
        t_split4 = bench(split4)
        ks = []
        ac = torch.empty(M, N, device="cuda", dtype=torch.float32)
        for nk in (2, 4):
            step = K // nk // 128 * 128
            offs = list(range(0, K, step))

            def splitk(offs=offs, step=step):
                ac.zero_()
                for k0 in offs:
                    k1 = min(K, k0 + step)
                    ac.add_(op(a[:, k0:k1].contiguous(),
                              w[:, k0:k1].contiguous(),
                              w_s[:, k0 // 128:k1 // 128].contiguous(),
                              lut, None, torch.float32, 256, 0, BN, BK))
                return ac
            ks.append((nk, bench(splitk)))
        print(f"  {label:9s} bitwise: " +
              " ".join(f"cfg{c}={v}" for c, v in eq.items()) +
              f" | split4/tiled={t_split4 / t_tiled:.3f}x | " +
              " ".join(f"k{nk}/tiled={t / t_tiled:.3f}x" for nk, t in ks))
        del w, w_s, a
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
