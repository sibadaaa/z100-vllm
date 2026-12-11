"""S126 WP0 xprof workload: M=32 tiled W8A16 on the real per-rank shapes.

Runs a short steady-state loop of the production op at M=32 for each shape so
``capture.sh`` can pull PMC counters (waves/GPUBusy/MemUnitBusy/FetchSize) per
dispatch.  Sizes are the real TP4 per-rank Qwen3.8-27B-FP8 layer shapes.

Usage (as root, see .agents/skills/dcu-xprof):
    .agents/skills/dcu-xprof/scripts/capture.sh .venv/bin/python \
        docs/perf/data/s126/wp0_xprof_workload.py \
        --metrics-mode pmc \
        --metrics GPUBusy,MemUnitBusy,MemUnitStalled,FetchSize,WriteSize,L2CacheHit,LDSBankConflict \
        --kernels fp8_emu_gemm_block_w8a16 --dispatches 0:18
"""

from __future__ import annotations

import os

import torch

os.environ.setdefault("VLLM_DCU_FP8_GEMV_MAX_M", "1")

# Only the five shapes that actually appear on the verify face (TP4 per-rank),
# plus the two exceptions the document cites: the fused in_proj_z (BN32 is a win
# there because 24 CTAs fit in one wave) and cfg1 on gate_up.
SHAPES = [
    ("gate_up_fused", 8704, 5120),
    ("gate_up_split", 4352, 5120),
    ("gdn_in_qkvz", 4096, 5120),
    ("q_proj", 3072, 5120),
    ("o_full", 5120, 1536),
    ("down_mlp_rowpar", 5120, 4352),
    ("ipz_gdn", 1536, 5120),
]
M = 32
BN = BK = 128
IT = int(os.environ.get("S126_IT", "3"))
# S126_SHAPE=<substring> runs one shape per capture: xprof's collection can stop
# silently after ~20-28 profiled dispatches, so keep each run to <=9.
_ONLY = os.environ.get("S126_SHAPE", "")
_CFG = int(os.environ.get("S126_CFG", "0"))


def main() -> None:
    import vllm  # noqa: F401
    import vllm._rocm_C  # noqa: F401
    from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import (
        _device_lut,
    )

    lut = _device_lut(torch.float8_e4m3fn, torch.device("cuda"))
    op = torch.ops._rocm_C.fp8_emu_gemm_block_w8a16
    for label, N, K in SHAPES:
        if _ONLY and _ONLY not in label:
            continue
        w = torch.randint(0, 126, (N, K), device="cuda", dtype=torch.uint8)
        w = w.view(torch.float8_e4m3fn)
        w_s = (torch.rand((N + BN - 1) // BN, K // BK, device="cuda") * 0.02
               + 1e-3).float()
        a = (torch.randn(M, K, device="cuda") * 0.5).to(torch.float16)
        for _ in range(3):  # warmup, outside the capture window when possible
            op(a, w, w_s, lut, None, torch.float16, 256, _CFG, BN, BK)
        for _ in range(IT):
            op(a, w, w_s, lut, None, torch.float16, 256, _CFG, BN, BK)
        torch.cuda.synchronize()
        print(f"[xprof] {label} N={N} K={K} done", flush=True)
        del w, w_s
        torch.cuda.empty_cache()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
