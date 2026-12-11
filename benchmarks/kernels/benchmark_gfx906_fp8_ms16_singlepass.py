# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""S132 WP1: FP8 M=16 single-pass vs two-launch split microbenchmark (gfx906).

Bare sustained CUDA-event timing on the production TP4 per-rank shapes (the
weights the M=16 verify batch reads every step), weighted by each role's
per-step share of the weight traffic.  The A1 pre-registered gate (docs/design/
z100/s132-fp8-m16-longctx/BUILD-PLAN.md 1.3) needs the single pass to beat the
shipped split here before it may enter the WP3 service A/B.

    .venv/bin/python benchmarks/kernels/benchmark_gfx906_fp8_ms16_singlepass.py

Exit code is non-zero when the gfx906 W8A16 op is not registered, so the
script is inert on other hardware.
"""

import argparse
import json
import os
import statistics

import torch

# `import vllm` builds the platform object but does not load the ROCm
# extension; the ops only appear once a module imports it.
import vllm._rocm_C  # noqa: F401

import vllm  # noqa: F401

BLOCK_N = BLOCK_K = 128

# Production TP4 per-rank (N, K) and the number of layers per rank, from
# runs/s132-fp8-m16-longctx/projections_tp4.json (WP0 dump).
SHAPES = [
    # (label, N, K, layers)
    ("gate_up", 8704, 5120, 64),
    ("down", 5120, 4352, 64),
    ("in_proj_qkvz", 4096, 5120, 48),
    ("out_proj", 5120, 1536, 48),
    ("o_proj", 5120, 1536, 16),
    ("qkv_proj", 3584, 5120, 16),
]


def _quantize_block(w, fp8_dtype):
    """Block 128x128 dividing-scale quantization (test-file convention)."""
    finfo = torch.finfo(fp8_dtype)
    n, k = w.shape
    wb = w.view(n // BLOCK_N, BLOCK_N, k // BLOCK_K, BLOCK_K)
    amax = wb.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-12)
    scale = amax / finfo.max
    q = (wb / scale).clamp(-finfo.max, finfo.max).to(fp8_dtype)
    return q.view(n, k), scale.squeeze().float()


def _time_median(fn, warmup: int, iters: int) -> float:
    """Median wall time of one fn() call in ms (CUDA events)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not hasattr(torch.ops._rocm_C, "fp8_emu_gemm_block_w8a16"):
        raise SystemExit("torch.ops._rocm_C.fp8_emu_gemm_block_w8a16 missing")
    from vllm.model_executor.kernels.linear.scaled_mm import gfx906_fp8 as mod

    fp8_dtype = torch.float8_e4m3fn
    lut = mod._device_lut(fp8_dtype, torch.device("cuda"))

    # Production route: the split is on in serve_deploy.sh.
    mod._SPLIT_ENABLED = True
    mod._SPLIT_MAX_M = 16
    # The single pass needs the kernel-side gate resolved on; it was read once
    # per process at the first dispatch, so require the env to be set.
    ms16_env_on = os.environ.get("VLLM_DCU_FP8_GEMV_MS16", "") == "1"

    results = {"shapes": [], "meta": {
        "so": os.path.realpath(mod.__file__),
        "ms16_env_on": ms16_env_on,
    }}
    weighted = {"split_ms": 0.0, "single_ms": 0.0}
    for label, n, k, layers in SHAPES:
        torch.manual_seed(0)
        a = torch.randn(16, k, device="cuda", dtype=torch.float16) * 0.5
        w = torch.randn(n, k, device="cuda") * 0.02
        w_q, w_s = _quantize_block(w, fp8_dtype)

        def split():
            return torch.cat([
                torch.ops._rocm_C.fp8_emu_gemm_block_w8a16(
                    a[s:s + 8], w_q, w_s, lut, None, torch.float32, 64, 0,
                    BLOCK_N, BLOCK_K)
                for s in range(0, 16, 8)], dim=0)

        def single():
            return torch.ops._rocm_C.fp8_emu_gemm_block_w8a16(
                a, w_q, w_s, lut, None, torch.float32, 64, 0, BLOCK_N, BLOCK_K)

        t_split = _time_median(split, args.warmup, args.iters)
        t_single = _time_median(single, args.warmup, args.iters)
        share = layers * n * k
        row = {"shape": label, "N": n, "K": k, "layers": layers,
               "split_ms": round(t_split, 4),
               "single_ms": round(t_single, 4),
               "speedup": round(t_split / t_single, 4),
               "traffic_share": share}
        results["shapes"].append(row)
        weighted["split_ms"] += t_split * share
        weighted["single_ms"] += t_single * share
        print(f"[ms16] {label:14s} split={t_split:8.3f} ms  "
              f"single={t_single:8.3f} ms  x{t_split / t_single:.3f}")

    w_split = weighted["split_ms"] / sum(s["traffic_share"]
                                         for s in results["shapes"])
    w_single = weighted["single_ms"] / sum(s["traffic_share"]
                                           for s in results["shapes"])
    results["weighted_blend"] = {
        "split_ms": round(w_split, 4),
        "single_ms": round(w_single, 4),
        "speedup": round(w_split / w_single, 4),
    }
    print(f"[ms16] weighted blend     split={w_split:8.3f} ms  "
          f"single={w_single:8.3f} ms  x{w_split / w_single:.3f}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(results, open(args.out, "w"), indent=1)
        print("[ms16] wrote", args.out)


if __name__ == "__main__":
    main()
