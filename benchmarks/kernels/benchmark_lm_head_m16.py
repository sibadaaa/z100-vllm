#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""S134 WP5: true-shape lm_head M=16 GEMM probe on gfx906 (Z100).

Fixed shape: M=16, N=62080, K=5120, fp16.  N=62080 is exactly one TP4
per-rank vocab shard of the real checkpoint (`lm_head.weight` is
[248320, 5120] bf16; 248320/4 = 62080), i.e. what each rank's lm_head call
reads every C=4 verify step.

Arms:
  * rocblas        -- the current service path (S121 SMALLM_GEMM=rocblas)
  * triton_current -- the repo's `triton_matmul` (the SMALLM fallback / WP3
                      n4k target)
  * cand-*         -- M=16-specialised tiled Triton configs (BLOCK_M=16,
                      larger BLOCK_N/BLOCK_K, more warps/stages)

Method: HIP graph replay (the service also replays a captured graph),
rotating x/out buffers across two graphs, weight resident in HBM.  Absolute
time is bare sustained; no profiler in the timed path.  The recorded kernel
name/resource counts come from a separate one-shot profiler/capture.

Targets from the C=4 trace (runs/s134-post-r2-two-track/RESULT-TP4.md):
  current rocBLAS = 4.551 ms/step, 1 call/step, 0.6357 GB/rank
  -3.0 ms/step  -> <= 1.551 ms/call (>= 410 GB/s)
  -3.303 ms/step -> <= 1.248 ms/call (>= 509 GB/s)

    .venv/bin/python benchmarks/kernels/benchmark_lm_head_m16.py \
        --out runs/s134-post-r2-two-track/wp5_lm_head_m16.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from vllm.model_executor.layers.utils import triton_matmul

M, K = 16, 5120
N = 62080
WEIGHT = "/mnt/game/models/Qwen3.8-27B-FP8/outside.safetensors"


@triton.jit
def _m16_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_bn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_am = tl.arange(0, BLOCK_M)
    a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < K - k * BLOCK_K) & (offs_bn[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c = acc.to(tl.float16)
    c_ptrs = c_ptr + offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=(offs_bn[None, :] < N))


def load_weight(rows: int) -> torch.Tensor:
    with safe_open(WEIGHT, framework="pt", device="cpu") as f:
        w = f.get_slice("lm_head.weight")[:rows]
    return w.to(torch.float16).contiguous().cuda()


def make_call(arm: str, w: torch.Tensor, x: torch.Tensor, out: torch.Tensor):
    if arm == "rocblas":
        return lambda: torch.mm(x, w.t(), out=out)
    if arm == "triton_current":
        return lambda: triton_matmul(x, w)
    raise KeyError(arm)


def build_cand(block_n: int, block_k: int, warps: int, stages: int, w, x, out):
    grid = (triton.cdiv(N, block_n),)
    holder = {}

    def fn():
        holder["ret"] = _m16_kernel[grid](
            x,
            w,
            out,
            N,
            K,
            x.stride(0),
            x.stride(1),
            w.stride(1),
            w.stride(0),
            out.stride(0),
            out.stride(1),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            BLOCK_M=16,
            num_warps=warps,
            num_stages=stages,
        )
        return out

    return fn, grid, holder


def capture(fn):
    for _ in range(12):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def time_graphs(graphs, iters: int, inner: int) -> float:
    for g in graphs:
        for _ in range(3):
            g.replay()
    torch.cuda.synchronize()
    samples = []
    for i in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for j in range(inner):
            graphs[j % len(graphs)].replay()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / inner)
    return statistics.median(samples)


def numeric(call, ref: torch.Tensor) -> dict:
    out = call().float()
    torch.cuda.synchronize()
    diff = (out - ref).abs()
    denom = ref.abs().clamp_min(1e-6)
    return {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "max_rel": (diff / denom).max().item(),
        "rel_l2": (
            (diff.square().sum() / ref.square().sum().clamp_min(1e-12)).sqrt()
        ).item(),
        "allclose_1e-2": bool(torch.allclose(out, ref, atol=1e-2, rtol=1e-2)),
    }


def dispatch_names(fn) -> list[str]:
    """Unique CUDA kernel names for one call (dispatch evidence)."""
    from torch.profiler import DeviceType, ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    names = []
    for e in p.events():
        if e.device_type == DeviceType.CUDA and e.name not in names:
            names.append(e.name)
    return names[:4]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=N)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    torch.cuda.set_device(0)
    torch.manual_seed(0)
    w = load_weight(a.rows)
    x0 = torch.randn(M, K, device="cuda", dtype=torch.float16)
    x1 = torch.randn(M, K, device="cuda", dtype=torch.float16)
    o0 = torch.empty(M, a.rows, device="cuda", dtype=torch.float16)
    o1 = torch.empty(M, a.rows, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()

    bytes_moved = (w.numel() + x0.numel() + o0.numel()) * 2
    flops = 2 * M * a.rows * K
    print(f"shape M={M} N={a.rows} K={K} fp16  weight={w.numel() * 2 / 1e9:.6f} GB")
    print(f"bytes/call={bytes_moved / 1e9:.6f} GB  flops/call={flops / 1e9:.3f} GFLOP")
    print("targets: <=1.551 ms (-3.0 ms/step) / <=1.248 ms (-3.303 ms/step)")

    ref_call = make_call("rocblas", w, x0, o0)
    ref = ref_call().float()
    torch.cuda.synchronize()

    arms = {}
    for name in ("rocblas", "triton_current"):
        calls = [
            make_call(name, w, x0, o0),
            make_call(name, w, x1, o1),
        ]
        graphs = [capture(fn) for fn in calls]
        ms = time_graphs(graphs, a.iters, a.inner)
        num = numeric(calls[0], ref)
        gbs = bytes_moved / (ms / 1e3) / 1e9
        arms[name] = {
            "ms": ms,
            "GB_s": gbs,
            "TFLOP_s": flops / (ms / 1e3) / 1e12,
            "numeric": num,
            "dispatch": dispatch_names(calls[0]),
        }
        print(
            f"\n{name:24s} {ms:8.4f} ms  {gbs:8.1f} GB/s  "
            f"{flops / (ms / 1e3) / 1e12:7.3f} TFLOP/s  "
            f"max|d|={num['max_abs']:.5f} relL2={num['rel_l2']:.3e}"
        )

    cand_cfgs = [
        (64, 64, 2, 3),
        (128, 64, 4, 3),
        (128, 64, 8, 3),
        (128, 128, 4, 2),
        (128, 128, 8, 2),
        (256, 64, 4, 3),
        (256, 64, 8, 3),
        (256, 128, 8, 2),
        (256, 32, 8, 3),
        (256, 32, 4, 3),
        (256, 64, 8, 2),
        (256, 64, 4, 2),
        (128, 64, 4, 2),
        (128, 64, 8, 2),
        (512, 32, 8, 1),
    ]
    best = None
    for bn, bk, warps, stages in cand_cfgs:
        label = f"cand-N{bn}K{bk}w{warps}s{stages}"
        try:
            fn0, _, h0 = build_cand(bn, bk, warps, stages, w, x0, o0)
            fn1, _, _ = build_cand(bn, bk, warps, stages, w, x1, o1)
            calls = [fn0, fn1]
            graphs = [capture(fn) for fn in calls]
            ms = time_graphs(graphs, a.iters, a.inner)
            num = numeric(calls[0], ref)
            ret = h0.get("ret")
            res = (
                {
                    "n_regs": ret.n_regs,
                    "n_spills": ret.n_spills,
                    "shared_bytes": getattr(ret.metadata, "shared", None),
                }
                if ret is not None
                else None
            )
            gbs = bytes_moved / (ms / 1e3) / 1e9
            arms[label] = {
                "ms": ms,
                "GB_s": gbs,
                "TFLOP_s": flops / (ms / 1e3) / 1e12,
                "numeric": num,
                "resources": res,
                "dispatch": dispatch_names(calls[0]),
                "cfg": [bn, bk, warps, stages],
            }
            print(
                f"{label:24s} {ms:8.4f} ms  {gbs:8.1f} GB/s  "
                f"{flops / (ms / 1e3) / 1e12:7.3f} TFLOP/s  "
                f"max|d|={num['max_abs']:.5f} relL2={num['rel_l2']:.3e}"
            )
            if best is None or ms < best["ms"]:
                best = arms[label] | {"label": label}
        except Exception as exc:  # noqa: BLE001 - a bad config must not kill the sweep
            print(f"{label:24s} FAILED: {type(exc).__name__}: {exc}")

    if best:
        target_30 = 1.551
        target_3303 = 1.248
        print(f"\nbest={best['label']} {best['ms']:.4f} ms {best['GB_s']:.1f} GB/s")
        print(
            f"  vs current rocblas {arms['rocblas']['ms']:.4f} ms: "
            f"saving {arms['rocblas']['ms'] - best['ms']:.4f} ms/step"
        )
        print(
            f"  <=1.551 ms (-3.0): {'YES' if best['ms'] <= target_30 else 'NO'}"
            f"   <=1.248 ms (-3.303): "
            f"{'YES' if best['ms'] <= target_3303 else 'NO'}"
        )

    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "shape": [M, a.rows, K],
                    "dtype": "float16",
                    "bytes_per_call": bytes_moved,
                    "flops_per_call": flops,
                    "arms": arms,
                },
                fh,
                indent=1,
            )
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
