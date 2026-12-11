#!/usr/bin/env python3
"""Read-ceiling sweep for the S38/S39 905 GB/s path.

1 GiB fp16 working set, window-timed (one event pair around 30 back-to-back
launches), so launch gap is amortized.  ``read1`` with BLOCK=4096 and the
default 4 warps is the codegen that measured ~905 GB/s: 4096 fp16 / 128 lanes
= 64 B/lane, lowered as four independent 16 B global loads per lane.

``read4`` issues four explicit ``tl.load`` blocks.  Sweep BLOCK/num_warps so
the comparison is tuned rather than default-vs-default.

Run (GPU 3 idle):
    source tools/dcu/env.sh
    HIP_VISIBLE_DEVICES=3 .venv/bin/python tools/dcu/read_ceiling_sweep.py
"""

import torch
import triton
import triton.language as tl


@triton.jit
def read1_kernel(X, OUT, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    tl.store(OUT + pid, tl.sum(x.to(tl.float32), axis=0))


@triton.jit
def read4_kernel(X, OUT, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * BLOCK * 4
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(4):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offs)
        acc += x.to(tl.float32)
    tl.store(OUT + pid, tl.sum(acc, axis=0))


def bench(fn, iters=30, warmup=8):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def main():
    n = 512 * 1024 * 1024  # 1 GiB fp16
    x = torch.randn(n, device="cuda:0", dtype=torch.float16)
    ref = x.sum(dtype=torch.float32).item()
    print(f"device={torch.cuda.get_device_name(0)} ref_sum={ref:.3f}")

    configs = []
    for block in (2048, 4096, 8192):
        for nw in (2, 4, 8):
            configs.append(("read1", block, nw))
    for block in (512, 1024, 2048, 4096):
        for nw in (4, 8):
            configs.append(("read4", block, nw))

    header = f"{'kernel':7s} {'BLOCK':>6s} {'warps':>5s} {'grid':>8s} {'GB/s':>9s} {'ms':>8s} {'rel':>9s}"
    print(header)
    print("-" * len(header))
    for kind, block, nw in configs:
        if kind == "read1":
            grid = (n // block,)
            out = torch.empty(grid[0], device="cuda:0", dtype=torch.float32)
            fn = lambda: read1_kernel[grid](x, out, BLOCK=block, num_warps=nw)
        else:
            grid = (n // (block * 4),)
            out = torch.empty(grid[0], device="cuda:0", dtype=torch.float32)
            fn = lambda: read4_kernel[grid](x, out, BLOCK=block, num_warps=nw)

        fn()
        torch.cuda.synchronize()
        got = out.sum().item()
        rel = abs(got - ref) / abs(ref)
        # S104 WP0 sink guard: a probe that lets the compiler drop the loads
        # reports a fake multi-TB/s ceiling (2026-11-18: 3165 GB/s).  The sink
        # must be read back into the result, so a mismatch is a hard failure.
        assert torch.isfinite(out).all().item(), "probe sink non-finite"
        assert rel < 1e-2, f"probe sink mismatch rel={rel:.2e}: loads dropped?"
        ms = bench(fn)
        gbs = n * 2 / ms / 1e6
        flag = "" if rel < 1e-3 else "  <-- CHECK"
        print(
            f"{kind:7s} {block:6d} {nw:5d} {grid[0]:8d} {gbs:9.1f} {ms:8.3f} {rel:9.2e}{flag}"
        )


if __name__ == "__main__":
    main()
