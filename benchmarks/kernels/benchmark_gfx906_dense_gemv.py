# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense fp16/bf16 decode GEMV benchmark for gfx906 (V100/Z100, Vega20).

Measures `torch.ops._rocm_C.bf16_emu_gemv` on the decode shape class and
reports the achieved weight-read bandwidth against the card's measured read
roof, because the kernel is a pure streaming read of W: its ceiling is
`N * K * element_size` bytes at the roof, independent of M up to the point
where the M-fold A re-read and the dot2 chain stop being free.

Baseline (2026-11-26, single Z100L, probe `tools/dcu/gemv-attrib/`):

    read roof (read_roof.cpp)            789.7 GB/s
    N=17408 K=5120 fp16  M=1 0.2634 ms   645 GB/s
                         M=2 0.4248       490
                         M=4 0.7009       297
                         M=8 1.2609       165

With the S124 exact-M uint4 instances the same probe geometry measures
0.2293 / 0.2714 / 0.4860 / 0.6237 ms, i.e. 1.14x / 1.46x / 1.48x / 2.01x.

Usage:

    .venv/bin/python benchmarks/kernels/benchmark_gfx906_dense_gemv.py \
        --dtype float16 --route 2

Exit code is non-zero when no gfx906 emulated GEMV op is registered, so the
script is inert on other hardware.
"""

import argparse
import itertools
import json

import torch

# `import vllm` builds the platform object but does not load the ROCm
# extension; the ops only appear once a module imports it (the linear-kernel
# table does this lazily).
import vllm._rocm_C  # noqa: F401

import vllm  # noqa: F401

# Measured read roof on the Z100L the numbers above were taken on
# (`tools/dcu/gemv-attrib/read_roof.cpp`, 2026-11-26). Override with --roof.
READ_ROOF_GB_S = 789.7

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def _threads_for(n_out: int) -> int:
    """The thread count the production dispatch picks (utils.py, measured)."""
    return 128 if n_out <= 4096 else 64


def _time_us(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.accelerator.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def bench_one(op, dtype, m, n, k, route, warmup, iters):
    """Time one (dtype, M, N, K) cell and return (us, GB/s, max abs error)."""
    x = (torch.randn(m, k, device="cuda") * 0.5).to(dtype)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(dtype)
    ref = torch.nn.functional.linear(x.to(torch.float32), w.to(torch.float32))
    threads = _threads_for(n)

    out = op(x, w, None, threads, route, False)
    err = (out.to(torch.float32) - ref.to(torch.float32)).abs().max().item()

    us = _time_us(lambda: op(x, w, None, threads, route, False), warmup, iters)
    weight_bytes = n * k * x.element_size()
    gbs = weight_bytes / (us * 1e3)
    return us, gbs, err


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float16")
    parser.add_argument(
        "--route",
        type=int,
        default=0,
        help="0 = auto (fp16 -> dot2, bf16 -> fp32), 1 = fp32, 2 = dot2",
    )
    parser.add_argument("--m", type=int, nargs="+", default=list(range(1, 9)))
    parser.add_argument("--n", type=int, nargs="+", default=[512, 1280, 17408])
    parser.add_argument("--k", type=int, nargs="+", default=[5120, 10240])
    parser.add_argument("--roof", type=float, default=READ_ROOF_GB_S)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--json", default="", help="also write the table here")
    args = parser.parse_args()

    if not hasattr(torch.ops, "_rocm_C") or not hasattr(
        torch.ops._rocm_C, "bf16_emu_gemv"
    ):
        print(
            "torch.ops._rocm_C.bf16_emu_gemv is not registered: this "
            "benchmark needs a gfx906 build of the ROCm extension.",
        )
        return 1

    dtype = DTYPES[args.dtype]
    op = torch.ops._rocm_C.bf16_emu_gemv
    roof = args.roof

    rows = []
    header = (
        f"{'dtype':9s} {'M':>2s} {'N':>6s} {'K':>6s} {'us':>9s} "
        f"{'GB/s':>7s} {'% roof':>7s} {'max|err|':>10s}"
    )
    print(header)
    for m, n, k in itertools.product(args.m, args.n, args.k):
        us, gbs, err = bench_one(
            op, dtype, m, n, k, args.route, args.warmup, args.iters
        )
        rows.append(dict(dtype=args.dtype, m=m, n=n, k=k, us=us, gb_s=gbs, err=err))
        print(
            f"{args.dtype:9s} {m:2d} {n:6d} {k:6d} {us:9.3f} "
            f"{gbs:7.1f} {100.0 * gbs / roof:6.1f}% {err:10.3e}"
        )

    best = max(rows, key=lambda r: r["gb_s"])
    print(
        f"\nread roof (measured) = {roof:.1f} GB/s; best cell "
        f"M={best['m']} N={best['n']} K={best['k']} at {best['gb_s']:.1f} GB/s "
        f"({100.0 * best['gb_s'] / roof:.1f}%)",
    )
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"roof_gb_s": roof, "rows": rows}, f, indent=1)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
