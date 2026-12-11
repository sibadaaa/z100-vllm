"""S125 WP0/WP1 cross-check: time the SHIPPED fp8 block GEMV on real shapes.

The WP1 probe's baseline arm is a hand copy of the shipped slice body; this
script times the actual production `_rocm_C` so the probe's stream column can
be validated against the kernel the service runs (and the WP0 truth table --
"which instantiation does M take" -- can be pinned on the real op).

Run through .s125/run.sh so an arm can be substituted:
    .s125/run.sh .s117/arms/build_wp1/_rocm_C.abi3.so 0 \
        .venv/bin/python .s125/real_gemv_time.py
"""

import argparse
import json
import os
import statistics
import sys

import torch


def bench(fn, iters=100, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--md", type=int, default=8)
    args = ap.parse_args()

    import vllm  # noqa: F401
    import vllm._rocm_C  # noqa: F401
    from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import _device_lut

    lut = _device_lut(torch.float8_e4m3fn, torch.device("cuda"))
    bn, bk = 128, 128
    # (label, N, K) per-rank TP4 production shapes; N is rounded up to block_n.
    shapes = [
        ("gate_up", 8704, 5120),
        ("qkv", 2048, 5120),
        ("down", 1280, 4352),
        ("o_proj", 1280, 1536),
        ("design_4352", 4352, 5120),
        ("lm_head(gemv leg)", 62080, 5120),
    ]
    rows = []
    for M in (1, 2, 4, 5, 6, 7, 8, args.md):
        M = int(M)
        for label, N, K in shapes:
            nkb = K // bk
            a = (torch.randn(M, K, device="cuda") * 0.5).to(torch.float16)
            w = torch.randint(0, 126, (N, K), device="cuda", dtype=torch.uint8)
            w = w.view(torch.float8_e4m3fn)
            w_s = (torch.rand(N // bn, nkb, device="cuda") * 0.02 + 1e-3).float()
            out_dtype = torch.float16

            def run():
                return torch.ops._rocm_C.fp8_emu_gemm_block_w8a16(
                    a, w, w_s, lut, None, out_dtype, 256, 0, bn, bk
                )

            try:
                ms = bench(run)
            except Exception as exc:  # noqa: BLE001
                print(f"  M={M} {label}: FAILED {exc}", file=sys.stderr)
                continue
            gbs = N * K / (ms * 1e6)
            rows.append(dict(M=M, label=label, N=N, K=K, ms=ms, gbs=gbs,
                             w_mib=N * K / 1048576))
            print(f"  M={M:<2d} {label:<18s} N={N:<6d} K={K:<6d} "
                  f"{ms:8.4f} ms  {gbs:7.1f} GB/s  (W {N*K/1048576:.1f} MiB)")
        print()

    if args.out:
        args.out = os.path.abspath(args.out)
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)
        print(f"[real_gemv_time] wrote {args.out} ({len(rows)} cells)")


if __name__ == "__main__":
    main()
