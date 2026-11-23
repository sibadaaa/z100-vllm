#!/usr/bin/env python3
"""S120 WP2 microbenchmark: the lm_head GEMV (fp16_gemv_stream_mn) at the
verify shape, M=16 and M=32 against rocBLAS.

DESIGN §2.3 asks for M=32 to stop going through rocBLAS `Cijk_*` (4.558 ms,
139.5 GB/s) and take the "read the weight once for the whole step" route the
draft pass already uses (M=8 GEMV: 1.522 ms, 417.6 GB/s).   The kernel only
instantiates M <= 8 (`kMsMax`), so the first question is empirical:

  * what does the EXISTING kernel family do at M=16/32, and
  * what does the wide-N GEMV reach at the real shape (N_rank=62080, K=5120)?

Everything here is measured in-process on an idle card; the reference is a
fp64 dequantised matmul, and the correctness criterion is max|d| relative to
|max| (the S103/S117 convention) plus an output md5 for the run-to-run check.

Shape provenance: N_rank = vocab/TP = 248320/4 = 62080, K = hidden = 5120,
both read from the checkpoint config, NOT from DESIGN §2.3 (which quotes
37,984 x 6144 -- a different model's constant, see other_attribution.md §0).

Usage:
  .venv/bin/python runs/s120-p1-rest/wp2_lmhead_probe.py \
      --ms 1,2,4,8,16,32 --out runs/s120-p1-rest/lmhead_probe.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import torch
import torch.nn.functional as F

CONFIG = "/mnt/game/models/Qwen3.8-27B-FP8/config.json"
TP = 4


def shapes():
    cfg = json.load(open(CONFIG))["text_config"]
    n_rank = cfg["vocab_size"] // TP
    return n_rank, cfg["hidden_size"]


def bench(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="1,2,4,8,16,32")
    ap.add_argument("--so", default="/home/lyh/z100-vllm/vllm/_rocm_C.abi3.so")
    ap.add_argument("--out", default=None)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    n_rank, hidden = shapes()
    w_bytes = n_rank * hidden * 2
    print(f"# shape N_rank={n_rank} (vocab {n_rank * TP}/TP{TP}) K={hidden}"
          f" weight {w_bytes / 1e9:.4f} GB fp16", flush=True)

    if not torch.cuda.is_available():
        print("no GPU", file=sys.stderr)
        return 2
    torch.ops.load_library(args.so)
    have_mn = hasattr(torch.ops._rocm_C, "fp16_gemv_stream_mn")
    print(f"# fp16_gemv_stream_mn registered: {have_mn}", flush=True)

    torch.manual_seed(0)
    # The real lm_head weight is fp16 on the device (checkpoint BF16 is cast at
    # load, see the S117 arm log).  Reading the true weights is not required for
    # a bandwidth probe; values only feed the correctness check.
    w = (torch.randn(n_rank, hidden, device="cuda") * 0.02).to(torch.float16)
    ms = [int(x) for x in args.ms.split(",")]
    a_all = (torch.randn(max(ms), hidden, device="cuda")).to(torch.float16)

    rows = []
    for m in ms:
        x = a_all[:m].contiguous()
        ref = F.linear(x.double(), w.double())
        r = {"M": m, "N": n_rank, "K": hidden}
        # 1) rocBLAS reference (what production runs at M=32)
        try:
            f = lambda: F.linear(x, w)  # noqa: E731
            t = bench(f, args.warmup, args.iters)
            out = F.linear(x, w)
            d = (out.double() - ref).abs().max().item()
            scale = ref.abs().max().item()
            r["rocblas_ms"] = t
            r["rocblas_gbs"] = w_bytes / (t / 1e3) / 1e9
            r["rocblas_relerr"] = d / scale
            r["rocblas_md5"] = hashlib.md5(
                out.cpu().numpy().tobytes()).hexdigest()[:12]
        except Exception as exc:  # noqa: BLE001
            r["rocblas_err"] = repr(exc)
        # 2) the existing streaming GEMV family
        if have_mn:
            try:
                f = lambda: torch.ops._rocm_C.fp16_gemv_stream_mn(x, w, None, 256)  # noqa: E731
                t = bench(f, args.warmup, args.iters)
                out = torch.ops._rocm_C.fp16_gemv_stream_mn(x, w, None, 256)
                d = (out.double() - ref).abs().max().item()
                scale = ref.abs().max().item()
                r["gemv_ms"] = t
                r["gemv_gbs"] = w_bytes / (t / 1e3) / 1e9
                r["gemv_relerr"] = d / scale
                r["gemv_md5"] = hashlib.md5(
                    out.cpu().numpy().tobytes()).hexdigest()[:12]
            except Exception as exc:  # noqa: BLE001
                r["gemv_err"] = repr(exc)
        rows.append(r)
        print(f"  M={m:2d}  rocBLAS {r.get('rocblas_ms', float('nan')):7.3f} ms "
              f"{r.get('rocblas_gbs', 0):6.1f} GB/s  |  "
              f"gemv {r.get('gemv_ms', float('nan')):7.3f} ms "
              f"{r.get('gemv_gbs', 0):6.1f} GB/s  "
              f"{'REJECTED: ' + r['gemv_err'][:60] if 'gemv_err' in r else ''}",
              flush=True)

    print("\n# per-step effect at the verify pass (1 launch/step in the trace)")
    base = next((x for x in rows if x["M"] == 32), {})
    for x in rows:
        if x["M"] in (16, 32) and "gemv_ms" in x and "rocblas_ms" in x:
            print(f"  M={x['M']}: save {x['rocblas_ms'] - x['gemv_ms']:+.3f} ms/step"
                  f" (target from DESIGN: {base.get('rocblas_ms', 0) - 2.5:+.2f})")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump({"n_rank": n_rank, "hidden": hidden,
                   "weight_bytes": w_bytes, "rows": rows}, open(args.out, "w"),
                  indent=1)
        print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
