"""S126 WP1: production-shape tile matrix + weighted verify-face verdict.

Every (shape, M, cfg) cell is launched directly through the production op on the
shipped extension (``VLLM_DCU_FP8_GEMV_MAX_M=1`` takes M >= 2 off the GEMV
branch).  Timing is the median of ``--reps`` independent CUDA-event runs; the
numeric gate compares each cfg against an fp64 reference and against ``auto``.

The weighted verdict uses the trace-derived per-step verify-face times from
``wp0_truth_table.md`` §2 (bucket -> shape -> ms/step), so a cfg choice is worth
only what the launch it applies to is worth.

Usage:
    VLLM_DCU_FP8_GEMV_MAX_M=1 .venv/bin/python \
        docs/perf/data/s126/wp1_matrix.py [--reps 5]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

import torch

# (bucket label, per-rank N, K, verify ms/step, draft ms/step)
# The bucket labels are the trace duration fingerprints the census matched; the
# per-step ms are the 5 *_full-count_* steps' sums (see wp0_verify_truth.md §2):
#   ~825us -> fused MLP gate_up (8704 x 5120, cfg2/BK64x64 auto)
#   ~300us -> row-parallel MLP down_proj (5120 x 4352, cfg1 auto)
#   ~350us -> GDN fused in_proj_qkvz (4096 x 5120, cfg1 auto)
#   ~100us -> row-parallel o_proj / GDN out_proj (5120 x 1536, cfg1 auto)
#   ~275us -> full-attention q/kv projection (3072 x 5120, cfg1 auto)
SHAPES = [
    ("gate_up", 8704, 5120, 50.08, 4.18),
    ("down_mlp", 5120, 4352, 20.11, 1.36),
    ("gdn_qkvz", 4096, 5120, 15.71, 1.51),
    ("o_proj", 5120, 1536, 6.76, 0.56),
    ("q_proj", 3072, 5120, 3.46, 0.24),
]
CFGS = [("auto", 0), ("cfg1", 1), ("cfg2", 36), ("cfg4", 38), ("cfg5", 5)]
MS = [24, 32]
BN = BK = 128
OUT = "docs/perf/data/s126/wp1_matrix.txt"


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


def ref_fp64(a: torch.Tensor, w: torch.Tensor, w_s: torch.Tensor):
    N, K = w.shape
    wd = w.to(torch.float32).to(torch.float64).reshape(N // BN, BN, K // BK, BK)
    wd = (wd * w_s.to(torch.float64)[:, None, :, None]).reshape(N, K)
    return a.to(torch.float64) @ wd.T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--device", type=int, default=2)
    args = ap.parse_args()
    os.environ.setdefault("HIP_VISIBLE_DEVICES", str(args.device))

    import vllm  # noqa: F401
    import vllm._rocm_C  # noqa: F401
    from vllm.model_executor.kernels.linear.scaled_mm.gfx906_fp8 import (
        _device_lut,
    )

    lut = _device_lut(torch.float8_e4m3fn, torch.device("cuda"))
    op = torch.ops._rocm_C.fp8_emu_gemm_block_w8a16
    lines = []
    table = {}
    for label, N, K, v_ms, d_ms in SHAPES:
        w = torch.randint(0, 126, (N, K), device="cuda", dtype=torch.uint8)
        w = w.view(torch.float8_e4m3fn)
        w_s = (torch.rand((N + BN - 1) // BN, K // BK, device="cuda") * 0.02
               + 1e-3).float()
        if (N % BN) != 0:
            raise SystemExit(f"N={N} is not a multiple of block_n={BN}")
        for M in MS:
            a = (torch.randn(M, K, device="cuda") * 0.5).to(torch.float16)
            ref = ref_fp64(a, w, w_s)
            peak = float(ref.abs().max())
            row = {}
            for cname, cfg in CFGS:
                def run(cfg=cfg):
                    return op(a, w, w_s, lut, None, torch.float16, 256, cfg,
                              BN, BK)
                out = run()
                mx = float((out.to(torch.float64) - ref).abs().max())
                us = statistics.median(bench(run) for _ in range(args.reps))
                row[cname] = dict(us=round(us, 1), max_abs=round(mx, 5),
                                  rel=round(mx / peak, 6) if peak else 0.0)
            table[(label, M)] = row
            auto = row["auto"]["us"]
            best = min(row, key=lambda c: row[c]["us"])
            txt = (f"{label:9s} N={N:<5d} K={K:<5d} M={M:2d}  " +
                   "  ".join(f"{c}={row[c]['us']:7.1f}" for c, _ in CFGS) +
                   f"   best={best:5s} {auto / row[best]['us']:.3f}x"
                   f"   max|d|={row[best]['max_abs']:.4f} "
                   f"({row[best]['rel']:.2e} of peak)")
            print(txt, flush=True)
            lines.append(txt)
        del w, w_s
        torch.cuda.empty_cache()

    # --- weighted verify-face verdict -------------------------------------
    lines.append("")
    lines.append("weighted verify face (verify + draft ms/step, "
                 "from wp0_truth_table.md §2):")
    total0 = 0.0
    for label, N, K, v_ms, d_ms in SHAPES:
        auto = table[(label, 32)]["auto"]["us"]
        for cname, _ in CFGS:
            row = table[(label, 32)][cname]
            gain = auto / row["us"]
            t = v_ms + d_ms
            total0 += 0  # keep the first pass separate
        lines.append(f"  {label:9s} face {v_ms + d_ms:6.2f} ms/step  " +
                     "  ".join(
                         f"{c}:{v_ms + d_ms:.2f}->"
                         f"{(v_ms + d_ms) / (auto / table[(label, 32)][c]['us']):6.2f}"
                         for c, _ in CFGS))
    face0 = sum(v + d for _, _, _, v, d in SHAPES)
    lines.append(f"  baseline face = {face0:.2f} ms/step")
    for pick in ("auto", "cfg1", "cfg2", "cfg4", "cfg5"):
        newface = 0.0
        for label, N, K, v_ms, d_ms in SHAPES:
            auto = table[(label, 32)]["auto"]["us"]
            us = table[(label, 32)][pick]["us"]
            newface += (v_ms + d_ms) * us / auto
        lines.append(f"  all->{pick:5s}: face {newface:6.2f} ms/step  "
                     f"{face0 / newface:.4f}x  "
                     f"save {face0 - newface:5.2f} ms/step")
    # the per-shape gate: only shapes with >=1.20x may change tile
    lines.append("")
    lines.append("per-shape gate (>=1.20x only), best cfg per shape:")
    newface = 0.0
    for label, N, K, v_ms, d_ms in SHAPES:
        row = table[(label, 32)]
        auto = row["auto"]["us"]
        best = min(row, key=lambda c: row[c]["us"])
        gain = auto / row[best]["us"]
        if gain >= 1.20:
            newface += (v_ms + d_ms) * row[best]["us"] / auto
            lines.append(f"  {label:9s} {best:5s} {gain:.3f}x  "
                         f"{v_ms + d_ms:.2f} -> "
                         f"{(v_ms + d_ms) / gain:.2f} ms/step  [ROUTE]")
        else:
            newface += v_ms + d_ms
            lines.append(f"  {label:9s} keep auto ({gain:.3f}x best)  "
                         f"[KEEP]")
    lines.append(f"  gated face = {newface:.2f} ms/step  "
                 f"{face0 / newface:.4f}x  save {face0 - newface:.2f} ms/step")
    lines.append(f"  kill line 1.15x -> "
                 f"{'PASS' if face0 / newface >= 1.15 else 'HIT (stop)'}")
    txt = "\n".join(lines)
    print("\n" + txt)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write(txt + "\n")
    with open(OUT.replace(".txt", ".json"), "w") as f:
        json.dump({f"{k[0]}@{k[1]}": v for k, v in table.items()}, f, indent=1)
    print(f"\n[s126] wrote {OUT}")


if __name__ == "__main__":
    main()
