#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""S103 shape sweep: time the production W8A16 fp8 GEMV entry point at the
real TP=2 decode shapes, per (shape, M[, arm]).

Two usage modes (IMPL-20261117):
  * WP-A: one process per kill-switch .so arm (``--so`` + ``--arm-label``);
    the arms differ only by the compiled-in macro, so the delta of the M=4
    times attributes the A-LDS / LUT / MAC components.
  * WP-C/E: one process, several in-process arms switched through
    ``torch.ops._rocm_C.set_gemv_arm(rows, nt, cpl, chains, pk)`` (``-1`` =
    auto), via ``--arms "cpl=2,ch=4,pk=0" ...``.

The process env is pinned to the production decode arm
(ROWS=4 / M1=1 / WA=1 / MAX_M=16 / STREAM=1) before the library loads, so the
geometry matches serve_deploy.sh; override with ``--env KEY=VAL`` (repeatable).

Usage:
  .venv/bin/python tools/dcu/gemv_shape_sweep.py \
      --so .s103/arms/build_base/_rocm_C.abi3.so --arm-label base \
      --shapes mlp.gate_up,mlp.down,gdn.out --ms 1,4 \
      --out runs/shape-adapt-20261117/wpA_base.json
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

# (tag, N, K, calls_per_step) -- per-rank shapes, TP=2 (same table as
# runs/diag-tp2-decode-20261117/gemv_tp2_probe.py).
SHAPES = [
    ("gdn.in_qkvz", 8192, 5120, 48),
    ("gdn.out", 5120, 3072, 48),
    ("mlp.gate_up", 17408, 5120, 64),
    ("mlp.down", 5120, 8704, 64),
    ("fa.qkv", 7168, 5120, 16),
    ("fa.o", 5120, 3072, 16),
    ("mtp.q", 6144, 5120, 1),
    ("mtp.o", 5120, 3072, 1),
    ("mtp.gate_up", 17408, 5120, 1),
    ("mtp.down", 5120, 8704, 1),
]
BLOCK_N = BLOCK_K = 128

# Production decode arm (serve_deploy.sh); envs are parsed once per process.
PROD_ENV = {
    "VLLM_DCU_FP8_GEMV_STREAM": "1",
    "VLLM_DCU_FP8_GEMV_STREAM_ROWS": "4",
    "VLLM_DCU_FP8_GEMV_M1": "1",
    "VLLM_DCU_FP8_GEMV_WA": "1",
    "VLLM_DCU_FP8_GEMV_MAX_M": "16",
}


def fp8_to_fp16_lut():
    bits = torch.arange(256, dtype=torch.int32)
    sign = torch.where((bits >> 7) & 1 == 1, -1.0, 1.0)
    exp = (bits >> 3) & 0xF
    man = bits & 0x7
    val = torch.where(
        exp == 0,
        man.float() * (1.0 / 8.0) * 2.0 ** (1 - 7),
        (1.0 + man.float() * (1.0 / 8.0)) * torch.pow(2.0, exp.float() - 7),
    )
    out = sign * val
    out = torch.where((exp == 0xF) & (man == 0x7),
                      torch.tensor(float("nan")), out)
    return out.to(torch.float16).contiguous()


def bench(fn, warmup=10, iters=50):
    for _ in range(warmup):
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


def parse_arm(spec):
    """`cpl=2,ch=4,pk=1` -> dict; missing keys = -1 (auto)."""
    d = {"rows": -1, "nt": -1, "cpl": -1, "ch": -1, "pk": -1}
    for kv in spec.split(","):
        k, v = kv.split("=")
        if k not in d:
            raise ValueError(f"unknown arm key {k!r} in {spec!r}")
        d[k] = int(v)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default="/home/lyh/z100-vllm/vllm/_rocm_C.abi3.so")
    ap.add_argument("--arm-label", default="base")
    ap.add_argument("--shapes", default="all",
                    help="comma list of SHAPES tags or 'all'")
    ap.add_argument("--ms", default="1,4")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--peak-gbs", type=float, default=782.0)
    ap.add_argument("--arms", nargs="*", default=["auto"],
                    help='in-process arms, e.g. "cpl=1,ch=1,pk=0" '
                         '"cpl=2,ch=4,pk=1"; default: a single "auto"')
    ap.add_argument("--env", action="append", default=[],
                    help="extra KEY=VAL, e.g. --env VLLM_DCU_FP8_GEMV_M1=0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    for k, v in PROD_ENV.items():
        os.environ.setdefault(k, v)
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v

    if not torch.cuda.is_available():
        print("no GPU", file=sys.stderr)
        return 2
    torch.ops.load_library(a.so)
    torch.manual_seed(0)

    ms = [int(x) for x in a.ms.split(",")]
    tags = [s[0] for s in SHAPES]
    if a.shapes != "all":
        want = [x.strip() for x in a.shapes.split(",")]
        unknown = [x for x in want if x not in tags]
        if unknown:
            print(f"unknown shapes {unknown}; known: {tags}", file=sys.stderr)
            return 2
        sel = [s for s in SHAPES if s[0] in want]
    else:
        sel = SHAPES

    has_arm_op = hasattr(torch.ops._rocm_C, "set_gemv_arm")
    arms = []
    for spec in a.arms:
        if spec == "auto":
            arms.append(("auto", {"rows": -1, "nt": -1, "cpl": -1,
                                  "ch": -1, "pk": -1}))
        else:
            d = parse_arm(spec)
            arms.append((spec, d))
    if len(arms) > 1 and not has_arm_op:
        print("this .so has no set_gemv_arm; use one arm per process",
              file=sys.stderr)
        return 2

    lut = fp8_to_fp16_lut().cuda()
    print(f"# so={a.so} arm_label={a.arm_label} arms={a.arms} "
          f"ms={ms} env_rows={os.environ['VLLM_DCU_FP8_GEMV_STREAM_ROWS']} "
          f"M1={os.environ['VLLM_DCU_FP8_GEMV_M1']} "
          f"WA={os.environ['VLLM_DCU_FP8_GEMV_WA']}", flush=True)

    rows = []
    for tag, n, k, calls in sel:
        w = (torch.randn(n, k, device="cuda") * 0.05).to(torch.float8_e4m3fn)
        nb, nk = (n + BLOCK_N - 1) // BLOCK_N, k // BLOCK_K
        w_s = torch.rand(nb, nk, device="cuda", dtype=torch.float32) * 0.5 + 0.75
        a_all = (torch.randn(max(ms), k, device="cuda") * 0.5).to(torch.float16)
        w64 = lut[w.view(torch.uint8).long()].double()
        row_scale = w_s.repeat_interleave(BLOCK_N, dim=0)[:n].double()
        for kb in range(nk):
            w64[:, kb * BLOCK_K:(kb + 1) * BLOCK_K] *= \
                row_scale[:, kb].unsqueeze(1)
        ref_all = F.linear(a_all.double(), w64)

        for arm_name, arm_d in arms:
            if has_arm_op:
                torch.ops._rocm_C.set_gemv_arm(
                    arm_d["rows"], arm_d["nt"], arm_d["cpl"],
                    arm_d["ch"], arm_d["pk"])
            for m in ms:
                aa = a_all[:m].contiguous()
                ref = ref_all[:m]

                def call():
                    return torch.ops._rocm_C.fp8_emu_gemm_block_w8a16(
                        aa, w, w_s, lut, None, torch.float16, 64, 0,
                        BLOCK_N, BLOCK_K)

                out = call()
                rel = ((out.double() - ref).abs().max()
                       / ref.abs().max().clamp_min(1e-30)).item()
                bad = not torch.isfinite(out.double()).all().item()
                us = bench(call, warmup=a.warmup, iters=a.iters) * 1e3
                gbs = n * k / us / 1e3
                rows.append({"tag": tag, "N": n, "K": k, "M": m,
                             "arm": arm_name, "us": round(us, 2),
                             "gbs": round(gbs, 1),
                             "pct_peak": round(100 * gbs / a.peak_gbs, 1),
                             "rel_err": float(f"{rel:.2e}"),
                             "nonfinite": bad,
                             "calls_per_step": calls})
                print(f"RESULT {tag:13s} N={n:6d} K={k:5d} M={m:2d} "
                      f"arm={arm_name:18s} t={us:9.2f}us {gbs:6.1f} GB/s "
                      f"({100*gbs/a.peak_gbs:4.1f}% peak) rel={rel:.1e}",
                      flush=True)
        del w, w_s, w64, ref_all
        torch.cuda.empty_cache()

    summary = {}
    for m in ms:
        for arm_name in [x[0] for x in arms]:
            selr = [r for r in rows if r["M"] == m and r["arm"] == arm_name]
            b = sum(r["N"] * r["K"] * r["calls_per_step"] for r in selr)
            t = sum(r["us"] * r["calls_per_step"] for r in selr)
            summary[f"M={m}/{arm_name}"] = {
                "fp8_bytes_gb": round(b / 1e9, 2),
                "ms_per_step": round(t / 1e3, 2),
                "eff_gbs": round(b / t / 1e3, 1),
                "pct_peak": round(100 * (b / t / 1e3) / a.peak_gbs, 1),
            }
            print(f"SUMMARY M={m} arm={arm_name} {json.dumps(summary[f'M={m}/{arm_name}'])}",
                  flush=True)

    # Arm deltas at each M (time vs the first arm; positive = faster).
    deltas = {}
    base_arm = arms[0][0]
    for m in ms:
        base_t = sum(r["us"] * r["calls_per_step"] for r in rows
                     if r["M"] == m and r["arm"] == base_arm)
        d = {}
        for arm_name in [x[0] for x in arms[1:]]:
            t = sum(r["us"] * r["calls_per_step"] for r in rows
                    if r["M"] == m and r["arm"] == arm_name)
            d[arm_name] = round(100 * (base_t - t) / base_t, 1)
        deltas[f"M={m}"] = d
    if len(arms) > 1:
        print(f"DELTA vs {base_arm} (% faster): {json.dumps(deltas)}",
              flush=True)

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"so": a.so, "arm_label": a.arm_label,
                   "device": torch.cuda.get_device_name(0),
                   "peak_gbs": a.peak_gbs, "arms": [x[0] for x in arms],
                   "rows": rows, "summary": summary, "deltas": deltas},
                  open(a.out, "w"), indent=1)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
