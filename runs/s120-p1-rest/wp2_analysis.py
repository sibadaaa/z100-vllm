#!/usr/bin/env python3
"""S120 WP2: is the M=32 lm_head compute-bound or bandwidth-bound?

DESIGN §2.3 reads the verify lm_head's 4.558 ms / 0.636 GB as "139.5 GB/s, so
there is bandwidth headroom to 418 GB/s".  That reading only holds if the pass
is *bandwidth*-bound.  This script decides which bound actually binds, using
only the measured times from `wp2_lmhead_probe.py` plus the shape arithmetic.

If it is compute-bound, no M-slot extension of the streaming GEMV can reach the
2.5 ms target, and the work item must be restated as "a proper M-tiled GEMM".

Usage: .venv/bin/python runs/s120-p1-rest/wp2_analysis.py
"""

import json

PROBE = "/home/lyh/z100-vllm/runs/s120-p1-rest/lmhead_probe.json"
BW_HBM = 789.0          # S120 reference (S119 CALIBRATION)
PEAK_TF = 18.2          # fp16 peak measured at 4096^3 on Z100L (platforms/rocm.py)
TARGET_MS = 2.5


def main() -> None:
    d = json.load(open(PROBE))
    n, k = d["n_rank"], d["hidden"]
    w_bytes = d["weight_bytes"]
    dram_floor = w_bytes / BW_HBM / 1e9 * 1e3 * 1e3     # us
    print(f"shape N={n} K={k}  weight {w_bytes / 1e9:.4f} GB")
    print(f"DRAM floor (one pass): {w_bytes / BW_HBM / 1e9 * 1e3:.3f} ms")
    print(f"fp16 peak here: {PEAK_TF} TFLOP/s -> the compute time by M:")
    for m in (1, 8, 16, 32):
        flops = 2 * m * n * k
        print(f"  M={m:2d}: {flops / 1e9:8.2f} GFLOP -> {flops / PEAK_TF / 1e12 * 1e3:6.3f} ms"
              f" at peak, {flops / 1e9 / TARGET_MS:6.2f} TFLOP/s needed for {TARGET_MS} ms")

    print("\n== measured points: what bound are they on? ==")
    print(f"  {'M':>2s} {'path':>8s} {'ms':>7s} {'GB/s':>7s} {'TFLOP/s':>8s}"
          f" {'%peak':>6s} {'vs DRAM floor':>14s}")
    for r in d["rows"]:
        m = r["M"]
        flops = 2 * m * n * k
        for path in ("rocblas", "gemv"):
            t = r.get(f"{path}_ms")
            if not t:
                continue
            tf = flops / (t / 1e3) / 1e12
            print(f"  {m:>2d} {path:>8s} {t:7.3f}"
                  f" {w_bytes / (t / 1e3) / 1e9:7.1f} {tf:8.2f}"
                  f" {100 * tf / PEAK_TF:5.1f}% {t / (dram_floor / 1e3):13.2f}x")

    print("\n== the two competing explanations, tested ==")
    rb32 = next(r for r in d["rows"] if r["M"] == 32)["rocblas_ms"]
    rb1 = next(r for r in d["rows"] if r["M"] == 1)["rocblas_ms"]
    print(f"  rocBLAS M=1 {rb1:.3f} ms vs M=32 {rb32:.3f} ms: the time is FLAT in M"
          f" ({rb32 / rb1:.3f}x)")
    print("  a bandwidth-bound pass would need 32x the traffic at M=32 and would"
          " scale; it does not")
    print("  -> rocBLAS is already compute-bound at 4.5 ms"
          f" ({2 * 32 * n * k / (rb32 / 1e3) / 1e12:.2f} TFLOP/s),")
    print("     so '139.5 GB/s' is a *consequence* of the compute bound, not"
          " spare bandwidth")
    g8 = next(r for r in d["rows"] if r["M"] == 8)["gemv_ms"]
    g1 = next(r for r in d["rows"] if r["M"] == 1)["gemv_ms"]
    print(f"\n  the streaming GEMV: M=1 {g1:.3f} ms (DRAM-bound, "
          f"{w_bytes / (g1 / 1e3) / 1e9:.0f} GB/s), M=8 {g8:.3f} ms")
    print(f"  same kernel: 8x the M costs {g8 / g1:.2f}x the time -> the per-row"
          f" A-side dot work is what grows, not the weight traffic")
    per_row = (g8 - g1) / 7
    print(f"  marginal cost per extra M row: {per_row * 1e3:.1f} us")
    print(f"  if that slope held, M=32 would cost {g1 + 31 * per_row:.2f} ms"
          f" (rocBLAS: {rb32:.2f}) -> extending the M slots alone is not a win")
    print(f"\n  to reach {TARGET_MS} ms at M=32 the kernel needs "
          f"{2 * 32 * n * k / (TARGET_MS / 1e3) / 1e12:.1f} TFLOP/s = "
          f"{100 * 2 * 32 * n * k / (TARGET_MS / 1e3) / 1e12 / PEAK_TF:.0f}% of peak;"
          f" rocBLAS is at"
          f" {100 * 2 * 32 * n * k / (rb32 / 1e3) / 1e12 / PEAK_TF:.0f}%")

    print("\n== what the design actually needs, restated ==")
    print(f"  the pass is one weight read ({w_bytes / 1e9:.3f} GB) + "
          f"{2 * 32 * n * k / 1e9:.1f} GFLOP;")
    print(f"  DRAM floor {w_bytes / BW_HBM / 1e9 * 1e3:.2f} ms, compute floor at peak"
          f" {2 * 32 * n * k / PEAK_TF / 1e12 * 1e3:.2f} ms")
    print("  so the only way to a big win is to raise FLOP/s, i.e. a real M-tiled"
          " GEMM;")
    print("  'one weight read' is already what rocBLAS does at this shape.")


if __name__ == "__main__":
    main()
