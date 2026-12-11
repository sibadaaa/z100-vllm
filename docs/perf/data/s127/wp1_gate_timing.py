"""S127 WP1: per-shape A/B timing through the gate (auto vs gated cfg1).

Same procedure as S126 ``wp1_gateup_ab.py`` (interleaved rounds, median +
spread) but driven through ``_fp8_emu_mm_block_w8a16_impl`` with
``_VERIFY_CFG_ON`` toggled, i.e. the exact path the router will take.  The
gap between the two arms is the gate's whole effect on the kernel side.

Usage:
    HIP_VISIBLE_DEVICES=2 .venv/bin/python docs/perf/data/s127/wp1_gate_timing.py
"""

from __future__ import annotations

import json
import os
import statistics

import torch

BN = BK = 128
SHAPES = [
    ("gate_up", 8704, 5120),
    ("down_mlp", 5120, 4352),
    ("gdn_qkvz", 4096, 5120),
    ("out_proj", 5120, 1536),
    ("qkv_fused", 3584, 5120),
]
M = 32
ROUNDS = 9
IT = 40


def bench(fn, it=IT, warm=15) -> float:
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


def main() -> None:
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "2")
    import vllm  # noqa: F401
    import vllm._rocm_C  # noqa: F401
    from vllm.model_executor.kernels.linear.scaled_mm import gfx906_fp8 as mod

    lut = mod._device_lut(torch.float8_e4m3fn, torch.device("cuda"))
    rec = {"M": M, "rounds": ROUNDS, "it": IT, "rows": []}
    for label, N, K in SHAPES:
        torch.manual_seed(1234)
        w = torch.randint(0, 126, (N, K), device="cuda", dtype=torch.uint8)
        w = w.view(torch.float8_e4m3fn)
        w_s = (torch.rand((N + BN - 1) // BN, K // BK, device="cuda") * 0.02
               + 1e-3).float()
        a = (torch.randn(M, K, device="cuda") * 0.5).to(torch.float16)

        def run(arm):
            mod._VERIFY_CFG_ON = arm
            return mod._fp8_emu_mm_block_w8a16_impl(
                a, w, w_s, lut, None, torch.float16, 64, 0, BN, BK)

        runs = {False: [], True: []}
        for r in range(ROUNDS):
            order = (False, True) if r % 2 == 0 else (True, False)
            for arm in order:
                runs[arm].append(bench(lambda arm=arm: run(arm)))
        mod._VERIFY_CFG_ON = True
        routed = mod._verify_cfg(M, N, K, BK)
        mod._VERIFY_CFG_ON = False
        med = {k: statistics.median(v) for k, v in runs.items()}
        spread = {k: (max(v) - min(v)) / med[k] * 100 for k, v in runs.items()}
        gain = med[False] / med[True]
        rec["rows"].append({
            "shape": label, "N": N, "K": K,
            "auto_us": med[False], "gated_us": med[True],
            "gain": gain, "spread_auto_pct": spread[False],
            "spread_gated_pct": spread[True], "gate_forced_cfg": routed,
        })
        print(f"{label:10s} N={N:<5d} K={K:<5d} M={M}  "
              f"auto={med[False]:7.1f}us  gated={med[True]:7.1f}us  "
              f"gain={gain:.3f}x  spread {spread[False]:.1f}%/"
              f"{spread[True]:.1f}%  windows-gate->cfg{routed}")
        del w, w_s, a
        torch.cuda.empty_cache()

    out = os.environ.get("OUT", "/home/lyh/z100-vllm/docs/perf/data/s127/"
                                "wp1_gate_timing.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
