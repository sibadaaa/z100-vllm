"""S127 WP1: the python gate on real verify shapes -- parity + routing proof.

Two halves, both on the production .so (no rebuild):

1. **Routing**: for every production verify shape x (M=24, M=32), report which
   cfg the gate resolves to and whether the routed call is bit-identical to
   the ungated auto call (``torch.equal``).  The contract is bitwise equality
   (S126 ``wp1_matrix.py``), so a tolerance would hide a gate that reached a
   different kernel.
2. **Gate-off no-op**: with the env at its default (0) the routed call must
   equal a direct ``fp8_emu_gemm_block_w8a16`` call at cfg 0.

Usage (production .so, one card):
    HIP_VISIBLE_DEVICES=2 .venv/bin/python docs/perf/data/s127/wp1_gate_parity.py
"""

from __future__ import annotations

import json
import os

import torch

BN = BK = 128
# TP4 production verify-face shapes (S126 WP0, layer-count cross-checked).
SHAPES = [
    ("gate_up", 8704, 5120),
    ("down_mlp", 5120, 4352),
    ("gdn_qkvz", 4096, 5120),
    ("out_proj", 5120, 1536),
    ("qkv_fused", 3584, 5120),
]
MS = [24, 32]


def main() -> None:
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "2")
    import vllm  # noqa: F401
    import vllm._rocm_C  # noqa: F401
    from vllm.model_executor.kernels.linear.scaled_mm import gfx906_fp8 as mod

    print(f"[env] {mod._VERIFY_CFG_ENV}={mod._VERIFY_CFG_RAW!r} "
          f"on={mod._VERIFY_CFG_ON} window=({mod._VERIFY_MIN_M},"
          f"{mod._VERIFY_MAX_M}] Nmin={mod._VERIFY_MIN_N}")
    lut = mod._device_lut(torch.float8_e4m3fn, torch.device("cuda"))
    rec = {"env_raw": mod._VERIFY_CFG_RAW, "on": mod._VERIFY_CFG_ON, "rows": []}

    for m in MS:
        for label, N, K in SHAPES:
            torch.manual_seed(1234)
            w = torch.randint(0, 126, (N, K), device="cuda", dtype=torch.uint8)
            w = w.view(torch.float8_e4m3fn)
            w_s = (torch.rand((N + BN - 1) // BN, K // BK, device="cuda")
                   * 0.02 + 1e-3).float()
            a = (torch.randn(m, K, device="cuda") * 0.5).to(torch.float16)

            def route(cfg):
                return mod._fp8_emu_mm_block_w8a16_impl(
                    a, w, w_s, lut, None, torch.float16, 64, cfg, BN, BK)

            # Gate off: must equal the raw cfg-0 call (shipped behaviour).
            mod._VERIFY_CFG_ON = False
            off = route(0)
            direct = torch.ops._rocm_C.fp8_emu_gemm_block_w8a16(
                a, w, w_s, lut, None, torch.float16, 64, 0, BN, BK)
            off_ok = torch.equal(off, direct)

            # The gate's decision under the *shipped* env, and under the arm
            # env (forced on), so one run answers both "is it a no-op today"
            # and "what would it route if adopted".
            gate = mod._verify_cfg(m, N, K, BK)
            mod._VERIFY_CFG_ON = True
            gate_on = mod._verify_cfg(m, N, K, BK)
            on = route(0)
            bitwise = torch.equal(on, off)
            mod._VERIFY_CFG_ON = bool(rec["on"])

            maxdiff = (on.to(torch.float32) - off.to(torch.float32)).abs().max()
            rec["rows"].append({
                "M": m, "shape": label, "N": N, "K": K, "gate_cfg": gate,
                "gate_cfg_forced_on": gate_on,
                "bitwise": bool(bitwise), "gate_off_is_cfg0": bool(off_ok),
                "max_abs_diff": float(maxdiff),
            })
            print(f"M={m:<3d} {label:10s} N={N:<5d} K={K:<5d} "
                  f"gate->cfg{gate}/on:cfg{gate_on}  bitwise={bitwise}  "
                  f"gate_off==cfg0:{off_ok}  max|Δ|={float(maxdiff):.3e}")
            del w, w_s, a
            torch.cuda.empty_cache()

    n_route = sum(1 for r in rec["rows"] if r["gate_cfg_forced_on"] == 1)
    rec["n_rows"] = len(rec["rows"])
    rec["n_routed"] = n_route
    rec["all_bitwise"] = all(r["bitwise"] for r in rec["rows"])
    rec["all_off_is_cfg0"] = all(r["gate_off_is_cfg0"] for r in rec["rows"])
    out = os.environ.get("OUT", "/home/lyh/z100-vllm/docs/perf/data/s127/"
                                "wp1_gate_parity.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"[summary] routed {n_route}/{rec['n_rows']} cells, "
          f"all bitwise={rec['all_bitwise']}, "
          f"off-noop={rec['all_off_is_cfg0']} -> {out}")


if __name__ == "__main__":
    main()
