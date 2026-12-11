#!/usr/bin/env python
"""Model the 1Cat reference against TP4 decode scenarios.

Research only: no model, kernel, or server is run. The legacy TP4 constants are
retained for comparability, but they are not a current TP4 service baseline.
See 1CAT-REFERENCE.md for evidence levels and corrections to the older model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BW_HBM = 790.0  # Local measured streaming-read ceiling, GB/s.
# Legacy kdyn normalization (29 GB / 4), retained for an apples-to-apples
# correction of its acceptance formula. This is not measured per-step HBM traffic.
W_FP8 = 29.0 / 4
# Read-only checkpoint measurement from this investigation: du -sb.
W_FP8_CHECKPOINT = 30.890053596 / 4
NVFP4_BYTES_PER_PARAM = 0.5 + 1.0 / 16  # E2M1 + E4M3 scale per group of 16.
W_NVFP4 = W_FP8 * NVFP4_BYTES_PER_PARAM
W_NVFP4_IDEAL = 27.0 * NVFP4_BYTES_PER_PARAM / 4
# S119 measured TP4 per-rank fp8 checkpoint bytes (weight_bytes.py audit).
W_TP4_CHECKPOINT = 6.0817

# M=16/32 use the original s111g 15.433 GB normalization and subtract an
# assumed 20 ms rest from TP2 no-MTP service ITL. They are not direct kernels.
BW_KERNEL = {
    1: 688,
    2: 676,
    3: 535,
    4: 453,
    8: 225,
    16: 15.433 / (0.216385694498967 - 0.020),
    32: 15.433 / (0.240193544999784 - 0.020),
}
# Sensitivity arm: use the newly measured checkpoint size consistently in both
# W_rank and the s111g service-to-kernel conversion. M<=8 stays unchanged.
BW_KERNEL_CHECKPOINT = dict(BW_KERNEL)
BW_KERNEL_CHECKPOINT.update({
    16: (W_FP8_CHECKPOINT * 2) / (0.216385694498967 - 0.020),
    32: (W_FP8_CHECKPOINT * 2) / (0.240193544999784 - 0.020),
})
# These are survival probabilities q_i = Pr(accepted_drafts > i), not
# conditional per-position probabilities. Verified against bench-k*.json.
P_MEAS = {
    1: [0.95],
    2: [0.915, 0.803],
    3: [0.914, 0.741, 0.638],
    4: [0.918, 0.776, 0.673, 0.612],
}


def interp(table: dict[int, float], m: int) -> float:
    keys = sorted(table)
    if m <= keys[0]:
        return table[keys[0]]
    if m >= keys[-1]:
        return table[keys[-1]]
    for lo, hi in zip(keys, keys[1:]):
        if lo <= m <= hi:
            frac = (m - lo) / (hi - lo)
            return table[lo] + frac * (table[hi] - table[lo])
    raise AssertionError("unreachable")


# ── S119（2026-11-23）：TP4 生产形状实测，替换"两点拟合 rest" ───────────────
# 出处 runs/s119-m0/CALIBRATION.md §1.2。rest = step − 同路由服务腿（派生量，
# 腿本身是直接微测；M=32 的腿用 trace 口径）。
BW_TP4 = {4: 263.8, 8: 158.3, 16: 75.1, 24: 35.2, 32: 58.4, 40: 26.1}
REST_TP4 = {4: 14.46, 8: 19.75, 16: 39.87, 32: 44.91}
MEASURED_M_TP4 = frozenset(REST_TP4)


def rest_tp4(m: int) -> float:
    """S119 measured rest(M); outside the measured set it interpolates and says so.

    The legacy form (17.9 + 1.47 m) is kept below for the historical
    comparison only -- it was a two-anchor scenario, never a TP4 measurement.
    """
    if m in REST_TP4:
        return REST_TP4[m]
    return _interp_rest(m)


def _interp_rest(m: int) -> float:
    keys = sorted(REST_TP4)
    if m <= keys[0]:
        return REST_TP4[keys[0]]
    if m >= keys[-1]:
        return REST_TP4[keys[-1]]
    for lo, hi in zip(keys, keys[1:]):
        if lo <= m <= hi:
            return REST_TP4[lo] + (m - lo) / (hi - lo) * (REST_TP4[hi] - REST_TP4[lo])
    raise AssertionError("unreachable")


def rest_legacy(m: int) -> float:
    """Pre-S119 two-anchor scenario, retained so old tables stay reproducible."""
    return 17.9 + 1.47 * m


def bw_tp4(m: int) -> float:
    """S119 measured TP4 leg bandwidth (GB/s); interpolated between points."""
    keys = sorted(BW_TP4)
    if m in BW_TP4:
        return BW_TP4[m]
    if m <= keys[0]:
        return BW_TP4[keys[0]]
    if m >= keys[-1]:
        return BW_TP4[keys[-1]]
    for lo, hi in zip(keys, keys[1:]):
        if lo <= m <= hi:
            return BW_TP4[lo] + (m - lo) / (hi - lo) * (BW_TP4[hi] - BW_TP4[lo])
    raise AssertionError("unreachable")


def q_ext(k: int) -> list[float]:
    """Return measured survival rates plus a marked geometric extrapolation."""
    if k == 0:
        return []
    src = P_MEAS.get(min(k, 4), P_MEAS[4])
    qs: list[float] = []
    for i in range(k):
        qs.append(src[i] if i < len(src) else qs[-1] * (0.612 / 0.673))
    return qs


def tok_per_step(k: int) -> float:
    # E[1 + accepted drafts] = 1 + sum_i Pr(accepted drafts > i).
    # Do not multiply q_i again: they already are prefix/survival probabilities.
    return 1.0 + sum(q_ext(k))


def aggregate(c: int, emitted_per_request: float, step_ms: float) -> float:
    return c * emitted_per_request * 1000.0 / step_ms


def weight_ms(weight_gb: float, bandwidth: float) -> float:
    return weight_gb / bandwidth * 1000.0


def target_step(c: int, emitted_per_request: float, target_tps: float) -> float:
    return c * emitted_per_request * 1000.0 / target_tps


def mode(name: str, c: int, k: int, emitted: float | None = None) -> dict:
    a = tok_per_step(k) if emitted is None else emitted
    return {"name": name, "c": c, "k": k, "m": c * (k + 1), "a": a}


def scenario(c: int, k: int, m: int, a: float, step: float) -> dict:
    return {
        "c": c,
        "k": k,
        "M": m,
        "tokens_per_request_step": round(a, 6),
        "step_ms": round(step, 4),
        "aggregate_tok_s": round(aggregate(c, a, step), 2),
        "per_request_tok_s": round(aggregate(1, a, step), 2),
    }


def current_step(
    item: dict,
    weight_gb: float | None = None,
    bw_table: dict[int, float] | None = None,
) -> float:
    """Step for a (C, M) point.

    Default = the S119 TP4 measurement set: 6.0817 GB/rank fp8 weight, measured
    BW(M), measured rest(M).  Passing ``weight_gb``/``bw_table`` restores the
    legacy 1CAT-normalised scenario for comparability (then the legacy rest
    formula is used too, so the two calibers never mix).
    """
    if weight_gb is None and bw_table is None:
        m = item["m"]
        return weight_ms(W_TP4_CHECKPOINT, bw_tp4(m)) + rest_tp4(m)
    wg = W_FP8 if weight_gb is None else weight_gb
    table = BW_KERNEL if bw_table is None else bw_table
    return weight_ms(wg, interp(table, item["m"])) + rest_legacy(item["m"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    current_k2 = mode("legacy scenario c=8 k=2", 8, 2)
    current_k3 = mode("legacy scenario c=8 k=3", 8, 3)
    current_candidates = [current_k2, current_k3]
    current_rows = {
        item["k"]: scenario(
            8, item["k"], item["m"], item["a"], current_step(item)
        )
        for item in current_candidates
    }
    current_c8 = max(
        current_candidates,
        key=lambda item: current_rows[item["k"]]["aggregate_tok_s"],
    )
    current_c8_step = current_step(current_c8)
    current_c1 = mode("legacy scenario c=1 k=4", 1, 4)
    current_c1_step = current_step(current_c1)

    modes = [
        current_k2,
        current_k3,
        mode("TP2 measured-acceptance k=4", 8, 4),
        mode("1Cat normalized MTP4", 8, 4, 3.8),
        mode("1Cat normalized DFlash2", 8, 7, 5.9),
    ]
    single_modes = [
        mode("TP2 measured-acceptance k=4", 1, 4),
        mode("1Cat normalized MTP4", 1, 4, 3.8),
    ]

    print("=== Inputs and corrected legacy scenarios ===")
    print(f"HBM streaming-read ceiling: {BW_HBM:.1f} GB/s/rank")
    print(f"Legacy FP8 normalization: {W_FP8:.4f} GB/rank")
    print(f"Measured checkpoint normalization: {W_FP8_CHECKPOINT:.4f} GB/rank")
    print(
        f"NVFP4 proportional estimate: {W_NVFP4:.4f} GB/rank; "
        f"ideal 27B+group16-scale floor: {W_NVFP4_IDEAL:.4f} GB/rank"
    )
    print(
        "Survival-form acceptance: "
        f"k2={tok_per_step(2):.6f}, k3={tok_per_step(3):.6f}, "
        f"k4={tok_per_step(4):.6f} token/request/round"
    )
    for item in current_candidates:
        row = current_rows[item["k"]]
        m = item["m"]
        bw = bw_tp4(m)
        print(
            f"k={item['k']} M={m}: S119 TP4 BW={bw:.4f} GB/s, "
            f"weight={weight_ms(W_TP4_CHECKPOINT, bw):.4f} ms, "
            f"rest={rest_tp4(m):.4f} ms"
            f"{'' if m in MEASURED_M_TP4 else ' (interp)'}, "
            f"step={row['step_ms']:.2f} ms, agg={row['aggregate_tok_s']:.2f} tok/s"
        )
        legacy_step = current_step(item, W_FP8, BW_KERNEL)
        legacy_agg = aggregate(8, tok_per_step(item["k"]), legacy_step)
        print(
            f"    legacy caliber (1CAT 7.25 GB + two-anchor rest): "
            f"BW={interp(BW_KERNEL, m):.2f} GB/s, "
            f"step={legacy_step:.2f} ms, agg={legacy_agg:.2f} tok/s"
        )
    current_c1_row = scenario(1, 4, 5, current_c1["a"], current_c1_step)
    print("Legacy c=1 k=4:", json.dumps(current_c1_row))

    print("\n=== Checkpoint-byte sensitivity (same BW/rest scenarios) ===")
    checkpoint_rows = {}
    for item in current_candidates:
        row = scenario(
            8,
            item["k"],
            item["m"],
            item["a"],
            current_step(item, W_FP8_CHECKPOINT, BW_KERNEL_CHECKPOINT),
        )
        checkpoint_rows[str(item["k"])] = row
        print(f"k={item['k']}: {json.dumps(row)}")

    print("\n=== Required round time ===")
    target_rows = []
    for target in (500, 1264, 1408, 2000):
        for item in modes:
            step = target_step(item["c"], item["a"], target)
            row = {
                "target_tok_s": target,
                "mode": item["name"],
                "M": item["m"],
                "required_step_ms": round(step, 4),
                "required_speedup_vs_best_legacy_c8": round(
                    current_c8_step / step, 3
                ),
            }
            target_rows.append(row)
            print(
                f"target={target:4d} {item['name']:30s} "
                f"M={item['m']:2d} step<={step:7.3f} ms"
            )
    print("Single-request 200 tok/s:")
    single_target_rows = []
    for item in single_modes:
        step = target_step(1, item["a"], 200)
        row = {
            "mode": item["name"],
            "M": item["m"],
            "required_step_ms": round(step, 4),
            "speedup_vs_legacy_c1": round(current_c1_step / step, 3),
        }
        single_target_rows.append(row)
        print(f"  {item['name']:30s} step<={step:.3f} ms")

    print("\n=== Necessary rest budgets at the measured HBM ceiling ===")
    requirement_rows = []
    for target in (500, 1264, 1408, 2000):
        for item in modes:
            step = target_step(item["c"], item["a"], target)
            for weight_name, weight_gb in (("FP8", W_FP8), ("NVFP4", W_NVFP4)):
                floor_weight_ms = weight_ms(weight_gb, BW_HBM)
                rest_budget = step - floor_weight_ms
                current_rest = rest_tp4(item["m"])
                row = {
                    "target_tok_s": target,
                    "mode": item["name"],
                    "M": item["m"],
                    "weight": weight_name,
                    "required_step_ms": round(step, 4),
                    "hbm_weight_floor_ms": round(floor_weight_ms, 4),
                    "required_rest_ms": round(rest_budget, 4),
                    "legacy_rest_scenario_ms": round(current_rest, 4),
                    "rest_reduction_x": (
                        round(current_rest / rest_budget, 3)
                        if rest_budget > 0
                        else None
                    ),
                    "rest_is_extrapolated": item["m"] > 12,
                }
                requirement_rows.append(row)
                if target == 2000:
                    print(
                        f"{item['name']:30s} {weight_name:5s} "
                        f"rest<={rest_budget:6.3f} ms "
                        f"(legacy rest {current_rest:.3f} ms)"
                    )

    print(f"\n=== Isolated levers at c=8, k={current_c8['k']} ===")
    current_m = current_c8["m"]
    current_bw = interp(BW_KERNEL, current_m)
    current_a = current_c8["a"]
    current_rest = rest_tp4(current_m)
    isolated = {}
    for name, weight_gb, bw, rest in (
        ("current", W_FP8, current_bw, current_rest),
        ("NVFP4 bytes only", W_NVFP4, current_bw, current_rest),
        ("FP8 kernel at HBM only", W_FP8, BW_HBM, current_rest),
        ("NVFP4 kernel at HBM only", W_NVFP4, BW_HBM, current_rest),
        ("rest=5ms only", W_FP8, current_bw, 5.0),
        ("FP8 HBM + rest=5ms", W_FP8, BW_HBM, 5.0),
        ("NVFP4 HBM + rest=5ms", W_NVFP4, BW_HBM, 5.0),
    ):
        step = weight_ms(weight_gb, bw) + rest
        isolated[name] = scenario(8, current_c8["k"], current_m, current_a, step)
        print(f"{name:30s} {isolated[name]['aggregate_tok_s']:8.2f} tok/s")

    print("\n=== Combined ideal HBM + rest=5ms scenarios ===")
    combined_rows = []
    for item in modes:
        for weight_name, weight_gb in (("FP8", W_FP8), ("NVFP4", W_NVFP4)):
            step = weight_ms(weight_gb, BW_HBM) + 5.0
            row = scenario(item["c"], item["k"], item["m"], item["a"], step)
            row["weight"] = weight_name
            combined_rows.append(row)
            print(
                f"{item['name']:30s} {weight_name:5s} "
                f"step={step:6.3f} ms agg={row['aggregate_tok_s']:8.2f} tok/s"
            )

    print("\n=== 1Cat measured all-live anchor and quantization ablation ===")
    onecat_actual = {
        "route": "NVFP4 MTP4 TP4 c=8, 2048 input/512 output, T=0",
        "all_live_tok_s": 1408.18,
        "round_ms": 22.25,
    }
    onecat_actual["implied_tokens_per_request_step"] = round(
        onecat_actual["all_live_tok_s"] * onecat_actual["round_ms"] / 8000.0,
        6,
    )
    print(
        "PR #1524 all-live anchor: "
        f"{onecat_actual['all_live_tok_s']:.2f} tok/s, "
        f"{onecat_actual['round_ms']:.2f} ms/round, "
        "implied tokens/request/round="
        f"{onecat_actual['implied_tokens_per_request_step']:.4f}"
    )
    ablation_rows = []
    for route, c, nv_ms, w8_ms in (
        ("MTP4", 1, 13.54, 15.60),
        ("MTP4", 8, 24.06, 24.62),
        ("DFlash2", 1, 13.9, 16.4),
        ("DFlash2", 8, 41.4, 45.2),
    ):
        gain = w8_ms / nv_ms - 1.0
        row = {
            "route": route,
            "c": c,
            "nvfp4_round_ms": nv_ms,
            "w8a16_fp8_round_ms": w8_ms,
            "nvfp4_throughput_gain": round(gain, 6),
        }
        ablation_rows.append(row)
        print(f"{route:7s} c={c}: NVFP4 throughput gain={gain:.2%}")

    output = {
        "inputs": {
            "bw_hbm_gb_s": BW_HBM,
            "w_fp8_legacy_gb_rank": W_FP8,
            "w_fp8_checkpoint_gb_rank": W_FP8_CHECKPOINT,
            "w_nvfp4_proportional_gb_rank": W_NVFP4,
            "w_nvfp4_ideal_gb_rank": W_NVFP4_IDEAL,
            "bw_m16_gb_s": BW_KERNEL[16],
            "bw_m32_gb_s": BW_KERNEL[32],
            "checkpoint_bw_m16_gb_s": BW_KERNEL_CHECKPOINT[16],
            "checkpoint_bw_m32_gb_s": BW_KERNEL_CHECKPOINT[32],
            "acceptance_is_survival_probability": True,
        },
        "current_legacy_scenarios": current_rows,
        "current_checkpoint_byte_sensitivity": checkpoint_rows,
        "current_best_legacy_c8": current_rows[current_c8["k"]],
        "current_legacy_c1": current_c1_row,
        "target_steps": target_rows,
        "single_200": single_target_rows,
        "requirements": requirement_rows,
        "isolated_current_c8": isolated,
        "combined_ideal": combined_rows,
        "onecat_actual_mtp4_c8": onecat_actual,
        "onecat_quantization_ablation": ablation_rows,
    }
    if args.json:
        args.json.write_text(json.dumps(output, indent=2) + "\n")
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
