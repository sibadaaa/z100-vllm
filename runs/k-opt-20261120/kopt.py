#!/usr/bin/env python
"""MTP k 优化器 — 数据驱动模型，全部锚点来自已落盘实测。

数据来源（不重新测量，只建模）：
  - PEAK=787 GB/s          runs/diag-tp2-decode-20261117 §0（卡2空闲 HBM 流式读）
  - BYTES=12.16 GB/卡/步   同上 §3（fp8 权重流 + lm_head）
  - BW_agg(M)              同上 gemv_tp2_m1248.json（真实 TP2 分片微测）
  - step(M, c=1)           runs/k-sweep-20261117/RESULT.md §4（k=1..4）
  - step(M, c=2)           同上 §3.2
  - per-position p         同上 §3.1 逐位接受率

模型:
  step(M) = t_gemv(M) + rest(M)
    t_gemv(M) = BYTES / BW_agg(M)   （线性拟合 M=1..4；M>4 有悬崖）
    rest(M)   = rs0 + rs1*M         （非 GEMV 固定成本，随行数微涨）
  tok/step = sum_i prod_{j<i} p_j   （逐位接受率连乘，含第 0 位 bonus）
  TPOT = step / tok/step;  tok/s = 1000 / TPOT

用法:
  .venv/bin/python runs/k-opt-20261120/kopt.py            # 全景表 + 最优
  .venv/bin/python runs/k-opt-20261120/kopt.py --mflat    # M-flat 修复后场景
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent

# ── 实测锚点 ────────────────────────────────────────────────
PEAK = 787.0      # GB/s

# ── S119（2026-11-23）：TP4 生产形状直接测量，替换 TP2 两点外推 ──────────────
# 出处：runs/s119-m0/CALIBRATION.md（t1_table.py 输出）。TP4 每 rank fp8 权重
# 6.0817 GB；M 是 verify 行数 = C·(k+1)。
W_TP4 = 6.0817          # GB/rank/步（weight_bytes.py 审计口径）
BW_TP4 = {1: 447.7, 2: 337.5, 4: 263.8, 8: 158.3, 16: 75.1,
          24: 35.2, 32: 58.4, 40: 26.1}   # GB/s；M=32 用 trace 腿 104.05 ms
REST_TP4 = {4: 14.46, 8: 19.75, 16: 39.87, 32: 44.91}   # = step − 同路由服务腿
# M 在 4/8/16/32 之间的形状（5/6/7/10/12/20/24）**没有实测**：kopt 对它们做线性
# 内插，而内插把 rest 压得比实测点更低，于是"最优 k"会系统性偏向这些小 M。
# 任何落在这些 M 上的结论都必须先补测（runs/s119-m0/wp1_micro.sh 加 --ms 即可）。
STEP_TP4 = {4: 37.51, 8: 58.18, 16: 120.81, 32: 148.96}  # C=1/2/4/8, k=3
TOKSTEP_TP4 = {4: 2.928, 8: 3.901, 16: 3.791, 32: 3.406}
MEASURED_C = {4: 1, 8: 2, 16: 4, 32: 8}   # M -> the C that was measured at k=3
MEASURED_M = frozenset(STEP_TP4) | {1, 2, 40}
# 旧 TP2 锚点只保留给历史对照，不再参与预测
BYTES_TP2 = 12.16     # GB/卡/步（TP2 口径）
BW_MEAS = {1: 625, 2: 440, 3: 354, 4: 311, 5: 183, 8: 150, 12: 135}
STEP_C1 = {1: 43.8, 2: 52.4, 3: 58.8, 4: 87.4}          # by k (TP2)
STEP_C2 = {4: 58.6, 6: 97.1, 8: 110.9, 10: 171.2}       # by M (TP2)
P_MEAS = {
    1: [0.95],
    2: [0.915, 0.803],
    3: [0.914, 0.741, 0.638],
    4: [0.918, 0.776, 0.673, 0.612],
}


def fit_linear(pairs):
    n = len(pairs)
    sx = sum(x for x, _ in pairs)
    sy = sum(y for _, y in pairs)
    sxx = sum(x * x for x, _ in pairs)
    sxy = sum(x * y for x, y in pairs)
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a = (sy - b * sx) / n
    return a, b


_T0, _T1 = fit_linear([(M, BYTES_TP2 / BW_MEAS[M] * 1000) for M in [1, 2, 3, 4]])
_R0, _R1 = fit_linear([(1, 12.6), (2, 16.2), (3, 18.0), (4, 19.7)])


def _interp(table: dict[int, float], m: int) -> float:
    keys = sorted(table)
    if m <= keys[0]:
        return table[keys[0]]
    if m >= keys[-1]:
        return table[keys[-1]]
    for lo, hi in zip(keys, keys[1:]):
        if lo <= m <= hi:
            return table[lo] + (m - lo) / (hi - lo) * (table[hi] - table[lo])
    raise AssertionError("unreachable")


def t_gemv(M: int, mflat: bool = False) -> float:
    """权重腿 (ms)。S119 起用 TP4 生产实测；mflat 只保留给旧场景对照。"""
    if mflat:
        return BYTES_TP2 / 625.0 * 1000
    bw = _interp(BW_TP4, M)
    return W_TP4 / bw * 1000


def rest(M: int) -> float:
    """非权重腿成本 (ms)。S119 起是 step − 同路由服务腿的实测派生值。"""
    return _interp(REST_TP4, M)


def p_ext(k: int, acc: str = "meas") -> list[float]:
    """per-position 接受率。k>4 外推：沿用最后一位衰减比 0.612/0.673。"""
    if acc == "flat":
        return [0.918] * k  # 乐观假设：无逐位衰减
    src = P_MEAS.get(min(k, 4), P_MEAS[4])
    ps: list[float] = []
    for i in range(k):
        ps.append(src[i] if i < len(src) else ps[-1] * (0.612 / 0.673))
    return ps


def tok_per_step(ps: list[float]) -> float:
    return sum(math.prod(ps[:i]) for i in range(len(ps) + 1))


def predict(k: int, conc: int = 1, mflat: bool = False, acc: str = "meas") -> dict:
    M = k + 1 if conc == 1 else conc * (k + 1)
    if mflat:
        # legacy scenario only (TP2 M-flat arm); not a production prediction
        s = (STEP_C2.get(M) if M in STEP_C2 else t_gemv(M, True) + conc * rest(M))
    else:
        # S119: the measured step is only valid for the (C, k) that produced it
        # -- C x (k+1) = M identifies the row count, NOT the sequence count, and
        # step depends on both.  So a measured step is used only when this C was
        # actually measured at k=3 (M = 4C); everything else is leg+rest built
        # from the same TP4 set.
        measured = MEASURED_C.get(M) == conc and k == 3
        s = STEP_TP4[M] if measured else t_gemv(M) + rest(M)
    t = tok_per_step(p_ext(k, acc))
    tpot = s / t
    return {
        "k": k, "M": M,
        "measured_shape": M in MEASURED_M,
        "step_ms": round(s, 1),
        "tok_per_step": round(t, 2),
        "tpot_ms": round(tpot, 1),
        "tok_s": round(1000.0 / tpot, 1),
        "bw_util": round((W_TP4 / t_gemv(M, mflat) * 1000) / PEAK, 2),
    }


def optimize(conc: int = 1, kmax: int = 8, mflat: bool = False, acc: str = "meas"):
    rows = [predict(k, conc, mflat, acc) for k in range(1, kmax + 1)]
    best = max(rows, key=lambda r: r["tok_s"])
    return rows, best


def validate_s119() -> None:
    """S119 T2 check: measured tok/step vs this model's acceptance, per C.

    The model's tok/step comes from TP2 per-position survival probabilities and
    does not know the prompt class; S119 measured both classes and found a large
    split (id 3.41-3.90, text 2.66-2.75 at k=3).  Printing the comparison keeps
    that gap visible instead of silently averaging it away.
    """
    meas_id = {4: 2.928, 8: 3.901, 16: 3.791, 32: 3.406}
    meas_text = {4: 2.747, 8: 2.656, 16: 2.713, 32: 2.688}
    print("\n== S119 T2 validation (k=3, production shape) ==")
    print("  M   model  measured(id)  measured(text)  model/ids  model/text")
    for m in (4, 8, 16, 32):
        model = tok_per_step(p_ext(3))
        print(f"  {m:>2}  {model:5.2f}  {meas_id[m]:11.3f}  {meas_text[m]:14.3f}"
              f"  {model / meas_id[m]:9.2f}  {model / meas_text[m]:10.2f}")
    worst_id = max(abs(model / v - 1) for v in meas_id.values())
    worst_text = max(abs(model / v - 1) for v in meas_text.values())
    print(f"  -> 模型对 id 面最大偏差 {100 * worst_id:.0f}%，对文本面最大偏差 "
          f"{100 * worst_text:.0f}%：S122 的 C 档表必须写明用哪一面。")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true",
                    help="print the S119 measured-vs-model tok/step check")
    ap.add_argument("--conc", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--mflat", action="store_true",
                    help="假设 variant-2 M-flat GEMV 已落地（恒 625 GB/s）")
    ap.add_argument("--acc", choices=["meas", "flat"], default="meas",
                    help="接受率模型：meas=实测+外推，flat=常数 0.918（乐观上界）")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    if args.validate:
        validate_s119()
        return

    out = {}
    for c in args.conc:
        rows, best = optimize(conc=c, kmax=args.kmax, mflat=args.mflat, acc=args.acc)
        out[f"c{c}"] = {"rows": rows, "best": best}
        hdr = f"k    M   step_ms  tok/step  TPOT    tok/s  bw_util"
        print(f"\n── c={c} " + ("(M-flat)" if args.mflat else "(当前内核)") +
              f", acc={args.acc} ──")
        print(hdr)
        for r in rows:
            mark = "  <= 最优" if r is best else ""
            shape = "" if r["measured_shape"] else "  [M 未实测: 内插]"
            print(f"k={r['k']}  M={r['M']:2d}  {r['step_ms']:6.1f}   "
                  f"{r['tok_per_step']:.2f}    {r['tpot_ms']:5.1f}  "
                  f"{r['tok_s']:6.1f}   {r['bw_util']:3.0%}{mark}{shape}")
        print(f"\n最优: k={best['k']} (M={best['M']}), "
              f"{best['tok_s']} tok/s, TPOT {best['tpot_ms']} ms"
              + ("" if best["measured_shape"] else
                 "  ← 该 M 未实测，结论需先补测"))

    if args.json:
        args.json.write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print(f"\n已写 {args.json}")


if __name__ == "__main__":
    main()
