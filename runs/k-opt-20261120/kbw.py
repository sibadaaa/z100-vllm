#!/usr/bin/env python
"""kbw.py — W8A16I 内核 (k, 带宽) 互斥边界的建模与搜索.

问题: MTP k↑ → verify M=1+k↑ → 内核 A-stage/DS 流量∝M → 读带宽↓。
k 和带宽在当前内核结构上互斥。本脚本把这对矛盾建成一个可搜索的模型:

  1. 校准: 用 4 个已落盘实测点 (M=1/3/4/8, 当前设计) 拟合分段斜率模型;
  2. 设计空间: 每个设计 d = (buf_depth, kSlice, ms_mode) 映射为斜率/截距
     的物理分量修正 (stage / ds+dot2 / barrier 三份额, 来自实测分解);
  3. 约束: LDS≤56KB 门, VGPR 模型 (spill=0), blk/CU≥2;
  4. 目标: 服务级 tok/s(k,d) = f(t_gemv10(BW3), rest, 接受率);
  5. 输出: 每个k的最优设计 / BW*(k) 互斥边界 / 贪心施工路线 (每步可证伪).

全部算术脚本实算 (AGENTS.md); 常量出处见 CONST 段注释。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# ── 实测常量 (出处) ──────────────────────────────────────────────────────────
# 地板 790 GB/s: runs/diag-tp2-decode-20261117 §0 (卡2 空闲 HBM 流式读 787, S110 WP-A0 790)
BW_HBM = 790.0
# 探针价 9.31 GB/步 (3 shape): runs/s110/ab/r2_w8a16i.json (gate_up 5.704+down 2.852+gdn.out 0.755)
W3 = 9.311
# 10-shape 全量 12.16 GB/步: runs/diag-tp2-decode-20261117 §3
W10 = 12.16
# w8a16i op gate: vllm/.../gfx906_sdot4.py:404 (x_2d.shape[0] <= 8)
M_GATE = 8

# 实测锚点: 3-shape AB (runs/s110/ab/r2_w8a16i.json, 同卡同进程, 3 轮中位)
#   M=1: 688 GB/s → t=13.53 ms; M=3: 535 → 17.40; M=4: 453 → 20.55; M=8: 225 → 41.38
T_MEAS = {1: 13.53, 3: 17.40, 4: 20.55, 8: 41.38}

# ── S119（2026-11-23）：TP4 生产形状 7-shape 混合实测，frontier 的新锚点 ─────
# 出处 runs/s119-m0/CALIBRATION.md §1.1。口径与上面的 3-shape AB 不同（TP4、
# 7 shape、6.0817 GB/rank），所以**不能与本文件的 T_MEAS 混用**；frontier 段
# 只用 S119 这套点，并在表里注明口径。
W_GB_TP4 = 6.0817
T_S119 = {1: 13.58, 2: 18.02, 4: 23.05, 8: 38.43, 16: 80.94,
          24: 172.77, 32: 104.05, 40: 233.27}
SRC_S119 = {16: "split 路由", 32: "trace 腿（call 表多记 1.54×）"}
BW_S119 = {m: W_GB_TP4 / t * 1e3 for m, t in T_S119.items()}
# rows 对照 (wpB1_geom_m4_nt256.json, nt=256): M=4 rows=4/8/16 → 408/428/418 GB/s
ROWS_FLAT_MEAS = {4: 408, 8: 428, 16: 418}

T_FLOOR = W3 / BW_HBM * 1000  # 11.79 ms — 纯 HBM 地板

# 斜率物理分解 (runs/k-opt-20261120/W8A16I-BW-OPT.md §2, gate_up 实测 17.7 μs/M):
#   ds+dot2 (consume 侧, ∝M) 46% · A-stage 40% · barrier/调度 14%
SHARE_DS = 0.46
SHARE_STAGE = 0.40
SHARE_BAR = 0.14

# ── 校准: 分段斜率/截距 (当前设计: depth=1, slice=1024, rows=8, nt=512, pow2-MS) ──
SLOPE4 = (T_MEAS[4] - T_MEAS[3]) / (4 - 3)          # 3.15 ms/M  (MS=4 段)
SLOPE8 = (T_MEAS[8] - T_MEAS[4]) / (8 - 4)          # 5.21 ms/M  (MS=8 段)
# 各段独立截距（实测锚定；MS=8 截距为负 = 模板基线更优、斜率更陡，中间点
# M=5..7 为线性内插，标注不确定性——未实测）
C0_4 = T_MEAS[3] - T_FLOOR - SLOPE4 * 3
C0_8 = T_MEAS[8] - T_FLOOR - SLOPE8 * 8
# MS=1 (M=1): 单点, 直接锚定
T_M1 = T_MEAS[1]


def t_pass(M: int, d: dict) -> float:
    """每 pass (9.31 GB) 预测时间 ms. d: depth/slice/ms_exact."""
    if M <= 1:
        return T_M1
    if M == 2:
        slope = SLOPE4 * 0.6
        c0 = T_M1 - T_FLOOR - slope * 1
        ms_eff = 2
    elif M <= 4:
        slope, c0 = SLOPE4, C0_4
        ms_eff = M if d.get("ms_exact") else 4
    else:
        slope, c0 = SLOPE8, C0_8
        ms_eff = M if d.get("ms_exact") else 8
    # 设计修正 (乘法, 作用于份额):
    depth = d.get("depth", 1)
    sl = d.get("slice", 1024)
    # a) 双缓冲: stage 份额 ×0.3 (仅首 slice 暴露; 保守取 0.3 而非 1/slices)
    f_stage = 0.3 if depth == 2 else 1.0
    # b) 大 slice: barrier 份额 ×(旧slice数/新slice数)/2, stage 粒度变粗 ×1.1
    f_bar = (1024 / sl) * 0.5 if sl > 1024 else 1.0
    if sl > 1024:
        f_stage *= 1.1
    # c) 精确 MS 模板: 消 mask 浪费 (M=3 时 MS=4→3: stage LDSW 25% + 分支)
    f_mask = 0.90 if (d.get("ms_exact") and ms_eff == M and M < 4) else 1.0
    slope_d = slope * (1 - SHARE_STAGE * (1 - f_stage)
                       - SHARE_BAR * (1 - f_bar)) * f_mask
    return T_FLOOR + c0 + slope_d * M


# ── 约束模型 (ISA census 校准: slice RW2 vgpr≈37+2.2·MS, MS=4: 46, MS=8: 55) ──
def vgpr_of(ms: int, depth: int) -> int:
    return int(37 + 2.2 * ms + (3 if depth == 2 else 0))  # 双缓冲指针/索引 +3


def constraints_ok(d: dict, M: int) -> tuple[bool, str]:
    ms = M if d.get("ms_exact") else (4 if M <= 4 else 8)
    lds = d.get("depth", 1) * ms * d.get("slice", 1024) * 2
    vg = vgpr_of(ms, d.get("depth", 1))
    blk_reg = 65536 // (vg * 512)
    blk_lds = 65536 // lds if lds else 99
    blk = min(blk_reg, blk_lds, 2560 // 512)
    if lds > 56 * 1024:
        return False, f"LDS {lds/1024:.0f}KB > 56KB 门"
    if vg > 64:
        return False, f"VGPR {vg} 溢出风险 (实测 spill=0 上限)"
    if blk < 2:
        return False, f"blk/CU={blk} < 2"
    return True, f"lds={lds/1024:.0f}KB vgpr={vg} blk/CU={blk}"


# ── 服务级模型 (承接 kopt.py) ────────────────────────────────────────────────
P_MEAS = {1: [0.95], 2: [0.915, 0.803], 3: [0.914, 0.741, 0.638],
          4: [0.918, 0.776, 0.673, 0.612]}


def p_ext(k: int) -> list[float]:
    src = P_MEAS.get(min(k, 4), P_MEAS[4])
    ps: list[float] = []
    for i in range(k):
        ps.append(src[i] if i < len(src) else ps[-1] * (0.612 / 0.673))
    return ps


def tok_per_step(k: int) -> float:
    return sum(math.prod(p_ext(k)[:i]) for i in range(k + 1))


def rest(M: int) -> float:
    base = {2: 14.5, 3: 16.3, 4: 18.0}
    return base.get(M, 18.0 + 2.31 * (M - 4))  # 已扣 1.74ms quant


def service(k: int, d: dict) -> dict:
    M = k + 1
    t3 = t_pass(M, d)                 # 3-shape 口径
    bw3 = W3 / (t3 / 1000)
    t10 = W10 / bw3 * 1000            # 3-shape agg ≈ 10-shape agg (差 <1%, 实测核对)
    s = t10 + rest(M)
    t = tok_per_step(k)
    return {"k": k, "M": M, "bw3": round(bw3), "floor_pct": round(bw3 / BW_HBM, 2),
            "step_ms": round(s, 1), "tok_per_step": round(t, 2),
            "tpot_ms": round(s / t, 1), "tok_s": round(1000 / (s / t), 1)}


def bw_of(d: dict, M: int) -> float:
    return W3 / (t_pass(M, d) / 1000)


# ── 设计空间搜索 ─────────────────────────────────────────────────────────────
DESIGNS = [
    {"name": "现状 (depth1/slice1024/pow2MS)", "depth": 1, "slice": 1024},
    {"name": "双缓冲 sA", "depth": 2, "slice": 1024},
    {"name": "双缓冲 + slice2048", "depth": 2, "slice": 2048},
    {"name": "双缓冲 + 精确MS", "depth": 2, "slice": 1024, "ms_exact": True},
    {"name": "双缓冲 + slice2048 + 精确MS", "depth": 2, "slice": 2048, "ms_exact": True},
    {"name": "slice2048 单缓冲", "depth": 1, "slice": 2048},
    {"name": "精确MS 单缓冲", "depth": 1, "slice": 1024, "ms_exact": True},
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    # 0) 模型校准自检
    print("═══ 0) 模型校准 (当前设计, 实测 4 点) ═══")
    cur = DESIGNS[0]
    for M in sorted(T_MEAS):
        pred = t_pass(M, cur)
        print(f"  M={M}: pred {pred:6.2f} ms (BW {W3/pred*1000:5.0f} GB/s)"
              f" vs meas {T_MEAS[M]:6.2f} ({W3/T_MEAS[M]*1000:5.0f})"
              f"  Δ {100*(pred-T_MEAS[M])/T_MEAS[M]:+.1f}%")
    # rows=16 平坦性验证 (实测无收益 → 模型不含 rows 修正, 应保持同值)
    print(f"  [边界] rows=16 实测平坦 (428→418 GB/s, -2%): 模型不含 rows 轴,"
          f" 与实测一致地不预测收益")

    # 1) 每个 k 的可行设计 + 最优
    print("\n═══ 1) 设计×k 全景 (服务级, c=1, 接受率实测+外推) ═══")
    all_rows = []
    for d in DESIGNS:
        ok, why = constraints_ok(d, 4)  # 用 M=4 检查代表点
        row = {"design": d["name"], "ok": ok, "why": why}
        for k in range(1, M_GATE):
            r = service(k, d)
            row[f"k{k}"] = r["tok_s"]
            if k in (2, 3):
                row[f"k{k}_bw"] = r["floor_pct"]
        all_rows.append(row)
        flag = "" if ok else "  ✗ " + why
        ks = "  ".join(f"k{k}={row[f'k{k}']:5.1f}" for k in range(1, M_GATE))
        print(f"  {d['name']:28s} {ks}{flag}")

    # 2) BW*(k) 互斥边界: 每 k 取可行设计的最大带宽
    print("\n═══ 1b) S119 TP4 实测前沿（口径：TP4 / 7 shape / 6.0817 GB per rank）═══")
    print(f"  {'M':>3} {'leg ms':>8} {'GB/s':>7} {'%峰值790':>9}  来源")
    for m in sorted(T_S119):
        print(f"  {m:>3} {T_S119[m]:>8.2f} {BW_S119[m]:>7.1f} "
              f"{100 * BW_S119[m] / BW_HBM:>8.1f}%  {SRC_S119.get(m, 'micro')}")
    b1, b8 = BW_S119[1], BW_S119[8]
    print(f"  → M<=8 随行数单调掉带宽（{b1:.0f} → {b8:.0f} GB/s）；M=16..32 在 "
          f"{min(BW_S119[m] for m in (16, 24, 32)):.0f}-"
          f"{max(BW_S119[m] for m in (16, 24, 32)):.0f} GB/s；")
    print(f"    M=40 只有 {BW_S119[40]:.0f} GB/s（{100 * BW_S119[40] / BW_HBM:.1f}% 峰值），"
          "是 k=4/C=8 判死（27B 模型）的直接依据。")

    print("\n═══ 2) 互斥边界 BW*(k) 与其服务收益 ═══")
    print(f"  {'k':>2} {'M':>2} {'BW* GB/s':>9} {'%地板':>6} {'step':>6} {'TPOT':>5} "
          f"{'tok/s':>6} {'设计':s}")
    frontier = {}
    for k in range(1, M_GATE):
        best = None
        for d in DESIGNS:
            ok, _ = constraints_ok(d, k + 1)
            if not ok:
                continue
            r = service(k, d)
            if best is None or r["tok_s"] > best[1]["tok_s"]:
                best = (d, r)
        d, r = best
        frontier[k] = r
        print(f"  {k:>2} {r['M']:>2} {r['bw3']:>9} {r['floor_pct']:>6.0%} "
              f"{r['step_ms']:>6.1f} {r['tpot_ms']:>5.1f} {r['tok_s']:>6.1f}  {d['name']}")

    # 3) 上限分解: 带宽墙 vs 接受率墙
    print("\n═══ 3) 双墙分解 ═══")
    for k in [2, 3, 4, 5]:
        M = k + 1
        if M > M_GATE:
            break
        t = tok_per_step(k)
        s_floor = T_FLOOR * W10 / W3 + rest(M)   # 贴 790 也不改 rest
        print(f"  k={k}: 现边界 {frontier[k]['tok_s']:6.1f} → 贴满790后 {1000/(s_floor/t):6.1f}"
              f" tok/s | 接受率墙 (t→0): ∞ → 实际受 {t:.2f} tok/step 限制")
    # 接受率墙: 无限带宽下 tok/s(k) 的峰值
    print("  无限带宽情形 tok/s(k): ", end="")
    peak = None
    for k in range(1, M_GATE):
        M = k + 1
        s = T_FLOOR * W10 / W3 + rest(M)
        v = 1000 / (s / tok_per_step(k))
        print(f"k{k}={v:.0f}", end=" ")
        if peak is None or v > peak[1]:
            peak = (k, v)
    print(f"→ 峰值 k={peak[0]} ({peak[1]:.0f} tok/s) — 带宽再高也到此")

    # 4) 贪心施工路线 (每步取 Δtok/s 最大, 从现状出发)
    print("\n═══ 4) 贪心路线 (每步可证伪) ═══")
    d_cur = DESIGNS[0]
    done = {d_cur["name"]}
    base3 = service(3, d_cur)["tok_s"]
    print(f"  起点: k=3 {base3:.1f} tok/s (现状)")
    for step in range(1, 4):
        cand = []
        for d in DESIGNS:
            if d["name"] in done:
                continue
            ok, why = constraints_ok(d, 4)
            if not ok:
                continue
            gain = service(3, d)["tok_s"] - base3
            cand.append((gain, d, why))
        if not cand:
            break
        cand.sort(key=lambda x: -x[0])
        gain, d, why = cand[0]
        r3 = service(3, d)
        r2 = service(2, d)
        done.add(d["name"])
        print(f"  第{step}步: {d['name']:28s} k=3 {base3:.1f}→{r3['tok_s']:.1f}"
              f" (+{gain:.1f})  k=2 {r2['tok_s']:.1f}  BW {r3['floor_pct']:.0%}地板"
              f"  [{why}]")
        print(f"         证伪微测: wa16_sweep.py --ms 3,4 预测 BW "
              f"{r3['bw3']}/{service(2,d)['bw3']} GB/s (±10%); 数值门 rel_err≤4e-4")
        base3 = r3["tok_s"]

    if args.json:
        out = {"frontier": frontier,
               "designs": [{**r} for r in all_rows]}
        args.json.write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print(f"\n已写 {args.json}")


if __name__ == "__main__":
    main()
