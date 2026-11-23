#!/usr/bin/env python3
"""S122 M3/M4: 500 t/s budget allocation + k-rescan decision model.

Anchors (S119, 2026-11-23: extrapolation replaced by direct measurement):
  W_rank fp8 = 6.0817 GB/rank (runs/conc-tp4-20261122/weight_bytes.py)
  leg(M)  measured TP4: 23.05/38.43/80.94/104.05 ms at M=4/8/16/32
          (M=32 is the trace leg: the DESIGN §1.3 call table over-counts
           400 vs 260 calls/step, see runs/s119-m0/t1_table.py §T1f)
  rest(M) measured TP4 = step - same-route leg = 14.46/19.75/39.87/44.91 ms
          at M=4/8/16/32 (runs/s119-m0/CALIBRATION.md §1.2)
  A(k): k=2 -> 2.718, k=3 -> 3.293 (TP2 survival-probability recomputation,
  1CAT §2.1); S119 measured tok/step at k=3: id face 3.41-3.90, text face
  2.66-2.75 (runs/s119-m0/t2_accept.py); k=4 -> 3.979 (TP2 k=4)
  The pre-S119 TP2 calibration (311/150 GB/s, rest = 16.27+0.6957*M) is kept
  only as a comparison column.
"""

W_RANK = 24_699_207_680 / 4
C8 = 8
A = {2: 2.718, 3: 3.293, "meas3": 3.57, 4: 3.979}

# S119 measured rest(M) (step - same-route leg).  Only these four points are
# measured; anything else interpolates and the caller must say so.
REST_S119 = {4: 14.46, 8: 19.75, 16: 39.87, 32: 44.91}
LEG_S119 = {4: 23.05, 8: 38.43, 16: 80.94, 32: 104.05}

def rest_fit(m):
    """S119: measured when available, linear interpolation between points."""
    if m in REST_S119:
        return REST_S119[m]
    keys = sorted(REST_S119)
    if m <= keys[0]:
        return REST_S119[keys[0]]
    if m >= keys[-1]:
        return REST_S119[keys[-1]]
    for lo, hi in zip(keys, keys[1:]):
        if lo <= m <= hi:
            return REST_S119[lo] + (m - lo) / (hi - lo) * (REST_S119[hi] - REST_S119[lo])
    raise AssertionError("unreachable")

def rest_legacy(m):
    """Pre-S119 two-anchor extrapolation, kept for the comparison rows."""
    return 16.27 + 0.6957 * m

def rest_floor():
    return 24.7  # S120 target

print("== 500 t/s 研究门（C=8）：整轮预算 = C*A/500 ==")
for k, a in A.items():
    if k == "meas3":
        continue
    print(f"  k={k} (A={a}): 整轮预算 {C8 * a / 0.5:.3f} ms；"
          f"verify M={C8 * (k + 1)}")
print(f"  本栈实测 A=3.57（k=3）: 预算 {C8 * A['meas3'] / 0.5:.3f} ms")

print("\n== 预算分配表：t_weight(BW) + rest = 整轮，判定 500 可达性 ==")
print(f"  {'内核场景':24s} {'t_weight ms':>11} {'rest(M=32)':>11} "
      f"{'整轮':>8} {'k=3 达标':>9}")
scen = [
    ("tiled 55.6（现状）", 55.6e9),
    ("S117 @150 GB/s", 150e9),
    ("S117 @225 GB/s", 225e9),
    ("S117 @311 GB/s", 311e9),
]
for tag, bw in scen:
    tw = W_RANK / bw * 1e3
    for rtag, r in (("S119 实测 44.9", rest_fit(32)),
                    ("S120 目标 24.7", 24.7)):
        tot = tw + r
        ok = "是" if tot <= C8 * A[3] / 0.5 else "否"
        print(f"  {tag:24s} {tw:>11.2f} {r:>11.2f} {tot:>8.2f}   {ok}")
    print()

print("== k 重扫决策（M4，在 M=40 内核落地后执行）==")
print("  M=40 需求方：k=4/C=8 verify M=40（S117 未实例化，见裁决项）")
for k, a in A.items():
    if k == "meas3":
        continue
    m = C8 * (k + 1)
    measured = "实测" if m in REST_S119 else "内插"
    leg_src = "实测" if m in LEG_S119 else "无点"
    leg = LEG_S119.get(m)
    leg_txt = f"leg {leg:6.1f} ms ({leg_src})" if leg else "leg  未测"
    print(f"  k={k}: M={m:2d}  A={a:.3f}  "
          f"500 预算 {C8 * a / 0.5:6.1f} ms  rest {rest_fit(m):5.1f} ms ({measured})"
          f"  {leg_txt}")
    if leg:
        tot = leg + rest_fit(m)
        print(f"        现状整轮 {tot:6.1f} ms -> "
              f"{'达标' if tot <= C8 * a / 0.5 else '不达标'}"
              f"（差 {tot - C8 * a / 0.5:+.1f} ms）")
print("  决策规则（沿用 kopt.py 逻辑，换 S119 实测 BW/rest）：")
print("    tok/s(k) = C*A(k)*1000/(t_weight(M=k+1)+rest(M))，")
print("    取 argmax；接受率用真实任务逐位测量（bench_k.py 口径），")
print("    不用固定 70% 替代；动态档按 batch 维度查表（k-sweep §5 先例）。")

print("\n== 与现状的差值（还差多少）==")
cur_step = 148.96          # S119 measured C=8 step (was 149.31 pre-S119)
cur_leg = LEG_S119[32]
print(f"  现状 C=8 整轮 {cur_step:.2f} ms（S119 实测；leg {cur_leg:.2f} + "
      f"rest {REST_S119[32]:.2f}）")
print(f"  现状 agg: A=3.406(id 实测) -> {C8 * 3.406 / (cur_step / 1e3):6.0f} t/s；"
      f"A=2.688(text 实测) -> {C8 * 2.688 / (cur_step / 1e3):6.0f} t/s")
for tag, tot in (("S117@225 + S119 rest", 27.44 + REST_S119[32]),
                 ("S117@225 + rest24.7", 27.44 + 24.7),
                 ("S117@311 + rest24.7", 19.85 + 24.7)):
    for a, an in ((3.406, "id"), (2.688, "text")):
        agg = C8 * a / (tot / 1e3)
        print(f"  {tag:22s} + A={a:.3f}({an:4s}): 整轮 {tot:6.2f} ms -> "
              f"{agg:6.0f} t/s {'(过500门)' if agg >= 500 else '(未过门)'}")
print("  注：S119 的 rest 是实测（44.91），比设计图当时用的拟合 38.3 高 17%，"
      "\n      所以 500 门对 rest 的要求比原预算表更紧。")
