#!/usr/bin/env python3
"""S120 v2 目标与组合收益核算：设计图 §4 / 施工图 §v2 引用的每个数字的来源。

输入（全部来自 S119 交付表 runs/s119-m0/，无手算）：
  t1_table.txt  T1e C=8 分解（trace 150.4 ms/step 口径）
  t2_accept.txt T2 接受长度（C=8 tok/step id 3.406 / text 2.688；
                           C=4 split id 3.791 / text 2.713）

Usage: .venv/bin/python runs/s120-p1-rest/s120_targets_check.py
"""

W_GB = 6.0817
BW_HBM = 789.0

# T1e（trace 150.4 ms/step 口径）
CUR = {"comm": 13.87, "other": 10.20, "attn": 8.72, "gemv": 5.91,
       "memcpy": 4.99, "gdn": 2.66}
LEG32_TRACE = 104.05
STEP8 = 148.96                 # probe step p50（S119）
A8 = {"id": 3.406, "text": 2.688}
A4 = {"id": 3.791, "text": 2.713}
LEG16_SPLIT = 80.94
REST16 = 39.87

# 目标（设计图 §4.1 表）
TGT = {"comm": 8.5, "other": 3.0, "attn": 6.5, "gemv": 2.5,
       "memcpy": 2.0, "gdn": 2.4}


def agg(c, a, step_ms):
    return c * a / (step_ms / 1e3)


def main():
    print("═ 1) rest 分解闭合检查")
    s = sum(CUR.values())
    print(f"  分项和 {s:.2f} ms（T1e 印刷 46.33，差 {abs(s-46.33):.2f} = 舍入）")
    print(f"  probe-step 口径 rest = {STEP8-LEG32_TRACE:.2f}"
          f"（{STEP8} − {LEG32_TRACE}）；trace 口径 46.33")
    print(f"  目标分项和 = {sum(TGT.values()):.2f}"
          f"（other 3.0 → 全项 24.9 ≈ M2 目标 24.7；other 收到 2.8 则 24.7 整）")

    print("\n═ 2) C=8 组合收益（两面并报）")
    print(f"  现状: step {STEP8:.2f} → agg id {agg(8,A8['id'],STEP8):.1f}"
          f" / text {agg(8,A8['text'],STEP8):.1f}")
    st = LEG32_TRACE + 24.7
    print(f"  rest→24.7（腿不动）: step {st:.2f} → agg id {agg(8,A8['id'],st):.1f}"
          f" / text {agg(8,A8['text'],st):.1f}"
          f"  (+{(agg(8,A8['id'],st)/agg(8,A8['id'],STEP8)-1)*100:.0f}%/"
          f"{(agg(8,A8['text'],st)/agg(8,A8['text'],STEP8)-1)*100:.0f}%)")
    leg225 = W_GB / 225 * 1e3          # 6.0817 GB / 225 GB/s = 27.03 ms
    st2 = leg225 + 24.7
    print(f"  叠加 P0@225（腿 {leg225:.1f}）: step {st2:.2f} → "
          f"agg id {agg(8,A8['id'],st2):.1f} / text {agg(8,A8['text'],st2):.1f}"
          f"  → 500 门只在 id 面（S119 判定 5）")
    print("\n═ 3) C=4 链（rest(16) 39.87 → 24.7）")
    st4 = LEG16_SPLIT + 24.7
    print(f"  现状: step {LEG16_SPLIT+REST16:.2f} → agg id "
          f"{agg(4,A4['id'],LEG16_SPLIT+REST16):.1f} / text "
          f"{agg(4,A4['text'],LEG16_SPLIT+REST16):.1f}")
    print(f"  rest→24.7: step {st4:.2f} → agg id {agg(4,A4['id'],st4):.1f}"
          f" / text {agg(4,A4['text'],st4):.1f}")

    print("\n═ 4) 成败项占比")
    print(f"  other+memcpy = {CUR['other']+CUR['memcpy']:.2f} ms"
          f" = rest 的 {(CUR['other']+CUR['memcpy'])/(STEP8-LEG32_TRACE)*100:.0f}%"
          f"（probe-step 口径）→ WP0 归因决定 ≤24.7 可行性")
    print(f"  HBM 地板参考: 腿下界 {W_GB/BW_HBM*1e3:.2f} ms（rest 目标 24.7 = 地板的 "
          f"{24.7/(W_GB/BW_HBM*1e3):.1f}×）")


if __name__ == "__main__":
    main()
