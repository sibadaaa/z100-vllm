#!/usr/bin/env python3
"""S123 M5: 1408/2000 necessary-condition recomputation with this stack's
measured anchors (1CAT §5 method, numbers re-derived, not copied).

Quantization byte scenarios (per rank, verify weight leg):
  fp8      : 6.1748 GB   (header audit)
  nvfp4est : 3.1270 GB   (fp8 x (4+1)/(8+1) scale-bundle ratio; 1CAT §4 的
             4.0781 GB/rank 是其旧权重口径 7.25 GB 的等比，此处按审计口径
             等比换算并标注"估算，未做 checkpoint 审计")
"""

W8 = 24_699_207_680 / 4
W4 = W8 * 5 / 9          # E2M1 + per-16 E4M3 scale estimate
ROOF = 790e9
C8 = 8
A = {2: 2.718, 3: 3.293, 4: 3.979, "mtp4": 3.8, "df2": 5.9}
A_SRC = {2: "TP2 生存概率复算", 3: "TP2 生存概率复算", 4: "TP2 k=4 实测",
         "mtp4": "1Cat 自报", "df2": "1Cat 自报"}
K_OF = {2: 2, 3: 3, 4: 4, "mtp4": 4, "df2": 7}

print("== 权重字节场景 ==")
for tag, w in (("FP8（现役）", W8), ("NVFP4 估算", W4)):
    print(f"  {tag:12s} {w/1e9:.4f} GB/rank -> roof(790) t_weight "
          f"{w / ROOF * 1e3:.3f} ms")

print("\n== 目标整轮预算 = C*A/target（C=8）==")
targets = (1408, 2000)
print(f"  {'产出口径':16s} {'A':>6} {'M':>4} "
      + "".join(f"{f'{t} t/s 预算':>14}" for t in targets))
budgets = {}
for k, a in A.items():
    m = C8 * (K_OF[k] + 1)
    row = []
    for t in targets:
        b = C8 * a / (t / 1e3)
        budgets[(k, t)] = b
        row.append(f"{b:>12.3f} ms")
    print(f"  {f'k={k}':16s} {a:>6.3f} {m:>4} " + "".join(row))

print("\n== S119 实测现状 vs 目标（TP4 k=3，生产形状）==")
S119 = {
    "step_C1": 37.51, "step_C2": 58.18, "step_C4": 120.81, "step_C8": 148.96,
    "tok_id": 3.406, "tok_text": 2.688,
    "leg32": 104.05, "rest32": 44.91, "leg40": 233.27,
}
print(f"  C=8 整轮 {S119['step_C8']:.2f} ms = leg {S119['leg32']:.2f} "
      f"+ rest {S119['rest32']:.2f}")
for t in targets:
    budget = C8 * S119["tok_id"] / (t / 1e3)
    print(f"  {t} t/s：id 面预算 {budget:6.2f} ms（差 {S119['step_C8'] - budget:+7.2f}）、"
          f"text 面预算 {C8 * S119['tok_text'] / (t / 1e3):6.2f} ms"
          f"（差 {S119['step_C8'] - C8 * S119['tok_text'] / (t / 1e3):+7.2f}）")
print(f"  M=40 实测腿 {S119['leg40']:.2f} ms：k=4/C=8（2000 目标整步预算 "
      f"{C8 * 3.979 / 2:.2f} ms）已超 {S119['leg40'] / (C8 * 3.979 / 2):.1f}×；"
      "k=4 判死有直接实测")

print("\n== 2000 t/s 必要条件：roof 权重腿贴满后允许的 rest ==")
print(f"  {'产出口径':16s} {'权重腿':>8} {'FP8 允许rest':>13} "
      f"{'NVFP4允许rest':>13}   S120 rest 目标 24.7 可容纳？")
for k in (3, 4, "mtp4", "df2"):
    m = C8 * (K_OF[k] + 1)
    b = budgets[(k, 2000)]
    r8 = b - W8 / ROOF * 1e3
    r4 = b - W4 / ROOF * 1e3
    ok = "k=4/mtp4/df2 勉强" if r4 >= 24.7 else \
         ("否（rest 需 < %.1f）" % r4 if r4 > 0 else "否（预算 < 权重腿）")
    print(f"  {f'k={k}':16s} {W8 / ROOF * 1e3:>6.2f} ms {r8:>11.2f} ms "
          f"{r4:>11.2f} ms   {ok}")

print("\n== 链路现状差（C=8, k=3, A=3.57 实测）==")
print(f"  现状整轮 149.31 ms；1408 预算 {budgets[(3, 1408)]:.2f} ms "
      f"(用实测A=3.57: {C8 * 3.57 / 1.408:.2f} ms)；"
      f"2000 预算 {budgets[(3, 2000)]:.2f} ms")
print("  -> 1408 需要整轮 ~20 ms：权重腿必须 ≤ 8-12 ms（NVFP4@roof 级）且")
print("     rest ≤ 8-12 ms（1Cat 集合通信融合+compact head+全图执行量级），")
print("     同时大 M 内核（M=32@roof）与接受率不塌。任何单杠杆都不成立。")

print("\n== 子项目与判据（详见 DESIGN.md）==")
print("  D1 DFlash2: M=64 内核 + 草稿模型/接受率/显存共同立项（S34 前科）")
print("  D2 NVFP4: checkpoint/scale 布局审计 + gfx906 INT4 解包负结果复核")
print("  D3 拓扑: 2xTP2 组合（TP2 C=2 上限 + 单流 56 t/s -> 合计上限待测）")
print("  D4 集合通信融合: reduce_scatter+RMSNorm+all_gather（PCIe 建模，不照搬 NVLink）")
