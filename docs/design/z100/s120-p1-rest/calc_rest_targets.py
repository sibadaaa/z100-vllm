#!/usr/bin/env python3
"""S120 P1/rest targets: per-class rest budget and service impact.

Anchors: runs/conc-tp4-20261122/trace_c8_rank0.json (C=8, M=32 verify,
8 steps, rank0) — class ms divided by 8; W_rank from weight_bytes.py.
Impact model: agg = C * A / (t_weight + rest), rest replaced per scenario.
"""

W_RANK = 24_699_207_680 / 4
A8 = 3.57
C8 = 8

# trace by_class (ms / step, gemm excluded = rest)
cur = {
    "comm (custom AR)": 11.68,
    "attn (verify 3D)": 9.78,
    "gemv (draft+lm_head)": 5.91,
    "memcpy": 5.37,
    "gdn": 3.08,
    "other": 3.15,
    "norm": 0.38,
}
cur_rest = sum(cur.values())

# sub-item targets: (item, current, target, mechanism)
plan = [
    ("comm: AR 门/两-shot/MIB 调参", 11.68, 8.5, "M=32 消息 128KiB 门复核 + payload 复核"),
    ("comm: reduce_scatter+RMSNorm+AG 融合", 0.0, 0.0, "并入上行 AR 项后单独裁决"),
    ("attn: verify 3D 分桶/分组", 9.78, 6.5, "TP4 num_kv_heads=1 网格稀疏（s116-attn 证据）"),
    ("gemv: lm_head M=32 rocBLAS→stream", 4.60, 2.5, "fp16_gemv_stream_mn 扩 M（S103 WP-D 模式）"),
    ("memcpy: 逐 kernel 定位后削减", 5.37, 2.0, "WP0 定位（疑似输入 staging/KV 写路径）"),
    ("gdn: _gdn_mtp_update 48 次/步", 3.08, 2.4, "launch 合并/批内融合"),
    ("norm+other", 3.53, 2.8, "随融合项顺带"),
]
target_rest = sum(t for _, c, t, _ in plan if c > 0)

print("== C=8 rest 分解（现状，trace 实测 39.35 ms；类合计 %.2f）==" % cur_rest)
for k, v in cur.items():
    print(f"  {k:24s} {v:7.2f} ms  ({100*v/cur_rest:4.1f}% of rest)")
print(f"  {'rest 合计':24s} {cur_rest:7.2f} ms")

print("\n== S120 子项目标（每项须过自己的微测+服务门）==")
print(f"  {'子项':36s} {'现状':>7} {'目标':>7}  机制")
for name, c, t, mech in plan:
    if c:
        print(f"  {name:36s} {c:>6.2f} {t:>7.2f}  {mech}")
print(f"  {'rest 目标合计':36s} {cur_rest:>6.2f} {target_rest:>7.2f}"
      f"  （−{cur_rest-target_rest:.1f} ms）")

print("\n== 组合收益：C=8 agg = 8*3.57 / (t_weight + rest) ==")
print(f"  {'t_weight 场景':28s} {'rest=%.1f(现状)':>15} "
          f"{'rest=%.1f(目标)':>15}" % (cur_rest, target_rest))
for bw, tag in ((55.6e9, "tiled 55.6 GB/s（现状内核）"),
                (150e9, "S117-M32 @150 GB/s"),
                (225e9, "S117-M32 @225 GB/s"),
                (311e9, "S117-M32 @311 GB/s")):
    tw = W_RANK / bw * 1e3  # ms
    a = C8 * A8 / ((tw + cur_rest) / 1e3)
    b = C8 * A8 / ((tw + target_rest) / 1e3)
    print(f"  {tag:28s} {a:>13.0f} t/s {b:>13.0f} t/s   (+{100*(b/a-1):.0f}%)")

print("\n== 单杠杆提醒（1CAT §4 纪律）==")
print("  rest 单独打到目标、内核不动（55.6 GB/s）：agg %.0f -> %.0f，"
      "不足以过任何研究门；P0 与 P1 必须联合评估。" %
      (C8 * A8 / ((W_RANK / 55.6e9 * 1e3 + cur_rest) / 1e3),
       C8 * A8 / ((W_RANK / 55.6e9 * 1e3 + target_rest) / 1e3)))
