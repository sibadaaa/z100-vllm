# runs/s122-m34 —— S122 工件导航

结论入口：[`docs/result/z100-s122-result.md`](../../docs/result/z100-s122-result.md)。

## 怎么复算（全部不需要 GPU，除标注 *）

```bash
cd /home/lyh/z100-vllm
.venv/bin/python runs/s122-m34/agg_caliber.py   # 口径溯源（只读 S120/S121 的原始 JSON）
.venv/bin/python runs/s122-m34/wp0_model.py     # WP0 决策（读 step_k4.json 时自动做实测回填）
.venv/bin/python runs/s122-m34/k_block_sizes.py # 每 k 的 scheduler block / retention
.venv/bin/python runs/s122-m34/acc_report.py    # WP1 逐位 p + 两个门
.venv/bin/python runs/s122-m34/gate500.py       # WP3 step 表 + 500 门 + 整轮分解
.venv/bin/python runs/s122-m34/k_decision.py    # 静态 k / 动态 k 触发 / k=4 净收益
.venv/bin/python runs/s122-m34/m3_targets.py    # M3 分 C 档目标表
.venv/bin/python runs/s122-m34/p_decay.py       # 逐位衰减 vs kopt；M=40 实测腿反推
```

*需要 GPU（会停生产、占卡、约 40 min/臂）：`run_arm_k.sh`。

## 脚本

| 文件 | 作用 |
|---|---|
| `run_arm_k.sh` | 一个 k 臂：渲染生产 argv（`serve_deploy.sh` 仍是唯一真源）+ 覆盖 `SPEC_SET`/`COMPILATION_CONFIG`/`PREFIX_RETENTION_INTERVAL`，私端口 `:8010` 冷启，跑 step 扫描与接受率，测完杀进程。`--tag` 给臂命名，`--env K=V` 加临时旋钮，`--no-acc` 只跑 step |
| `accept_probe.py` | 逐位接受率探针：`/metrics` 的 spec-decode 计数器（`drafts`/`accepted`/`accepted_per_pos`）差分，同时报流侧 chunk 比 |
| `agg_caliber.py` | 把 S120/S121 的 agg 用三种公式各算一遍，定位 200.8 与 162.3 的口径 |
| `wp0_model.py` | M=40 实例化决策：500 门→腿带宽、族衰减外推、LDS/寄存器几何、实测回填 |
| `k_block_sizes.py` | 从 checkpoint config 复算 GDN 状态页 → scheduler block → retention（复现 1616/1632） |
| `acc_report.py` | 接受率总表 + 门 1（k=3 对锚）+ 门 2（A4 ≥ A3×1.10） |
| `gate500.py` | step 总表、500 门判定、整轮分解（仅 M=32 有 trace 口径） |
| `k_decision.py` | 每 C 段 argmax k、动态 k 触发检查、k=4 逐变体净收益 |
| `m3_targets.py` | M3 分 C 档目标表（同形状两冷启中位）+ 到 500 的距离 |
| `p_decay.py` | 逐位衰减 vs `kopt.py` 的模型；M=40 实测 step 反推腿带宽 |

## 数据

| 文件 | 内容 |
|---|---|
| `step_k{2,2b,2c,3,3b,4,4s20}.json` | `probe_conc.py` 的 C=1/2/4/8 × 2 reps（gen=512，ids 面） |
| `acc_k*_c8_ids.json` / `_c8_text.json` / `_c4_text.json` / `_c8_s119text.json` | `accept_probe.py` 的逐位接受率（三面） |
| `arm_k*.log` | 每个臂的完整服务日志（spec/block size/FP 指纹都在开头几行） |
| `arms.log` | 所有臂的时间线与每次探针的一行摘要 |
| `logs/<arm>.excerpt.log` | 每臂的配置证据（spec / capture 集 / retention / block size / lcm / 引擎侧接受长度），**入库的是摘要**；完整服务日志 `arm_<arm>.log`（~300 KB/臂）留在工作区不入库 |
| `*.txt` | 各脚本的落盘输出（即结果文档引用的表格） |
| `*.json`（决策类） | `wp0_decision.json`、`gate500.json`、`k_decision.json`、`m3_targets.json`、`acceptance_table.json`、`k_block_sizes.json` |

## 臂一览

| 臂 | k | capture 集 | retention | 额外旋钮 | 用途 |
|---|--:|---|--:|---|---|
| `k3` | 3 | `[1,2,4,8,16,32]` | 1632 | — | 生产基线 |
| `k3b` | 3 | 同 | 1632 | — | 复现臂（step 差 0.01%） |
| `k2` | 2 | `[1,2,4,8,16,24,32]` | 1616 | — | **capture 舍入缺陷臂**（C=4 → 18 行 → tiled） |
| `k2c` | 2 | 同 | 1616 | `SPLIT_MAX_M=20` | 缺陷机制对照（18 行进 split） |
| `k2b` | 2 | `[1,2,4,8,12,24]` | 1616 | — | 正确 capture 集（C=4 → 12 行 → split） |
| `k4` | 4 | `[1,2,4,8,16,32,40]` | 1664 | — | k=4 主臂 |
| `k4s20` | 4 | 同 | 1664 | `SPLIT_MAX_M=20` | C=4 的 M=20 verify 能否走 split |
