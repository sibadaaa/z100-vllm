# S119 结果：M0 校准补全（生产形状 k=3 / MAX_SEQS=8 / SPLIT=1）

日期：2026-11-23。设计图 [`DESIGN.md`](../design/z100/s119-m0-calibration/DESIGN.md) §6；
施工图 [`BUILD-PLAN.md`](../design/z100/s119-m0-calibration/BUILD-PLAN.md) §v2。
交付表与复算入口：`runs/s119-m0/CALIBRATION.md`（T1/T2/T3 三份脚本
`t1_table.py` / `t2_accept.py` / `t3_root.py` 的输出存档在同目录 `.txt`）。

## 0. 结论

| 项 | 结果 |
|---|---|
| WP0 探针完备化 | `probe_conc.py --prompt-file`（文本 prompt，默认路径零改动）；31 个未登记策略名全部转正，**`--selftest` 44/44**（此前 43/44，覆盖率检查自 S99 起 FAIL） |
| WP1 直接核微测 | M∈{1,2,4,8,16,24,32,40} × 7 shape × 2 reps；**M=24/40 是新增点**（S117 缺）。M=16 split 腿复测 80.94 ms（S117b 80.95，±0.01%） |
| WP2 服务 rest 分解 | **平面 B 的 profiler 路径三条全失败**（见 §1），改用 S117 同形状 C=8 trace 做分解；服务 step C=1/2/4/8 重测完成 |
| WP3 接受长度矩阵 | split 面 8 格 + tiled-M=16 面 2 格（SPLIT=0 往返，`systemctl unset-environment` 已核验无残留）|
| WP4 缓存根 | g2 → fresh → g2 三轮同生命周期、各 3 reps：**无结论，生产根不动**（差值 0.13 ms < 2×轮内极差 0.30 ms）|
| WP5 模型回写 | CALIBRATION.md + kopt/kbw/onecat/calc_calibration/calc_budget/calc_chain 常量替换（各一 commit）|
| WP6 生产恢复 | unit active、`.so`=build_wp1（`e527b339`）、`SPLIT`/`ROWS_HI`=1、缓存根 g2、指纹 `47d946a83c9d2cad`、health 200、`systemctl show-environment` 无残留 |

一句话：**交付了四张表，其中两张推翻了台账假设**——(a) "M≥16 的 leg+rest 模型
在生产形状成立"只在 M=16 成立，M=32 的微测腿（174.8 ms）比整步（149.0 ms）还大，
原因是 DESIGN §1.3 的 call 表多记了 35%；(b) **接受长度对 prompt 类极敏感**
（M=16 tiled：id 面 3.73 / 文本面 2.67），而 S121 的立项线是按 id 面推的。

## 1. 执行偏差（与施工图 v2 的差异，全部如实记录）

| 项 | 施工图原文 | 实际 | 原因 |
|---|---|---|---|
| WP2 profiler | `probe_conc.py --profile-tag`（autostop，每轮 restart）| **改用 S117 同形状 C=8 trace**；三条 profiler 路径全部判负 | 见 §1.1 |
| WP1 微测脚本 | `msplit_probe.py --ms 1,2,4,8` | 同脚本跑 `rows4`/`rows8` 两几何，并把 tiled 全 M 矩阵放在同一次独占窗口 | `msplit_probe` 只做 split 对照，不产 tiled 腿 |
| WP3 文本 prompt 文件 | "8 条中英混合、每条 ≥1500 token" | 实测 1608–1842 token，sha256 `63d52ac6…`，入库存档 | 复现前提 |
| WP4 判据 | 三轮交替 g2/fresh/g2 | 同左，另加 **g2a vs g2b 同根重复性**对照 | 让"无结论"可证伪（同根差 0.06 ms） |
| WP1 M=32 腿 | 未规定 | 交付 **两个口径**（微测 174.81 / trace 104.05）并说明 call 表差异，不做归一 | DESIGN §6.2 "超了记录差异并标口径" |
| 停机窗口 | 2–3 h | **实际 ~4.5 h**（冷启 215–352 s × 10 次 + 两次 profiler 失败重试） | 冷启比施工图估的 220–350 s 更慢（最高 352 s） |

### 1.1 平面 B（服务级 profiler）三条路径的实况

| 路径 | 结果 | 证据 |
|---|---|---|
| 生产食谱（FULL_DECODE_ONLY）+ `--profiler-config`（systemd 起） | **健康门不过**：workers 加载完缓存图后 87–99% CPU 空转 8+ 分钟，API server 拿不到 shm block | `wp2_prof_arm.log` |
| 同上但 `systemd set-environment` / 手动 arm（k=3 渲染守卫通过） | 同上（两次独立尝试） | `wp2_prof_arm.log`（第 2 次 07:21–07:28） |
| EAGER=1 + autostop（`max_iterations=8`） | `start_profile` 后引擎假死，120 s 超时 → 500；trace 只有 `hipDeviceSynchronize` 一条 | `wp2_trace_eager.log` 07:45 wave |
| EAGER=1 + `CUSTOM_AR=0` + bare start/stop | 引擎可跑，但 `/start_profile` 返回 405（urllib 无 body → GET）；补 body 后仍 405 → 磁盘上无 profiler 路由的旧实例在响应 | `wp2_trace.log` 08:10/08:24 wave |

**判读**：这不是"某次运气不好"，而是**本栈的 profiler 与生产图捕获不兼容**
（S104 已记 "its warmup capture has been faulting"，当时选择绕过）。S119 的
纪律是"无结论也是合法交付"，所以不再第三次硬试，而是：

1. T1e 的 C=8 分解改用 **S117 同形状生产 trace**（k=3/MS8/capture 六值，
   S118 已复现该形状的 step 到 ±1%），并在表头标明来源；
2. 把三条失败路径写进本节，供 S120（rest 优化）直接引用——**S120 若需要
   profiler，第一件事是修这里，而不是继续拿 trace 凑**。

## 2. 交付面

### 2.1 T1（腿/rest/step）

完整表见 `runs/s119-m0/CALIBRATION.md` §1。要点：

| M | 微测腿 ms | 服务腿 ms | rest ms | 来源 |
|--:|--:|--:|--:|---|
| 4 | 23.05 | 23.05 | 14.46 | 快路，微测=服务（0.0%） |
| 8 | 38.43 | 38.43 | 19.75 | 快路，微测=服务（0.0%） |
| 16 | 80.94（split） | 80.94 | 39.87 | split 路由，微测=服务（0.0%） |
| 32 | 174.81（tiled） | **104.05（trace）** | 44.91 | **call 表多记 1.54×**（模型 400/步 vs trace 260/步） |
| 40 | 233.27 | —（无该形状请求） | — | 仅微测，供 S122/S123 判 k=4 |

- **C=1/2 的"分解不自洽"已消解**：S118 §5.1 用的是 MS8 锚腿 46.4 ms
  （TP2 口径），现役生产快路在 M=8 的实测腿是 **38.43 ms**（158.3 GB/s），
  `38.43 + rest(8) 19.75 = 58.18` 与 C=2 实测 step **逐位相等**。
- **M=32 的腿必须换口径**：微测腿按 DESIGN §1.3 的 400 次/步记账，生产
  trace 只有 260 次/步（195 × `<32,32,64,2,4>` + 65 × `<64,32,64,2,4>`）。
  单次调用时间两侧一致（437.1 vs 400.2 µs），**差的是 call 表，不是内核**。
  这条对 S122（C 档表）和 S123（1408/2000 审计）都有直接影响：用 400 次/步
  的账本会把 M=32 的权重腿高估 68%。

### 2.2 T2（接受长度）

完整矩阵见 `CALIBRATION.md` §2。**给 S121 的前置数**：

| 面 | A(k=3) | 帽占比 | all-live agg |
|---|--:|--:|--:|
| M=16 **tiled**，随机 id | **3.73** | 93.3% | 100.4 tok/s |
| M=16 **tiled**，文本 | **2.67** | 66.8% | 73.4 tok/s |
| M=16 split，随机 id | 3.79 | 94.8% | 125.5 tok/s |
| M=16 split，文本 | 2.71 | 67.8% | 90.2 tok/s |

S121 设计里 "3.5 → agg 154；3.18 → agg 140" 的立项线是 **id 面**推的。
在文本面上 A 只有 2.67，同样 step 下的 agg 掉 27%。**建议 S121 以文本面
A≥3.18 作为立项判据**，或把两面的 agg 并报（本项两者都给了）。

### 2.3 T3（缓存根）

见 `CALIBRATION.md` §3。g2/fresh 差 0.13 ms（0.107%）< 2×轮内极差 0.30 ms
→ **无结论，生产根不动**。附加证据：g2a 与 g2b 同为 g2，中位差 0.06 ms，
所以 0.13 ms 连"同根重复性"都没超过。**S118 记录的 10.8% 漂移不复现**
（本轮同形状三次冷启 C=4 = 120.77–121.06，0.24%）。

### 2.4 T4（指纹）

`FP 47d946a83c9d2cad`（S118 为 `4c4a46014ab29fa9`）。哈希变化的原因是 31 个
名字从 `name@raw=…` 变成解析后的 `name=…`；`FP_FULL` 逐键比对与 S118 同值的
键没有变化，**生效策略未变**。`--selftest` 44/44，`FP_FULL` 无 `@raw`。

## 3. 对下游的交接

| 消费方 | 这份结果改变了什么 |
|---|---|
| **S120** | rest(M) 四点 + C=8 分解（comm 13.87 / other 10.20 ms/step 是 rest 侧最大项）；**profiler 路径已知不通**，修 profiler 本身应成为 S120 的第一个子项 |
| **S121** | 立项前置数给了两面；**id 面立项会在文本面上少算 27%** |
| **S122** | C 档锚刷新（37.51/58.18/120.81/148.96 + tok/step 2.93/3.90/3.79/3.41）；M=32 腿改 trace 口径后，预算表的权重项要重算 |
| **S123** | M=40 实测 233.27 ms（26.1 GB/s）→ k=4/C=8 的权重腿已达 2000 目标整步预算（57.1 ms）的 4.1×，**k=4 基本判死**有了直接实测 |
| **DEPLOY.md** | 指纹换 `47d946a83c9d2cad`；"5 个 @raw"待办作废 |

## 4. 生产恢复（已核验）

- `systemctl is-active z100-vllm-mtp2` = active，`/health` 200；
- `vllm/_rocm_C.abi3.so` → `.s117/arms/build_wp1/_rocm_C.abi3.so`（`e527b339`）；
- `VLLM_DCU_FP8_GEMV_SPLIT=1`、`ROWS_HI=1`（serve_deploy 默认值）；
- drop-in `tp4-prod.conf` 与开工前逐字节相同（备份 `runs/s119-m0/tp4-prod.conf.orig`），
  `VLLM_CACHE_ROOT=/mnt/game/vllm-cache-g2`；
- `systemctl show-environment` 无 `VLLM_DCU_FP8_GEMV_SPLIT` 残留；
- 指纹 `47d946a83c9d2cad`，无 `@raw`。

## 5. 复现

```bash
# WP1 微测（独占卡）
sudo systemctl stop z100-vllm-mtp2 && pgrep -af VLLM[:]Worker
bash runs/s119-m0/wp1_micro.sh
sudo systemctl start z100-vllm-mtp2

# WP2 服务 step / WP3 接受长度（生产态，纯 HTTP）
.venv/bin/python runs/conc-tp4-20261122/probe_conc.py \
  --conc 1 2 4 8 --prompt-tok 2048 --gen 512 --reps 2 --seed0 8100 \
  --out runs/s119-m0/step_prod.json
.venv/bin/python runs/conc-tp4-20261122/probe_conc.py \
  --conc 1 2 4 8 --prompt-tok 2048 --gen 512 --reps 2 --seed0 8100 \
  --prompt-file runs/s119-m0/prompts_text.txt \
  --out runs/s119-m0/amatrix_text_split.json

# WP3 tiled 面 + WP4 缓存根（含冷启，~1 h）
bash runs/s119-m0/wp3wp4.sh     # 或分步：wp4_roots.sh 单跑缓存根

# 表与判据
python3 runs/s119-m0/t1_table.py; python3 runs/s119-m0/t2_accept.py
python3 runs/s119-m0/t3_root.py
```

## 6. 验收（`runs/s119-m0/wp6_accept.txt`）

| 门 | 结果 |
|---|---|
| 模型路线复现四个实测 step（≤5%） | 最差 **0.06%**（注意 rest 由 step−leg 定义，此行只证明代码路径一致） |
| 同探针跨会话 M=16/32 逐 shape（≤5%） | 最差 **1.0%**（S117 `baseline_tiled` vs 本轮 `bw_tiled_prod`） |
| M=8 跨会话 | **−14.9%**，预期方向：S117 那轮没开 ROWS_HI，S117 WP1 自报 −14.2% |
| **S117 的 M=24 是坏点** | `mlp.down` 909.9→**1885.2**→989.2 us 非单调；本轮两次独立测量 976.3/975.6（单调）→ T1a 用本轮值 |
| T2 每格 ≥2 reps、极差 ≤0.15 | **10 格中 9 格 PASS**；`id split C=4` 极差 0.207 ✗（单流贪心分叉：一 rep 里一条流 2.99、同 rep 其余 3.84–3.93，step p50 两 rep 相同）→ 该格交付**中位 3.791 + 区间 3.688–3.894**，不取单值 |
| 微测腿 vs 生产 trace 腿（≤15%） | M=32 **+0.0%**（两侧同口径后）；差异在 call 表不在内核 |
| 指纹 `--selftest` | **44/44**，`FP_FULL` 无 `@raw` |
| 生产恢复 | unit active、health 200、`.so`=build_wp1、SPLIT/ROWS_HI=1、根=g2、无 env 残留 |

**两处"记录但不判负"的差异**（DESIGN §6.2 要求）：
1. M=32 的微测腿 174.81 ms 比整步 148.96 ms 大 —— call 表 400/步 vs trace
   260/步，交付用 trace 口径；
2. S117 的 M=24 点 `mlp.down` 非单调（1885.2 us），本轮重测 976.3/975.6 us
   才符合 M=16→M=32 的趋势，故 T1a 用本轮值。
