# S111 结果：S110 G4 补跑 + 切片 A 探针 + S106 复活 + O4 收账

日期：2026-11-19。设计图：[`docs/design/z100/s111-slice-a-g4-revival-o4/…-design.md`](../design/z100/s111-slice-a-g4-revival-o4/z100-s111-slice-a-g4-revival-o4-design.md)；
施工图：[`…-construction.md`](../design/z100/s111-slice-a-g4-revival-o4/z100-s111-slice-a-g4-revival-o4-construction.md)；
台账：[`.s111/README.md`](../../.s111/README.md)；原始数据：[`runs/s111/`](../../runs/s111/)。

## 1. 结论（先看）

1. **T1（S110 G4）跑完了，门也过了，但过关的是 int8 主栈而不是新内核。**
   两臂（同 `.so`、同 INT8-w8a8 checkpoint、只差 env）p512g64 greedy 的
   accept 都是 **3.824**（≥ 3.5388 硬门），ITL 都是 **44.6 ms/步**。
   `w16=0` 的路由 census 证明 `vllm::w8a16_sdot4i_mm` **在服务里一次都没跑**：
   `_W8A16I_AVAILABLE` 是模块导入时求值，而 `vllm.platforms.rocm` 的
   `import vllm._rocm_C` 可能晚于 `gfx906_sdot4` 的导入 ⇒ 新 op 的
   `custom_op` 根本不注册。**S110 的处置维持"不采纳、默认关"**，
   采纳入口的前置修复项是导入顺序（不是数值、不是性能）。
2. **本刀最大的单个真收益是 `WHOLEA`（S105 的整行激活派发）**：
   一次构造错误的对照（cand 只开 W8A16、忘了开 WHOLEA）给出
   **73.2 → 44.6 ms/步（−39%）**，accept 不变（3.824）。这条此前只有内核口径
   （18.86 ms / 493.7 GB/s），本刀第一次给出服务级数字。
3. **T4（切片 A）落在灰区，未施工。** standalone fp8 三臂探针没建，但用
   **S110 正式内核的 A 源消融**（同一 `.so`，只切 `W8A16_INT8_MODE`）证明
   机制本身值 **−34.4%（M=4：31.62 → 20.74 ms）**；同窗口 fp8 现役是 32.81 ms，
   naive 外推 21.53 ms（低于预筛线 25.92）。外推不可信的唯一原因是
   **fp8 的 widen 与 A staging 争 LDS 带宽**（int8 的 widen 是寄存器 ALU，
   LUT 只贵 1.4%）。按设计图 §6 风险 4 处置：**允许再花 0.5 天做只读微测
   （`kKillAstage` 消融），本刀树内零改动、不派发、不采纳。**
4. **T2（S106）复验：V1/V4/V5 全过，V3 的门被证伪（无判别力），V2 判别力为零。**
   ITL 四档全在 ±3%（131k 78.03 vs 77.81）；V1 生产口径 worst 1.657e-3 ≤ 5e-3；
   V4 median 4.67e-5 ≤ 1e-3、p95 1.18e-2 ≤ 2e-2。**S106 维持"采纳"。**
5. **T3（O4）复核不可判**：`o3_control.json` 未被保留（全盘无副本），
   预注册的逐 token 对拍做不了。替代证据（现役 8 prompt ×3 次逐字节稳定、
   prompt token 数与 §4 表逐个相同）只够排除"臂内不确定性"。**O4 仍不可发布（终审），
   但"基线可复现"这条此后不得当作已证事实引用。**
6. **decode 带宽（本刀收尾实测，生产只读，`prodband` ×3）**：端到端 **270.7 GB/s**
   （15.435 GB/rank ÷ 57.01 ms ITL，三次 56.998/57.012/57.022，离散 0.04%），
   是实测读地板 790 GB/s 的 **34.3%**；
   内核口径现役 fp8 stream **283.7 GB/s**、int8 wholea **493.2**、
   W8A16 切片 **446.8**（均为 9.31 GB 探针价，不可与端到端混用）。

## 2. 收益/结论表

| 项 | 口径 | 结果 | 判定 |
|---|---|---|---|
| T1 G4 | p512g64 greedy accept ×3 | 3.824 / 3.824 / 3.824（门 3.5388） | **过** |
| T1 ITL | 同上 | cand 44.65 vs control 44.61（同一路径） | 无差 |
| T1 路由 | 服务内计数器（custom_op 体内） | `w16=0`、`mm=3000` | **新臂未生效** |
| T1 真收益 | WHOLEA on/off | 73.2 → 44.6 ms/步（−39%） | 服务级首次量化 |
| T2 V1 | vs fp32 参考 26 角点 | worst 1.657e-3（门 5e-3） | 过 |
| T2 V3 | 4 ctx accept | 512/131k 过；8k/32k 随随机 prompt 变 | 门无判别力 |
| T2 V4 | logprob median / p95 | 4.67e-5 / 1.18e-2 | 过 |
| T2 V5 | 4 ctx ITL | 56.95 / 58.87 / 62.86 / 78.03（±3% 内） | 过 |
| T3 | 复核 parity | 基线缺失 | **不可判** |
| T4 | A 源消融（同内核） | 切片比 global 快 34.4%（M=4） | 机制成立 |
| T4 | fp8 外推 vs 预筛线 | 21.53 < 25.92，但 LDS 争用未量 | **灰区，只读微测再判** |

## 3. T1：为什么"内核快 42%"兑现不了

本刀用同一份权重、同一形状表、同一张卡测了三条路径的每 M 价格
（`runs/s111/t1/{route_census,fp8_per_m}.json`，9.31 GB 探针价）：

| M | fp8 stream（现役） | int8 wholea | W8A16 切片 |
|---:|---:|---:|---:|
| 1 | 17.01 | 15.65 | 14.34 |
| 4 | 32.81 | 18.88 | 20.84 |
| 8 | 51.04 | 52.94 | 41.95 |

MTP k=3 一步 = 3×draft(M=1) + 1×verify(M=4)：**83.83 / 65.82 / 63.84 ms**，
即 int8 wholea 的模型部分比 fp8 stream 快 **42.5%**（W8A16 再快 3%）。
但服务级只有两种能直接比的口径：

- **WHOLEA 开关**（同路径、同 checkpoint、同单元）：73.2 → **44.6 ms/步（−39.1%）**；
- **现役 fp8 vs int8 wholea**（跨 checkpoint、跨卡对）：56.95 → **44.61（−21.7%）**。

用加性模型 `step = F + GEMV(M)` 闭合（`runs/s111/step_model.txt`）：

- 模型 A（探针价 = 整个 GEMV 份额）：`F = 56.95 − 32.81 = 24.14`，预测 int8 = 43.02，
  实测 44.61，差 **1.59 ms（3.6%）**；
- 模型 B（GEMV 按同比例缩）：份额 0.510 ⇒ `G = 29.06`、`F = 27.89`。

⇒ **F ∈ [24.1, 27.9] ms/步，GEMV 占 51–58%**。所以口径规则是：
内核比值只能乘 GEMV 那一段，不能直接乘端到端 ITL。

## 4. T4：切片 A 的证据链

设计图 §2.4 的预筛线 25.92 ms（= 采纳线 29.46 × 0.88，`.s111/ledger.py` 实算），
采纳线 29.46、熔断线 31.89。

### 4.1 同内核 A 源消融（本刀新增，比 standalone 探针更接近生产）

`VLLM_DCU_W8A16_INT8_MODE` 在**正式内核**里选 A 源（0=per-(m,chunk) global、
1=整行 LDS、2=1024 切片 LDS），其余代码逐行相同，且带 kPf=2 预取环
（standalone 探针没有这个环，S109 的偏差记录里写明）：

| M | A=global | A=整行 LDS | A=切片 LDS | 切片/global |
|---:|---:|---:|---:|---:|
| 1 | 13.43 | 13.37 | 13.74 | +2.3% |
| 2 | 18.04 | 17.49 | **14.45** | −19.9% |
| 4 | 31.62 | 33.81 | **20.74** | **−34.4%** |
| 8 | 62.00 | 62.39 | **41.73** | −32.7% |

M=1 时三臂同速（差 2.3%），与 S110 的结论一致：**切片收益全部来自 M≥2 的
A 行复用**，不是为了"少读 global"。

### 4.2 fp8 侧外推为什么不能直接信

fp8 现役（S108 P1，同窗口）M=4 = **32.81 ms**（rows=0）/ 32.92（rows=4）。
把 4.1 的比值照搬过来：`32.81 × 0.656 = 21.53 ms`，低于预筛线。
但两条路径的 widen 原语不同：

| 路径 | A 侧 widen | 代价 |
|---|---|---|
| int8（S110） | 寄存器里 4 条 ALU（`v_cvt_f32_i32_sdwa` + `v_cvt_pkrtz_f16_f32`） | S110 WP-A1 实测：LUT 臂只慢 1.4% |
| fp8（现役） | 256 项 **LDS LUT**（每 4 码一次 LDS 读） | 与 staged A 切片抢同一份 LDS 带宽 |

这正是设计图 §2.4 想把"探针预筛"剔掉的那一项，而这个消融**测不到它**。

### 4.3 判定

**灰区（UNDECIDED）**。处置按设计图 §6 风险 4：允许再花 0.5 天做
**正式内核只读微测**（`VLLM_GEMV_KILL_ASTAGE` 消融 + 切片 A 的 fp8 版），
数据说话后再定施工与否。本刀：**树内零改动、不派发、不采纳**。

确定可以记账的部分：**"只改 A 读"机制本身值 −34.4%（M=4）**，
在 int8 上已兑现（S105/S110 派发）；fp8 上唯一没量的是 LDS 争用项，
下一步只测这一项，不需要重新论证方向。

**S109 GGA 直线的结论不变**（GGA 在 fp8 上更差：S110 三臂 300.1 vs 切片 190.1 µs），
**S105 §4.4 split-K 仍不立项**。

## 5. 事故与恢复

本刀在 WP-T1 步 7 准备路由 census 时，用一个会**跟随符号链接**的写操作
截断了仓库中**未提交**的 `vllm/model_executor/kernels/linear/scaled_mm/gfx906_sdot4.py`
（17243 B，含 S105 wholea + S110 W8A16 派发）。恢复方式与验证见
[`.s111/recovery/RECOVERY.md`](../../.s111/recovery/RECOVERY.md)：用 11:03:56 的
`__pycache__` 字节码重建，**75 个 code object 的 `co_code`/`co_lnotab`/`co_consts`/
`co_names` 与 pyc 逐字节相同**，`source size` 字段 17244 与实际 17244 相符。
生产未受影响（服务未重启、`.so` 未动、`/health` 200）。

## 6. 交付物

| 文件 | 用途 |
|---|---|
| `.s111/launch_unit.sh` / `stop_unit.sh` / `make_shim.sh` / `materialize.sh` | 影子包单元（不碰 `vllm/` 软链，S89 图缓存隔离） |
| `.s111/ledger.py` / `runs/s111/ledger.json` | 全部门线实算（3.5388 / 29.46 / 25.92 / 31.89） |
| `.s111/summarize.py` / `runs/s111/summary.txt` | 所有臂的表格与门判定 |
| `.s111/route_census.py` + `.s111/overlay_import.py` | 路由 census；overlay 只改影子树里的派发文件（配合复现「导入顺序决定新 op 是否注册」） |
| `.s111/bench_unit.sh` / `quality_battery.py` / `logprob_capture.py` / `t3_capture.py` | 服务级 bench、质量电池、logprob、parity |
| `.s111/recovery/` | 事故恢复材料（pyc、反汇编、验证脚本说明） |

## 7. 后续建议（不属本刀）

1. **修 `_W8A16I_AVAILABLE` 的导入顺序**，再重跑 T1 —— 这是 S110 唯一真正缺失的
   凭证，一行改动（模块头 `import vllm._rocm_C` 或惰性探测）。
2. **V3 换固定 prompt 数据集**（`bench serve` 的 random 数据集吃 `DEFAULT_SEED=0`，
   同一命令重复是同一 prompt；accept 因此测的是文本难度而不是数值面）。
3. **每步的固定开销被反解到 F ∈ [24.1, 27.9] ms**（§3、`runs/s111/step_model.txt`）。
   下一刀应先拆 F（attention / AR / host 派发各占多少），而不是继续压 GEMV ——
   GEMV 段已经只剩 29.1 ms（模型 B）或 18.9 ms（探针口径）。
4. **T4 的只读微测**（`kKillAstage` 消融）：0.5 天，唯一要量的是
   "fp8 widen 的 LDS LUT 与 A 切片 staging 的争用"，量完直接把灰区判死。
