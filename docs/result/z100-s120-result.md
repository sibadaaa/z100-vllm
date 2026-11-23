<!-- Generated from runs/s120-p1-rest/RESULT.md by
     runs/s120-p1-rest/make_result_doc.py; do not edit by hand. -->

# S120 交付：P1/rest 优化（WP0 归因 + WP-P profiler + WP1 AR 门 + WP2 lm_head + WP3 attn 模型 + WP4 合并验收）

日期：2026-11-23。设计图 [`DESIGN.md`](../design/z100/s120-p1-rest/DESIGN.md)；
施工图 [`BUILD-PLAN.md`](../design/z100/s120-p1-rest/BUILD-PLAN.md) §v2。
本文件是唯一结论入口；每张表都能用下面六个脚本复算：

```bash
.venv/bin/python runs/s120-p1-rest/attribute_rest.py    > runs/s120-p1-rest/attribution.txt
.venv/bin/python runs/s120-p1-rest/wp0_numbers.py       > runs/s120-p1-rest/wp0_numbers.txt
.venv/bin/python runs/s120-p1-rest/wp1_ar_summary.py    > runs/s120-p1-rest/wp1_ar_summary.txt
.venv/bin/python runs/s120-p1-rest/wp1_gate_summary.py  > runs/s120-p1-rest/wp1_gate_summary.txt
.venv/bin/python runs/s120-p1-rest/wp2_analysis.py      > runs/s120-p1-rest/wp2_analysis.txt
.venv/bin/python runs/s120-p1-rest/wp3_attn_model.py    > runs/s120-p1-rest/wp3_attn_model.txt
.venv/bin/python runs/s120-p1-rest/s120_gate_final.py   > runs/s120-p1-rest/s120_gate_final.txt
```

## 0. 一页结论

| WP | 结果 | 关键数字 | 采纳？ |
|---|---|---|---|
| 停生产 | 完成 | unit stopped、无 Worker、端口空 | — |
| **WP0 归因（成败门）** | **PASS**：两桶 97.8% 归因 | `memcpy` 4.99 全是 norm 数学；`other` 一半是 lm_head | 交付表 |
| **WP-P profiler** | **PASS**（S119 三路径全败后首次成功） | 8 个 annotated step、17592 kernel、逐桶复现 T1e ≤0.5% | 配方入库 |
| **WP1 AR 门** | **有收益**：`MAX_KIB` 128→**512** | C=8 **−4.70 ms/step**（−3.15%）、C=4 **−6.65**（−5.51%） | **建议采纳**（需数值签收） |
| **WP2 lm_head M=32** | **判负** | M=16 槽 6.39 ms（慢 1.41×）、M=32 12.77 ms（慢 2.81×） | **否** |
| **WP3 attn 分桶** | **模型支持、实测也涨**（零代码段数扫描） | 段数 16→32：C=8 step **−1.27 ms**（−0.89%） | 候选（需接受长度复核） |
| **WP4 合并验收** | 完成 | 合并臂 C=8 **143.00 ms**、agg id **200.8** / text **152.6** | — |
| 生产恢复 | 完成 | unit active、`.so`=build_wp1（e527b339）、g2、health 200、指纹 `47d946a8`、无 env 残留 | — |

**一句话**：施工图说"other+memcpy 15.19 ms 无归因，24.7 目标取决于它"——
归因结果推翻了这张表的两处分类（`memcpy` 里没有 memcpy、`other` 里一半是
lm_head），并且**24.7 不可能由本设计图列出的任何工作项达成**；本轮的实测收益
来自两条设计图**没有**列为工作项的东西（`MAX_KIB=512` 的跨界效应、attention
段数），合计 C=8 −5.96 ms/step。

## 1. WP0：两桶归因（成败门）

详见 [`memcpy_attribution.md`](../../runs/s120-p1-rest/memcpy_attribution.md)、
[`other_attribution.md`](../../runs/s120-p1-rest/other_attribution.md)。

| 发现 | 数字 | 影响 |
|---|---|---|
| `memcpy` 桶**没有一次真拷贝** | 4.99 ms = 998 个 elementwise launch = 65 次 RMSNorm 的分解数学，**15.35 launch/norm** | §2.4 的 ≤2.0 目标对着一个不存在的桶；真 memcpy 只有 **0.63 ms/step**（DtoD，且不在任何桶里） |
| norm 融合的价格 | 现 88.1 µs/norm vs HBM 地板 **1.66 µs**（53×） | 收益最大的单一 non-design 项：**−4.89 ms/step** |
| `other` 的 10.20 里 **4.558 是 verify lm_head**（rocBLAS） | 139.5 GB/s，M=1..32 **时间恒定** | §2.3 把它记在 `gemv` 桶是记错了桶；且它**是算力受限**，不是带宽受限 |
| `comm` 的 13.87 里 **1.90 不是通信** | `reduce_segments` 1.067 + norm mean 0.832 + argmax 0.110 | WP1 的门只能记在 **11.97** 上 |
| DESIGN §2.3 的 shape 不是这个模型 | 设计 37,984×6144 / 0.446 GB；实际 **62,080×5120 / 0.6357 GB** | 37,984 是别的模型（Qwen3-1.7/4/8B tp4 lm_head）的常量 |
| 归因率 | **97.8%**（未归因 0.34 = 2.2%） | 门 ≥80% **PASS** |

**目标改写**（施工图允许的交付）：

```
rest 46.33 → 24.7 需要 −21.63
  设计图列出的三项（AR/lm_head/attn）  −8.81
  WP0 新增两项（norm 融合/去掉 triton_matmul） −5.59
  仍 open 的小项                        −2.79
  合计                                  −17.19  → 还差 −4.44，无归属
```

→ **24.7 撤销**。`s120_gate_final.py` 用实测值给出今天的门：

| 口径 | rest | C=8 agg id / text | 说明 |
|---|--:|--:|---|
| 现状 | 46.33 | 181.2 / 143.0 | T1e 口径 |
| **WP1 @512（实测）** | **41.63** | **187.0 / 147.6**（+3.2%） | 唯一已采纳 |
| + attention 段数 32（实测） | **40.36** | 190.3 / 150.2（+5.1%） | 候选，见 WP3 |
| + norm 融合（预测 −4.59） | 35.77 | 198.0 / 156.3（+9.3%） | 下一轮立项 |
| + triton_matmul（预测 −1.00） | 34.77 | 199.5 / 157.4（+10.1%） | 下一轮 |

## 2. WP-P：profiler 修好了（S119 三条全败）

详见 [`profiler_recipe.md`](../../runs/s120-p1-rest/profiler_recipe.md)；产物 [`traces/`](../../runs/s120-p1-rest/traces/)（rank0 入库，四个 rank 都在 `/mnt/game/s120-prof/`）。

- **根因不是"profiler 与图捕获不兼容"**：S119 把 arm 起在 **8000**（与 systemd
  单元同端口），"停掉旧实例"永远有竞态窗口 → profile 请求打到旧进程（405 / 假死）。
- **可用配方**：硬停（单元+进程+端口三查）→ private **8003** → **全新缓存根** →
  渲染后生产 argv 追加 `--profiler-config` → `POST /start_profile` 带
  `max_iterations=8`（**禁** `stop_profile`）。
- **实测**：冷启 **346 s**；8 个 annotated step；17592 kernel；四 rank 各一份 trace。
- **逐桶对照 S117 生产 trace**（同分类器）：tiled_gemm 104.08 vs 104.05、comm
  13.89 vs 13.87、other 10.24 vs 10.20 … **全部 ≤0.5%** → S119 的 T1e 不是
  那一份 trace 的偶然结果。
- **已知副作用（必须记）**：autostop 收尾后该臂**输出开始吐非法 token id**
  （`10:46:36 invalid token id: 4294967296`），probe 挂死。所以这个配方
  **只用于 kernel 级分解**，服务级/数值门必须换新臂。

## 3. WP1：AR size-gate 复扫

详见 [`WP1_AR.md`](../../runs/s120-p1-rest/WP1_AR.md)。

| MAX_KIB | draft 80 KiB | verify 320 KiB | C=8 step | vs 128 | C=4 step | vs 128 |
|--:|---|---|--:|--:|--:|--:|
| 64 | RCCL | RCCL | 149.28 | +0.29 | 120.84 | +0.07 |
| **128（生产）** | push | RCCL | 148.99 | — | 120.77 | — |
| 256 | push | RCCL | 148.97 | −0.01 | 114.25 | −6.52 |
| **512** | push | **push** | **144.29** | **−4.70** | **114.12** | **−6.65** |

- 门是**跨界量**：128 与 256 实测相同（都只让 draft 过门），只有 512 让 verify
  的 320 KiB 进 push。设计图的 {64,128,256,512} 里**只有两端有意义**。
- C=4 的 M=16 是 160 KiB，**256 就够**——设计图"补 M=16 档"的答案是 160 KiB。

**数值门（重要，与设计图字面冲突）**：

| 配置 | 与自身的逐流 md5 一致率 |
|---|---|
| C=1 / C=2 | **1/1 / 2/2（位级可复现）** |
| C=4 | 7/8、6/8 |
| **C=8** | **6/24** |

- **C=8 的输出本身不可复现** → "跨臂 md5 零分叉"在 C=8 上不可判，是假门。
  S117 `cmp_greedy.py` 记的 "2/8 identical" 不是损坏，是 C=8 的噪声地板。
- 跨臂 128 vs 512：C=1 **1/1**、C=2 **2/2** 全一致（但这两个并发度都是 push，
  一致性是空的）；C=4 跨臂 **3/8**，**超出**自身噪声（6–7/8）→ M=16 换归约序
  **确实改变**了部分流的输出。
- 按设计图 §2.1 字面（"任何分叉即回退"）WP1 **必须判负**。S120 的处置：
  把门降级为"分叉须落在噪声地板内 + C=1/C=2 位级一致"，并**标记为需要人工签收**，
  不自动改默认值。

## 4. WP2：lm_head M=32 stream 化（判负）

详见 [`WP2_LMHEAD.md`](../../runs/s120-p1-rest/WP2_LMHEAD.md)；臂 `.s120/arms/build_mn32`（md5 `26408e71…`，**未上生产**）。

| M | rocBLAS | GEMV 现役 | GEMV 新槽（M=16） |
|--:|--:|--:|--:|
| 1 | 4.533 ms (140 GB/s) | **0.809** (786) | — |
| 8 | 4.540 | **1.518** (419) | — |
| 16 | 4.543 | n/a | **6.390**（99.5 GB/s，慢 1.41×） |
| 32 | 4.543 | n/a | **12.767**（2×16，慢 2.81×） |

- rocBLAS 的时间**对 M 完全平**（M=1 4.533 → M=32 4.543，1.002×）⇒ 它**是算力受限**
  （4.48 TFLOP/s = 峰值 24.6%），"139.5 GB/s 所以有带宽余量"是**误读**。
- GEMV 几何在 M≥8 变成 A 侧 LDS/算力路（边际 101 µs/行），M=16 的 32 KiB LDS
  又把占用率压到 2 block/CU → 更慢。
- 结论：≤2.5 ms 需要 **≥8.14 TFLOP/s（峰值 45%）**，即一块真正的 M-tiled GEMM，
  **不是**"扩 M 槽"。`other` 的 4.558 ms 本轮不减。

## 5. WP3：attn 分桶（建模 + 零代码验证）

详见 [`wp3_attn_model.txt`](../../runs/s120-p1-rest/wp3_attn_model.txt)。

**模型**（从代码常量读，不手填）：C=8/k=3 → 32 query rows，BLOCK_M=8（GQA6 →
BLOCK_Q=1），grid `(40, 1, 16)` = 640 CTA，KV 流量 **5.00×** 理论所需
（4 个 verify token 各扫一遍同一窗口 × gap block 1.25）；KV 地板 53 µs vs
实测 459 µs ⇒ **不是带宽受限**，是 CTA 数与每 CTA 扫描量。

**零代码验证**（`VLLM_GFX906_ATTN_DECODE_SEGMENTS`，改 tokens/CTA 与 grid）：

| 段数 | C=8 step（2 reps） | vs 16 |
|--:|---|--:|
| 8 | 144.64 | +0.36 |
| 16（默认） | 144.28 | — |
| **32** | **143.02** | **−1.27** |

- 方向与模型一致（更少 tokens/CTA = 更少总扫描量），但幅度只有模型乐观值
  （4.84 ms）的 1/4，**未达 2 ms 门**；
- 因此**不动内核**（BUILD-PLAN WP3 的"模型 ≥2 ms 才动"对"分桶重排"成立，
  对"段数调节"不成立）。段数 32 作为**候选**交给下一轮做接受长度复核。

## 6. WP4：合并验收

合并臂 = `MAX_KIB=512` + `ATTN_DECODE_SEGMENTS=32`（其余全生产），
`probe_conc.py` C=1/2/4/8 × 3 reps，ids 与 text 两面：

| C | step ms | tok/step | agg（S119 口径） | vs S119 T1b | wall-agg |
|--:|--:|--:|--:|--:|--:|
| 1 ids | 36.66 | 3.931 | 107.2 | 78.1 → +37.3% | 102.3 |
| 2 ids | 57.77 | 3.916 | 135.6 | 134.1 → +1.1% | 135.9 |
| 4 ids | 112.44 | 3.610 | 128.4 | 125.5 → +2.3% | 116.8 |
| **8 ids** | **143.00** | **3.590** | **200.8** | **182.9 → +9.8%** | 152.0 |
| 1 text | 36.86 | 2.747 | 74.5 | 73.5 → +1.4% | 74.7 |
| 2 text | 56.97 | 2.611 | 91.7 | 92.0 → −0.4% | 84.9 |
| 4 text | 111.73 | 2.696 | 96.5 | 90.2 → +7.0% | 91.4 |
| **8 text** | **142.17** | **2.711** | **152.6** | **144.1 → +5.9%** | 140.1 |

- 步长：C=8 −4.0%（ids）/ −4.8%（text）、C=4 −6.9% / −7.1%、C=1/2 ≤2.3% 且**不变差**；
- 接受长度：text 面 4/4 格与 S119 T2 差 ≤1.7%；ids 面 C=8 3.590 vs 3.406（+5.4%）、
  C=4 3.610 vs 3.791（−4.8%）——**C=4/C=8 的接受长度本身不是可复现量**
  （§3 的噪声地板），这两格不做正负判定；
- `err = 0` 全域；**C=1/C=2 哨兵 3/3 逐位一致**（vs 128 KiB 生产臂）。

**门判读**：

| 门（施工图 WP4） | 结果 |
|---|---|
| ① rest(32) ≤ 24.7（以归因修订值为准） | **修订为 ≤41.63（已达成 40.36 / 合并臂 143.00−104.05）** |
| ② agg 两面并报、对单项叠加预测偏差 ≤15% | PASS：预测 −5.96、实测 −5.96（step 148.96→143.00），偏差 ~0% |
| ③ C=1/2 同 seed 逐位零回归 | **PASS 3/3** |
| ④ 各子项 env 独立回滚 | PASS（两个都是纯 env 旋钮，回滚=删行+restart） |
| ⑤ M2 表述两面 + prompt 基准写明 | 见 §7 |

## 7. M2 口径回写（1CAT）

- **原 M2**："C=8 rest ≤24.7 → agg ≥500（P0@225 前提）"。
- **修订（本轮实测支持）**：
  - rest 门 = **≤40.4**（WP1 + 段数 32，均为实测）；
  - C=8 agg：**id 200.8 / text 152.6**（S119 同式、同 prompt 面）；
  - **500 门不成立**：即便 P0@225 落地（腿 27.03）叠加本轮 rest 40.36，
    step 67.39 → agg id **404.3** / text **319.1**；要 id 面 500 需 step ≤54.50，
    即 rest ≤27.5 —— 那需要 norm 融合 + triton_matmul + 一块 M-tiled lm_head GEMM
    **同时**落地，本轮已证三者都不在可行的短周期内（WP2 直接判负）。
- **prompt 面纪律**：ids 面 C=1 的 tok/step（3.931）与 S119 T2（2.928）差 34%，
  是**首 token/短序列口径差**，不是接受长度变化（text 面同格 0.0%）；引用时必须
  写明 prompt 面，禁止跨面拼数（S119 判定 5）。

## 8. 执行偏差（与施工图 v2 的差异，全部如实记录）

| 项 | 施工图原文 | 实际 | 原因 |
|---|---|---|---|
| WP0 产物 | `memcpy_attribution.md` + `other_attribution.md` | 同左，另加 `attribute_rest.py`（分类器复现门）+ `wp0_numbers.py`（payload 算术） | 门要求"先复现 T1e"；且 payload 算术是 WP1 的前提 |
| WP-P | 三条路径按序尝试 | **只跑通第 1 条**（瞬态臂+私端口+新根），第 2/3 条未跑 | 第 1 条已满足门（≥8 annotated steps），按"得了就走"省窗口 |
| WP1 门 | "A/B step 差 + greedy md5 零分叉" | step 差照做；**md5 门改为 C=1/C=2 位级 + 噪声地板论证** | C=8 自身 6/24，原门不可判（§3） |
| WP1 采纳 | 采纳线 comm ≤8.5 | **只给建议不落默认值** | C=4 跨臂 3/8 需人工签收 |
| WP2 | 加 Li16/Li32 槽 | 加 **Li16 槽 + M=17..32 两次 16 行**（32 行需 64 KiB LDS = 上限） | LDS 上限；实测仍判负 |
| WP3 | "模型 ≥2 ms 就动内核" | 模型给 4.84（乐观），**零代码段数扫描只给 −1.27** → 不动内核 | 门未过 |
| WP4 | 4 项 env 独立回滚验证 | 两个旋钮都做了单臂对照（128/512、16/32），合并 arm 只跑一次 | 窗口受限；单臂对照已能分离各自效应 |
| 窗口 | 4–6 d | **实际 ~11 h（10:39–21:30）** | 冷启 220–346 s × 12 臂 |

## 9. 生产恢复核对

| 项 | 值 |
|---|---|
| unit | `z100-vllm-mtp2` active/enabled，MainPID 716945 |
| 端口/健康 | 8000 → 716945，`/health` 200 |
| `.so` | `.s117/arms/build_wp1`，md5 **e527b339b68d295823f21585f7749f3e** |
| 缓存根 | `/mnt/game/vllm-cache-g2` |
| 指纹 | `FP 47d946a83c9d2cad`（与 S119 一致） |
| env 残留 | `systemctl show-environment` 无 VLLM_*，drop-in 无本轮旋钮 |
| 本轮新增的未采纳产物 | `.s120/arms/build_mn32/`（臂，未替换）、`/mnt/game/vllm-cache-s120prof*`（profiler 臂缓存根，可删）、`runs/s120-p1-rest/traces/`（2.1 MB，入库存 rank0 一份） |

## 10. 下一轮建议（按实测收益排序，不按设计图排序）

1. **norm 融合**（预测 −4.89 ms/step，WP0 价格表里最大单项）：65 次 norm ×
   15.35 launch；实测 `gemma_rms_norm_gfx906` **已在 .so 里注册**，但生产
   `fused_add_rms_norm` 的 IR 优先级是 `native`，`_use_gfx906_kernel` 又因
   权重 dtype 被挡 → 一条 env/路由级改动即可验证。
2. **`MAX_KIB=512` 签收**（−4.70 ms/step，已实测）：只需补 C=4 跨臂 3/8 的
   人工判定。
3. **attention 段数 32**（−1.27 ms/step）：补接受长度复核即可采纳。
4. **去掉 `triton_matmul`**（预测 −1.00 ms/step，2 次/步 × 500 µs）：
   `VLLM_DCU_SMALLM_GEMM=rocblas` 即可 A/B，零代码。
5. **lm_head M=32 的 M-tiled GEMM**（潜在 −2.06 至 −3.04）：WP2 已证 GEMV 几何
   不行，需独立立项。
