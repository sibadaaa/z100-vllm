# 1Cat NVFP4 高吞吐路线对 Z100 TP4 的启示（只建模、只读调研）

日期：2026-11-20。对象：Qwen3.8-27B，Z100L×4、TP4，重点为 C=8 最大 decode 吞吐。

> 本轮没有改 `vllm/`、`csrc/` 或部署配置，没有启动服务、编译内核或运行新 GPU 实验。
> 复算：`.venv/bin/python runs/k-opt-20261120/onecat_model.py --json runs/k-opt-20261120/onecat_model.json`。
> 文中严格区分【公开自报实测】、【本地实测锚】、【旧模型复算】和【理论必要条件】。

## 0. 结论

1. **可以借鉴，但任务不应定义成“移植 NVFP4”。** 1Cat 的高吞吐来自
   **投机接受长度 + M=9…64 单遍权重复用 + grouped attention/GDN +
   集合通信融合 + compact head/采样 + 无主机同步图执行**的组合。
2. **FP8 W8A16 就应该先研究 M=16…64 权重复用，不必等 NVFP4。**
   1Cat v1.5.4 同机对照中，NVFP4 相对 W8A16-FP8 的 MTP4 吞吐优势，
   单路为 **15.21%**，C8 只剩 **2.33%**。它不是我们 C=8 缺口的主要解释。
3. 本轮复核发现旧 `kdyn/kopt` 把 per-position **生存概率又连乘了一次**。
   修正后，旧模型不再是“k=2、144.6 t/s”，而是 **k=3 略优于 k=2**。
   但 TP4 C=8 的 direct kernel、rest 和真实接受率仍未测，因此这些值只是模型情景，
   **不是生产实测，也不能用来宣布物理上限。**
4. **研究顺序应是：先校准 TP4 真实 M=16…40 成本，再做 FP8 单遍权重复用，
   同步拆 rest，最后重扫 k 和评估 NVFP4。** 只减权重字节或只压一个 kernel 都不够。
5. 500/1408/2000 t/s 应先换算成整轮预算。以修正后的 k=3 接受长度 3.293 为例，
   三者分别要求 **52.688/18.710/13.172 ms**。
   2000 即使 FP8 权重贴满 790 GB/s，也只给其余全部工作留下 **3.995 ms**；
   这是整链研究目标，不是调参承诺。

## 1. 先统一 1Cat 的数字口径

### 1.1 v1.5.4 发布矩阵：轮时实测，27B 吞吐按固定接受率折算

硬件为 4×V100-SXM2-32GB、NVLink、TP4；模型为 Qwen3.8-27B；
纯 decode 只统计所有请求都在 decode 的步。27B 合成表不是直接测得的业务 tok/s，
而是用实测每轮 ms 乘以固定产出：MTP4=3.8、DFlash2=5.9 token/请求/轮。

| 27B 路线 | 8K C1 | 8K C8 合计 | C8 每轮实测 |
|---|---:|---:|---:|
| NVFP4 + MTP4 | 281 t/s | 1264 t/s | 24.06 ms |
| NVFP4 + DFlash2 | 425 t/s | 1139 t/s | 41.4 ms |
| W8A16-FP8 + MTP4 | 未直接列 tok/s | 1235 t/s | 24.62 ms |
| W8A16-FP8 + DFlash2 | 未直接列 tok/s | 1044 t/s | 45.2 ms |

来源：[1Cat v1.5.4 release](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.4)。
真实数据集和 agent 表才是实测输出吞吐；不能把这些数与固定接受率折算混用。
例如 v1.5.4 中文写作实测为 MTP4 227、DFlash2 191 t/s；
历史 [PR #422](https://github.com/1CatAI/1Cat-vLLM/pull/422) 的特定 web prompt
则有 DFlash2 206.06 streaming decode t/s。**“单流约 200”有特定负载证据，但不是固定速率。**

### 1.2 PR #1524：更接近高并发实测的锚点

2048 输入、512 输出、T=0、all-live decode、真实 spec 计数：

- NVFP4+MTP4，**TP4 C8 = 1408.18 t/s，22.25 ms/轮**；
  反推为 **3.9165 token/请求/轮**（脚本实算）。
- W8A16-FP8+MTP4，TP4 C8 = **1334.55 t/s**。
- 另有 **2×TP2 组成 DP2 = 1620 t/s**；这是两个 TP2 引擎的合计，
  **不能写成 TP4 C8**。

来源：[PR #1524](https://github.com/1CatAI/1Cat-vLLM/pull/1524)。

截至本轮检索，未在同一 27B、同一 TP4 服务的公开资料中找到 C8≈2000 的对应证据。
因此本文把 **1408 当公开自报实测参考点，把 2000 当用户提出的目标情景**。
这些公开数据是项目作者/PR 自报，不是第三方独立复现的物理上限。

### 1.3 量化格式本身不是 C8 的主要解释

用 v1.5.4 的实测每轮 ms 做同口径换算（脚本输出）：

| 路线 | C1：NVFP4 相对 W8A16-FP8 | C8：NVFP4 相对 W8A16-FP8 |
|---|---:|---:|
| MTP4 | **+15.21%** | **+2.33%** |
| DFlash2 | **+17.99%** | **+9.18%** |

所以应学习 1Cat 的**整链执行结构**，而不是把 C8 差距归因为 4-bit 权重。
W8A16 在分布上还更接近 BF16（v1.5.4 报告 top-20 KLD 0.0210 vs 0.0485），
不能只凭小样本任务分说两种量化“输出一样”。

## 2. 对旧 TP4 模型的必要更正

### 2.1 per-position 已经是前缀/生存概率

[`vllm/v1/spec_decode/metrics.py`](../../vllm/v1/spec_decode/metrics.py) 的
`observe_draft()` 对一次 accepted length 的前 i 位分别计数，因此

```text
q_i = Pr(accepted_drafts > i)
E[token/round] = 1 + Σ_i q_i
```

旧模型把 `q_i` 当条件接受率，又计算 `Πq_i`，造成二次连乘。
原始 `bench-k2.json` 可直接验证：

```text
q0=0.9154929577, q1=0.8028169014
1+q0+q1 = 2.718309859 = 服务端 mean acceptance length
```

所以修正后的接受长度为：k=2 **2.718**、k=3 **3.293**、k=4 **3.979**（表值取整）。
k>4 的外推仍只是假设，不因公式修正而变成实测。

### 2.2 修正后的旧模型情景，不是 TP4 实测基线

仍沿用旧模型公式：

```text
M       = c × (1+k)
step    = W_rank / BW_kernel(M) + rest(M)
T_agg   = c × A(k) × 1000 / step_ms
```

同时修正 M=16/32 的 checkpoint-normalized 换算算术。
主列保留旧 `W_rank=29/4=7.25 GB` 以便与旧模型比较；
敏感列使用本轮只读测得的 checkpoint `du -sb = 30,890,053,596 bytes`，
并一致重算 M=16/32 的归一化 BW。

| C=8 情景 | k=2，M=24 | k=3，M=32 |
|---|---:|---:|
| 旧归一化：W=7.25 GB/rank | 144.28 t/s | **156.45 t/s** |
| checkpoint 归一化敏感性：W=7.7225 GB/rank | 138.51 t/s | **150.51 t/s** |
| 旧 rest 情景 | 53.18 ms | 64.94 ms |
| 结论 | — | **k=3 略优，但不是实测结论** |

证据限制必须一起保留：

- 790 GB/s 是本地单卡流式读屋顶，不是 tiled kernel 实测。
- M=1…8 BW 来自 TP2 微测；M=16/32 来自 TP2 无 MTP service ITL 再减假定 rest，
  M=24 是插值；它们都不是 TP4 direct kernel。
- 上述 tiled BW 是 checkpoint-normalized effective BW，不等于物理 HBM 利用率。
- `rest=17.9+1.47M` 来自旧 TP4 两点拟合，M=24/32/40 均为外推；
  既有文档自己也说明旧栈锚不可直接用于现栈。
- TP4 C=8 的接受率、真实逐步权重字节和 rest 仍待直接测量。

> **S119 更新（2026-11-23，TP4 生产形状直接实测）**：上面这张表的口径已被
> `runs/s119-m0/CALIBRATION.md` 取代——`k=2/M=24` 的 TP4 实测腿是
> **172.78 ms**（35.2 GB/s），`k=3/M=32` 的 trace 腿是 **104.05 ms**
> （58.4 GB/s，微测腿 174.81 ms 因为 call 表多记 1.54× 而不可用），
> rest 实测 42.39/44.91 ms。按 S119 口径重算的 C=8 情景是
> **k=2/M=24: 101.1 t/s**、**k=3/M=32: 176.8 t/s**（`onecat_model.py` 的
> "S119 TP4" 行），两者都低于上表——**上表的 t/s 是旧 7.25 GB + 两点 rest
> 外推的口径，不能再当 TP4 现状**。k=3 仍优于 k=2，但差距从 8% 扩大到 75%，
> 因为 M=24 没有快路。

因此，本轮**撤回“实测 k=2/144.6”以及“已证明 500 物理不可达”两类表述**。
旧 [`KDYN-RESULT.md`](KDYN-RESULT.md) 和 [`CEILING-500.md`](CEILING-500.md)
只保留作历史假设来源，不再作为当前裁决依据。

## 3. 目标吞吐首先换算成整轮预算

| 目标聚合 | k=2，A=2.718 | k=3，A=3.293 | TP2实测接受率 k=4，A=3.979 | 1Cat MTP4，A=3.8 | 1Cat DFlash2，A=5.9 |
|---:|---:|---:|---:|---:|---:|
| 500 t/s | 43.488 ms | 52.688 ms | 63.664 ms | 60.800 ms | 94.400 ms |
| 1264 t/s | 17.203 ms | 20.842 ms | 25.184 ms | 24.051 ms | 37.342 ms |
| 1408 t/s | 15.443 ms | 18.710 ms | 22.608 ms | 21.591 ms | 33.523 ms |
| 2000 t/s | 10.872 ms | 13.172 ms | 15.916 ms | 15.200 ms | 23.600 ms |

对应 verify M 分别为：k=2→24，k=3→32，k=4→40，DFlash2 k=7→64。
**提高接受长度能放宽轮时预算，但会把 M 推入当前未验证的内核域。**

## 4. 单杠杆为什么都不够

以下采用修正后旧模型中较好的 k=3、M=32 情景；除显式写 rest=5 ms 外，
rest=64.94 ms。NVFP4 使用比例估算 **4.0781 GB/rank**
（E2M1+每 16 元素一个 E4M3 scale，把旧 7.25 GB 等比缩小；
不是 checkpoint 或内核实测）。理想 27B 全量化下界为 3.7969 GB/rank。

| 情景 | 聚合模型值 | 解释 |
|---|---:|---|
| 当前旧模型情景 | 156.45 t/s | 仅作比较基线 |
| 只减少为 NVFP4 字节，有效 BW 不变 | 213.96 t/s | 字节减少无法消除低效内核和 rest |
| 只把 FP8 权重腿贴到 790 GB/s | 355.44 t/s | rest 不动，仍远低于高目标 |
| NVFP4 权重腿也贴到 790 GB/s | 375.79 t/s | 量化不是全部杠杆 |
| 只把 rest 压到 5 ms，权重腿不变 | 242.93 t/s | 103 ms 权重腿仍主导 |
| FP8 权重贴 790 + rest=5 ms | 1858.19 t/s | 极端理想联合情景，不是预测 |
| NVFP4 权重贴 790 + rest=5 ms | 2592.36 t/s | 所有假设同时成立才越过 2000 |

若换用 TP2 实测接受率 k=4，在同一“790+rest=5”理想情景下，FP8 也可得到 2245 t/s；
这仍只是代数敏感性，不表示 M=40 内核、接受率或 rest 已可实现。
**真正结论是：权重腿、rest 和接受长度必须联合设计。**

## 5. 单流 200 与 C8=2000 的必要条件

### 5.1 单流 200 t/s

按 TP2 k=4 实测接受长度，200 t/s 要求整轮 **≤19.895 ms**；
按 1Cat MTP4 的 3.8 产出，要求 **≤19.0 ms**。
当前旧模型 c=1 k=4 为 43.558 ms / 91.35 t/s，且 M=5 数据本身也是外推。
因此单流 200 也不能仅靠更换权重格式解释。

### 5.2 C8=2000：HBM 已经贴顶后还剩多少 rest 预算

下表先假设权重能贴满本地实测 790 GB/s，再用目标整轮预算减去权重项。
rest 包含 attention、GDN、AR、lm_head、采样、draft、调度等全部非权重项。

| 每轮产出口径 | FP8：允许 rest | NVFP4：允许 rest |
|---|---:|---:|
| k=2，A=2.718 | 1.695 ms | 5.710 ms |
| k=3，A=3.293 | 3.995 ms | 8.010 ms |
| TP2实测接受率 k=4，A=3.979 | 6.739 ms | 10.754 ms |
| 1Cat MTP4，A=3.8 | 6.023 ms | 10.038 ms |
| 1Cat DFlash2，A=5.9 | 14.423 ms | 18.438 ms |

这些是**必要条件而非可达预测**，尚未计入大 M 下的计算效率、LDS/VGPR、
通信拓扑和接受率下降。当前 rest 外推在 M=24/32/40/64 上也没有实测资格。

> **S119 更新（2026-11-23）**：rest 已有四点实测（M=4/8/16/32 =
> 14.46/19.75/39.87/44.91 ms），**M=32 的实测 rest 44.91 ms 是上表所有
> "允许 rest" 值的 3–26 倍**（FP8 列最高 6.7 ms）。也就是说：**在 2000 t/s
> 的必要条件里，即使权重腿贴满 790 GB/s，现役 rest 也超预算一个量级**——
> 这一条从"外推推测"升级为"实测否证"。同理，M=40 的实测腿 233.27 ms
> （26.1 GB/s）已经超过 2000 目标整步预算 15.20 ms 的 15 倍，**k=4/C=8
> 不需要再等地基外的优化，现内核结构下已判死**。

## 6. 1Cat 真正值得迁移的机制

### P0：先做 FP8 的 M=16…64 单遍权重复用

1Cat 的两条直接证据：

- [PR #1157](https://github.com/1CatAI/1Cat-vLLM/pull/1157)：
  QPN8 M=17…32 从 4 个 8-row chunk 改为单遍权重读；其文档也记录，
  单遍后仍只到其单遍理论地板的约 45%，并非所有问题自动消失。
- [PR #1518](https://github.com/1CatAI/1Cat-vLLM/pull/1518)：
  NVFP4 QPN2 paired-64、Split=16、512 threads/CTA、zero-spill，覆盖 M=9…64；
  64 层 target projection 在 M=20 从 11.60→8.47 ms，M=40 从 17.25→14.11 ms。

对 gfx906 可迁移的是**结构**：真实 `(M,N,K)` 特化、一份 W load/dequant 供多行复用、
激活广播、gated SiLU 融合、固定 split/归约顺序、受限 scratch 和精确 fallback。
**不能移植的是 SM70 HMMA/MMA kernel 本体。** 本地源码明确 gfx906 无 MFMA/WMMA；
现有 W8A16I 也只有 M≤8，且服务 dispatch 还有 guard 问题，不能靠调 env 变成 M=40 路线。

### P1：把 rest 当作同等主项目，而不是“其他开销”

1Cat [PR #1472](https://github.com/1CatAI/1Cat-vLLM/pull/1472)、#1518、#1524 的组合包括：

- 1-stage P2P collective、`reduce_scatter + GemmaRMSNorm + all_gather` 融合，
  覆盖 1…64 行；我们需按 PCIe 小消息延迟重新建模，不能照搬 NVLink 结论。
- grouped attention 跨请求共享行块、V read 与 QK 重叠、GDN batch/状态回放；
  重点是消除按请求碎片化和同步，不只是提高某个 attention kernel 的带宽。
- bounded/compact target head、top-64 采样、TP Top-K 合并和全图执行，
  避免全词表 FP32 物化与 `.cpu()`/`.item()` 主机同步。
- prefill/decode 分离属于端到端稳定性与 TTFT/尾延迟优化；
  **不应把它计成纯 decode C8 峰值收益。**

在 TP4 现栈没有 M=8/16/24/32/40 的 rest 分解前，无法科学地给这些子项排收益顺序。

### P2：MTP 高 k 应在大 M 内核成立后重扫，DFlash2 是独立算法项目

当前降低 k 是躲避大 M 内核悬崖的工程结果，不代表更高 k 永远没有价值。
M=40 权重复用、集合通信和采样链修好后，应按真实负载重扫 k=2/3/4 和动态 k。

不能直接套用 1Cat 的 70% 接受率：其真实数据集也随内容显著变化。
DFlash2 的 5.9 产出确实能放宽 2000 的步时预算，但本仓历史 S34 已证伪当时的
独立草稿路线；重新引入 DFlash2 应作为草稿模型、接受率、质量和显存共同立项，
**不是移植几个 kernel 就能获得的红利**。

### P3：NVFP4 放在执行结构验证之后

NVFP4 的研究价值是降低权重字节和显存，为单流与 rest 留出空间；
但 gfx906 既有 INT4 解包负结果仍在，且 1Cat 自己的 W8A16 C8 对照已证明
FP4 不是高并发的主要来源。建议顺序：

1. FP8 W8A16 证明 M=16…40 单遍复用与数值/服务收益；
2. 同步做 NVFP4 checkpoint、scale 布局和真实分片字节审计；
3. 只有原型在真实 M/N/K 上同时通过有效带宽、数值和质量门，才进入服务比较。

## 7. 建议的研究里程碑与证伪顺序

| 阶段 | 要回答的问题 | 出口/停止条件 |
|---|---|---|
| M0：校准 TP4 | 现栈 `t_weight(M)` 与 `rest(M)` 到底是多少？ | M=8/16/24/32/40，direct kernel、真实字节与 service 分开；不再用两点外推代替 |
| M1：FP8 权重复用 | 能否消除 M≥16 的约 70–85 GB/s tiled 情景？ | 真实 shape 微测 → 数值 → 服务；失败则不先上 NVFP4 |
| M2：rest 拆解 | AR、attention/GDN、head/采样、host 各多少 ms？ | 按绝对毫秒排序，不预设通信或带宽就是主因 |
| M3：500 研究门 | k=2/3 能否分别进入 43.488/52.688 ms 整轮？ | 只约束权重+rest 总和；任意预算拆分须标明是设计选择 |
| M4：k 重扫 | M=40 可用后，k=4 的真实接受率和净收益如何？ | 真实任务 accept + TPOT + 聚合共同决定，不用固定 70% 替代 |
| M5：1408/2000 研究 | 是否能进入 13–24 ms 整轮域？ | 逐项对照第 5 节必要条件；达不到就缩小目标，不改称实测 |

每一步仍须遵循：真实 shape 微测 → 数值对照 → 服务 smoke → 同口径端到端。
本轮只给出模型和调研，不声称这些里程碑已经通过。

## 8. 复算与来源

本地模型与原始证据：

- [`onecat_model.py`](onecat_model.py)：修正后的接受率、目标轮时、rest 预算和量化对照。
- [`onecat_model.json`](onecat_model.json)：本次脚本真实输出。
- [`kdyn.py`](kdyn.py)、[`KDYN-RESULT.md`](KDYN-RESULT.md)：旧模型及常量来源；其结论已被本文更正。
- [`CEILING-500.md`](CEILING-500.md)：旧 500 情景；不再作为“物理不可达”的证据。
- [`../../vllm/v1/spec_decode/metrics.py`](../../vllm/v1/spec_decode/metrics.py) 与
  [`../k-sweep-20261117/bench-k2.json`](../k-sweep-20261117/bench-k2.json)：生存概率口径证据。

外部资料：

- [1Cat v1.5.4 release](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.4)
- [PR #1518：MTP decode、M=9…64、compact sampling、collective](https://github.com/1CatAI/1Cat-vLLM/pull/1518)
- [PR #1524：TP2/TP4、FP8/W8A16、all-live 1408 锚点](https://github.com/1CatAI/1Cat-vLLM/pull/1524)
- [PR #1472：MTP/GDN/grouped attention/集合通信共享](https://github.com/1CatAI/1Cat-vLLM/pull/1472)
- [PR #1157：FP8 M=17…32 单遍权重读](https://github.com/1CatAI/1Cat-vLLM/pull/1157)
- [PR #422：历史单流 206.06 t/s 证据](https://github.com/1CatAI/1Cat-vLLM/pull/422)
