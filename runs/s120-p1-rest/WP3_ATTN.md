# S120 WP3：attention verify 3D 分桶——解析模型 + 零代码证伪

> 模型：[`wp3_attn_model.py`](wp3_attn_model.py) → [`wp3_attn_model.txt`](wp3_attn_model.txt)
> （常量从 `vllm/v1/attention/ops/triton_unified_attention.py` 源码读取，不手填）。
> 实测：`seg32_c8.json`、`seg8_c8.json`（驱动脚本 [`wp3_seg.sh`](wp3_seg.sh)），
> 基准臂 [`ar_kib512_c8.json`](ar_kib512_c8.json)；日志摘录 [`logs/wp3_seg.excerpt.log`](logs/wp3_seg.excerpt.log)。

## 0. 结论

**不动内核。** 模型支持"分桶能减少 KV 扫描量"，但**零代码的段数扫描只拿到
−1.27 ms/step（−0.89%）**，是模型乐观值（4.84）的 1/4，也没过施工图的 2 ms 门。
段数 32 记为**候选**（下一步只需接受长度复核，不需要改内核）。

## 1. 生产实际跑的网格（模型 §1）

C=8 / k=3 → 32 个 query 行；TP4 每 rank `q_heads=6`、`kv_heads=1`、GQA=6、
head_dim=256；`_decode_block_m` 给 **BLOCK_M=8**（6 行有效 + 2 行 padding）、
**BLOCK_Q=1**（一个 block 只覆盖一个 token）。

```
grid = (40, 1, 16) = 640 CTA        # (q_blocks, kv_heads, segments)
  ideal q-blocks 32，gap blocks 8（+20%）
  行 padding 浪费 25%（8 行里 6 行有用）
  10.7 CTA/CU
KV 流量 = 41.94 MB/launch vs 理论所需 8.39 MB = 5.00×
  其中 4.00× 来自"4 个 verify token 各扫一遍同一窗口"
  gap block 1.25×，segment 尾巴 1.00×
KV 地板 53 µs vs 实测 459 µs  →  NOT bandwidth-bound
```

**判读**：这个 kernel 的代价是"**每 CTA 扫 128 个 KV token**"（128 tokens × 512 B
= 64 KiB/CTA），不是"总字节量"。这也解释了为什么 S116 的"segments 在 4 以上就饱和"
是 prefill 结论——decode/verify 的段数是 **tokens/CTA 的分母**，方向相反。

## 2. 分桶（token 合并）模型

`BLOCK_M` 必须是 GQA（6）的倍数，所以合并 t 个 token 需要
`BLOCK_M = next_pow2(6t)`、`BLOCK_Q = BLOCK_M // 6`：

| tokens/block | BLOCK_M | BLOCK_Q | q-blocks | CTA | waves | KV 冗余 | tok/CTA | 模型 us/launch | 16 层收益 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **1（现状）** | 8 | 1 | 40 | 640 | 11 | **5.00×** | 128 | **459** | — |
| 2 | 16 | 2 | 24 | 768 | 13 | 3.00× | 64 | 271 | −3.00 ms |
| 4 | 32 | 5 | 14 | 896 | 15 | 1.75× | 32 | 156 | −4.84 ms |

（`us/launch = waves × tok/CTA × 实测每-token 斜率 326 ns`；斜率由今天的
459 µs / 11 waves / 128 tokens 标定。这是**乐观上界**：它假设换 BLOCK_M
不改变每次访存的效率。）

## 3. 零代码证伪：段数扫描

模型说"代价 ∝ tokens/CTA"，而 `VLLM_GFX906_ATTN_DECODE_SEGMENTS` 直接就是
tokens/CTA 的分母——不需要碰内核就能验这个假设（段数 16→32 使 tok/CTA 128→64）。
同一缓存根、同一形状、C=8、2 reps：

| 段数 | tok/CTA | C=8 step（2 reps） | vs 16 |
|--:|--:|---|--:|
| 8 | 256 | 144.64 | +0.36 |
| **16（生产默认）** | 128 | **144.28** | — |
| **32** | 64 | **143.02** | **−1.27** |

- **方向对**：减少 tok/CTA 确实变快（+0.36 / 0 / −1.27 单调）。
- **幅度不对**：模型说 128→64 应给 −3.0 量级，实测只有 −1.27。原因是段数翻倍
  **同时**把 grid 从 640 提到 1280 CTA（waves 11→22），多出来的 reduce 与调度
  吃掉了大部分收益。合并 token（BLOCK_M↑）不会付这份代价，所以模型的
  4.84 仍可能成立——但那是**改内核**的事，不是本轮。
- 段数 32 的收益 **−1.27 ms/step** 是真实的、零风险（纯 env），且与 WP1 的
  −4.70 **可叠加**（合并臂实测 143.00 = 148.96 − 4.70 − 1.26；1.26 是均值口径、1.27 是中位口径，同一测量的两种汇总）。

## 4. 接受长度（未做，下一轮的门）

段数改变的是 split-KV 的归约分组，**属数值序敏感项**。本轮的段数扫描只测了
step 与 tok/step（C=8 的 tok/step 3.581 vs 3.502，在 C=8 的噪声地板内），
**没有**做 C=1/2 位级对照。采纳前的门：

1. C=1/C=2 逐流 md5 与生产（段数 16）一致（这两个并发度位级可复现，见
   [`WP1_AR.md`](WP1_AR.md) §3）；
2. text 面接受长度 4/4 格与 S119 T2 差 ≤1%（S120 合并臂已测 4/4 格 ≤1.7%，
   但那是 512+32 合并臂，需在只改段数时复测）。

## 5. 为什么"分桶重排"仍是下一轮的第一候选

- 模型给出 **−4.84 ms/step** 的上界，是除 norm 融合（−4.89）之外最大的单项；
- 它**不与** WP1/norm 融合冲突（改的是 attention 内部）；
- 代价是改 `triton_unified_attention.py` 的 grid 构造 + `BLOCK_M/BLOCK_Q` 语义，
  属"有风险项"，需要 WP-P 的 trace 配方做 kernel 级验证（本轮已具备）。

但按施工图"模型 ≥2 ms 才动内核"，本轮**不动**——模型是乐观值，段数实验表明
乐观值会打折 4 倍；下一轮应先在**微测**里证 BLOCK_M=32 的单 launch 时间，
再决定是否动生产代码。
