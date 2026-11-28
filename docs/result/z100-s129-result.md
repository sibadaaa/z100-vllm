<!-- Generated summary of runs/s129-row-premium/RESULT.md; the run dir is the
     primary record (runs/ is .gitignored). Numbers recomputed by that dir's
     scripts (summary.py / report_*.py / verdict_s129.py / project_l3.py). -->

# S129 交付：多行 prefill 合步的 per-token 溢价 —— **机制成立，L2 修复判负**

日期：2026-11-27。设计图 [`DESIGN.md`](../design/z100/s129-prefill-row-premium/DESIGN.md)、
施工图 [`BUILD-PLAN.md`](../design/z100/s129-prefill-row-premium/BUILD-PLAN.md)；
完整台账 `runs/s129-row-premium/RESULT.md`（全部 JSON/日志/trace 与复算脚本）。

## 0. 一页结论

| WP | 结果 | 关键数字 |
|---|---|---|
| 停生产 / 恢复 | 完成 | 生产 `active`、health 200、`.so` 仍 `e527b339`、指纹 `295c27503a2a4252`、**零配置改动** |
| WP0 前置 | 完成 | 3D 门 / HIP inner 门 / 段缓冲 / GDN 成本全部贴行号复核 |
| WP1 判别矩阵 | 完成 | 7 格 × 3 reps × 双遍（3D / 强制 2D） |
| **WP2 归因** | **完成** | 溢价 **100% 在 attention 桶**；单行 HIP inner **26.6k** vs 多行 Triton **94–100k** ns/千对 qk（**3.5–3.8×**） |
| WP3 L2 / L1 | **判负** | L2 生产形状 **+7.0%**（31.32 → 33.51 s）；L1 segments 8 无收益 |
| WP4 生产形状 A/B | 完成 | 3D 31.32 s / 2D 33.51 s（C=4×8k，3 reps） |
| WP5 采纳 | 未执行 | 无项过门 |

**一句话**：S128 说的「多行合步溢价」是真的，但它**不是行数的函数**——是「这一步有没有
被 3D 门接走」的函数。被接走的多行步用不上 int8-KV **HIP inner**
（该内核门是 `num_seqs == 1`），落到 Triton split-KV，**同一份因果注意力要付 3.5–3.8 倍**。
于是「让多行回落 2D」的 L2 反而更慢（2D 也没有 HIP inner），**L2 判负**；唯一出口是
把 HIP inner 做成行感知（L3，重建 `.so`），投影 admission 34.95 → **25.1–31.7 s**
（G2 ≤29.9 s 边缘）。

## 1. 判别矩阵（同请求流，只差 `VLLM_GFX906_ATTN_PREFILL_3D_MIN_CTX`）

| 格 | 行内 L | 3D tok/s | 2D tok/s | 2D/3D | 进 3D 门？ |
|---|--:|--:|--:|--:|:--:|
| 1 × 8160 | 8160 | **1281.3** | 817.6 | 0.638 | 是 |
| 1 × 16320 | 16320 | 1185.9 | 608.9 | 0.513 | 是 |
| 2 × 8160 | 8160 | 945.1 | 876.1 | 0.927 | 是 |
| 4 × 8160 | 8160 | 801.9 | 734.1 | 0.915 | 是 |
| 2 × 16320 | 16320 | **693.9** | 628.8 | 0.906 | 是 |
| 4 × 3264 | 3264 | 1092.6 | **1136.8** | 1.040 | 否 |
| 8 × 4032 | 4032 | 1090.5 | **1106.9** | 1.015 | 否 |

门火（L≥4096）中位 **0.906**，门静（L<4096）**1.028**（= 同路径噪声）。
**设计图 §3 的「2D 更快」是选择效应**：那些格子本来就没进 3D。

## 2. 归因（生产 C=4×8k admission 波，torch profiler）

| step | 墙钟 ms | attention ms | 占比 |
|---|--:|--:|--:|
| 2 × 8160 | 7221 | 2156 | 29.9% |
| 3 × 8176 | 8315 | 3178 | 38.2% |
| 4 × 8192 | 8373 | 3195 | 38.2% |
| 3 × 6560 | 7278 | 3065 | 42.1% |

其余桶**每 token 恒定**（行数 1→8 全程持平）：gdn 19–22、gemm 373–387、comm 75–94、
memcpy 37–44 µs/tok → **H3（GDN）/H4（host）被否**。

## 3. 判负与出口

- **L2（多行回落 2D）判负**：生产 mean-TTFT 31.32 → 33.51 s（**+2.19 s，+7.0%**），
  逐 step 全慢 288–573 ms；2×16320 也慢 9.4%。
- **L1（segments 4→8）判负**：四格 −4.0% … +1.4%，方向与机理一致（改不了「没 HIP inner」）。
- **L3 出口**：`attnd_inner_kvint8` 只按第 0 行取 `q_len`（[:114](../csrc/rocm/attnd_inner_kvint8.hip#L114)）、
  grid 也只按单行算（[:477](../csrc/rocm/attnd_inner_kvint8.hip#L477)），要重建 `.so`。
  投影（只用实测 step）：生产 admission 34.95 → **25.1–31.7 s（1033–1307 tok/s）**，
  **G2 边缘**；单步 2×14688 可省 14.5 s（该步 38.3%）。

## 4. 口径沉淀（下一轮必须遵守）

1. **「2D vs 3D」不能按形状标签比**，必须按**该步行内 `max_seqlen_k` 是否过门**分组，
   否则会重犯设计图 §3 的选择效应；
2. **`1×8160` 实际是 6528+1616+16 三步**（1632 块对齐 + MTP lookahead 尾块），
   「单行步」的 per-token 价必须按步算，不能按请求算；
3. 服务级 per-token 价要用**引擎侧逐 step 日志的和**（`adm_rate`），客户端 TTFT
   会带上调度器切步差异（同一格 3D 差 1.6 s、2D 差 0.07 s 就是这来源）；
4. 多行价的实测区间是 **100.3k–250.9k ns/千对**（随行内 L 变），单行 HIP 价
   **26.5k–26.7k**（对 L 不敏感）——L3 的收益投影只能用实测 step，不许外插。
