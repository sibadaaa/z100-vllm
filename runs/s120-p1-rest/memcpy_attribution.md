# S120 WP0：`memcpy` 与 `other` 两桶的逐 kernel 归因（成败门）

> 数据源：`/mnt/game/s30c-prof/conc8ms32_rank0.1795348276950648590.pt.trace.json.gz`
> （与 `runs/conc-tp4-20261122/` 里的副本逐字节相同，md5 `64755e62…`）。
> 复算入口：`.venv/bin/python runs/s120-p1-rest/attribute_rest.py`
> → 输出存档 [`attribution.txt`](attribution.txt) / [`attribution.json`](attribution.json)。
> 面额算术：`.venv/bin/python runs/s120-p1-rest/wp0_numbers.py` → [`wp0_numbers.txt`](wp0_numbers.txt)。

## 0. 门判读

| 门（BUILD-PLAN §v2 WP0） | 结果 |
|---|---|
| 先复现 S119 T1e 分类（不得跨分类器拼数） | **PASS**：七个桶全部 ≤0.005 ms 偏差（`attribute_rest.py` stage 1） |
| 两桶合计 ≥80% 归因到具体 kernel/路径 | **PASS**：97.8%（stage 3；未归因 0.34 ms = 2.2%） |
| ≤24.7 ms 目标是否可保留 | **否**——见 §5，目标必须改写（本文件即为此改写提供依据） |

一句话：**`memcpy` 这 4.99 ms 里一个字节的拷贝都没有**，它是 65 次 RMSNorm 的
998 个 elementwise launch；**`other` 的 10.20 ms 里 4.56 ms 是 verify 的 lm_head
（rocBLAS）**。真正属于"结构性开销"（graph staging / KV 写）的只有 0.63 ms/step
的 DtoD（且不计入任何桶）。

## 1. `memcpy` 桶 = 4.99 ms/step：**全部是 RMSNorm 的分解数学**

S119 分类器把 `elementwise` / `cpy` / `Memset` 归到 `memcpy` 桶。trace 里这一桶
按 kernel 家族摊开后只有一类东西：

| 家族 | ms/step | launches/step | us/launch | 实际身份 |
|---|--:|--:|--:|---|
| `float16_to_float_copy` | 1.011 | 196 | 5.2 | `x.float()` 上转 |
| `direct_copy`（half） | 0.955 | 152 | 6.3 | `.to(half)` 下转 / contiguous |
| `MeanOps` reduce | 0.832 | 65 | 12.8 | `pow(2).mean(-1)` 的归约 |
| `MulFunctor`（float） | 0.681 | 130 | 5.2 | `x * rrms` 与 `* w` |
| `float16_copy` | 0.640 | 130 | 4.9 | 下转 |
| `CUDAFunctorOnSelf_add`（float） | 0.639 | 130 | 4.9 | 残差 `+` |
| `CUDAFunctor_add`（float, 3 输入） | 0.324 | 65 | 5.0 | `+ eps` |
| `pow_tensor_scalar` | 0.322 | 65 | 5.0 | `pow(2)` |
| `rsqrt_kernel` | 0.320 | 65 | 4.9 | `rsqrt` |
| **合计** | **5.72（含 0.83 落在 `comm` 桶里的 mean）** | **998** | | |

**计数闭合**：`pow` / `rsqrt` / `add(eps)` / `mean` 各 65 次/步 = `64 层 + 最终 norm`，
与 `text_config.num_hidden_layers=64` 精确一致。每个 norm 折合 **15.35 个
elementwise/归约 launch**（`vllm/ir/ops/layernorm.py::fused_add_rms_norm` 的
native 分解，加上 GDN/MTP 的 gated norm 再分解一次），65 个 norm × 15.35 =
998 次/步，与 trace 逐条吻合（`per norm` 列即各项除以 65）。

**为什么 88 µs/norm**：32 行 × 5120 隐藏维 = 1.31 MB 的读写总量，HBM 只要
**1.66 µs**（789 GB/s）——实测 88.1 µs 是它的 **53 倍**。这 88 µs 全是 launch
延迟（~5 µs × 15.35）。所以这一项的性质是"launch 数"，不是"带宽"：
**唯一解法是融合**，与 DESIGN §2.5"随融合顺带"一致，单纯削减字节量不会动它。

## 2. `other` 桶 = 10.20 ms/step：一半是 lm_head，一半是 GDN/注意力的 pointwise

| 物理路径 | ms/step | 占两桶 | 说明 |
|---|--:|--:|---|
| `lm_head` verify，M=32，rocBLAS `Cijk_…MT128x128x16` | **4.558** | 30.0% | 1 次/步，grid 124160，139.5 GB/s |
| `lm_head` draft，M=16，rocBLAS `MT16x16x32` + `Cijk_H_PostGSU` | 0.737 + 0.266 | 6.6% | 48 次/步（16 层 full-attn × 3 draft） |
| `lm_head` 其它 rocBLAS（`MT128x64x16`） | 0.182 | 1.2% | 1 次/步 |
| triton pointwise（GDN 融合点乘/silu/slice） | 2.464 | 16.2% | 8 个不同 `triton_poi_fused_*`，各 ~48/步 |
| `triton_matmul_kernel` | 1.001 | 6.6% | 2 次/步 × 500 µs（`layers/utils.py` 的 M≤16 兜底） |
| `_penalties_kernel` | 0.143 | 0.9% | 采样惩罚 |
| `_reshape_cache_per_token_head` | 0.097 | 0.6% | KV 视图重排（不是拷贝） |
| `precopy/postprocess_mamba_align` | 0.051 + 0.050 | 0.7% | mamba 对齐 |
| 其余 50 个 kernel（每步 ≤0.02） | ~0.6 | 4% | sampler / draft 预处理 |
| **合计** | **10.20** | | |

`triton_red_fused__to_copy_add_fused_add_rms_norm_4`（0.259，48/步）是**已经融合好的**
add+rms_norm（linear-attn 层的那个），对照 §1 的分解路径正好说明融合的收益方向：
同样一次 norm，融合版 5.4 µs，分解版 75 µs。

## 3. 真正的 memcpy（不在任何桶里）

S119 分类器只数 `cat=="kernel"`，`gpu_memcpy`/`gpu_memset` 事件根本没进桶。
它们单独统计是：

| 类别 | ms/step | n/step | B/step | 有效带宽 |
|---|--:|--:|--:|--:|
| DtoD | 0.630 | 132 | 656,076 | 1.04 GB/s |
| HtoD | 0.057 | 6 | 240 | — |
| DtoH | 0.007 | 2 | 288 | — |
| memset | 0.015 | 3 | 0 | — |

656 KB/步的 DtoD 全是小张量（Graph 输入 staging / draft token 搬运），总量
0.63 ms/step。**DESIGN §2.4 给 memcpy 的 ≤2.0 ms 目标是针对一个不存在的桶**：
该桶已经是 4.99 ms 的 norm 数学，而真 memcpy 只有 0.63 ms，已在目标之下。

## 4. `comm` 桶也有一半不是通信（对 WP1 的门很关键）

S119 分类器先判 `reduce` 再判 `elementwise`，于是 `MeanOps` 归约与采样器 `argmax`
落进了 `comm`：

| 项 | ms/step | 能否被 AR 旋钮影响 |
|---|--:|---|
| NCCL `ncclDevKernel_Generic_4` | 11.117（137 次/步，81 µs/次） | ✅ |
| NCCL `AllGather_Ring_i8` | 0.480（1 次/步） | ✅ |
| `cross_device_reduce_push`（custom AR） | 0.115 + 0.064 | ✅ |
| NCCL `AllReduce_Ring_f16` | 0.082 | ✅ |
| `reduce_segments`（attention 3D 的分段归约） | 1.067（19 次/步） | ❌ 属 WP3 |
| norm `MeanOps` | 0.832 | ❌ 属 norm 融合 |
| 采样器 `argmax` | 0.110 | ❌ |
| **comm 合计** | **13.87** | AR 面 **11.97**，非通信 **1.90** |

**WP1 的 8.5 目标只能记在 11.97 上**，不能把 13.87 当分母。

## 5. 目标改写（本 WP 的交付结论）

按物理路径重排后的 rest（`wp0_numbers.txt`）：

```
 4.57  lm_head draft M=8 GEMV            keep       11.97  AR/RCCL                 WP1
 4.56  lm_head verify M=32 rocBLAS       WP2         9.78  attn 3D + reduce_segments WP3
 1.19  lm_head draft M=16 rocBLAS 等     open        4.89  decomposed norm         融合
 2.46  triton pointwise (GDN 融合)       keep        2.66  gdn mtp update + conv1d  keep
 1.34  gdn in_proj_ba (记在 gemv)        keep        1.00  triton_matmul            open
 0.83  norm mean + argmax (记在 comm)    open        0.27  sampler/penalties/cache  open
 0.34  unattributed                      open        0.06  mamba align              open
 ---
 45.91 ms/step（T1e 46.33 = 分类器桶和；差 0.42 = stage-3 的窗口归属）
```

**为什么 24.7 仍可达**：四项设计目标合计 −13.40（AR −3.47、lm_head −2.06、
norm −4.59、attn −3.28），到 24.7 还差 **−7.81**。这 7.81 不在原表里，
必须来自本文件新列入的 open 项：`triton_matmul` 1.00 + `triton pointwise`
2.46（若并入 GDN 主核）+ lm_head draft 的 rocBLAS 残差 1.19 + 采样/缓存 0.27
+ argmax/mean 0.83 + 未归因 0.34 ≈ 6.1，仍缺约 1.7。

**因此 §5 的结论是（按 BUILD-PLAN "允许的交付：把 24.7 改成归因支持的值"）**：

- **WS120-A（保守，全部为已测量或已实现路径的合成）：28.5–30 ms** ← 建议作为门；
- 24.7 只有在大幅改动（norm 全融合 + pointwise 并入 GDN 主核 + triton_matmul 消除）
  同时成立时才可达，**不应当作合并门**；
- AR 面的 8.5 也偏乐观：137 次 AR × 81 µs 是 RCCL 的价格，custom push 实测
  29 µs/次 → 若全部改走 push 是 4.0 ms，这才是 AR 面的真实下界（见 §6）。

## 6. 对 WP1 的预先判读（本 WP 的主要可用产出）

`wp0_numbers.py` 算的 payload：

| pass | M | AR payload | vs `MAX_KIB=128`（131,072 B） |
|---|--:|--:|---|
| draft | 8 | 81,920 B = 80 KiB | **放行**（custom AR） |
| verify | 32 | 327,680 B = 320 KiB | **拒绝 → RCCL** |

- 门的上界是 **M ≤ 12**（131072 / (5120×2)），C=8 的 verify（M=32）**永远**过不了
  128 KiB 门；`push` 的分块上限是 `max_size/world_size = 2 MiB`，320 KiB 完全放得下。
- 也就是说：**把 `MAX_KIB` 提到 512 就能让 verify 的 320 KiB 走 custom push**，
  并且同一张门也是 `custom_all_reduce_fused`（AR+RMSNorm 融合尾声）的入口——
  现在 trace 里每步只有 2 次 `cross_device_reduce_push_fused`，就是这张门挡的。
- 价格：NCCL 81 µs/次 vs push 29 µs/次（同一 trace 实测）。137 次/步若全部
  走 push，AR 面从 11.97 降到 ~4.0 ms/step；即使只把 verify 那一半挪过去，
  也值 ~4 ms/step。

这正是 WP1 要测的东西，也是 `runs/s120-p1-rest/wp1_ar.sh` 的假设。
