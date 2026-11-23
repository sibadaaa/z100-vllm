# S120 WP0：`other` 桶（10.20 ms/step）归因 + `comm` 桶分解

> 同 [`memcpy_attribution.md`](memcpy_attribution.md) 的数据源与复算入口：
> `.venv/bin/python runs/s120-p1-rest/attribute_rest.py` → [`attribution.txt`](attribution.txt)。
> 面额算术：`.venv/bin/python runs/s120-p1-rest/wp0_numbers.py` → [`wp0_numbers.txt`](wp0_numbers.txt)。

## 0. 结论（对施工图的三处订正）

1. **`other` 的一半是 lm_head，不是"未分类杂项"**：verify 的 M=32 lm_head
   走 rocBLAS，占 4.558 ms/step；DESIGN §2.3 把它记在 `gemv` 桶里是**记错了桶**
   （`gemv` 桶 5.91 里只有 draft 的 3 次 M=8 GEMV）。§2.3 的 ≤2.5 ms 目标必须
   记在 `other` 上，`gemv` 面没有可减的东西。
2. **§2.3 的 shape 不是这个模型**：设计图写 `N_rank=37,984 × K=6144`、
   "权重 0.446 GB/次"；本模型是 `N_rank=248320/4=62080 × K=5120`、
   **0.6357 GB/次**。37,984 是 vLLM 里别的模型（Qwen3-1.7B/4B/8B tp4 lm_head）
   的常量，从 `batch_invariant_configs.py` 串进来的。
3. **`comm` 的 13.87 里有 1.90 不是通信**：`reduce_segments`（attention 3D 分段
   归约）1.067 + norm `MeanOps` 0.832 + 采样器 `argmax` 0.110。WP1 的门只能
   记在 **11.97** 上。

## 1. `other` 逐 kernel（stage 2 全表见 `attribution.txt`）

| kernel | ms/step | n/step | us/launch | 身份 |
|---|--:|--:|--:|---|
| `Cijk_…MT128x128x16` | **4.558** | 1.00 | 4558.5 | verify lm_head，M=32，grid 124160 |
| `triton_poi_fused_*`（8 个不同变体合计） | 2.464 | ~350 | 4.9 | GDN 层内点乘/silu/slice 融合 |
| `Cijk_…MT16x16x32_SN` | 0.737 | 48.00 | 15.4 | draft lm_head M=16（16 个 full-attn 层 × 3 draft 步） |
| `causal_conv1d_gfx906_mtp_update_width4` | 0.425 | 48.00 | 8.9 | MTP conv1d |
| `Cijk_H_PostGSU` | 0.266 | 49.00 | 5.4 | 上面两个 rocBLAS 的后处理 |
| `_reshape_cache_per_token_head` | 0.097 | 19.00 | 5.1 | KV 视图重排（不是拷贝） |
| `Cijk_…MT128x64x16` | 0.182 | 1.00 | 182.4 | 另一个 lm_head 形状（1 次/步） |
| `_penalties_kernel` | 0.143 | 1.00 | 143.1 | 采样惩罚 |
| `precopy/postprocess_mamba_align` | 0.101 | 2.00 | 50.5 | mamba 对齐 |
| `triton_matmul_kernel` | 1.001 | 2.00 | 500.5 | `layers/utils.py` 的 M≤16 兜底 GEMM |
| 其余 ~50 个（sampler/draft 准备） | ~0.6 | | | 每步 ≤0.02 |

**`triton_matmul_kernel` 是唯一"意外"项**：每步只有 2 次调用却花 1.00 ms，
单次 500 µs。它是 `vllm/model_executor/layers/utils.py::triton_matmul` 的单配置
Triton GEMM，在 `n <= 16` 且非 gfx9 时兜底——本栈 gfx906 命中该分支。S22 当年
实测它比 rocBLAS 慢 1.8–4.6×，但 `VLLM_DCU_SMALLM_GEMM=off` 是生产默认值。
2 次 × 500 µs 对应什么 shape 需要 trace 的 grid/shape（本题材未记录 shape），
但**这 1.00 ms 是一条独立、零风险的杠杆**（§4 open 项）。

## 2. lm_head 的账（两面并报）

```
per-rank 权重 = 248320/4 × 5120 × 2 B = 0.6357 GB
verify M=32 rocBLAS   4.558 ms/launch → 139.5 GB/s    ← `other` 桶
draft  M=8  GEMV      1.522 ms/launch → 417.6 GB/s    ← `gemv` 桶
draft  M=16 rocBLAS  15.4 µs × 48/步  → 0.737 ms       ← `other` 桶
```

- **139.5 vs 417.6 GB/s**：同一个 0.636 GB 权重，M=32 的 rocBLAS 只有 M=8 的
  自研 GEMV 的 **1/3 带宽**。若 M=32 能到 418 GB/s，单次 1.52 ms、
  省 **3.04 ms/step**——比 §2.3 的 2.06 目标还多。
- 因此 WP2（把 `fp16_gemv_stream_mn` 的 M 槽从 8 扩到 16/32）**方向是对的，
  但记账要改**：目标记在 `other`，起点 4.558（不是 `gemv` 的 5.91 里的某一段）。
- `mtp.fc`（N=1280）与 GDN `in_proj_ba`（N=24）走的是 `fp8_emu_gemv_stream_block`
  1.339 ms/step，属 `gemv` 桶，**不动**。

## 3. `comm` 桶分解（stage 7）

| 项 | ms/step | n/step | us/launch | 归 WP1 管？ |
|---|--:|--:|--:|---|
| NCCL `Generic_4` | 11.117 | 137.0 | 81.1 | ✅ |
| NCCL `AllGather_Ring_i8` | 0.480 | 1.0 | 479.6 | ✅ |
| `cross_device_reduce_push` | 0.115 | 4.0 | 28.8 | ✅ |
| NCCL `AllReduce_Ring_f16` | 0.082 | 1.0 | 81.9 | ✅ |
| `cross_device_reduce_push_fused` | 0.064 | 2.0 | 31.9 | ✅ |
| 采样器 `argmax`（`reduce_kernel…ArgMaxOps`） | 0.110 | 3.0 | 36.5 | ❌ |
| `reduce_segments`（attn 3D 分段） | 1.067 | 19.0 | 56.2 | ❌ WP3 |
| norm `MeanOps` | 0.832 | 65.0 | 12.8 | ❌ norm 融合 |
| **合计** | **13.87** | | | **AR 面 11.97** |

**137 次 NCCL/步 × 81.1 µs**：64 层 × 2（attn 出口 + MLP 出口）≈ 128，加上
draft/verify 两趟的边角，与 128+9 吻合。**这就是 `VLLM_DCU_CUSTOM_AR_FUSION_SKIP`
的代价**：融合打开时 AR 应与后续 norm 合并成一次 push（trace 里
`cross_device_reduce_push_fused` 只有 2 次/步，说明融合只覆盖了极少数层）。

## 4. WP1 的预先判读（payload 算术，`wp0_numbers.py`）

| pass | M | AR payload | `MAX_KIB=128`（131,072 B） |
|---|--:|--:|---|
| draft | 8 | 81,920 B = 80 KiB | **放行** |
| verify | 32 | 327,680 B = 320 KiB | **拒绝 → RCCL** |

- 门的上界是 **M ≤ 12**；C=8 的 verify（M=32）**永远**过不了 128 KiB。
- `push` 的分块上限 = `max_size/world_size` = 8192/4 = **2 MiB**，320 KiB 放得下。
- 所以 `MAX_KIB ∈ {64,128,256,512}` 复扫里，**只有 ≥256 才会让 verify 的
  320 KiB 进入 custom push**；`MAX_KIB=128`（生产值）等价于"只有 draft 走 custom"。
- 价格：NCCL 81 µs/次 vs push 29 µs/次（**同一 trace 内实测**）。若 verify 侧的
  ~101 次/步改走 push，按 29 µs 计是 2.9 ms，加 draft 侧 ~36 次 × 29 µs = 1.0 ms，
  AR 面 **11.97 → ~4.0**。
- 这也是 `custom_all_reduce_fused`（AR+RMSNorm 融合尾声）的同一张门：
  `if not 1 <= rows <= 36` + `inp_size <= MAX_KIB`，M=32 的 320 KiB 现在被挡。

## 5. 目标改写（BUILD-PLAN 允许的交付："把 24.7 改成归因支持的值"）

按物理路径重排的 rest（详见 `memcpy_attribution.md` §5）：

| 路径 | ms/step | 归属 |
|---|--:|---|
| AR/RCCL | 11.97 | WP1 |
| attn 3D + reduce_segments | 9.78 | WP3 |
| norm 分解数学 | 4.89 | 融合（新立项，原表没有） |
| lm_head verify M=32 | 4.56 | WP2（记在 `other`） |
| lm_head draft M=8 GEMV | 4.57 | 不动 |
| triton pointwise（GDN） | 2.46 | 不动 |
| gdn mtp update + conv1d | 2.66 | 不动 |
| gdn in_proj_ba | 1.34 | 不动 |
| lm_head draft M=16 rocBLAS + postGSU | 1.19 | open |
| triton_matmul | 1.00 | open |
| norm mean + argmax | 0.94 | open |
| sampler/penalties/cache | 0.27 | open |
| mamba align | 0.06 | 不动 |
| 未归因 | 0.34 | open |
| **合计** | **45.9** | （T1e 桶和 46.33，差 0.4 = 窗口归属） |

算式由 `s120_gate_recalc.py` 给出（`s120_gate_recalc.txt`），**不手算**：

```
rest 46.33 → 24.7 需要 -21.63
  三个设计 WP（AR/lm_head/attn）        -8.81
  WP0 新增两项（norm 融合、triton_matmul）-5.59
  仍 open 的小项合计                    -2.79
  合计                                 -17.19  → 还差 -4.44
  缺口只能从"设计视为不动"的 11.03 ms 里出（draft lm_head GEMV + GDN + pointwise）
  → 要做到 24.7 必须再砍掉这一带的 40.3%，而没有任何 WP 覆盖它
```

**结论（本 WP 对 M2 口径的正式修订）**：

| 口径 | 值 | 依据 |
|---|--:|---|
| **台账能支持的最好门** | **rest ≤ 31.93** | 五个具体项全部兑现（AR 8.5 / lm_head 2.5 / norm 0.3 / triton_matmul 0 / attn 6.5） |
| **不含 WP3 的门（保守）** | **rest ≤ 35.21** | 同上但 attn 不动（WP3 是高风险项，先不做也算成功） |
| 原 24.7 | **撤销** | 需要额外 4.44 ms，无归属 |

组合收益（同式，`s120_gate_recalc.txt`）：

```
rest 46.33 → 35.21（腿 104.05）: step 139.26 → agg id 195.7 / text 154.4  (+8.0%)
rest 46.33 → 31.93            : step 135.98 → agg id 200.4 / text 158.1  (+10.6%)
原 24.7（作参照）             : step 128.75 → agg id 211.6 / text 167.0  (+16.8%)
P0@225 叠加 35.21             : step  62.24 → agg id 437.8 / text 345.5
P0@225 叠加 31.93             : step  58.96 → agg id 462.1 / text 364.7
```

**500 门（id 面）要求 step ≤ 54.50 ms**：只有 rest ≤ 27.5 且腿 27.03 才成立
——即 24.7 那一档。按修订后的门，**500 门在 P0@225 下也不成立**（462 是上界）。
这条要回写 1CAT M2。

**60% 服务门换算**（BUILD-PLAN §3）：

| 门 | 预测减少 | 实测必须 ≥ | 即 rest ≤ |
|---|--:|--:|--:|
| 不含 WP3 | −11.12 | −6.67 | 39.66 |
| 含 WP3 | −14.40 | −8.64 | 37.69 |

## 6. `other` 里什么不可动（避免下一轮重复啃）

- **`triton_poi_fused_*` 2.464**：GDN 层内的点乘/silu/slice，每步 ~350 次、每次
  4.9 µs——这已经是"融合过的"形态，单次延迟就是 launch 底噪。要动它的唯一
  办法是把它们并进 `_gdn_mtp_update` 那种大核，属 GDN 主核改造，不在 rest 项内。
- **`causal_conv1d_gfx906_mtp_update_width4` 0.425**：48 次/步 × 8.9 µs，
  已是专用核。
- **`_gdn_mtp_update_kernel` 2.657**（在 `gdn` 桶）：48 次/步 × 55.3 µs。
  48 次 = 16 个 full-attn 层 × 3 draft 步，即 GDN 的 MTP 更新与层数强绑定，
  "launch 合并"最多把它们并成 16 次，理论收益 < 1 ms，且数值序敏感。

## 7. 复算与门（自检）

```bash
.venv/bin/python runs/s120-p1-rest/attribute_rest.py   # 全部表 + attribution.json
.venv/bin/python runs/s120-p1-rest/wp0_numbers.py      # payload / lm_head / budget
```

- stage 1 逐桶比对 S119 T1e（±0.005 ms）——**跨分类器拼数一律禁止**；
- stage 3 两桶闭合 15.186 vs 15.19（分配算法：图内 kernel 按 `gpu_user_annotation`
  窗口归属，图外 kernel 归到紧随其后的那个 step——arch 里 lm_head/采样确实在
  `generation_*` 标注之外运行，丢掉它们会把两桶从 15.19 缩到 8.55）；
- stage 5 真 memcpy 单独统计（0.63 ms/step DtoD），与桶无关。
