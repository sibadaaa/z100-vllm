# S104 结果：M-flat 权重流带宽（P1 证伪 + 生产启动修复）

日期：2026-11-18。设计图：[`../design/z100/s104-mflat-bandwidth/z100-s104-mflat-bandwidth-design.md`](../design/z100/s104-mflat-bandwidth/z100-s104-mflat-bandwidth-design.md)
施工图：[`../design/z100/s104-mflat-bandwidth/z100-s104-mflat-bandwidth-construction.md`](../design/z100/s104-mflat-bandwidth/z100-s104-mflat-bandwidth-construction.md)
台账：`.s104/README.md`、`.s104/ledger.json`；原始数据：`runs/s104/`。

## 0. 一句话

按图做完 WP0 + WP-B：**P1（整行激活、M-flat）实现正确但更慢，未过采纳线，默认关闭**
（M=4 最好 36.81 ms vs 基线 30.45 ms，慢 21%）；施工中顺带定位并修掉了
**生产服务在预热阶段必崩**的越界读（S103 的 lm_head 多行内核），修后服务可正常起，
单流 decode **16.43–16.47 ms/token、57.5–57.6 ms/步、约 60.8 tok/s**，与 S103
的 57.7 ms/步持平。

## 1. WP0：口径与台账（完成）

- `.s104/ledger.json` 落盘（md5 `fee05667221ee921707f1e8e63d31b95`）：屋顶（GEMV 形
  纯读 790 GB/s、copy 816、64 B/lane 909.6）+ 本轮基线 + 生产形状。
- `tools/dcu/read_ceiling_sweep.py` 加 sink 硬断言：`OUT` 必须被读回、有限、与参考
  相对误差 < 1e-2，否则直接 assert 失败（防 2026-11-18 假 3165 GB/s 的 DCE）。
- 开工指纹与设计图不一致：设计图冻结时在役 `.so` 是 `build_wpd2`（期望 md5
  `276236ed`），实际是 `build_final`（`33951b82`）。本专项基线用 `build_final`。

## 2. WP-B：P1 wholea-M≥2（做完，**证伪**）

新内核 `fp8_emu_gemv_wholea_ms_kernel`（`.cu`/`.hip` 双源同步）：MS 行激活一次性
进 LDS、一次 `__syncthreads`、K 走 W 切片时不再搬激活；每个 W chunk 只查表一次，
喂给全部 MS 行。门：`VLLM_DCU_FP8_GEMV_WHOLEA_M`（默认 0），LDS 门
`MS*K*2 + nkb*4 ≤ 56 KiB`（按实际 MS 槽位，不是运行期 M）。

### 2.1 数值：逐位相同

`.s104/parity.py` 固定输入，三个形状 × M∈{1,4}：

| 对比 | 结果 |
|---|---|
| 新 `.so` 默认（WHOLEA_M=0） vs `build_final` | 6/6 张量 `torch.equal` 全真 |
| 新 `.so` WHOLEA_M=1（wholea 路径） vs 基线 | 6/6 张量 `torch.equal` 全真 |

也就是说这个内核的算术和现役路径**完全一致**，慢是几何问题，不是实现问题。

### 2.2 速度：三种几何全部更慢

`gemv_shape_sweep.py`，M=4，三形状加权每步（9.31 GB 权重），同机空闲：

| 臂 | rows/nt | LDS/block | warps/CU | M=4 ms/步 | GB/s | vs 基线 |
|---|---|---:|---:|---:|---:|---:|
| 基线 stream | 4/256 | 8.6 KiB | 28 | **30.45** | 305.8 | — |
| wholea | 4/256 | 40.6 KiB | 4 | 62.25 | 149.6 | +104.4% |
| wholea | 8/512 | 40.6 KiB | 8 | 39.71 | 234.5 | +30.4% |
| wholea | 16/512 | 40.6 KiB | 8 | **36.81** | 253.0 | **+20.9%** |
| wholea | 32/512 | 40.6 KiB | 8 | 82.87 | 112.4 | +172.2% |
| stream | 16/512 | 8.6 KiB | 16 | 30.96 | 300.8 | +1.7% |
| stream | 32/512 | 8.6 KiB | 16 | 59.01 | 157.8 | +93.8% |

分形状（wholea 最好档 rows=16）：

| 形状 | 基线 | wholea | 差 |
|---|---:|---:|---:|
| `mlp.gate_up` K=5120 | 277.80 µs | 369.79 µs | **+33.1%** |
| `gdn.out` K=3072 | 70.73 µs | 70.81 µs | 打平 |
| `mlp.down` K=8704 | 144.86 µs | 152.25 µs | +5.1%（被 LDS 门挡回 stream） |

### 2.3 为什么不行（机制已钉死）

- 现役 stream 每 block 只有一片激活（4×1024×2 ≈ 8 KiB），64 KiB 的 CU 能放
  7 个 block、28 个 warp；
- wholea 要整行（4×5120×2 = 40 KiB），一个 CU 只放得下 1 个 block；
  即使加到 512 线程也只有 8 个 warp，差 3.5×；
- 只有 K=3072（24 KiB，2 block/CU、16 warp）能打平——这条正好给出交叉点：
  **2 个 block 打平、1 个 block 慢 21%**，不是实现问题，是 LDS 容量硬约束。
- 施工图预期的"去掉重搬能省 17%"（S103 的 KILL_ASTAGE 口径）在整行方案里被
  占用率损失吃掉：省下的搬运工时不敌少掉的 20 个 warp。

**处置**：不采纳。新内核留在树里、默认关闭（`WHOLEA_M=0`），用于复现与后续
LDS 更大的平台；生产路径逐位不变。WP-B 出口（M=4 step −≥3.5 ms）**未达到**。

## 3. 顺带修掉：生产服务预热必崩（P0）

开工时 `z100-vllm-mtp2.service` 已在 crash-loop，`start.sh` 拉不起来。日志是
`compile_or_warm_up_model` 里 `RuntimeError: cancelled`，内核日志是 GPU
`XID:81 page fault (UTCL2)`，随后 ROCR 的 VMFaultHandler 段错误。与 S104 无关，
但挡住服务验收，必须查。

**根因**：S103 的 lm_head 多行内核 `fp16_gemv_stream_mn_kernel` 在搬激活时
按**模板槽位 MS** 搬（M=3 → MS=4），却按运行期 M 判断使用；最后一行
（m = M..MS-1）会读 A 张量之外的一整行（K×2 字节）。M=3 的 warmup 正好踩中。

**修法**：搬运行加 `m < M` 门，越界行填 0（这些行本来就不参与累加），
双源同步。修后 M=3/4/8 的 2..8 全档都能起服务；数值不变（未使用的行）。

**验证**：`build_wpd2`/`build_final` 两版都在同一处崩溃；打进该修复的
`.s104/arms/build_mnfix`（md5 `9ce7f53d…`）连续起服务 1 次成功、0 次 VMFault。

## 4. decode 实测（WP-F 第 2 步）

服务：TP=2，MTP k=3，卡 0/1，`:8000`，`build_mnfix`，MN 默认开，profiler 关闭。
客户端：`vllm bench serve`，openai backend，random p512 / g64，贪心，单流，
3 次独立重复（`.s104/bench_anchor.sh`）。

| 次 | TTFT ms | TPOT ms | ITL（步）ms | tok/步 | 稳态 tok/s |
|---|---:|---:|---:|---:|---:|
| 1 | 369.6 | 16.46 | 57.62 | 3.50 | 60.8 |
| 2 | 401.7 | 16.47 | 57.63 | 3.50 | 60.7 |
| 3 | 410.7 | 16.43 | 57.52 | 3.50 | 60.9 |

对照 S103（同 TP2/k=3 口径）：15.47 ms/token、57.72 ms/步、64.6 tok/s。
**每步持平**（57.5 vs 57.7 ms），每 token 慢 6%，差异来自这次随机 prompt 的
接受长度（3.50 vs 3.73 token/步），不是内核变慢。S104 没有改默认内核，
这个结果就是"当前生产栈的真实 decode 速度"。

## 5. 门禁回填

| 门 | 结果 |
|---|---|
| WP-B 逐位（M=1 与 M=4） | ✅ 6/6 `torch.equal` |
| WP-B M=4 出口 −≥3.5 ms | ❌ +6.36 ms（36.81 vs 30.45） |
| c=2 不劣 +2% | 未测（WP-B 未采纳，不进服务） |
| 服务 8192 smoke / p512g64 ×3 | ✅ 起服务成功，anchor ×3 见 §4 |
| 0 崩溃 / NRestarts | ✅ 修复后 1 次起服务、0 次 VM fault |

## 6. 下一步（按性价比）

1. **P2（int8 dot4）是唯一还剩的大杠杆**：S103 已证计算路 11.6 ms，换 int8
   点积+免查表才可能把 M=4 从 30.45 拉到 17–20 ms；代价是权重离线转 int8
   （替换、不是副本）和 G1–G5 数值门，属于跨版本改动，本轮未动。
2. **P1 不要再用"整行激活"重试**：64 KiB LDS 下最多 2 block/CU，只够打平；
   要再做 M-flat，得从"每 block 更少激活"或"int8 权重"入手。
3. **P3（AR 聚合）**仍是 TP4 形态的第二刀，TP2 收益小。
4. 生产建议：把 §3 的越界修复回并到主线 `.so`（当前 `.s104/arms/build_mnfix`
   已在 `vllm/_rocm_C.abi3.so` 上跑通）。
