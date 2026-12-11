# S134 结果（精简版）：post-R2 双轨 —— G4 复测、WP3 SMALLM 收紧、WP5 lm_head 探针

完整台账：[`runs/s134-post-r2-two-track/RESULT-TP4.md`](../../runs/s134-post-r2-two-track/RESULT-TP4.md)（4 卡）·
[`RESULT.md`](../../runs/s134-post-r2-two-track/RESULT.md)（2 卡子集）·
[`WP3-RESULT.md`](../../runs/s134-post-r2-two-track/WP3-RESULT.md) ·
[`WP5-RESULT.md`](../../runs/s134-post-r2-two-track/WP5-RESULT.md) ·
路线图行：`docs/design/z100/z100-conc-roadmap.md`（2026-12-02 修订）。

## 一句话

当前生产栈（build_r2 + s512 + MBT 32768 + UTIL 0.93）的 C=4/8k 三波：step
中位 **90.3795 ms**（门 89.8365，+0.543 / +0.60%）、首波最慢流 **38.538 t/s**
（门 40）→ **G4 仍未过**；两条“便宜路线”均判 No-go：**WP3**
（`SMALLM_GEMM=rocblas-n4k`，把 lm_head M=16 从 rocBLAS 切回 Triton）step
降到 **88.23–88.27 ms**（过 step 门）但最慢流 **35.58/40.47/42.64**、
`tok/step` 同步 −0.8…−4.4%；**WP5** 配置级 M=16 候选最好 **2.542 ms**
（目标 1.248/1.551）。生产零改动，默认仍 `VLLM_DCU_SMALLM_GEMM=rocblas`。

## 判定速览

| 项 | 判定 | 数字 |
|---|---|---|
| G4 step ≤89.836537 | **FAIL** | 中位 90.379524（+0.543，+0.60%） |
| G4 逐流 ≥40 | **FAIL** | 首波 38.538（回到 40 需 step ≤87.073，−3.303） |
| sum_streams ≥160 | PASS | 165.87 / 173.67 / 174.04 |
| TTFT mean ≤29.9 | PASS | 19.20 / 19.58 / 23.47 s |
| KV ≥1.70M | PASS | 1,727,767（与 S133 采纳值逐字相同） |
| C=8/8k | 报告，不设门 | step 149.64 ms；20.1–26.5 t/s；TTFT 45.7–46.0 s |
| C=4 trace / s512 命中 | PASS | 260 次/步、51.556 ms、56.82% busy；C++ tiled 回退 0 |
| WP3 `rocblas-n4k` | **No-go** | step 门过；慢流 35.581 < 40，`tok/step` 三波一致下降 |
| WP5 lm_head 配置级候选 | **No-go** | 2.528–2.542 vs ≤1.551 / ≤1.248 ms |
| 采纳 / 恢复 | 零改动 | 生产单元 `inactive`、`.so` build_r2 `27ac5fed`、KV 未变 |

## 1. 4 卡 TP4：G4 复测（C=4/8k，T=0，gen=512，seed 7700/8700/9700）

原始 JSON：[`arms/TP4_8k.json`](../../runs/s134-post-r2-two-track/arms/TP4_8k.json)；
判定脚本 [`g4_verdict.py`](../../runs/s134-post-r2-two-track/g4_verdict.py)。

| 波 | 逐流 t/s | step p50 波内均值 ms | sum_streams | all_live | TTFT mean s | 判定 |
|--:|--:|--:|--:|--:|--:|--:|
| 7700 | 43.163 / 41.932 / 42.238 / **38.538** | 90.376231 | 165.872 | 154.453 | 19.196 | FAIL（流 + step） |
| 8700 | 43.310 / 43.452 / 43.454 / 43.453 | 90.441692 | 173.669 | 173.573 | 19.581 | FAIL（step） |
| 9700 | 43.826 / 43.497 / 43.496 / 43.218 | 90.379524 | 174.037 | 173.210 | 23.466 | FAIL（step） |

- step 中位比门高 **0.543 ms（0.60%）**；最慢流回到 40 需 step **87.073156 ms**
  （再减 3.303075 ms，相对当前 −3.65%）；
- 与 S133 `PROD_adopt_8k`（90.240/90.234/90.236）同栈同种子复现到 +0.14 ms
  以内，窗口环境没有引入新回归；失败模式一致：**step 压在门外，慢流由 seed 决定**；
- A-B-A（同 seed 7700、同 warm 缓存根）step **90.391312 ms**（+0.015081，0.017%），
  吞吐 42.506–43.439 t/s；该复测 TTFT 0.644 s 是 prefix 命中，**不能用于 TTFT 门**。

## 2. C=8/8k（新面，首次实测）

| 波 | 逐流 t/s 范围 | step p50 均值 ms | sum_streams | all_live | TTFT mean s |
|--:|--:|--:|--:|--:|--:|
| 8100 | 23.458–26.353 | 149.668267 | 199.952 | 183.389 | 45.701 |
| 9100 | 21.779–26.472 | 149.638994 | 196.327 | 174.571 | 45.992 |
| 10100 | 20.121–26.031 | 149.644570 | 182.308 | 158.959 | 46.018 |

step ≈ **149.64 ms**，与 S128 台账的 C=8/8k 149.6 ms 吻合（S127 的 127.5 ms 是
**C=8/2k**，设计图 §3.3 记错）。8×8k > MBT 32768，必然分两次 admission；本窗口
未给 C=8 定门，只记录，不得从 C=4 外推。

## 3. C=4/8k decode trace（M=16，s512 命中）

profiler 臂只做归因，服务数字不进门。rank0 中间 5 个纯 decode 窗口：
wall 92.884 ms、busy union 90.742 ms、gap 2.136 ms、busy fraction 0.9733。

| 桶 | ms/步 | 占 busy |
|---|--:|--:|
| fp8_s512（`fp8_emu_gemv_stream_ms16_s512_kernel`，260 次/步） | 51.556 | 56.82% |
| attention（19 次 unified_attention_3d + reduce） | 17.404 | 19.18% |
| ar_comm（custom push + NCCL） | 6.490 | 7.15% |
| gemm（rocBLAS：1×MT128x128 4.551 + 48×MT16x16 0.761） | 5.707 | 6.29% |
| memcpy / elementwise | 2.995 | 3.30% |
| fp16_gemv_stream（3 次/步） | 2.891 | 3.19% |
| gdn | 1.914 | 2.11% |
| fp8_gemv（draft，8×M=4） | 0.649 | 0.72% |
| norm / rope | 0.373 | 0.41% |
| fp8_tiled_w8a16（图融合 elementwise） | 0.236 | 0.26% |
| 其余 + unknown | 0.527 | 0.58% |

1. s512 真命中：无 `fp8_emu_gemm_block_w8a16_kernel`（C++ tiled GEMM）启动；
2. **lm_head 形状坐实**（WP5）：单次/步的 `Cijk_*_MT128x128x16` = per-rank
   `[62080, 5120]` fp16（248320/4×5120×2 = **0.6357 GB**），4.551 ms → **139.7 GB/s**；
   省 3.3 ms 需单次 1.248 ms / 509 GB/s，省 3.0 ms 需 1.551 ms / 410 GB/s；
3. gap 2.136 ms 含 profiler 自身 ~2.5 ms 的 wall 抬升（trace wall 92.884 vs bare
   90.376），WP4 仍没有超过 6.36 ms 缺口的可归因项。

## 4. WP3：`SMALLM_GEMM=rocblas-n4k`（No-go，默认关闭）

契约：`on_gfx906 and n >= 4 and n_out <= 4096`，**不带** `or n >= 16` 出口——
lm_head（m=62080）与 mtp.fc（m=5120）回 Triton，N=12 的 in_proj 仍走 rocBLAS；
未知模式启动即 `ValueError`（不再静默降级为 off）。实现见提交 `84c77d37`。

| 判据 | 结果 |
|---|---|
| step ≤89.836537 | **PASS**（88.228 / 88.255 / 88.265） |
| 逐流 ≥40 | **FAIL**（35.581 / 40.470 / 42.637；A-B-A 复现 35.515） |
| `tok/step` | 三波 −4.4% / −3.2% / −0.8%（收益被接受率吃掉） |
| sum_streams ≥160 | PASS（165.58 / 170.08 / 173.39） |
| 2k 锚 | C=4 78.67→76.73、78.91→76.31（慢流反而 38.9→40.1、38.7→40.2）；C≤2 不回退 |
| 数值 | C≤2 贪心 **6/6 逐位**不变；C=4 非逐位（Triton vs rocBLAS 累加序，8k 2/4、1/4、2/4） |

慢流本身跨波波动大（基线同 seed 复测 38.5→42.5），不能把慢流回退全归因 WP3；
可归因的是 `tok/step` 三波一致下降。按“失败即止”保持默认 `rocblas`。

## 5. WP5：lm_head M=16 真 shape 探针（No-go）

真 shape **M=16, N=62080, K=5120, fp16**（0.6357 GB/rank），脚本
[`benchmarks/kernels/benchmark_lm_head_m16.py`](../../benchmarks/kernels/benchmark_lm_head_m16.py)。

| 臂 | ms/次 | GB/s |
|---|--:|--:|
| 当前服务 rocBLAS（`Cijk_MT128x128x16`） | 4.5525（复测 4.5448） | 140.1 |
| 当前 SMALLM 回退（repo `triton_matmul`） | 2.5371（复测 2.5300） | 251.4 |
| 最佳候选配置（与 Triton 同配置） | 2.5418（复测 2.5276） | 250.9 |

数值：max|Δ|=0.00195、rel-L2 1.885e-05、allclose(1e-2) 全 True。候选扫描
（BN128/256、BK32–128、多 warp/stage）没有净胜：最好的也只是与当前 Triton
同配置（2.5418 / 复测 2.5276），距目标 **0.99–1.29 ms**；配置级 M-tiled 路线
关闭，不得转回流式扩槽（2×M8/mn32 已判负）。

## 6. 2 卡 TP2 子集（窗口期记录，不构成门）

卡 0/1 被占时期只测了 TP2/MS=2：C=1 62.4–70.4 t/s、C=2 每流 34.5–38.8、
step p50 101.54 ms（A-B-A −0.078）、M=8 trace 未归因 gap 仅 0.616 ms/步；
KV 447k–499k（**远低于 1.70M 门**）。C=4/C=8/G4 在 2 卡上不可测，不能拿
C=2 的 101.54 ms 或 KV 值替代 TP4 结论。

## 7. 文档漂移登记（三处）

| # | 漂移 | 事实 | 处置 |
|--:|---|---|---|
| 1 | S133 `RESULT.md` 仍写“两 env 默认 0、零采纳” | 提交 `0ddc9edeb2` 已采纳 R2 + MBT 32768 + UTIL 0.93 | 以最终提交与现场 argv 为准 |
| 2 | DEPLOY 的生产 FP `4f2bd9bfa42442a8` | 指纹工具的 `MBT` 派生键把 launcher 默认值硬编码成 8192，实际 argv 是 32768；同 env 显式 `MBT=32768` 重算为 `b0aa84b2a820fa7e` | 行为身份用 argv/.so/maps；工具 bug 单独立项，本次不改（会改所有历史 FP 语义） |
| 3 | 设计图“C=8 近期先验 127.5 ms” | 127.5 是 C=8/**2k**；C=8/8k 是 149.6（本次 149.64 复现） | 先验改记 149.6 ms；不影响 C=4 门 |

## 8. 现场与恢复

- 所有私有臂已停止，`:8003` 空出，卡 0–3 VRAM 0%；
- 生产单元保持 `inactive`，生产 `.so` 未改（build_r2 符号链接，md5 `27ac5fed`），
  `serve_deploy.sh` / `launch_mtp2.sh` 零改动；
- 唯一进树改动：WP3 的默认关闭模式 + 测试 + 指纹工具；无 `.so` 变更。

## 9. 后续入口

1. **G4 只剩“新单遍 M=16 内核（≤1.248 ms）”一条路**，且必须同时保住接受率/
   慢流（WP3 已证明 step 收益会被 `tok/step` 下降吃掉），需独立立项；
2. 64k 的 81.92 s 是否业务硬门仍待用户确认（Track L 未进入）；
3. WP4（trace gap）在 TP4 上无可归因项（2.14 ms 含 profiler 抬升），关闭；
4. 指纹工具的 `MBT` 默认值来源单独立项修复，并同步 DEPLOY 的 FP 行。
