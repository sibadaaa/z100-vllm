# S112 结果：W8A16I 复活 + 内核带宽边界收敛 + TP4 锚定

日期：2026-11-20。施工图：
[`docs/design/z100/s112-w8a16i-revival-kboundary/s112-construction.md`](../design/z100/s112-w8a16i-revival-kboundary/s112-construction.md)；
台账：[`.s112/README.md`](../../.s112/README.md)；原始数据：[`runs/s112/`](../../runs/s112/)。

## 1. 结论（先看）

1. **WP-A 服务级复活成功，但只到“采纳候选”**：统一入口
   `vllm::sdot4_dispatch` 把量化与 M 分派都收进不透明 op 体内，服务 census
   从 S111f 的 `w16=0` 变成 **`w16=5712/8484`**（M=1/2/4/5/8 全部命中）；
   G4 **accept 3.824 ×3 ≥ 3.5388**、ITL **47.13/47.16/47.18 ms**（生产 fp8
   56.9 ms）。两条门按新证据降级而不是报绿：**V3 v2 的对照必须换成 int8
   控制臂**（对 fp8 基线 +28.9% 是换 checkpoint，不是内核差异），**G2 KL 在
   换数值面后不可判**（贪心第 3~35 token 就分叉，逐位 KL 被上下文差异主导）。
2. **WP-B 预注册证伪门 3/3 红，但拿到了全部机制数据**：双缓冲 sA + slice2048
   落地、`out` 与现役臂**逐位一致**，ISA 证明 A 的 global 读确实提前到 dot2
   链之前、store 后置；然而 **M=3/4 收益 ≈ 0**（533 vs 533、450 vs 448）→
   kbw 模型“A-stage 串行段 7 µs/M”的归因被证伪。M 成本在 consume 路径
   （每 chunk 每行 8×dot2 + 2×ds_read_b128），MS=4 段 **3.0–3.4 ms/step/M**、
   MS=8 段 **~3.8 ms/step/M**。
   实测天花板 **M=3 533 / M=4 450 / M=8 241 GB/s**（目标 701/587/290）。
   按图纸做的一轮返工（SLICE 1024/2048 × rows 8/16/32 × nt 256/512 × 双槽
   开关 × MS=3 精确档）没有一个组合过门；保留的净收益是 **M=1 +3.0%、
   M=5 +11.1%、M=6 +10.6%、M=8 +7.8%**，M=3/4 持平（+0.1%/−0.4%）。
3. **查出并修掉现役单槽内核的 RW>1 数值 bug**：W refill 写在按行循环内，会
   覆盖 `pf[B][rr>0]`，`rows/nwarp>1` 时输出错误（`rel≈1.1`）。现役 `rows=8`
   是 RW=1，所以历史数据（S110 的 535/453/225）与生产都没被污染；RW>1 现在
   路由到两槽内核，`rows=16` 的旧结论（“无收益”）作废。
4. **WP-C 阻塞，且 KV 口径需要更正**：生产占卡 0/1（30.3 GiB/卡），TP4 需要
   维护窗口。KV 实测：TP2 **640,465 tokens**（262k → 2.44×，c=8 需
   `MAXLEN ≤ 80,058`）；TP4（S101 实测 485,340）262k → **1.85×**，c=8 需
   `MAXLEN ≤ 60,667`。蓝图里“262k 下 7.53 条”是 **TP2** 的数字，TP4 不成立
   —— c=8 档在 TP4 上要么降到 ~57k 上下文，要么标注容量约束。
5. **WP-D：tiled 腿没有物理路径**。内核口径 tiled 腿 TP2 **17–22% 地板、
   M-flat**（M=16/24/32：gate_up 167.6/173.9/149.3 GB/s）；TP4 分片（N/2）后
   down/gdn 掉到 **9–11%**（CTA 数不够），说明 TP4 的 tiled 腿更差。
   `llvm-mc` 实测 gfx906 **不接受 `v_mfma_*`**（gfx90a 正常编码），
   `v_dot2/4/8` 齐全 → 没有矩阵核路径，**CEILING-500 路 B 判死**。
6. **WP-E decode 带宽（同窗口，TP2 / k=3 / c=1）**：W8A16I 臂
   **47.16 ms → 327.2 GB/s（41.4% 地板）/ 57.7 tok/s**；生产 fp8
   **56.87 ms → 271.4 GB/s（34.4%）/ 44.3 tok/s**。ITL **−17.1%**、
   吞吐 **+30.3%**、accept 3.824 vs 3.611。c=2：77.80 ms / 3.146。
   建议 canary，不建议现在动生产（理由见 §8）。

---

## 2. 口径与门线（沿用，未新增）

| 口径 | 定义 | 值 |
|---|---|---|
| G4 | accept ≥ 3.611 × 0.98 | **3.5388** |
| 采纳线 | 30.37 × 0.97 | 29.4589 ms |
| `BW_kernel(M)` | `W_probe(9.31 GB) / T_probe` | — |
| `BW_service` | `W_rank(15.434 GB) / ITL_p50` | — |
| 地板 | 16 B/lane 读上限 | 790 GB/s |

台账脚本 `.s111/ledger.py` 重跑 → `runs/s112/ledger.json`。

---

## 3. WP-A：dispatch 内移（服务级复活）

改动只在 `vllm/model_executor/kernels/linear/scaled_mm/gfx906_sdot4.py`：
新增 `vllm::sdot4_dispatch`（`custom_op` + `register_fake`），体内按运行时 M
分派 w8a16i / wholea / gemv / gemm，并把 `scaled_int8_quant` 内移；
`apply_weights` 只剩一次不透明调用。

**为什么这解决 S111f 的死代码**：S111f 证明 `dynamic=False +
skip_all_guards_unsafe` 会把 `apply_weights` 里的 Python 分支按 trace 时的 M
特化。现在分支在 custom-op 体内、eager 执行，编译图里只有一个 extern call。

### 3.1 单进程 smoke（`/tmp/smoke.log`，命令见 §11）

- `torch.compile(dynamic=True)` 对 M=1..8 + M=16 **一次编译、8 次重放**，
  无 guard 失败；
- profiler 命中 `w8a16i_gemv_slice2_kernel<1,1|4…>`，M=16 走
  `w8a8_sdot4_gemm_kernel`；
- W8A16I 对 int8 量化参考 `rel≈9e-3`（这是**激活量化**差异，不是内核误差；
  内核相对 fp64 参考的 `rel_err` 见 §4.2）。

### 3.2 服务 census（`runs/s112/arm_final/svc.log`）

```
{'call': 8484, 'w16': 5712, 'gemm': 2772,
 'w16_m1': 680, 'w16_m2': 720, 'w16_m4': 1848, 'w16_m5': 616, 'w16_m8': 1848,
 'gemm_m10': 616, 'gemm_m16': 924, 'gemm_m20': 308, 'gemm_m496': 308,
 'gemm_m512': 308, 'gemm_m8192': 308}
```

- `w16 > 0`：**硬前置通过**（S111f 的 `w16=0` 已消失）；
- 67% 的调用走 W8A16I（M≤8），33% 是 M≥10 的 prefill/chunked 形状，按契约
  落 int8 tiled gemm；
- 三个独立进程（3 次服务启动）census 一致 → 不是偶然命中。

### 3.3 验收链逐条对账

| 门 | 结果 | 判定 |
|---|---|---|
| census `w16>0` | 5712/8484 | 绿 |
| G4（p512g64 ×3） | 3.824 / 3.824 / 3.824；ITL 47.13/47.16/47.18 | 绿 |
| V3 v2 固定集 512 档 | 候选 3.830 vs int8 控制 3.850 = **−0.51%**；单例 p1 = −4.10% | 均值绿 / 单例红 |
| V3 v2 vs fp8 基线 | +28.9%（**换 checkpoint**） | 不适用 |
| G2 KL ≤1e-2 | 不可判（序列分叉，15.7–23.0 nats） | 不适用 |
| quality battery | 8/8 完成、文本连贯 | 绿（非逐字节同控制臂） |
| c=2 veto | ITL 77.80（S111 int8 控制 95.42）、accept 3.146（控制 3.071） | 绿 |

**为什么 V3 对 fp8 基线必红**：W8A16I 臂跑的是 `Qwen3.8-27B-Channel-INT8-w8a8`，
生产 fp8 跑的是 `Qwen3.8-27B-FP8`，权重表示不同 → 固定集 accept 均值
2.972 → 3.850。V3 v2 的基线必须是**同 checkpoint 的 int8 控制臂**，否则门在
测 checkpoint 不是测内核。这一条要在下一刀写进台账（V3 v3 对照表）。

---

## 4. WP-B：内核边界收敛（证伪 + 重校准）

### 4.1 设计落地

- `w8a16i_gemv_slice2_kernel<RW, MS, SLICE, NT, T>`：sA 两槽，slice i+1 的
  global 读在 consume(i) 前发射、寄存器→LDS 写在 consume 后，**每 slice 一个
  barrier**；SLICE=1024/2048（MS=8 自动回 1024，双槽 64 KiB 超 56 KiB 门）；
- `w8a16i_ms_for` 增加 MS=3 精确档；
- 自动策略（实测驱动）：`MS<=2 || MS>=8` → 两槽；`MS=3/4` → 现役单槽
  （RW=1 代码逐位保留）。`VLLM_DCU_W8A16_INT8_BUF=1|2` 可强制。

ISA 证据（`/tmp/s112isa_*.co` 反汇编）：两槽内核主循环里
`global_load_dwordx4`（A 下一 slice）出现在 dot2 链**之前**、
`ds_write_b128` 在链**之后** —— 重叠确实发生；`RW=1` 无 spill（vgpr 34–52）。

### 4.2 数值硬门

- 所有臂/构建对 b1 的 `out` **sha256 逐位一致**：`runs/s112/md5/`
  （3 shape × M=1..8 × rows=8 = 24 条/臂，build1/2/3 × BUF=0/1/2 全 0 差异）；
- 对 fp64 参考 `rel_err ≤ 3.8e-4`（S110 G1 口径）。

### 4.3 同窗口带宽（9.31 GB/step，rows=8）

| M | b1 现役 | 本刀 | 目标 | 门 | 判定 |
|--:|---:|---:|---:|---|---|
| 1 | 683.0 | **703.5** | — | — | +3.0% |
| 2 | 645.3 | **651.2** | 676* | 补实测 | −3.7% vs 外推 |
| 3 | 532.6 | **533.6** | 701 | [631,771] | **红** |
| 4 | 448.4 | **449.9** | 587 | [528,646] | **红** |
| 5 | 307.1 | **341.2** | — | — | +11.1% |
| 6 | 271.9 | **300.6** | — | — | +10.6% |
| 8 | 223.8 | **241.0** | ≥290 | [261,319] | **红** |

\* kbw 对 M=2 是纯外推（无实测点），本刀补上了。

数据：`runs/s112/final_b1_final.json`、`final_b3_auto.json`、`wpB_table.json`。

### 4.4 返工矩阵（图纸允许的一轮）与重校准

返工覆盖（全部落盘 `wpB_geo_*` / `wpB_n_*` / `wpB_ms3_*`）：

| 变量 | 取值 | 最好结果 |
|---|---|---|
| A 槽数 | 1 / 2 | M=3: 533 vs 534；M=4: 450 vs 448 |
| SLICE | 1024 / 2048 | M=3: 455 vs 497（双槽）；M=4: 385 vs 428 |
| rows/CTA | 8 / 16 / 32 | rows=16 在 RW=2 时 M=3 530 / M=4 441；RW=4 崩（spill） |
| nt | 256 / 512 | nt=256 全面更差（M=4 391 vs 430） |
| MS=3 精确档 | on/off | M=3 522.6 → 528.2（同臂 +1.1%，最终 533.6） |

**没有任何组合进入 [631,771] / [528,646] / ≥290。** 份额重校准：

- 双槽重叠在 ISA 上确认发生，M=3/4 收益 0 → **A-stage 不是 M 成本来源**；
- 每 M 行的增量 ≈ consume 路径：MS=4 段 **3.0–3.4 ms/step/M**、MS=8 段
  **3.7–3.8 ms/step/M**（`final_b3_auto.json` 的 13.1→14.3→17.4→20.9→…→38.6）；
- 因此 701/587（89%/74% 地板）在这套算术下不可达；**实测天花板
  533/450（67%/57% 地板）**，kbw 的“双缓冲+slice2048 → 74–89% 地板”要改写。

---

## 5. WP-C：TP4 锚定（阻塞）

- `bash .s112/preflight_tp4.sh` → `HCU0/HCU1 busy: 30304 MiB`，exit 12；
  TP4 单元需要 4 卡窗口，本刀在“零生产改动”约束下拿不到；
- `.s112/kv_capacity.py`（脚本实算）：TP2 640,465 tokens → 262k 2.44×、
  c=8 需 ≤80,058；TP4 485,340 → 262k 1.85×、c=8 需 ≤60,667；
- 替代产出：TP4 分片（N/2）内核微测并入 WP-D；`rest_tp4` 曲线、
  `runs/s112/tp4_anchor.json`、TP4 动态 k 表定稿**未产出**，顺延到维护窗口。

---

## 6. WP-D：tiled 腿 + MFMA

`runs/s112/wpD_tiled.json`（GB/s，TP2 地板 790）：

| shard | shape | M=16 | M=24 | M=32 |
|---|---|---:|---:|---:|
| TP2 | gate_up | 167.6 | 173.9 | 149.3 |
| TP2 | down | 157.2 | 153.4 | 153.8 |
| TP2 | gdn | 139.9 | 132.9 | 128.4 |
| TP4 | gate_up | 176.4 | 168.8 | 163.5 |
| TP4 | down | 84.7 | 82.0 | 80.9 |
| TP4 | gdn | 77.5 | 75.4 | 70.9 |

1. tiled 腿 **M-flat、17–22% 地板**；TP4 分片后 down/gdn 只有 **9–11%**
   —— N 减半 → CTA 数不够，TP4 的 tiled 腿比 TP2 更差；
2. MFMA：`llvm-mc -mcpu=gfx906` 对 `v_mfma_f32_16x16x16f16` 报
   “instruction not supported on this GPU”，gfx90a 正常编码；`v_dot2/4/8`
   在 gfx906 可用（`runs/s112/wpD_mfma.txt`）；
3. 出口：**tiled 腿 4.6× 无物理路径 → CEILING-500 路 B 判死**；继续提吞吐
   只能走 int4（另立项）。

---

## 7. WP-E：decode 带宽

`runs/s112/decode_bw_final.json`（同窗口，TP2 / k=3 / c=1 / greedy）：

| 臂 | ITL p50 | TPOT | accept | tok/s | BW_service | 地板 |
|---|---:|---:|---:|---:|---:|---:|
| 生产 fp8 `:8000` | 56.87 | 16.26 | 3.611 | 44.28 | 271.4 GB/s | 34.4% |
| **W8A16I + 本刀内核** | **47.16** | **12.75** | **3.824** | **57.72** | **327.2 GB/s** | **41.4%** |
| W8A16I c=2 | 77.80 | 25.36 | 3.146 | 43.81 | 198.4 GB/s | 25.1% |

- 相对生产 fp8：**ITL −17.1%、tok/s +30.3%**（accept 也更高）；
- 相对 int8 臂要分两种口径，不能混：
  **S111 的 control**（`SDOT4=1 + WHOLEA=1`，但导入序修复前 wholea 分支不可达，
  实际走 plain int8 gemv）**44.61 ms** → 本臂慢 **5.7%**；
  **S111f 的 control**（同 env，导入序修好后真的走 wholea，默认 `NT=256`）
  **54.17 ms** → 本臂快 **13.1%**。本轮复测的控制臂 54.87 ms 与 S111f 一致。
- 结论：W8A16I **输给 int8 plain gemv、赢 int8 wholea（默认几何）与生产 fp8**；
  差距就是 §4.3 的 M=4 内核差（450 vs 493.7 GB/s）。canary 前应把 int8 plain gemv
  作为真正的对照臂补齐（见 §8）。
- 本刀内核自身贡献（相对 b1）：verify M=4 持平、draft M=1 +3%、c=2 的 M=8 +7.8%。

---

## 8. 部署建议

1. **TP2 c=1（生产主场景）**：W8A16I + 本刀内核可 canary（`:8002` 影子单元
   已验证）。预期 ITL 47.2 ms / 57.7 tok/s，回滚 = 去 env + 换回生产 `.so`。
2. **不建议现在动生产**，两个前置：
   - V3 的对照口径：先用 int8 控制臂做基线重跑 512/8192/32768/131072 四档，
     再判 W8A16I；对 fp8 基线判必红，且没有信息量；
   - M=4 的剩余内核差距（450 vs int8 493.7 GB/s / plain gemv 44.61 ms 服务价）：
     这是 c=1 服务的主形状，补上它 W8A16I 才能同时赢 fp8 和 int8 两条臂。
3. **TP4**：等维护窗口补 `rest_tp4(M)` 与动态 k 表；KV 容量按 §5 的口径标注
   （c=8 需 `MAXLEN ≤ 60,667`）。
4. **下一刀**：M=4/8 consume 路径（LDS A 读 / dot2 发牌）而不是 A staging；
   V3 v3 换对照；int4 checkpoint 预研（CEILING 路 C）。

---

## 9. 零改动复核（`.s112/wp_close_snapshot.txt`）

| 项 | 收工 |
|---|---|
| 生产 `.so` | `9ce7f53d…`（`.s104/arms/build_mnfix`）未变 |
| `z100-vllm-mtp2` | active / `/health` 200 |
| 独立单元 | `:8002` 全部停止（remaining=0） |
| 仓库改动 | `csrc/rocm/w8a8_sdot4.{cu,hip}`、`gfx906_sdot4.py`（+ 本刀前已存在的 s111f 文档改动） |

---

## 10. 复现

> 交付源码重建的 `.so` md5 = `6707ce479f046f89a4fee9572f7e5d02`
> （`/tmp/s112-final-build`），与服务验收用的 `e32fed2e…`（`/tmp/s112-build3`）
> 只差注释；两者 `out` 逐位一致（`runs/s112/md5/final_rows8.txt`），
> 带宽 705.8/444.9/241.6 GB/s（M=1/4/8，复测与 build3 同窗口一致）。

```bash
# 构建（每个臂独立 OUT，不碰工作树软链）
OUT=/tmp/s112-build3 bash .s110/build.sh

# 逐位数值硬门
HIP_VISIBLE_DEVICES=2 .venv/bin/python .s112/wa16_md5.py \
  --so /tmp/s112-build3/_rocm_C.abi3.so --rows 8 --out runs/s112/md5/check.txt

# 带宽（证伪门）
HIP_VISIBLE_DEVICES=2 VLLM_DCU_W8A16_INT8_BUF=0 .venv/bin/python \
  .s110/wa16_sweep.py --so /tmp/s112-build3/_rocm_C.abi3.so \
  --ms 1,2,3,4,5,6,8 --rows 8 --out runs/s112/final.json

# 服务单元（census + G4 + 带宽）
.venv/bin/python .s112/mk_census.py /tmp/gfx906_sdot4_census.py
bash .s112/make_shim.sh /home/lyh/s112-tree /tmp/s112-build3/_rocm_C.abi3.so
bash .s112/overlay.sh /home/lyh/s112-tree \
  vllm/model_executor/kernels/linear/scaled_mm/gfx906_sdot4.py /tmp/gfx906_sdot4_census.py
SKIP_SHIM=1 SO=/tmp/s112-build3/_rocm_C.abi3.so VLLM_DCU_USE_INT8_SDOT4=1 \
  VLLM_DCU_W8A16_INT8=1 VLLM_DCU_SDOT4_CENSUS=1 VLLM_DCU_INT8_WHOLEA=1 \
  bash .s112/launch_unit.sh            # 之后 PORT=8002 bash .s112/bench_unit.sh final p512g64 3
bash .s112/stop_unit.sh                # atexit 打 census

# TP4 预检 / KV 容量 / tiled 探针 / MFMA
bash .s112/preflight_tp4.sh
.venv/bin/python .s112/kv_capacity.py --tokens 640465 --cs 1,2,4,8
HIP_VISIBLE_DEVICES=2 .venv/bin/python .s112/wpD_tiled_probe.py \
  --so /tmp/s112-build3/_rocm_C.abi3.so --ms 16,24,32 --shard tp2,tp4
bash .s112/wpD_mfma_check.sh
```
