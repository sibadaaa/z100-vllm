# 形状适配计划：按 (M, K, 规模) 分档把 decode 权重流拉回读带宽顶部（2026-11-17）

> **施工图**：[`IMPL-20261117-shape-adapt-construction`](IMPL-20261117-shape-adapt-construction.md)
> （改哪一行、怎么验、怎么退；本文只讲策略与收益边界）。
> **输入**：[`READ-CEILING-20261117`](READ-CEILING-20261117.md)（905 GB/s 的达峰条件）+
> 本轮补测的 `runs/diag-tp2-decode-20261117/gemv_tp2_m1248.json`（M=1/2/4/8 × 10 个真实分片）
> + 同目录 `RESULT.md`（M=1/M=3 逐项分解）+ `runs/k-sweep-20261117/RESULT.md`（k=3 → verify M=4 已投产）。
> **目标**：单流 decode 从 **step 58.8 ms / TPOT 17.9 ms / 56.0 tok/s**
> 提到 **step 35–40 ms / TPOT 10.5–12 ms / 80–90 tok/s**；c=2 不再被迫退 k。
> **纪律**：微测 → 数值 → 服务三关，任何一关不过不采纳（[AGENTS §6](../../AGENTS.md)）；
> 一次只动一个形状类，每步都能用 env 开关回退。

---

## 0. 结论（先看这段）

1. **今天 decode 的 68% 是「每步把 12.34 GB fp8 权重读一遍」，但读的效率只有 309 GB/s（M=4）/ 608（M=1）。**
   同一张卡纯读天花板 **905**，GEMV 形状实测上限 **782–840**（fp16 lm_head，32 B/lane）。
   差距不是硬件，是**所有形状共用同一套几何**：16 B/lane、每 CTA 12–34 KiB（生产 rows=4）、
   M≥2 时每个 W chunk 按行重读 A。
2. **形状适配要做三件事**（按收益排序）：
   - **M-flat（M≥2）**：一份 W 只 load 一次、只 LUT 一次、供 M 行用 → M=4 从 309 拉到 550–650，
     verify 段 40.0 → 19–22 ms（**−18~21 ms/步，主收益**）。
   - **lm_head 合批**：M≥2 时同一份 1.27 GB 权重在一步内被读约 3 遍（≈1.9 次全量 fp16 GEMV
     + 1 次 Triton GEMM），6.0 ms → 1.7 ms（**−4.3 ms/步**）。
   - **M=1 的 lane 宽 16 → 32/64 B**：608 → 750–820；只影响 k=1 / c=2 / dynk 路线
     （生产 k=3 的 draft 只有 0.23 ms，所以这条是"保底与复用"，不是主收益）。
3. **收益预估**（同一套其它项不变）：保守 42.0 ms / 78 tok/s（+39%），
   中性 35.2 ms / 93 tok/s（+67%），乐观 31.1 ms / 106 tok/s（+89%）。
   取中位数对外口径：**80–90 tok/s**。
4. **有一个前提没被证实**：M 惩罚到底落在 A-LDS、dot2 依赖链、还是 LUT，目前只有
   "不是 HBM" 这一条硬结论（`RESULT.md` §4 的 L2 驻留实验）。所以 Phase 0 先用
   kill-switch 定性，**Phase 0 不过就不写 Phase 2 的新内核**（见 §11 的熔断条款）。

---

## 1. 锚点与口径

| 锚点 | 值 | 来源 | 口径 |
|---|---:|---|---|
| HBM 流式读（本卡实测峰） | **782–787 GB/s** | `RESULT.md` §0 | 1/2/4 GiB 读-reduce |
| 纯读天花板（4×16 B/lane，8 KiB/CTA） | **905–909.6** | READ-CEILING §结果 | 1 GiB fp16，窗口计时 |
| 同天花板掉档点 | 32 KiB/CTA → 821（4 warps）/ 888.8（8 warps） | 同上 | 每 CTA 8–16 KiB 是达峰区 |
| GEMV 16 B/lane（S39 mode 6） | 782.7 | READ-CEILING §观察 4 | fp16 权重、无 LUT |
| **fp16 lm_head，32 B/lane（在役）** | **793**（1.60 ms / 1.27 GB） | 本轮 trace（grid 31040×256） | 无 LUT、M=1 |
| fp8 GEMV，16 B/lane，M=1（在役） | **608**（20.30 ms / 12.34 GB） | 本轮 | 含 LUT + A-LDS |
| fp8 GEMV，16 B/lane，**M=4**（生产 verify） | **309**（39.98 ms） | 本轮 | 同上 |

**带宽口径**：本文所有 GB/s = **权重字节 / kernel 时间**，不把 A 的重读算进分子；
这样 M=1/4/8 可以直接横比，也能直接乘 calls/step 得到每步毫秒。

---

## 2. 现状：形状画像（本轮实测，TP=2 生产分片）

### 2.1 主表（GB/s；生产臂 `ROWS=4 / M1=1 / WA=1 / MAX_M=16`，30 iter，fp32 参考 rel ≤ 4e-4）

| shape | N×K | calls/步 | 字节/步 | M=1 | M=2 | **M=4** | M=8 |
|---|---|---:|---:|---:|---:|---:|---:|
| `mlp.gate_up` | 17408×5120 | 64 | 5.70 GB | 678 | 470 | **325** | 156 |
| `mlp.down` | 5120×8704 | 64 | 2.85 GB | 592 | 444 | **311** | 146 |
| `gdn.in_qkvz` | 8192×5120 | 48 | 2.01 GB | 575 | 406 | **307** | 151 |
| `fa.qkv` | 7168×5120 | 16 | 0.59 GB | 610 | 429 | **304** | 150 |
| `gdn.out` | 5120×3072 | 48 | 0.76 GB | 437 | 340 | **242** | 123 |
| `fa.o` | 5120×3072 | 16 | 0.25 GB | 434 | 324 | **242** | 124 |
| `mtp.{q,o,gate_up,down}` | — | 4 | 0.19 GB | 433–682 | 340–469 | 228–319 | 124–156 |
| **合计 / 加权** | — | 260 | **12.34 GB** | **608** | 436 | **309** | **149** |

每步权重量时间：**M=1 20.30 ms、M=2 28.32、M=4 39.98、M=8 82.82**。
生产 k=3 是 M=4：verify 段 40.0 ms 占 step 58.8 ms 的 68%。

### 2.2 M=4 的账（按类拆，单位 ms/步）

| 类 | 当前 | 787 GB/s 理想 | 缺口 | 占 39.98 |
|---|---:|---:|---:|---:|
| `gate_up`（64 次） | 17.54 | 7.24 | 10.30 | 44% |
| `down`（64 次） | 9.18 | 3.62 | 5.56 | 23% |
| `in_qkvz`（48 次） | 6.55 | 2.56 | 3.99 | 16% |
| `fa.qkv`（16 次） | 1.93 | 0.75 | 1.18 | 5% |
| `gdn.out + fa.o + mtp.o`（65 次） | 4.23 | 1.30 | 2.93 | 11% |
| `mtp` 其余 | 0.55 | 0.22 | 0.33 | 1% |
| **合计** | **39.98** | **15.69** | **24.3** | 100% |

### 2.3 五个观察（决定了 §3 的规则）

- **观察 A｜16 B/lane 不是唯一变量，但它是最大的一条。** 同样 16 B/lane，S39 的纯 dot 内核
  782.7，生产在 K≥5120 的六个分片上只有 575–681：差在 LUT、A-LDS 重读、以及每 CTA 20–34 KiB
  （K=5120 rows=4 = 20 KiB，K=8704 = 34 KiB），三项都落在 READ-CEILING 的达峰区之外。
- **观察 B｜32 B/lane 的 GEMV 形状已经被验证能到 793。** fp16 lm_head 内核
  （`fp16_gemv_stream_m1_kernel`，每 lane 两个连续 `uint4` = 32 B）在 M=1 跑 793 GB/s。
  **fp8 侧现在是每 lane 一个 `uint4` = 16 B**（`fp8_emu_gemv_wholea_m1_kernel` /
  `stream_block_kernel`，`kStreamChunk=16`）。把 lane 宽对齐到 32 B 是低风险、可先拿的一步。
- **观察 C｜加 rows 不是杠杆。** rows 4→8→16：M=1 608→573→562，M=4 309→287→303（全为合计）。
  与 READ-CEILING 的"每 CTA 8–16 KiB"一致：rows=4 在 K=5120 已经是 20 KiB，方向应该**往下**
  （rows=2）而不是往上，但单靠 rows 不够——必须同时改 lane 宽和 M 复用。
- **观察 D｜M 惩罚在片上，且随 M 近线性。** 字节不变：M=1→2 ×1.39、→4 ×1.97、→8 ×4.08；
  L2 驻留（K=512，权重 4 MiB 全命中）时 t(M=3)/t(M=1) 仍有 1.53 ⇒ 排除"权重被多读几遍"，
  也排除 HBM。**这是 Phase 0 要拆开的那一层。**
- **观察 E｜lm_head 在 M≥2 反而退化。** M=1 是 1.60 ms（793 GB/s）；M=3 的 trace 里同一份
  1.27 GB 权重被读约 3 遍：≈1.9 次全量 `fp16_gemv_stream_m1`（1.60 ms/次）+ 1 次小头（0.08 ms）
  + 1 次 `vllm::rocm_unquantized_gemm`（Triton，3.04 ms，grid 1940×128 = M=2 × N/128，418 GB/s），
  合计 **6.0 ms**。形状是 (M≤4)×124160×5120，一次读完只要 1.6–1.8 ms。

---

## 3. 适配规则（从 905 的结果翻译到 GEMV）

| # | 规则 | 依据 | 落到代码 |
|---|---|---|---|
| **R1** | lane 宽 ≥32 B，目标 64 B（4 条独立 16 B load） | read4 1024/8 = 909.6；fp16 GEMV 32 B = 793 | `CPL` 模板参数（chunks per lane）∈{1,2,4} |
| **R2** | 每 CTA 的 W 字节 = 8–16 KiB ⇒ `rows ≈ 16 KiB / K`（fp8） | 32 KiB/CTA 掉 2–10% | `stream_block_select` 的 rows 规则改为按 K 算 |
| **R3** | M≥2 必须 M-flat：一个 chunk 只 load 一次 W、只做一次 LUT、A 只读一次，供 M 行 FMA | M=4 时间 ×1.97 而字节不变；variant 2 方向对但实现掉档 | 新内核 `stream3`（§6） |
| **R4** | 小矩阵（N·K ≤ 32 MB）单独一档：K=3072 只有 434–437（M=1） | 波次/尾块/启动占比高，不能套大矩阵几何 | `stream_block_select` 增加规模分支；split-K 作为实验项 |
| **R5** | 改访问粒度必须同时量 LUT，用 kill-switch 分离 | fp8 LUT 历史代价 −45%（`GEMV-OPT` §2） | Phase 0 的 A1/A2/A3 臂 |
| **R6** | 所有新路径按 (M, N, K) 派发，且默认值 = 今天行为，env 可回退 | 生产纪律 | `VLLM_DCU_FP8_GEMV_CPL/MFLAT/SHAPE_CFG` |

**为什么不是"直接照抄 905"**：905 是 64 B/lane 的纯读；GEMV 每 16 B 还要付 8 次 dot2 + 4 次 LUT
+ 2 次 A-LDS。所以 GEMV 的目标是 **780–850**，不是 905；M=4 的务实目标是 **550–650**
（先把 M 惩罚消掉，再谈贴顶）。

---

## 4. Phase 0：先定位 M 惩罚（0.5 天，零生产改动）

> 目的：在写新内核之前，把"309 GB/s 的 M=4"拆成 A-LDS / dot2 链 / LUT / W-load 延迟四份。
> 做法与 S99 的 kill-switch 同款：改模板/编译期开关，出 5 个临时 `.so` 臂，**只在空闲卡 2/3**跑。

| 臂 | 改动（只影响探针构建） | 与 baseline 的差 = 什么成本 |
|---|---|---|
| A0 | 生产内核 M=4 | 基准 39.98 ms |
| A1 | 去掉 A 的 LDS 读（`xa/xb` 用常量 uint4） | A-LDS 读 + bank/延迟 |
| A2 | 跳过 LUT（`p[]` 直接取 `vv` 的低 16 位） | fp8→fp16 widen |
| A3 | 跳过 dot2（`acc +=` 原始位模式） | MAC + 依赖链 |
| A4 | rows=2（每 CTA 10 KiB）与 rows=1（8.5 KiB） | CTA 工作集（R2） |
| A5 | CPL=2（32 B/lane，§5 的模板先落一版） | lane 宽（R1） |

**判据矩阵**

| 若 | 结论 | Phase 2 的形态 |
|---|---|---|
| A1 掉 ≥40% | A-LDS 是主项 | A 提到寄存器、rows-inner（stream3 原设计） |
| A3 掉 ≥40% | dot2 链/issue 是主项 | 4 条独立累加链 + `v_pk_fma_f16` 双链；必要时走 `v_dot4_i32_i8` |
| A2 掉 ≥30% | LUT 是主项 | 先做 W8A16 的"载入即 widen"或 int8 dot4（与 kernel 改动解耦） |
| A4/A5 单臂 ≥15% | 几何本身 | R1/R2 直接进 Phase 1，M-flat 降级为"结构整理" |
| 都不显著 | W-load 延迟/占用 | 先 CPL=4 + 双缓冲再评估；**熔断**（§11） |

**产物**：`runs/shape-adapt-20261117/phase0.json` + 一张归因表；不合并任何代码。

---

## 5. Phase 1：M=1 的 lane 宽与几何（1 天，低风险先拿）

**目标形状**：M=1 的 10 个分片（608 GB/s 合计），尤其 K=3072 的 434–437。

**改动**（`csrc/rocm/fp8_emu_gemm.hip`）：

1. 给 `fp8_emu_gemv_wholea_m1_kernel`（:1405）与 `fp8_emu_gemv_stream_block_kernel`（:682）
   加模板参数 `CPL ∈ {1,2,4}`：lane 拥有 `CPL` 个**连续** chunk（`lane*CPL + q`），
   W 侧 `CPL` 条独立 `uint4` load，A 侧 `CPL` 对 `uint4`，`acc[RW][CPL]` 或两条链。
2. `dispatch_gemv_wholea_m1`（:1766）按 `K` 选 CPL：`K ≥ 4096 → 4`，否则 `2`；余数由现有
   `chunks_ = min(...)` 的 peel 路径处理（K=8704 的 512 尾巴落半组 lane，已是现成逻辑）。
3. `stream_block_select`（:1875）加 `rows ≈ 16 KiB / K`：K=3072→4、5120→2、8704→1；
   `VLLM_DCU_FP8_GEMV_STREAM_ROWS` 的合法值补 1/2（当前只允许 4/8/16/32/64）。
4. 新开关：`VLLM_DCU_FP8_GEMV_CPL=1|2|4`（默认 `1` = 今天行为）。

**判据**：M=1 各 shape ≥ 750 GB/s（K=3072 ≥ 650）；相对误差 ≤1e-3；每步合计 ≤16.5 ms（现在 20.3）。
**注意**：这一阶段**不动 M≥2**，所以生产 k=3 的 verify 不受影响，可以先上灰度观测。

---

## 6. Phase 2：M-flat 权重流（2 天，主收益）

**目标形状**：M=2/4/8（生产 k=3 的 verify 是 M=4；c=2 是 M=8）。

**设计（`stream3`，按 Phase 0 的裁决微调）**

```
grid = cdiv(N, rows)            rows ≈ 16 KiB / K
每 64 lane 一组，lane 拥有 CPL×16 B 的 W；RW 个 W 行/warp
每 slice（1024×CPL 元素）：
  stage A slice [MS][SLICE] fp16 到 LDS（M=4, CPL=2 → 16 KiB）
  __syncthreads()
  load W4[r][q] for r<RW, q<CPL     // RW×CPL 条独立 16 B load，不依赖 A
  for r in 0..RW-1:
    LUT(w4[r]) 每 chunk 只做一次      // CPL×4 个 dword
    for m in 0..MS-1:  dot2 × (CPL×8)，4 条累加链
  __syncthreads()
```

与今天 variant 1 的差别只有三处：**W 供 M 行复用（不再按 m 重读 A 的同一段）、LUT 每 chunk
一次、RW×CPL 条 16 B load 同时在飞（RW=2, CPL=2 就是 read4 的 4 条）**。variant 2（:2042）
是同一方向的旧尝试，但它把**整块 A**（`M*K*2`）塞进 LDS 并在 K-outer 里换序，K=8704 直接
超门、实测 111 GB/s —— 本计划要求 **按 slice 提升 A**，并保留 `stream_block_select` 的
LDS 门作为最后防线。

**判据（微测，6 个真实分片）**

| M | 及格（go） | 优秀 | 对应 step |
|---:|---:|---:|---:|
| 4 | **≥550 GB/s**（22.4 ms） | 650（19.0 ms） | 41.2 / 37.8 ms |
| 8 | ≥450 | 550 | — |
| 2 | ≥550 | 650 | — |

**数值门**：`max|Δ|/max|ref| ≤ 1e-3`（探针自带 fp64 参考）；若改用 `v_pk_fma_f16` 双链，
按 M3FAST 的约定过"max|Δ| + inf/NaN 扫描"，不要求逐位。
**服务门**：512/32k 同窗口 step p50 −≥3%，accept 不变（±0.05），200 步 0 crash，重启 N≥2。

**风险**：寄存器压力掉 occupancy（variant 2 的教训）；MS=8 时 `acc[RW][MS]` 要控制在 32 个
float 以内，必要时 M=8 单独实例化 `RW=1`。

---

## 7. Phase 3：lm_head 合批（1 天，独立线）

**现状**：形状是 (M≤4)×124160×5120 fp16，1.27 GB/卡，M=1 一次 1.60 ms（793 GB/s）已贴顶；
但 M≥2 时一步内被读约 3 次 = **6.0 ms**（观察 E）。

**两条路，先做便宜的**：

1. **内核**：`fp16_gemv_stream_m1_kernel`（:3901）加 `MS` 模板（M-flat，32 B/lane 不变），
   让一次调用能吃 M≤8 行 —— 解决"一次调用内被拆行"，但解决不了"调用本身有 3 次"。
2. **调度**（真正的收益）：把同一 step 的 draft/verify logits 合成一次 lm_head（M≤8 行拼接），
   走 (1) 的 M-flat 内核。改动在 model runner 的采样前后处理，**只影响 logits 计算，不动采样语义**；
   需要 parity 的逐位对照（同一 hidden 拼接后一次 GEMM vs 分开多次，floating 顺序不同）。

**判据**：lm_head 段 6.0 → **≤2.2 ms/步**；greedy 逐位只在允许的容差内（按 S46 的 parity 协议），
accept 不变；回退 = env 关。

---

## 8. Phase 4：派发表 + 验收（1 天）

1. 把 §9 的规则固化成 `gemv_shape_cfg(M, N, K, ...) -> {variant, rows, cpl, mflat, splitk}`，
   替换散落在 `stream_block_select` / `w8a16_cfg` 里的隐式规则；**默认值必须逐位等于今天**。
2. 三个 knobs 保留：`VLLM_DCU_FP8_GEMV_CPL`、`VLLM_DCU_FP8_GEMV_MFLAT`、
   `VLLM_DCU_FP8_GEMV_SHAPE_CFG`（off = 旧规则）。
3. 重编走 [`BUILD.md`](../../BUILD.md) §3 的宿主 relink；`strings` 门 + `IMPORT_OK`；
   `.so` md5 记进 DEPLOY §4 的回滚表（当前生产 `3ccebe80`）。
4. 服务验收：`start.sh restart` → 冷启 ≤260 s → 512/32k/128k 三档 step p50、
   `vllm bench serve`、`perf1_e2e_parity.py --arm shapeadapt`。
5. **k 复扫**：M-flat 之后 k=4（M=5）的悬崖应该消失，c=2（M=8）也不再被迫退 k=1。
   用 `runs/k-sweep-20261117/bench_k.py` 复测 k∈{3,4,5} × c∈{1,2}，再决定是否改
   `SPEC_SET` 与 `cudagraph_capture_sizes`。

---

## 9. 目标态派发表（Phase 0 后定稿）

| 形状类 | N×K/卡 | M | 内核 | rows/CTA | lane | split-K | 目标 GB/s |
|---|---|---|---:|---|---:|---:|---:|
| `gate_up` / `in_qkvz` / `qkv` | ×5120 | 1 | `wholea_m1<CPL=4>` | 2（10 KiB） | 64 B | 1 | 820 |
| | | 2–4 | `stream3<MS=4,CPL=2,RW=2>` | 2 | 32 B | 1 | 600–650 |
| | | 8 | `stream3<MS=8,CPL=2,RW=1>` | 2 | 32 B | 1 | 500 |
| `down` | 5120×8704 | 1 | `wholea_m1<CPL=4>` | 1（8.5 KiB） | 64 B | 1 | 800 |
| | | 2–8 | `stream3<CPL=2>` | 1 | 32 B | 1 | 550–650 |
| `gdn.out` / `fa.o` / `mtp.o` | 5120×3072 | 1 | `wholea_m1<CPL=2>` | 4（12 KiB） | 32 B | 1（实验 2） | 700 |
| | | 2–4 | `stream3<CPL=2,MS=4>` | 4 | 32 B | 1 | 550 |
| `mtp.{q,gate_up,down}` | — | 1 | 同上（calls=1，可不特化） | — | — | — | — |
| `lm_head` | 124160×5120 fp16 | ≤8 | `fp16_mflat` + 合批 | 2 | 64 B | 1 | 780 |

`rows` 一律按 `16 KiB / K` 取整；`CPL=4 if K≥4096 else 2`；K=8704 的 512 尾巴走现有 peel。

---

## 10. 收益预估（同一套其它项不变；step 58.8 ms / 3.29 tok/step）

| 阶段 | 改动 | 省 | step | TPOT | tok/s |
|---|---|---:|---:|---:|---:|
| 现状 | — | — | 58.8 | 17.9 | 56.0 |
| P2 保守（M=4 450） | verify 40.0→27.4 | −12.6 | 46.2 | 14.0 | 71.2 |
| P2 中性（600） | →20.6 | −19.4 | 39.4 | 12.0 | 83.5 |
| P2 乐观（750） | →16.5 | −23.5 | 35.3 | 10.7 | 93.2 |
| **+ P3**（lm_head 6.0→1.8） | 三档各再 −4.2 | | **42.0 / 35.2 / 31.1** | **12.8 / 10.7 / 9.5** | **78 / 93 / 106** |
| + P1 + P4（M=1/dynk 路线、K=3072 档） | 只在 k=1/c=2 路线体现 | | — | — | — |

**对外口径取中性偏保守：80–90 tok/s（+43–61%）。** c=2 的 M=8 若到 550，
step 110.9→50.5，3.08 tok/step ≈ 61 tok/s，与现在 c=2 最优（k=1 的 63.9）同档——
即"c=2 不再需要为 M 惩罚退 k"，是否净赢要等 Phase 4 复扫。

---

## 11. 不做 / 风险 / 熔断

**不做**

| 想法 | 为什么 |
|---|---|
| 把 905 直接当 GEMV 目标 | 905 是 64 B/lane 纯读；GEMV 每 16 B 有 8 dot2 + LUT + A-LDS |
| 靠 rows=8/16 提带宽 | 本轮实测全为负收益（观察 C） |
| 以预取/双缓冲为第一杠杆 | S91 已证伪 decode attention 的"取数延迟"叙事；本轮的"多条 load 在飞"是同一 slice 内的 ILP（CPL），不是跨 slice 的预取 |
| 换 rocBLAS / `torch.mm` | 历史 90–292 GB/s，比手写差 2–3× |
| 重写整个 GEMV 栈 | variant 1 在 M=1 已有 608，缺口是形状规则不是架构 |

**风险**

1. **Phase 0 若显示 LUT+MAC 占 ≥70%**：M-flat 的天花板只剩 ~1.3×，此时**熔断**，
   转 int8 `v_dot4_i32_i8` 路线（S99 已有硬件点积），本计划只保留 Phase 1/3。
2. **寄存器压力**：M-flat 的 `RW×MS` 累加器可能把 VGPR 推过 128，掉 2 CTA/CU。
   应对：M=8 用 `RW=1`、累加器控制在 32 float 内；用 `__launch_bounds__` 约束。
3. **数值**：fp16 双链会改累加序，必须过 §6 的门 + 服务 parity；不允许"只跑 benchmark"。
4. **长上下文**：本计划只动 decode 权重流；128k 的 attention/AR 占比更高，
   收益会被摊薄（预计 128k 档 tok/s 增益 ≈ 短档的 60%），Phase 4 必须按三档报数。
5. **编译缓存**：换 `.so` 会触发 225 s 冷启；A/B 必须用独立 `VLLM_CACHE_ROOT`。

---

## 12. 排期（约 5.5 天，单人在空闲卡 2/3 上做）

| 顺序 | 内容 | 依赖 | 产出 | 出口条件 |
|---|---|---|---|---|
| D0（0.5d） | Phase 0 归因 | 无 | `phase0.json` + 归因表 | 按判据矩阵选中一条，否则熔断 |
| D1（1d） | Phase 1 M=1 CPL/rows | Phase 0 | 新 `.so` 臂 + 微测表 | M=1 ≥750 |
| D2–D3（2d） | Phase 2 stream3 | Phase 0/1 | 新内核 + 6 shape 表 | M=4 ≥550 |
| D4（1d） | Phase 3 lm_head | 无（可并行） | 合批 + 微测 | ≤2.2 ms |
| D5（1d） | Phase 4 派发/服务/k 复扫 | 全部 | DEPLOY 更新 + 回滚点 | 服务 −≥3%、0 crash |

---

## 13. 复跑与产物

```bash
# 0) 环境（空闲卡）
export DTK_ROOT=/mnt/game/host-runtime/dtk2604; set +u; . tools/dcu/env.sh
export HIP_VISIBLE_DEVICES=2 HSA_FORCE_FINE_GRAIN_PCIE=1

# 1) 复现本轮形状画像（M=1/2/4/8）
.venv/bin/python runs/diag-tp2-decode-20261117/gemv_tp2_probe.py \
  --ms 1,2,4,8 --iters 30 --out runs/shape-adapt-20261117/gemv_m1248.json

# 2) 几何对照（rows=4/8/16；CPL 落地后加 --cpl）
for R in 4 8 16; do
  VLLM_DCU_FP8_GEMV_STREAM_ROWS=$R .venv/bin/python \
    runs/diag-tp2-decode-20261117/gemv_tp2_probe.py --ms 1,4 --iters 30 \
    --out runs/shape-adapt-20261117/gemv_rows$R.json
done

# 3) 服务级（独立端口/缓存根，不碰生产 0/1）
#    launch_tp2_diag.sh 已固定 DEVICES=2,3 / PORT=8002 / MAX_SEQS=1 / 独立缓存根；
#    要换端口就复制一份改，不要给脚本传 -E。
sudo -n systemd-run --unit=z100-shapeadapt --uid=lyh --gid=lyh \
  -p MemoryMax=18G -p MemorySwapMax=32G -p Nice=5 \
  bash runs/diag-tp2-decode-20261117/launch_tp2_diag.sh
.venv/bin/python runs/diag-tp2-decode-20261117/probe_tp2_decode.py \
  --base http://127.0.0.1:8002 --prompt-tok 512 --gen 128 --reps 3 \
  --out runs/shape-adapt-20261117/bench_c1.json
sudo -n systemctl stop z100-shapeadapt
```

**产物目录**：`runs/shape-adapt-20261117/`（`phase0.json`、`gemv_*.json`、`bench_*.json`、
`prof_*.json`、`RESULT.md`）。本轮已产出的基线：
`runs/diag-tp2-decode-20261117/gemv_tp2_m1248.json`、`gemv_tp2_rows{8,16}.json`。

---

## 14. 与既有结论的关系

- **不是推翻 S91**：S91 证伪的是"decode attention 算完等取数"；本计划处理的是 GEMV 的
  **M 复用与访问粒度**，两者不冲突。S91 之后 decode 未再动过权重流，本计划就是补这条线。
- **不是复活 variant 2**：variant 2 把整块 A 进 LDS 且 K-outer 换序，K=8704 超门、实测 111 GB/s；
  本计划要求**按 slice 提升 + 保留 LDS 门**，并用 Phase 0 的归因决定是否采用。
- **与 READ-CEILING 的关系**：那份结果给的是"达峰条件"（32–64 B/lane、8–16 KiB/CTA），
  本计划把它翻译成 GEMV 的 `CPL`、`rows`、`M-flat` 三个可执行旋钮，并用
  "GEMV 目标 780–850、不追 905"的口径守住预期。
