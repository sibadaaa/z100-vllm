# S110 结果：W8A16-int8 权重变体（激活 fp16，权重 int8 dequant + dot2）

日期：2026-11-19。设计图：
[`docs/design/z100/s110-w8a16-int8-weight/z100-s110-w8a16-int8-weight-design.md`](../design/z100/s110-w8a16-int8-weight/z100-s110-w8a16-int8-weight-design.md)；
施工图：[`...-construction.md`](../design/z100/s110-w8a16-int8-weight/z100-s110-w8a16-int8-weight-construction.md)；
台账：[`.s110/README.md`](../../.s110/README.md)；原始数据：[`runs/s110/`](../../runs/s110/)。
上游：[S105](z100-s105-result.md)（int8 wholea 493.7 GB/s，激活量化证伪）、
[S108](z100-s108-wa8-vgpr-lutfree-result.md) §10（点名本方向）、S109（探针纪律）。

## 1. 结论（先看）

1. **内核做成了，且过了采纳线**：新的 `w8a16_sdot4i_gemv_wholea`
   （激活 fp16 直读、权重 int8 在寄存器里 dequant 成 fp16、`v_dot2_f32_f16`
   累加）在 M=4、9.31 GB 探针口径下 **20.71 ms / 449.5 GB/s**，对现役
   同口径（rows=4 生产几何 30.37 ms / 306.6 GB/s）**−31.8%**，对
   本仓默认几何（32.72 ms）**−36.7%**。采纳门是 29.46–29.75 ms，
   **超线 30% 通过**。
2. **三臂 ISA 探针证伪了"dequant 很贵"的担心**：1 GiB int8 流上
   纯读 787.0、dequant 775.8、LDS-LUT 775.8 GB/s，**b/a = 0.986 ≥ 0.80
   门**（LUT 臂 0.982，两者在带宽上等价）。objdump 实见
   `v_cvt_f32_i32_sdwa`（byte 选择 + sign-extend 合一，4 条/dword）+
   `v_cvt_pkrtz_f16_f32`（2 条/dword），**每 4 码 6 条**，无分支无表。
3. **真正的加速来源不是"省查表"，而是 A 侧 L2 流量**：把激活按
   **1024 元素切片**（MS×1024×2 = 8 KiB LDS）搬一次、供整个切片的
   M 行复用，M=4 从 296 GB/s（A 走 global per-(m,chunk)）抬到
   **449.5**；M=1 时两者几乎同速（685 vs 682），说明 M≥2 的差距就是
   A 的 8× 放大读。
4. **数值门 G1 全绿**：7 个真实 (N,K) × M∈{1,3,4,8}，对 fp64 参考
   **worst rel 4.342e-4 ≤ 5e-3**（预注册新线），28 格全有限。
5. **G0 转换门全绿**：`convert_fp8_to_int8.py --mode convert --dry-run`
   407 层，rel **3.918e-3 ~ 3.937e-3**（门 1.5e-2），与 S105 的 3.935e-3
   复现一致。
6. **服务级门（G2/G3/G4/G5/G6）本次未跑**：施工图规定"仅当 WP-C 全绿
   且用户明示才动 `vllm/` 软链与生产服务"，本刀**没有切换软链**（仍是
   `.s104/arms/build_mnfix`，md5 `9ce7f53d…`）、**没有重启生产**。
   因此接受长度 G4（硬门）**未验证**，新臂**默认关**
   （`VLLM_DCU_W8A16_INT8=0`），派发零风险。
7. **decode 带宽收尾实测**（§7）：内核口径现役 284.5→新臂 **449.5 GB/s**；
   实测读地板 **787 GB/s**；生产服务端到端 decode 带宽 **268.6 GB/s**
   （15.44 GB/步 ÷ 57.47 ms ITL），**是读地板的 34.0%**——现役离地板还有
   近 3 倍距离，本刀的 1.58× 只吃掉其中一小段。

## 2. 施工内容

| WP | 内容 | 产物 |
|---|---|---|
| A0 | 快照 + 台账 + 基线复测 | `.s110/wpA0_*`、`.s110/ledger.py`、`runs/s110/wpA0/` |
| A1 | dequant ISA 三臂探针（1 GiB，sink 读回断言） | `.s110/dequant_probe.hip`、`runs/s110/` |
| B0 | fp8→int8 per-channel 转换 dry-run（G0） | `runs/s110/wpB0_requant_dryrun.json` |
| B1 | 新内核 + 派发 + 微测 + ISA 审计 | `csrc/rocm/w8a8_sdot4.{cu,hip}`、`gfx906_sdot4.py`、`.s110/arms/build_b1` |
| B2 | G1 数值门 | `runs/s110/wpB2_g1.json` |
| C | 服务验收 | **未触发**（施工图：需用户明示才动生产） |

### 2.1 新内核（`csrc/rocm/w8a8_sdot4.cu`，双源 `.hip` 逐 hunk 同步）

- `w8a16i_gemv_wholea_kernel<RW, MS, STAGE_A, T>`：A 侧两种来源
  （整行 LDS / per-(m,chunk) global），M-flat 累加器、2 深度 W 预取环；
- `w8a16i_gemv_slice_kernel<RW, MS, T>`（**生产选它**）：按 1024 元素切片
  把 A 搬进 LDS 一次（MS×1024×2 B），W 环跨切片预取，每切片一个 barrier；
- 派发：`_rocm_C.w8a16_sdot4i_gemv_wholea(a16, w, w_s, bias, out_dtype,
  nt, rows)`；python 侧 `VLLM_DCU_W8A16_INT8`（默认 0）+ 三个 knobs
  （`_NT=512`、`_ROWS=8`、`_MODE`），走 `torch.library.custom_op`
  `vllm::w8a16_sdot4i_mm`（S11k：避免 Dynamo 钉死 token 维）。

**与施工图的两处偏差（都有实测支撑）**：

1. **A 不用"整行 LDS"**：fp16 把 S105 的 `MS*K` 撑成 `MS*K*2`，
   K=5120/MS=4 = 40 KiB（1 blk/CU，S104 实测 −20.9%）、K=8704/MS=4 = 69 KiB
   直接超门。改为**切片 LDS**（8 KiB，占用不变）+ 逐 (m,chunk) global 备份；
   实测切片版比整行版快 2.2×（M=4 gate_up 190 vs 334 µs）。
2. **`rows=8/nt=512` 是新的最优几何**（RW=1）：实测 20.70 ms，优于
   rows=16/nt=512（22.78）、rows=8/nt=256（21.76）、rows=4/nt=256（22.79）。

## 3. WP-A1：dequant 指令实测（预注册门 b ≥ a×0.80）

探针 `.s110/dequant_probe.hip`：1 GiB int8、每 lane 16 B/步、grid 480×256、
20 iters × 3 rep 取最大；OUT 无条件写回并读回断言（`SINK or=0xbff0bff0`）。

| 臂 | 做什么 | GB/s | 比值 |
|---|---|---:|---:|
| a | 纯读（地板） | **787.0** | — |
| b | `cvt_f32_i32`（sdwa）×4 + `cvt_pkrtz_f16_f32`×2 每 dword | **775.8** | **0.986** |
| c | 256 项 LDS LUT（fp8 现役 widen 形状） | 775.8 | 0.982 |

- **判定：b 路可走**（0.986 ≫ 0.80）。dequant 在这条读取几何上**完全被
  DRAM 掩盖**，这直接说明"省查表"本身换不到带宽——与 §1.3 的归因一致。
- mini 形状先跑比特对拍（S109 纪律）：512 chunk × 8 对全等，
  `0/4096 pairs mismatched`（int8→fp16 对 |x| ≤ 128 无损）。
- ISA（`llvm-objdump -S --offload-arch=gfx906`，DTK 2604 clang）：
  每 dword `v_cvt_f32_i32_sdwa ×4`（src0_sel:BYTE_0..3 + sext，即字节选择
  与符号扩展合一）+ `v_cvt_pkrtz_f16_f32 ×2`，共 **6 条/4 码**，
  与设计图 §2.1 的估算逐条吻合。

## 4. WP-B0：转换门 G0

`tools/dcu/convert_fp8_to_int8.py --mode convert --dry-run`（407 层，
`runs/s110/wpB0_requant_dryrun.json`）：rel **min 3.918e-3 / median
3.935e-3 / max 3.937e-3**，超 1.5e-2 的层 **0**，超 5e-3 的层 **0**。
与 S105 §2.4 的 3.935e-3 逐位复现。**G0 过。**

## 5. WP-B1：微测（G7 口径，交替 A/B × 3 轮）

`bash .s110/verify_ab.sh 3 1,3,4,8 8 512`（一臂一进程、轮内交替、
9.31 GB/步加权、3 形状 64/64/48 calls）。离散度最大 **0.91%**（门 3%）。

| M | 现役 fp8 W8A16（auto 几何） | W8A16-int8（rows=8/nt=512） | Δ |
|---:|---:|---:|---:|
| 1 | 16.59 ms / 561 GB/s | **13.58 ms / 686 GB/s** | **−18.0%** |
| 3 | 28.69 / 324 | **17.51 / 532** | **−38.8%** |
| 4 | 32.72 / 284.5 | **20.71 / 449.5** | **−36.7%** |
| 8 | 50.93 / 183 | **41.67 / 223** | **−18.2%** |

现役若按**生产几何**（`VLLM_DCU_FP8_GEMV_STREAM_ROWS=4`）测，M=4 是
30.37 ms / 306.6 GB/s（`runs/s110/wpA0/s110_rows4.json`），对它的 Δ 是
**−31.8%**。表里用 auto 几何是为了同进程同几何的严格交替口径。

**采纳门**：探针口径 M=4 ≤ 29.46–29.75 ms → 实测 **20.71 ms**，通过。

### 5.1 为什么是"切片 A"而不是"整行 A"（机制账，全部实测）

| A 来源 | M=4 gate_up | M=4 down | M=1 gate_up | 说明 |
|---|---:|---:|---:|---|
| per-(m,chunk) global | 300.1 µs | 153.0 µs | 126.6 µs | 无 LDS，A 被读 MS 次/块 |
| 整行 LDS（MS×K×2） | 334.2 µs | 153.0 µs | — | 40 KiB → 1 blk/CU |
| **切片 LDS（MS×1024×2）** | **190.1 µs** | **98.4 µs** | 126.6 µs | 8 KiB，占用不变 |

- 三者的 W 侧代码、dequant 序列、dot2 链**完全相同**，唯一变量是 A 的来源；
- M=1 时切片与 global 同速（685 vs 682 GB/s）——M=1 的 A 只有 1 行，
  没有放大可省；M=4 的差距正是 A 的 **8× L2 放大**（MS=4 × 2×16 B/块
  对 16 B W）；
- 整行 LDS 更慢是 S104 已记录的占用惩罚（40 KiB → 1 blk/CU），
  fp16 让这一惩罚在 K=5120 就成立。

### 5.2 ISA 审计（`.s110/isa_wa16i.py`，从 `.so` 的 gfx906 code object 读）

| 内核（含 `at::Half`） | VGPR | spill | private | 动态 LDS | 静态指令 | cvt_f32_i32 | cvt_pkrtz | dot2 | ds_read_b128 | blk/CU@512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| slice RW=1 MS=4（生产） | 38 | 0 | 0 B | 8.0 KiB | 1000 | 64 | 32 | 128 | 32 | **3** |
| slice RW=2 MS=4 | 46 | 0 | 0 B | 8.0 KiB | 1719 | 128 | 64 | 256 | 64 | 2 |
| global RW=1 MS=4 | 37 | 0 | 0 B | 0 | 347 | 48 | 24 | 128 | 0 | 3 |
| 现役 fp8 stream（S108 §3） | 42 | 0 | 0 B | 8.6 KiB | 1883 | — | — | — | 32 | — |

- 生产臂 **38 VGPR、0 spill**，LDS 8.0 KiB → 512 线程下 3 blk/CU（24 warp），
  与现役 fp8 stream 的占用同档；静态指令 1000 对现役 1883（**−47%**），
  少掉的正是 LUT 查表段（现役每 16 码 4 条 `ds_read_u16`；本刀为 0）。
- dequant 的 64+32 = 96 条 cvt 全部落在 8 个切片体里，与 W 的 8 个
  `global_load_dwordx4` 同段流水。

## 6. WP-B2：数值门 G1（预注册 5e-3）

`.s110/g1_parity.py`（7 个真实 (N,K) × M∈{1,3,4,8}，fp64 参考 =
int8 权重精确反量化 × fp16 激活，即只测内核自身累加）：

| 形状 | N×K | worst rel |
|---|---|---:|
| mlp.gate_up | 17408×5120 | 2.6e-4 |
| mlp.down | 5120×8704 | 4.0e-4 |
| gdn.out | 5120×3072 | 3.7e-4 |
| gdn.in_qkvz | 8192×5120 | 3.2e-4 |
| fa.qkv | 7168×5120 | 2.6e-4 |
| fa.o | 5120×3072 | 3.7e-4 |
| mtp.q | 6144×5120 | 2.5e-4 |
| **总 worst** | | **4.342e-4** |

28/28 格有限、**全部 ≤ 5e-3** → **G1 PASS**（余量 11×）。

## 7. decode 带宽收尾实测（本刀最后一步）

### 7.1 硬件读地板（本机实测，非规格表）

`.s110/dequant_probe.hip` 臂 a（1 GiB、16 B/lane、480×256）：
**787.0 GB/s**（`runs/s110/` 探针输出；S104 口径的 16 B/lane 屋顶是 790，
复现一致；64 B/lane 屋顶 909.5）。

### 7.2 内核口径 decode 带宽（权重字节 / 内核时间）

| M | 现役 fp8 W8A16 | W8A16-int8 | 倍数 |
|---:|---:|---:|---:|
| 1 | 561 | **686** | 1.22× |
| 3 | 324 | **532** | 1.64× |
| 4 | 284.5（生产几何 306.6） | **449.5** | 1.58×（对生产几何 1.47×） |
| 8 | 183 | **223** | 1.22× |

占 787 GB/s 地板的比例：现役 36–39%、新臂 **57%**（M=4）。

### 7.3 生产服务端到端 decode 带宽（只读，不动生产）

`.s110/bench_prod.sh`（p512/g64、贪心、3 次；生产单元 0/1 全程在跑）：

| 次 | TTFT ms | TPOT ms | ITL ms | accept_len | tok/s |
|---|---:|---:|---:|---:|---:|
| 1 | 1650.2（冷） | 15.47 | 57.34 | 3.88 | 24.4 |
| 2 | 405.9 | 20.07 | 57.47 | 2.95 | 38.3 |
| 3 | 393.8 | 25.56 | 57.52 | 2.29 | 31.9 |
| 中位 | 405.9 | — | **57.47** | — | — |

每 rank 权重 30.87/2 = **15.44 GB/步 ÷ 57.47 ms = 268.6 GB/s**，
**读地板的 34.0%**。与 S108 §8b 的 268.6 GB/s 逐位一致（生产未漂移）。

> 注：accept_len 在 3 次里从 3.88 掉到 2.29，是**同一活体服务**的
> 抽样波动（S108 的 3 次是 3.611/3.611/3.611，其 bench 走的是同一 p512g64
> 但固定随机种子的 greedy 请求）。本刀不据此改动任何门线；G4 的正式
> 判定必须用 WP-C 的独立单元按施工图口径跑，本次未做。

### 7.4 若采纳的步时投影（ledger 实算）

`非 GEMV 固定开销 17.43 ms + 12.16 GB ÷ 0.4495 GB/ms = 44.48 ms`，
对现役 57.48 ms 是 **−22.6%**（S105 int8 是 42.04 ms / −26.9%，但它死在
激活量化；本刀数值面全绿）。

## 8. 门禁回填（对照施工图 §WP）

| 门 | 定义 | 实测 | 结论 |
|---|---|---|---|
| G0 转换 | 逐层 rel ≤ 1.5e-2 | 407 层 worst 3.937e-3 | ✅ |
| G1 数值 | 7 形状 × M，fp64 参考 ≤ 5e-3 | worst **4.342e-4** | ✅（余量 11×） |
| G7 微测 | 交替 A/B×3，离散度 ≤ 3% | 离散度 ≤ 0.91% | ✅ |
| 采纳线 | M=4 ≤ 29.46–29.75 ms | **20.71 ms** | ✅（−30%） |
| G2 端到端 KL | ≤ 1e-2 | 未跑（需服务切换） | — |
| G3 质量 | 4 prompt 零退化 | 未跑 | — |
| **G4 接受长度** | ≥ 3.539 | **未跑（硬门未验）** | ⛔ 阻塞采纳 |
| G5 服务 smoke | TTFT/TPOT 不劣 | 未跑 | — |
| G6 c=2 veto | 不劣 +2% | 未跑 | — |
| G8 探针 sink | 无条件写回 + 读回 | `or=0xbff0bff0`，断言过 | ✅ |
| 零改动 | 生产 `.so` `9ce7f53d…`、服务在跑 | 未动、`/health` 200 | ✅ |

## 9. 处置

- **内核达标、数值达标，但 G4（接受长度硬门）未验证 → 不采纳、默认关。**
  `VLLM_DCU_W8A16_INT8` 默认 0；关闭时派发路径与今天逐位相同
  （`_W8A16I` 为假 → 直接走 `w8a8_sdot4_mm`）。
- 生产 `.so` 全程未动（`vllm/_rocm_C.abi3.so -> .s104/arms/build_mnfix`，
  `9ce7f53d…`），`z100-vllm-mtp2` 全程 active、`/health` 200。
- 新臂与开关留树，供 WP-C（独立单元）验证接受长度后再决定。

## 10. 复现

```bash
cd /home/lyh/z100-vllm && export DTK_ROOT=/mnt/game/host-runtime/dtk2604
source tools/dcu/env.sh && export HIP_VISIBLE_DEVICES=2

# ISA 探针（WP-A1）
clang++ -O2 -std=gnu++20 --offload-arch=gfx906 -x hip \
  -o .s110/dequant_probe .s110/dequant_probe.hip -lstdc++ && ./.s110/dequant_probe 1024 20 3

# G0 转换
.venv/bin/python tools/dcu/convert_fp8_to_int8.py --mode convert --dry-run \
  --out runs/s110/wpB0_requant_dryrun.json

# 构建（只重编 touch 的两个 TU，其余复用 .s108/arms/build_final）
OUT=$PWD/.s110/arms/build_b1 bash .s110/build.sh

# 微测（G7 口径）
bash .s110/verify_ab.sh 3 1,3,4,8 8 512

# G1
HIP_VISIBLE_DEVICES=2 .venv/bin/python .s110/g1_parity.py \
  .s110/arms/build_b1/_rocm_C.abi3.so runs/s110/wpB2_g1.json 8 512

# ISA 审计
.venv/bin/python .s110/isa_wa16i.py .s110/arms/build_b1/_rocm_C.abi3.so

# 生产 decode 带宽（只读）
bash .s110/bench_prod.sh && .venv/bin/python .s110/ledger.py
```

## 11. 留给 WP-C 的清单

1. 独立 systemd 单元（端口 8001、独立 `VLLM_CACHE_ROOT`、卡 2/3），
   `VLLM_DCU_USE_INT8_SDOT4=1 VLLM_DCU_W8A16_INT8=1`，模型用
   `/mnt/game/models/Qwen3.8-27B-Channel-INT8-w8a8`（per-channel int8 现成）；
2. 第一道先跑 **G4 接受长度**（MTP k=3、p512g64，滑窗均值 ≥ 3.539），
   红了即停，不看 TTFT/TPOT；
3. 过了再跑 G2（128 token KL）、G3（4 prompt）、G5（8192/32k/131k smoke）、
   G6（c=2）；
4. 全绿且用户明示，才切 `vllm/` 软链 + 重启生产；
   回滚 = 去掉 `VLLM_DCU_W8A16_INT8` 或指回 `.s104/arms/build_mnfix`。
