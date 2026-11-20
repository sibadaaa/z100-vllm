# S105 结果：decode int8 dot4 + int8 整行激活（做完，**不采纳**）

日期：2026-11-18。设计图：
[`docs/design/z100/s105-decode-int8-dot4/z100-s105-decode-int8-dot4-design.md`](../design/z100/s105-decode-int8-dot4/z100-s105-decode-int8-dot4-design.md)；
施工图：[`...-construction.md`](../design/z100/s105-decode-int8-dot4/z100-s105-decode-int8-dot4-construction.md)；
台账：[`.s105/README.md`](../../.s105/README.md)；原始数据：[`runs/s105/`](../../runs/s105/)。

## 1. 结论（先看）

1. **内核做成了，而且比设计目标更快**：新的 int8 整行激活内核
   `w8a8_sdot4_gemv_wholea` 在 M=4、9.31 GB 探针口径下 **18.86 ms /
   493.7 GB/s**，比现役 fp8 流的 **30.67 ms** 快 **38.6%**（设计 P2 目标
   20–22 ms、P2b 目标 16–17 ms；本刀落在两者之间）。
2. **服务级步时也确实降了**：同卡（0/1）、同 MTP k=3 配置，p512g64
   单流步时（ITL）**57.66 → 50.90 ms（−11.7%）**，TTFT **404 → 306 ms
   （−24.2%）**。
3. **但单 token 解码反而慢了 3.0%，稳态吞吐低 2.9%**：投机解码接受长度从
   **3.611 掉到 3.048（−15.6%）**，把步时收益吃掉了。
4. **数值/质量门红，按施工图"任一数值门红 → 停"处置**：
   - G1（7 个真实形状 × M∈{1,3,4,8}）：最差 **1.49e-2 > 3e-3**；
   - G3（3 个 greedy prompt）：3/3 与 fp8 生产输出分叉，其中 1 条从中文
     切成英文并复读；
   - G4（接受长度）：3.611 → 3.048。
   根因是 **W8A8 的激活 per-token int8 量化**（生产是 W8A16，激活保持
   fp16）；权重 per-channel int8 本身只有 ~0.4% 误差。这是设计图 §2.2
   明确标注的"新增数值边界"，不是内核算错。
5. **处置：不采纳。** 派发默认保持 int8 关（`VLLM_DCU_USE_INT8_SDOT4=0`），
   `vllm/_rocm_C.abi3.so` 已指回生产臂 `.s104/arms/build_mnfix`；新内核与
   env 开关留在树里，默认关，供后续 W8A16-int8 权重变体或块量化复用。
6. **生产服务按用户要求保持停止**（`z100-vllm-mtp2` inactive，端口 8000 空）。

## 2. 实测数字

### 2.1 内核微测（卡 0，交替口径，三形状加权 9.31 GB/步）

| 臂 | M=1 | M=2 | M=3 | M=4 |
|---|---:|---:|---:|---:|
| fp8 W8A16 现役（`build_mnfix`） | 15.30 ms / 608.7 GB/s | — | 26.86 / 346.7 | 30.67 / 303.6 |
| int8 普通 GEMV（每行一 CTA） | 15.25 / 610.4 | — | — | 37.47 / 248.5 |
| **int8 整行 `wholea`（nt=512, rows=8）** | — | **13.00 / 716.2** | **16.96 / 548.9** | **18.86 / 493.7** |

- M=4：**−38.6%**（30.67 → 18.86 ms）。
- M=8：`gate_up` 426.4 µs / 209.0 GB/s、`gdn.out` 66.6 µs / 236.3 GB/s；
  `down`（K=8704、MS=8 = 68 KiB）超 56 KiB 门，回退普通 GEMV。整步约
  50 ms（基线 62.9 ms，−20%），未进服务验收。
- 普通 GEMV 的 M=4 反而比 fp8 慢 22%：每输出行一个 CTA，M=4 时激活行
  要从 L2 重读 4 次（每 word 5 条 load），不是权重带宽瓶颈。**这是
  P2"内核已 M-flat 就够"判断的反例，整行 LDS 激活是达标的必要条件。**

LDS/VGPR 实测（从设备码对象元数据读出，非估算）：生产臂
`RW=1, MS=4`：VGPR **31**、SGPR 50、private **0**（无 spill）、动态 LDS
**20 KiB**（K=5120）→ **3 block/CU**；K=8704 为 34.8 KiB → 1 block/CU。
设计图 §2.2 的交叉点判断（20 KiB → 3 block）成立。

### 2.2 服务端到端（卡 0/1，TP=2，MTP k=3，p512g64 ×3，取 r2/r3）

| 指标 | fp8 生产臂 | int8 wholea | 差 |
|---|---:|---:|---:|
| 步时 ITL（ms） | 57.655 | 50.899 | **−11.72%** |
| 单 token TPOT（ms） | 16.473 | 16.966 | **+2.99%** |
| TTFT（ms） | 403.98 | 306.22 | **−24.20%** |
| 基准吞吐（tok/s，含 TTFT） | 44.378 | 46.529 | **+4.85%** |
| 稳态 tok/s（1000/TPOT） | 60.71 | 58.94 | **−2.91%** |
| 接受长度 | 3.611 | 3.048 | **−15.60%** |

第一轮（r1）TTFT 1.2–1.5 s 是冷启动/首次请求，不计入。两臂都跑在生产
卡 0/1、相同 CLI/env（除 int8 开关与模型），fp8 基线 57.66 ms 与 S104
生产锚点 57.52–57.63 ms 一致。

### 2.3 数值与质量门

| 门 | 定义 | 实测 | 结论 |
|---|---|---|---|
| G1 | 7 真实形状 × M∈{1,3,4,8}，输出 rel ≤3e-3 | 最差 **1.492e-2**（24 格中 22 格 >3e-3） | **红** |
| G2 | 128 token KL ≤1e-2 | 未跑（G1 已红，按纪律停） | — |
| G3 | 4 prompt greedy + 抽检零退化 | 3/3 分叉；1 条语言切换+复读；1 条未按要求作答 | **红** |
| G4 | Δlogprob + 接受长度 | 3.611 → 3.048（−15.6%） | **红（参考项）** |
| G5 | TTFT 不劣、TPOT ±3% | TTFT −24.2%、TPOT +2.99% | 边缘过 |
| G6 | c=2 不劣 +2% | 未跑（G1/G3 已红） | — |

G1 的参考用"同一份 int8 权重反量化 + 未量化 fp16 激活"，即只隔离激活
量化这一项新增误差。脚本：`runs/s105/tools/g1_real_weights.py`，结果
`runs/s105/wpG1_realweights.json`。

### 2.4 权重转换对拍（WP-B1）

- 存量 `/mnt/game/models/Qwen3.8-27B-Channel-INT8-w8a8`：未量化张量与
  FP8 checkpoint **逐字节相同**（embed/norm/conv1d 抽检）；per-channel
  amax 与 fp8 反量化 amax 中位比 **0.9979**；
- 对拍 9 个代表层：rel **1.921e-2 ~ 3.318e-2**（门 1.5e-2）。这不是 int8
  转换误差，而是 **fp8 checkpoint 自身的舍入**（e4m3 每元素最大 6.25%）：
  该 checkpoint 是从原始 bf16 量化的，保真度高于 fp8；
- 从 fp8 重新 per-channel 量化的管线：rel **3.935e-3**，过 1.5e-2 门
  （`tools/dcu/convert_fp8_to_int8.py --mode convert --dry-run`）。
  结论：转换管线合格；存量 int8 checkpoint 可直接用于速度/质量验收。

### 2.5 读取几何（WP-C）

纯读探针（1 GiB，sink 无条件写回并读回校验）：

| 映射 | 最好 GB/s |
|---|---:|
| CPL=1（相邻 lane 连续 16 B，1 KiB 行）、prefetch ring 4 | **770.1**（1024 CTA） |
| CPL=2（每 lane 2 个连续 16 B） | 748.3 |
| CPL=4 | 250.0 |
| 基线 CPL=1、ring 2 | 768.8 |

- **≥750 门用现有 CPL=1 映射就过了（770）**；设计图设想的"每 lane 2–4 个
  连续 16 B"反而更差（CPL=2 −2.8%、CPL=4 −68%），与 S103 的 CPL 结论同向。
  故 P4 关闭：**没有可移植的新映射**；现有几何已在 770/790 屋顶的 97.5%。
- 探针源码：`runs/s105/tools/pure_read_geom.hip`；日志
  `runs/s105/wpC_pureread.log`。

## 3. 施工内容

| WP | 内容 | 产物 |
|---|---|---|
| WP0 | 基线复测、fp16 整行对照、LDS/VGPR 实测 | `runs/s105/wp0_*.json`、`.s105/README.md` |
| WP-B1 | fp8→per-channel int8 转换/对拍工具 | `tools/dcu/convert_fp8_to_int8.py`、`runs/s105/wpB1_*` |
| WP-B2 | int8 sdot4 接管 decode（现有 GEMV 已 M-flat，M=4 实测不达标） | `runs/s105/int8_gemv_base_m14.json` |
| WP-B3 | 新内核 `w8a8_sdot4_gemv_wholea` + 派发 + 数值对拍 | `csrc/rocm/w8a8_sdot4.{cu,hip}`、`gfx906_sdot4.py`、`.s105/arms/build_wholea` |
| WP-C | 纯读几何筛选 | `runs/s105/tools/pure_read_geom.hip` |
| WP-E | 派发定稿：因 G1/G3 红，int8 默认关，不采纳 | 本文件 §1.5 |
| WP-F | 服务验收：p512g64 ×3、3 prompt、0 crash | `runs/s105/bench/`、`runs/s105/quality/` |

新增开关（默认全关，不影响生产）：

```bash
VLLM_DCU_USE_INT8_SDOT4=1          # 选 Gfx906Sdot4Int8 kernel
VLLM_DCU_INT8_WHOLEA=1             # M>=2 走整行内核
VLLM_DCU_INT8_WHOLEA_NT=512        # 512 线程（最优档）
VLLM_DCU_INT8_WHOLEA_ROWS=8        # 每 CTA 8 行 W（=nt/64，rw=1）
VLLM_DCU_INT8_WHOLEA_MAX_KIB=56    # LDS 门（WP0 余量扫描用）
```

## 4. 为什么没采纳（给后续刀的建议）

1. **W8A8 的激活量化是质量瓶颈，不是内核**：G1 只隔离激活量化就到
   1.5e-2；若要 int8 权重 + fp16 激活（W8A16），必须换掉 sdot4（它要求
   两侧 int8），例如 int8 权重零拷贝扩成 fp16 后用 `v_dot2`，或 per-group
   块量化。本刀不做，留给后续设计图。
2. **接受长度比步时更值钱**：步时 −11.7% 但接受长度 −15.6%，净稳态
   −2.9%。任何改变数值的 decode 刀都应先看接受长度，再看步时。
3. **P4 不要重试"每 lane 多 chunk"映射**：CPL≥2 实测更差；读取层已在
   770/790，边际只有 2.5%，而整步收益的大头在计算/搬运。
4. **M=8 的 `down` 是硬门**：68 KiB > 56 KiB，MS=8 只能覆盖 K≤5120 的
   形状；c=2 场景需单独设计（rows=2/MS=4 分段或 split-K）。

## 5. 复现

```bash
cd /home/lyh/z100-vllm
export DTK_ROOT=/mnt/game/host-runtime/dtk2604
source tools/dcu/env.sh
export CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11

# 内核微测
HIP_VISIBLE_DEVICES=0 .venv/bin/python runs/s105/tools/int8_gemv_sweep.py \
  --so .s105/arms/build_wholea/_rocm_C.abi3.so --wholea \
  --shapes mlp.gate_up,mlp.down,gdn.out --ms 2,3,4,8 --nts 256,512 \
  --rows 0,8,16 --out runs/s105/int8_wholea_sweep.json

# 数值对拍 / G1
HIP_VISIBLE_DEVICES=0 .venv/bin/python runs/s105/tools/wholea_parity.py \
  --so .s105/arms/build_wholea/_rocm_C.abi3.so
HIP_VISIBLE_DEVICES=0 .venv/bin/python runs/s105/tools/g1_real_weights.py

# 服务（两臂都跑卡 0/1、端口 8001）
ln -sfn $PWD/.s105/arms/build_wholea/_rocm_C.abi3.so vllm/_rocm_C.abi3.so
DEVICES=0,1 VLLM_DCU_INT8_WHOLEA_NT=512 bash .s105/launch_int8.sh
# 基线：ln -sfn $PWD/.s104/arms/build_mnfix/_rocm_C.abi3.so vllm/_rocm_C.abi3.so
#       MODEL=/mnt/game/models/Qwen3.8-27B-FP8 PORT=8001 DEVICES=0,1 \
#       bash serve_deploy.sh
```

收工状态：`vllm/_rocm_C.abi3.so -> .s104/arms/build_mnfix`（生产臂），
生产单元 inactive，4 卡空闲；`fp8_emu_gemm.{cu,hip}` 未改动
（`3025a283…` / `eb1f914f…`）。
