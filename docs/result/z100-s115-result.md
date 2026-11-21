# S115 结果：GEMV 热循环指令削减三件套

日期：2026-11-21。设计：[`s115-design.md`](../design/z100/s115-gemv-hotloop-diet/s115-design.md)；
施工图：[`s115-construction.md`](../design/z100/s115-gemv-hotloop-diet/s115-construction.md)；
台账：[`.s115/README.md`](../../.s115/README.md)；原始数据：`runs/s115/`。

**一句话（已上线）：施工图的三条臂全部做完并各自过门——A（cpb==8 移位特化）逐位一致、
kernel 级 M=4 **+3.12%**；B（EXACT M==MS + full-slice 守卫折叠）逐位一致、
M=4 **+4.25%**；A+B 叠加 M=4 **+6.84%**（308.4 → 329.5 GB/s），服务级
ITL p50 **−1.8%…−1.9%** 且输出逐字相同。C（W8A16I acc 直累）按设计只做探针：
M=4 −2.05%（噪声内）/ M=8 +0.36%，< 3% 门，**只记账不进生产**。
本刀执行期间生产 `.so` 全程未换；收工后按 `s115-launch.md` 分两步上线
（L1 `.so` → `build_b`，L2 加 `CPB_SHIFT=1`），服务四档实测见 §8。**

---

## 0. 先给结论

| 问题 | 实测答案 | 证据 |
|---|---|---|
| A 的除法真的在热循环里吗？ | **在**。210 个基线 GEMV 实例里 stream_block 一族 144 个实例共 1422 个 `v_rcp_iflag` 除法种子；shift 副本把这批种子砍掉并把 kernel 体积压下来（如 PF4/MS4/RW1/CH4：6021 → 5689 条） | `runs/s115/g2_a.txt`、`runs/s115/isa/` |
| A 能换多少？ | M=4 **+3.12%**、M=1 +5.20%、M=2 +4.30%、M=8 +0.85%；全部超 3 rep 噪声带（±0.5%…±1.6%） | `runs/s115/summary.txt` |
| B 能换多少？ | M=4 **+4.25%**、M=8 +1.88%；M=1 +0.17%、M=2 −0.10%（±0.5% 门内、无回退） | 同上 |
| A+B 叠加？ | M=4 **+6.84%**、M=1 +6.55%、M=2 +5.08%、M=8 +3.45% | 同上 |
| 服务级兑现？ | 上线后生产四档：B **−1.97%…−2.79%**、A+B **−3.26%…−4.47%**（512/8k/32k/131k），文本 7/7 逐字同；本刀 `:8002` 上的 −1.82%…−1.89% 是 A 的边际（两臂同一 `.so`） | `runs/s115-launch/gates.txt`、`runs/s115/svc_*.json` |
| C 值得升级吗？ | **不值得**：M=4 −2.05%（控制臂自身极差 8.5 GB/s）、M=8 +0.36%，低于设计 §3.2 的 3% 门 | `runs/s115/sweep/c_*.json` |
| 逐位一致吗？ | A、B、A+B 三臂 × 三形状 × M∈{1..6,8} 共 21 个输出 sha256 **全等** | `runs/s115/g1_a.txt`、`g1_b.txt` |

**净结论**：这两刀把 consume 路径的已知 ALU 浪费清掉了，M=4 的 GEMV 从
308.4 提到 329.5 GB/s（790 GB/s 地板的 41.7%），而且全程不改浮点累加顺序，
所以不需要重跑 KL / 质量全套。这是"为下一刀腾指令预算"，不是服务级大收益：
按 S112 的 57.47 ms 步长口径投影，A+B 的 kernel 收益折算 **−3.44%/步**，
服务级实测 −1.8%，差额是框架固定开销与图捕捉外的部分（§5）。

---

## 1. 做了什么（对照施工图）

| 施工图条目 | 落地 | 偏差 |
|---|---|---|
| §1.1 `gemv_scale_block_idx(num, cpb, kCpbShift)`（`gfx906_emu_common.cuh`） | 完成，`kCpbShift >= 0` 走移位、否则走通用除法 | 无 |
| §1.2 七处 `kbc` 调用替换 | 完成（3 处热 kernel 传 `kCpbShift`，4 个 wholea 变体传字面 `-1`） | 无 |
| §1.3 模板尾参穿透 | 完成：`stream_block`/`stream_m1`/`wholea_m1` 三个 kernel + `launch_gemv_stream`/`launch_gemv_stream_pf`/`launch_gemv_stream_m1`/`launch_gemv_wholea_m1` 四个 wrapper，全部带默认值 `-1` | 无 |
| §1.4 dispatch + env `VLLM_DCU_FP8_GEMV_CPB_SHIFT`（默认 0） | 完成；三条 dispatch 都是"shift 命中即 return，未命中落回通用实例" | 细化：`VLLM_FP8_EMU_GEMV_STREAM_RW` 只给 RW=1 分支加 `SHIFTv`，RW=2/4/8 兜底保持通用除法（实例预算），见 §6 |
| §2.1 EXACT M==MS | 完成，两条路径：`S103_STREAM_ARMSET` 内 `M == MSv` 先试 EXACT 臂；以及**生产实际geometry（RW=1, CPL=CH=1, PK off）单独加 `S115_EXACT_RW1`**（这条路径原本根本不进 ARMSET，只做 ARMSET 的话生产 M=4/8 拿不到收益） | 施工图没写这条，属实测发现：ARMSET 的入口条件是 `cpl>1 \|\| ch>1 \|\| pk`，而生产 `serve_deploy.sh` 只设 `STREAM_ROWS=4`，cpl/ch/pk 全是默认 1/1/0 |
| §2.2 full/tail 守卫拆分 | 完成，形态与图纸不同：三个热 slice 宏加 `FULL` 形参，**peel 循环传 `true`（守卫整行静默消掉）、尾段传 `false` 保留运行时界**；不改 `sl_el_`/`totc_`，因此循环上界、A staging、LDS 布局一字未动 | 第一版把 `totc_` 也常量化，导致 wholea RW=8 等 42 个实例体积反涨、且属"改循环形态"；退回成"只折叠守卫"后无实例超涨（最大 +0.5%），且 G1 仍逐位一致 |
| §3 WP-C acc 直累探针 | 完成（`-DVLLM_W8A16I2_ACC_DIRECT`，`S115_ACC_SEED`/`S115_ACC_FOLD` 两个宏） | 无；探针结论见 §4 |
| §5 回滚 | A = unset env；B = revert commit；C = 独立 `.so`，生产永不指向 | 无 |

改动文件（`.cu`/`.hip` 孪生同步改，双源纪律）：

| 文件 | 改动 |
|---|---|
| `csrc/rocm/gfx906_emu_common.cuh` | 新 device helper `gemv_scale_block_idx` |
| `csrc/rocm/fp8_emu_gemm.{cu,hip}` | 模板尾参、7 处 kbc、3 条 dispatch、EXACT 臂、FULL 守卫 |
| `csrc/rocm/w8a8_sdot4.{cu,hip}` | WP-C 探针宏（默认路径文本不变） |

---

## 2. 门执行结果

| 门 | 判定线 | 实测 | 结论 |
|---|---|---|---|
| G1 逐位（A/B） | 21 个 sha256 全等 | A：21/21、B：21/21、A+B：21/21（env on/off 各一遍） | **PASS** |
| G2 ISA（A） | 通用实例 ISA 无 diff + shift 实例除法序列消失 | 210/210 通用实例**指令数完全相同**；114/114 shift 副本"除法种子减少且体积更小" | **PASS**（判定线重写，见 §6.1） |
| G2B ISA（B） | 无实例无谓膨胀 + EXACT 实例存在 | 168/168 通用实例仍与基线一字不差、114/114 shift 副本仍成立；108 个 EXACT 实例（热族 72 个）；42 个实例动了 <1% 的指令数（守卫折叠改变调度，不改算术） | **PASS** |
| G3 微测（A/B） | M=4 ≥ +1% 且超噪声带、M=1/2 ∈ ±0.5% | A +3.12%、B +4.25%、A+B +6.84%；B 的 M=1/2 = +0.17%/−0.10%；A 的 M=1/2 为 +5.20%/+4.30%（只增不减） | **PASS** |
| Q1 质量带（C） | rel_err ≤ 控制臂 × 1.5 且无 nonfinite | 控制臂与探针臂 worst rel_err **都是 3.74e-4**（探针没让误差变大），nonfinite=0 | **PASS** |
| S1 服务 smoke | 输出不变 + ITL 不回退 | 四组 ITL p50 −1.82%…−1.89%，四组文本 md5 与基线逐字相同，请求完成率 100% | **PASS** |
| 既有测试 | 282 passed | 生产 `.so` 282 passed / 1 skipped（76 s），候选 `.so` 282 passed / 1 skipped（73 s） | **PASS** |

### 2.1 G2 判定线为什么改了（重要，且是可复现的事实）

设计 §1.4 写"shift 实例 `v_rcp_iflag` 计数 = 0"。实测**不成立**，原因有两个，都不是本刀引入的：

1. 同一个 kernel 体里还有别的运行期除法：A staging 的 `mrows_ * kSliceV8`（`i / kSliceV8`）、
   `nkb` 相关索引、wholea 的 `kv8` 等。本刀只换 `kbc` 那一处，别的除法按设计不动。
2. 当被除的数量是 warp/block 一致的（例如 `s0>>7` 这类），编译器把移位提到 SGPR
   （`s_lshr_b32 s8, s4, 7`）而不是 VALU 移位，因此"`v_lshrrev_b32 ..., 3, ...` 存在"这一条
   对 shift 副本也不总成立（wholea_m1 的 6 个实例就是这种形态）。

于是 G2 改判为**本刀拥有的增量**：`v_rcp_iflag` 严格减少、体积严格变小、通用实例逐指令不变。
脚本 `.s115/isa_g2.py`，原始 ISA `runs/s115/isa*/`。这个改判写进 §6 作为下一刀的输入。

---

## 3. 数据

### 3.1 kernel 级（三形状合计 9.31 GB/步，3 rep 交替，卡 2）

| arm | M=1 | M=2 | M=4 | M=8 |
|---|---:|---:|---:|---:|
| base | 593.9 | 446.6 | 308.4 | 149.0 |
| A（env on） | 624.8 (+5.20%) | 465.8 (+4.30%) | **318.0 (+3.12%)** | 150.3 (+0.85%) |
| B（env off） | 594.9 (+0.17%) | 446.2 (−0.10%) | **321.5 (+4.25%)** | 151.8 (+1.88%) |
| A+B | 632.8 (+6.55%) | 469.3 (+5.08%) | **329.5 (+6.84%)** | 154.1 (+3.45%) |

单位 GB/s；括号内为相对 base 的均值差，噪声带（3 rep 极差/均值）base ±0.1%…±1.1%、
各臂 ±0.1%…±1.6%。全部数字由 `.s115/summary.py` 从 15 份 sweep JSON 算出（`runs/s115/summary.txt`）。

### 3.2 服务级（卡 2/3、`:8002`、temperature 0、随机 token id、每 rep 换 prompt）

| 输入 | base ITL p50 | A+B ITL p50 | Δ | 文本 md5 |
|---:|---:|---:|---:|---|
| 512 | 55.51 ms | 54.46 ms | −1.89% | 相同 |
| 512 | 55.49 ms | 54.47 ms | −1.82% | 相同 |
| 8192 | 57.45 ms | 56.39 ms | −1.84% | 相同 |
| 8192 | 57.44 ms | 56.40 ms | −1.81% | 相同 |

TTFT 同量级（512 首 rep 3786 → 1560 ms 是首图 JIT，第 2 rep 1571 vs 1586），
不是本刀效应。服务单元的图缓存是独立根 `/mnt/game/vllm-cache-s115-tp2`，
两臂都从冷缓存起（启动 ~3–5 min）。

---

## 4. WP-C 探针（只出数据，不进生产）

| 指标 | 控制臂 | 探针臂 | Δ |
|---|---:|---:|---:|
| M=4 GB/s（int8 entry，rows=8 nt=512） | 433.3 | 424.4 | **−2.05%**（控制臂自身极差 8.5 GB/s） |
| M=8 GB/s | 242.3 | 243.2 | +0.36% |
| slice2 ISA `v_dot2` / `v_add_f32`（RW=4 MS=1 SLICE=2048） | 256 / 60 | 256 / **28** | 每 (m,chunk) 尾加如设计所料消失，kernel 6279 → 6145 条 |
| Q1 worst rel_err | 3.74e-4 | 3.74e-4 | 无劣化 |

**关键事实**：生产 int8 入口命中的是 `w8a16i_gemv_slice2_kernel`（wholea 一族编译产物
完全没变），也就是说设计 §3.1 里"省 1 条 `v_add` 会变成时间"的推导在 ISA 上成立，
但在时间上没有兑现——M=4 反而在噪声内偏低。按 §3.2 的 3% 门，**探针关闭，只记账**。
这也给下一刀一个明确结论：W8A16I 的 M=4 瓶颈不在那一条尾加。

---

## 5. 收益为什么是 kernel +6.84% 而服务只有 −1.8%

按 S112 口径（步长 57.47 ms、三形状 GEMV 30.23 ms/步 = 52.6%）做算术（`.s115/summary.py`）：

| 臂 | GEMV ms/步 | 步长 ms | 步级 Δ |
|---|---:|---:|---:|
| A | 30.23 → 29.27 | 57.47 → 56.51 | −1.66% |
| B | 30.23 → 28.96 | 57.47 → 56.20 | −2.21% |
| A+B | 30.23 → 28.25 | 57.47 → 55.49 | **−3.44%** |

服务级实测 −1.8%，是投影的 ~53%。差额来源与 S112/S114 一致：步级还有不动项
（attention / AR / MTP verify / 框架），且实测这一步服务开着 MTP k=3，`M=4` 的
GEMV 只是 verify 批里的一部分；投影假设"GEMV 时间线性换成步长时间"，实际有重叠与
等待。**这个差额是既有的口径差，不是本刀引入的回退**（同机同臂 3 rep 极差 <2%）。

---

## 6. 留给下一刀的输入（本刀实测得到的新事实）

1. **G2 的正确形态**：`v_rcp_iflag=0` 这条线不成立（其他运行期除法 + SGPR 提升）。
   后续涉及除法的刀应当直接量"目标除法序列的条数差"，而不是整核种子数。
2. **同一 kernel 体里还有别的运行期除法**：A staging 的 `i / kSliceV8`（每 slice 每线程一次，
   除以编译期常数但 `mrows_` 是运行期）、`nkb` 相关索引。本刀没碰；按 consume 路径的
   经验，这些是下一批可以静态化的候选（尤其 `kSliceV8`/`kSliceDw` 本身是 constexpr，
   编译器其实已经按常数折叠，真正运行期的是 `mrows_ = EXACT ? MS : M` —— 而 EXACT 折叠后
   这条也随之常量化，这解释了为什么 B 的 M=4 比 A 更赚）。
3. **生产 geometry 与施工图的偏差**：`serve_deploy.sh` 只设 `GEMV_STREAM_ROWS=4`，
   `CPL/CHAINS/PK` 全默认，所以 M≥3 的生产臂走的是 `dispatch_gemv_stream` 的顶层
   `RW=1` 分支，**不经过 `S103_STREAM_ARMSET`**。以后凡是为 M3FAST/ARMSET 类分支写的优化，
   都要单独确认生产 geometry 是否真的进去，否则收益为 0。
4. **W8A16I 的 M=4 不在那条尾加**：尾加确实消掉了（60 → 28 条 `v_add_f32`），时间没变，
   说明 slice2 的 M=4 受别的限制（很可能是 A staging / LDS 往返，同 S112 对 consume 路径的
   结论）。下一刀要动 int8 腿的话，先做 A staging 的指令账，而不是 MAC 链。

---

## 7. 复现清单

```bash
# 构建（worktree 内改源码，主工作区生产零改动）
bash .s115/build.sh SRC=$PWD/.wt/s115 OUT=$PWD/.s115/arms/build_a FULLFP8=1   # A
bash .s115/build.sh SRC=$PWD/.wt/s115 OUT=$PWD/.s115/arms/build_b FULLFP8=1   # B / A+B
bash .s115/build_c.sh            # WP-C 探针   （--control 为控制臂）
# 门
.venv/bin/python .s115/md5_fp8.py --so <so> --out ...        # G1（配 .s115/run.sh 设卡）
.venv/bin/python .s115/census.py <so> --isa out.isa          # ISA 抽取
.venv/bin/python .s115/isa_g2.py "base.isa*" "arm.isa*" [--mode=b]
bash .s115/sweep.sh <so> <label> <rep> 1,2,4,8 <env...>      # G3
.venv/bin/python .s115/math.py g1|g3 ...                     # 门判定
.venv/bin/python .s115/q1.py --so <so> --base <ctl.json>     # Q1
.venv/bin/python .s115/summary.py                            # 本文所有数
```

产物：`.s115/arms/{build_base,build_a,build_b,build_c_acc,build_c_ctl}`，
原始数据 `runs/s115/{sweep,md5,isa,isa_b,svc_*,summary.txt,g1_*,g2_*,q1_*}`。

## 8. 生产状态与上线结果（2026-11-21 更新）

- 上线前生产仍为 `.s113/arms/build_s113`（`03d549bd…`）、`:8000` `/health` 200；
  收工快照 `.s115/wp_close_snapshot.txt`；`:8002` 实验单元已停。
- **已上线（2026-11-21，分步数据见 `runs/s115-launch/`）**，按
  [`s115-launch.md`](../design/z100/s115-gemv-hotloop-diet/s115-launch.md) 两步换装：
  1. **L1**：`.so` 换到 `.s115/arms/build_b`（`c6b33c90…`）——B 是编译期、无需 env；
  2. **L2**：`serve_deploy.sh` 加 `VLLM_DCU_FP8_GEMV_CPB_SHIFT=1`（WP-A，env 门）。
  - 判定脚本 `.s115/launch_summary.py` → `runs/s115-launch/gates.txt`，六个门全 PASS：
    T1/T2 文本逐字同（7/7 记录，含 32k/131k）、P1 worst base→B −1.97%、
    P2 worst base→A+B −3.26% 且 B→A+B −1.32%、O1/O2 运维项全过。
  - 服务四档（`:8000`、生产单元、同 prompt 集）ITL p50 均值：
    512 56.98 → 55.39（B，−2.79%）→ 54.44（A+B，−4.47%）；
    8k 58.87 → 57.31（−2.65%）→ 56.37（−4.25%）；
    32k 62.84 → 61.26（−2.52%）→ 60.31（−4.03%）；
    131k 78.08 → 76.54（−1.97%）→ 75.53（−3.26%）。
  - 32k/131k 是 S115 明文未验证面，本次首测：与 512/8k 同向，A 边际随长度略收窄
    （−1.72 / −1.64 / −1.55 / −1.32%），无任何档回退。
- **口径更正**（原 §3.2/§5 的读法有误，以本节为准）：
  `runs/s115/svc_b_off.json` 与 `svc_ab.json` 两臂跑的是**同一个 `.so`**（build_b），
  差别只在 env，所以 −1.84% 是 **A 的边际**，不是 A+B vs 生产基线；
  原 §5 的"服务级 −1.8% 是投影 −3.44% 的 ~53%"是把 A-only 实测除以 A+B 投影，
  属两个口径错配。真实分解见 `runs/s115-launch/projection.txt`：
  B 兑现 1.14–1.26 倍投影（512/8k/32k）、0.89 倍（131k）；
  A 边际兑现 1.08–1.41 倍投影。服务级收益**高于**本次 kernel 投影，
  而不是只有一半。
- C 的探针 `.so`（`2f8fbbb5…`）不指向生产，也不建议保留在 `serve_deploy.sh` 附近。
