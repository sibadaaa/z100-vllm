# S108 结果：VGPR 瘦身 + LUT-free widen（fp8 整行激活）——两刀都**证伪**

日期：2026-11-19。施工图：
[`docs/design/z100/s108-wa8-vgpr-lutfree/z100-s108-wa8-vgpr-lutfree-construction.md`](../design/z100/s108-wa8-vgpr-lutfree/z100-s108-wa8-vgpr-lutfree-construction.md)；
设计图：[`...-design.md`](../design/z100/s108-wa8-vgpr-lutfree/z100-s108-wa8-vgpr-lutfree-design.md)；
台账：[`.s108/README.md`](../../.s108/README.md)；原始数据：
[`runs/shape-adapt-20261117/wa8b/`](../../runs/shape-adapt-20261117/wa8b/)；
上游：[S107 结果](z100-s107-wa8-result.md)（fp8 整行 −25%，证伪）。

## 1. 结论（先看）

1. **P1（VGPR 瘦身）达成，但不产生任何收益**：wa8 内核 RW=1/MS=4 从
   **53 → 45 VGPR**（施工图验收线 ≤45），spill 0、private 0，
   `ds_read_u16` 480→320、`ds_read_b128` 24→16、静态指令 2971→2219
   （−25.3%）。但**在唯一可能改变 warp 数的配置上（K=3072/M=4、
   rows=4/nt=256）4 blk/16 warp 与 53 VGPR 时完全相同**——LDS 12.9 KiB、
   65536/13184 = 4.97 → 4 block 是**LDS 封顶**，寄存器不是。
   实测 92.51 µs（S107）→ 92.18 µs（P1），**−0.36%**，即噪声内。
2. **P2（LUT-free 位运算 widen）数值逐位对得上，但慢一个量级**：
   12/12 `torch.equal`（256 码全逐位验证，mismatches = 0），
   A 侧每 (m, chunk) 的 `ds_read_u16` 从 320 降到 64 条（5×），
   代价是 **静态指令 2219 → 8161（3.68×）**，M=4 步时
   **46.98 → 127.73 ms（+172%）**。G-B 门（≤ kill-LUT + 2.0 ms）实测
   **+85.74 ms**，超线 43 倍。
3. **两刀都不采纳、默认关**。新 `.so`（`.s108/arms/build_final`，
   md5 `bcf8ab58…`）在**三个臂（默认 / `WHOLEA_M8=1` / `WHOLEA_M8_LF=1`）
   下都与生产 `.so` 12/12 `torch.equal`**；生产 `.so` 全程未动
   （`9ce7f53d…`），服务在跑、`/health` 200。
4. **施工图预注册的熔断条款直接成立**：A2 的判读语句是"若 P1 ≈ B2（无差）
   → 16→16 warp 不是差异源，熔断成立，整线停"。实测 P1 与 B2 差 −0.36%，
   就是这一条。§2 的 P2 因为依赖 A1/A2"绿"而本不该开工——为把归因钉死到
   底（而不是靠推断），仍完整跑了 G1 与 G-B，代价是两次构建 + 一次交替微测。

## 2. 施工内容（双源同步，`fp8_emu_gemm.cu` +292 / −27 行）

| 位置 | 内容 |
|---|---|
| [`csrc/rocm/fp8_emu_gemm.cu:2362`](csrc/rocm/fp8_emu_gemm.cu#L2362-L2541) | P1：wa8 内核 `kPf` 3→2、删 `vvc[CPL]` 中转（compute-then-refill）、`adx`/`sA` 下标 int64→int32 |
| [`csrc/rocm/fp8_emu_gemm.cu:2545`](csrc/rocm/fp8_emu_gemm.cu#L2545-L2720) | P2：`fp8_emu_gemv_wholea_ms8lf_kernel`（克隆 P1 内核，只换 A 侧 widen 原语） |
| [`csrc/rocm/fp8_emu_gemm.cu:2810`](csrc/rocm/fp8_emu_gemm.cu#L2810-L2874) | `wholea_ms8lf_enabled()`、`launch_gemv_wholea_ms8lf`、`dispatch_gemv_wholea_ms8lf` |
| [`csrc/rocm/fp8_emu_gemm.cu:4498`](csrc/rocm/fp8_emu_gemm.cu#L4498-L4506) | W8A8 dispatch：`LF=1 > M8=1 > stream` 的优先级分支 |
| [`csrc/rocm/gfx906_emu_common.cuh:183`](csrc/rocm/gfx906_emu_common.cuh#L183-L220) | `fp8_to_f16_bits` / `fp8x2_to_f16x2_alu` / `fp8x4_to_f16x2x2_alu` + 8 项 subnormal 常量表（16 B，`__constant__`，不进 LDS） |

`fp8_emu_gemm.hip` 是 gitignore 的本地重链孪生源，同一批 hunk 已同步（仅
`hipLaunchKernelGGL` / `<<<>>>` 写法不同，`diff` 已核）。

与施工图的两处偏差（都有实测支撑）：

1. **P2 没有用 `__clz`**：设计图 §1.2 允许"clz 或 8 项微表"。gfx906 上
   `__clz` 的下沉没能先验证（DTK 头文件路径问题挡了探针构建），而
   8 项微表是 16 B 常量内存、零 LDS、零依赖链——直接选它，符合雷区里
   "别在位技巧上烧构建轮"的纪律。
2. **`__launch_bounds__` 探针做了又删**：为了在 512 线程下把 24 warp 点
   强行做出来，加过 `-DVLLM_WHOLEA_MS8_LB_*` 探针臂；构建后 ISA 显示
   45 VGPR 已由编译器自主给出，探针在数学上等于无效配置（LDS 仍是 4 blk），
   收工前整段删除，不留死代码。

## 3. WP-A1 ISA（`.s108/isa_wa8p1.py`，从 `.so` 的 gfx906 code object 读）

硬件口径同 S107（`runs/shape-adapt-20261117/wa8/hw_probe.txt`，
`torch.cuda.get_device_properties`）：每 CU 64 KiB LDS、65536 VGPR、
2560 线程、warp 64。

| 内核（MS=4，K=5120；stream 是 RW=2，其余 RW=1） | VGPR | spill | private | 动态 LDS | instrs | `ds_read_u16` | `ds_read_b128` |
|---|---:|---:|---:|---:|---:|---:|---:|
| stream（生产 W8A8） | 42 | 0 | 0 B | 8.6 KiB | 1883 | 80 | 32 |
| S107 wa8 | 53 | 0 | 0 B | 20.6 KiB | 2971 | 480 | 24 |
| **S108 P1** | **45** | **0** | **0 B** | 20.6 KiB | **2219** | **320** | **16** |
| S108 P1+LF | 51 | 0 | 0 B | 20.6 KiB | **8161** | **64** | 16 |

- **验收线 G-A 前半（vgpr ≤ 45 且无 spill）达成**，落点正好在设计图
  §1.1 账本的区间下沿（预算 −8..−13 → 落点 40..45）；
- 指令被削掉的主要是 `ds_read_b128`（24→16）与 `ds_read_u16`（480→320）：
  `vvc[]` 的拷贝消失后，编译器把相邻 (c, m) 的 LDS 读合并了；
- **P1+LF 的 51 VGPR 与 3.68× 指令量就是 P2 的墓志铭**：
  widen 从"查表 1 条 ds_read"变成"每 16 码约 10 条标量 VALU"，
  在已经因 LDS 封顶而只有 3 blk/CU 的配置上，VALU 是纯增量。

## 4. WP-A2：熔断判据重跑（S107 欠的那次测量）

配置纠偏照施工图：**K=3072 / M=4 / rows=4 / nt=256**（S107 用
rows=8→nt=512，从构造上就到不了 4 block；这里 12.9 KiB → 4.97 → 4 blk）。

| 臂（3 轮中位，µs，单形状 0.75 GB） | K=3072/M=4 @rows=4/nt=256 | 相对 B0 |
|---|---:|---:|
| B0 stream（生产） | **89.50** | — |
| B2 S107 wa8（VGPR 53） | 92.51 | **+3.36%** |
| **P1（VGPR 45）** | **92.18** | **+2.99%** |
| kill-LUT 参照（1 轮，G8 同口径） | 83.19 | −7.05% |

三臂 3 轮离散度 ≤0.4%（`runs/.../wa8b/r{1,2,3}_{B0r4,B2r4,P1r4}.json`）。

**判读**：P1 与 B2 差 **−0.36%**，落在噪声内。也就是说：

- VGPR 从 53 瘦到 45 **完全兑现**（ISA 可查），但 **warp 数一动没动**——
  K=3072 的 4 block 上限是 LDS（12.9 KiB × 4 = 51.6 KiB < 64 KiB，第 5 个
  装不下），不是寄存器；
- 施工图 §1.1 的预算是诚实的："42 只有 @512 线程能把 K=5120 抬到
  3 blk/24 warp"，而 **K=3072 @256 线程无论 vgpr 53/51/45/42 都是
  4 blk/16 warp**（脚本实算见 §9）。即**在本形状族里 VGPR 根本没有
  可兑换的 warp 额度**，瘦身的收益上限是 0；
- 于是 A2 的熔断条款（"P1 ≈ B2 → 16→16 warp 不是差异源，熔断成立，
  整线停"）**逐字成立**。

## 5. WP-B：LUT-free widen（G1 绿、G-B 红）

### 5.1 G1 数值（**逐位**，不是"误差在门内"）

`.s108/lutfree_probe.py` 先用 Python 把 256 个 e4m3fn 码按位运算重构，
与 host 侧 LUT 逐码比对：**mismatches = 0**
（`runs/.../wa8b/s108_lutfree_check.txt`）。有一个关键细节是脚本抓出来的：
**host LUT 对 0x7F 与 0xFF 都产出 `0x7E00`**（`float('nan')` 转 fp16 丢了
符号），所以 ALU 版也必须对两个码都返回 `0x7E00`——按"保留符号位"写会
在 NaN 上失配 1/256，G1 就会从 `torch.equal` 退回 rel 门（施工图雷区明令
禁止）。

内核侧（`.s107/parity_wa8.py` 口径，3 形状 × M∈{2,3,4,8}，对生产 `.so`
`build_mnfix` 的 dump）：

| 臂（`.s108/arms/build_final` 同一份 `.so`，只换 env） | 结果 |
|---|---|
| 默认（无 env，现役派发） | **12/12 `torch.equal`** |
| `WHOLEA_M8=1`（P1） | **12/12 `torch.equal`** |
| `WHOLEA_M8_LF=1`（P1+LF） | **12/12 `torch.equal`** |
| vs fp32 参考 | rel 2.26e-4 ~ 3.77e-4（门 3e-3） |

### 5.2 G-B 微测（同进程交替，3 轮，9.31 GB/步，M=4）

| 臂 | ms/步（3 轮） | 中位 | 相对 kill-LUT |
|---|---|---:|---:|
| kill-LUT（`.s107/arms/build_wa8_killlut`，16 B A 读、零 widen） | 41.96 / 42.22 / 42.28 | **42.22** | — |
| P1+LF（16 B A 读 + ALU widen） | 128.07 / 127.96 / 127.71 | **127.96** | **+85.74 ms（+203%）** |

验收线是 **P1+LF ≤ kill-LUT + 2.0 ms**。实测 **+85.74 ms，超线 42.9 倍**。

**归因（ISA 可查，不是推测）**：两者 A 侧 LDS 读完全相同（都是每
(m, chunk) 16 B），唯一差别就是 widen 的实现：

| | widen 的代价 | 每 (m, chunk) LDS 读 |
|---|---|---|
| LUT 版 | 1 条 `ds_read_u16`/2 码（4 条/16 码） | 16 B 码 + 32 B 表 = 48 B |
| ALU 版 | ~8–10 条标量 VALU/2 码 | **16 B** |

省下 32 B/（m, chunk）的 LDS，付出的是 **≈40 条 VALU/（m, chunk）**。
这个内核在 M=4 时的瓶颈本来就是"LDS 读 + 依赖链"，而 ALU widen 把一个
带宽问题换成了**指令发射问题**：`instrs` 3.68×、`v_dot2` 不变，于是
VALU 队列成了唯一的新瓶颈。S103 的 kill-LUT 分解（读激活 22%、查表 19%、
乘加 19%，三者串联）早就说明这段路是**多项串联**，砍掉一项不会让另一项
变便宜——这正是"三个阶段串着排队"的又一次实证。

## 6. WP-C：全形状（3 轮交替，rows/nt = 各臂默认）

单位 ms/步（9.31 GB 权重子集），3 轮中位，离散度 ≤1.4%：

| 臂 | M=2 | M=3 | M=4 | M=8 |
|---|---:|---:|---:|---:|
| B0 stream（生产） | **26.74** | **33.50** | **38.04** | **61.66** |
| P1（VGPR 45） | 26.26（−1.8%） | 38.48（+14.9%） | 46.98（+23.5%） | 86.89（+40.9%） |
| P1+LF | 57.35（+114%） | 98.69（+195%） | 127.73（+236%） | 222.40（+261%） |
| B1 fp16 整行（S104 臂，自身最优 rows=16，2 轮） | — | — | **34.68 / 35.09** | — |

- **G2 采纳线 ≤ 33.64 ms（B1 −3%）**：P1 46.98（**超线 39.7%**）、
  P1+LF 127.73（超线 279.7%），**未过**；
- **G3 M=8 ≤ 61.75 ms（B0）**：P1 86.89、P1+LF 222.40，**未过**，
  shape-gate 也就不必讨论放行 M=8；
- 参考行：B1 在同几何（rows=16）下 34.68/35.09（中位 34.89），对照 B0 同
  rows=16 的 34.89/34.65（中位 34.77）—— **fp16 整行在 rows=16 是 +0.33%
  的打平**（S104 记录的 −10.3% 是在 W8A8 入口、rows=8 的对照口径下取得的，
  不要混报）；
- M=2 是唯一 P1 小胜的档（−1.8%，且 B2 在 S107 里也是 −0.8%）：
  MS=2 时整行 LDS 只有 10.3 KiB、占用率高，但 1.8% 在 G2 的 3% 离散度
  门槛内，**不作为采纳依据**。

## 7. 门禁回填（对照施工图 §4）

| 门 | 定义 | 实测 | 结论 |
|---|---|---|---|
| G-A 前半 | P1 `vgpr ≤ 45` 且无 spill | 45 / spill 0 / private 0 B | ✅ |
| G-A 后半 | K=3072/M=4 @256 线程重跑熔断判据 | P1 92.18 vs B2 92.51 µs（**−0.36%**），16→16 warp | ❌ **熔断成立** |
| G1 | 3 形状 × M∈{2,3,4,8} vs 生产 `.so` | 12/12 `torch.equal`（三臂全等） | ✅ |
| G-B | LUT-free ≤ kill-LUT + 2.0 ms | +85.74 ms | ❌（超线 43×） |
| G2 | M=4 加权 ≤ 33.64 ms | P1 46.98、P1+LF 127.73 | ❌ |
| G3 | M=8 ≤ 61.75 ms | 86.89 / 222.40 | ❌（shape-gate 不开） |
| G4 服务 | 仅当 G2 过线 | 未触发 | — |
| G5 零改动 | 生产 `.so` 指纹 `9ce7f53d…`、默认路径逐位 | 未动；默认路径 12/12 逐位 | ✅ |

回归：`tests/kernels/quantization/test_gfx906_fp8_emu.py` +
`..._cpl.py` **254 passed, 1 skipped**（64 s）。

## 8. decode 带宽与 LDS 占用（收尾实测）

**a. 读屋顶**（`tools/dcu/read_ceiling_sweep.py`，卡 2 空闲，1 GiB fp16，
`runs/.../wa8b/read_ceiling.txt`）

| 配置 | GB/s |
|---|---:|
| 最好（read4 512/4 warp = 907.7；read4 1024/8 = 908.8；read1 8192/8 = 906.9） | **906.9 – 908.8** |
| 最差（read1 2048/8 warp = 642.1；read4 512/8 = 644.0） | 642.1 – 644.0 |

即卡 2 可用读上限 ≈ **909 GB/s**（与 S107 台账同口径，复现一致）。

**b. 生产 decode**（现役单元 0/1，TP=2、MTP k=3、p512g64、贪心、3 次）

| 次 | TTFT ms | TPOT ms/token | ITL ms/步 | accept | accept_len |
|---|---:|---:|---:|---:|---:|
| 1 | 404.3 | 16.42 | 57.48 | 87.0% | 3.611 |
| 2 | 389.3 | 16.44 | 57.55 | 87.0% | 3.611 |
| 3 | 400.7 | 16.41 | 57.43 | 87.0% | 3.611 |
| 中位 | 400.7 | **16.42** | **57.48** | 87.0% | 3.611 |

对照 S107 同口径（57.61 ms）：**−0.22%**，在漂移内 —— 本刀对生产
**零影响**（开关默认关，且生产走 W8A16 入口，本刀挂 W8A8）。
按"一步读一遍权重"的等效口径：每 rank 权重 30.87/2 = **15.44 GB**，
**15.44 GB / 57.48 ms = 268.6 GB/s = 读屋顶的 29.6%**。

同口径权重子集的带宽（M=4，9.31 GB/步）：生产 stream **244.7 GB/s**、
P1 198.2、P1+LF 72.9；S105 int8 整行仍是 493.7 GB/s（历史达标线）。

**c. LDS 占用**（wa8 布局 `MS*K + MS*nkb*4`，静态 512 B，脚本实算）

| K | MS | 动态 LDS | 总计 | 占 64 KiB | block/CU（LDS 上限） |
|---:|---:|---:|---:|---:|---:|
| 3072 | 4 | 12.4 KiB | 12.9 KiB | 20.1% | **4** |
| 5120 | 4 | 20.6 KiB | 21.1 KiB | 33.0% | 3 |
| 8704 | 4 | 35.1 KiB | 35.6 KiB | 55.6% | 1 |
| 3072 | 8 | 24.8 KiB | 25.2 KiB | 39.5% | 2 |
| 5120 | 8 | 41.2 KiB | 41.8 KiB | 65.2% | 1 |
| 8704 | 8 | 70.1 KiB | 70.6 KiB | 110.4% | **0（超门，挡回 tiled GEMM）** |

**这张表和 §3 的 VGPR 表要一起读**：K=5120/MS=4 在 vgpr 45 与 42 下都是
3 blk（LDS 3.03 → 3），K=8704 无论 vgpr 都只有 1 blk。**整行激活这条路
一旦进场，占用的天花板就是它自己搬进 LDS 的那 20–35 KiB**，
寄存器瘦身只能把"寄存器封顶"换成"LDS 封顶"，warp 数不会因此增加。

## 9. 判据用的脚本输出（可复现）

`wa8b/isa_*.txt` 是 ISA 原始表；§4/§8 的块数由 `.venv/bin/python` 实算，
输出如下（文中所有占用率数字都出自这一段，无手算）：

```text
K=3072 MS=4: dyn=12672 +512 = 13184 B -> 65536/13184 = 4.97 -> 4 blk
  vgpr=53 @256thr: regs_blk=4  lds_blk=4  thr_blk=10 -> 4 blk = 16 warps
  vgpr=45 @256thr: regs_blk=5  lds_blk=4  thr_blk=10 -> 4 blk = 16 warps
  vgpr=45 @512thr: regs_blk=2  lds_blk=4  thr_blk=5  -> 2 blk = 16 warps
  vgpr=42 @512thr: regs_blk=3  lds_blk=4  thr_blk=5  -> 3 blk = 24 warps（未达）
K=5120 MS=4: dyn=21120 +512 = 21632 B -> 3 blk（vgpr 53/51/45/42 相同）
K=8704 MS=4: dyn=35904 +512 = 36416 B -> 1 blk（vgpr 无关）
```

## 10. 处置与后续

- **不采纳**：`WHOLEA_M8_LF` 与 `WHOLEA_M8` 都默认 0；内核与开关留树
  （默认路径已验 12/12 逐位），回滚 = 没有 env。生产 `.so` 未动，
  `z100-vllm-mtp2` 在跑、`/health` 200。
- **S107 §10 的禁令要升级成更宽的结论**：不只是"别再用整行激活 + 换位宽"，
  而是**"整行激活这条路的两个可调旋钮（位宽、寄存器）都已用到尽头"**：
  - 位宽：fp16（S104）、fp8（S107）都证伪；
  - 寄存器：53 → 45 证伪（本刀），且 LDS 封顶使 warp 数不可兑换；
  - 查表：LDS 表（S107）、global 表（S107-GLOBAL-LUT）、无表 ALU（本刀）
    三条都证伪——**ALU 版最贵**，因为它把带宽问题换成了发射问题。
  这条路上唯一还没被否的，是 §8c 表里"**把整行激活搬出 LDS**"
  （例如 A 直接从 global 按 m 读、靠 L2 复用），但那是另一套访存形态，
  不是本轮任何一张图纸的延伸。
- **仍然是达标线的只有 S105 int8**（493.7 GB/s、M=4 18.86 ms），它的红在
  数值面（激活 int8 量化 1.49e-2）而不是几何面；若要继续追 decode 带宽，
  应从 S105 §4.1 的 **W8A16-int8 权重变体**接（权重 int8、激活留 fp16），
  那才是绕开"激活量化门"的正路。
- **留档**：`.s108/arms/{build_p1,build_p1lf,build_p1lb,build_final}`、
  `runs/shape-adapt-20261117/wa8b/`（`r*_*.json`、`isa_*.txt`、
  `parity_*.pt`、`read_ceiling.txt`、`gb_lf_killut.log`、`wpC_final3.log`、
  `s108_final_numbers.txt`、`s108_lutfree_check.txt`）、
  `runs/s108/bench/prod_anchor_r{1,2,3}.json`。
