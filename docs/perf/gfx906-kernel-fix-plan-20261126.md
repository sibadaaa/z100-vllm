# gfx906 kernel 修复计划（dense GEMV / fp8 去LUT / FastLLM 侧门）

> 依据：2026-11-26 复跑结论（`tools/dcu/gemv-attrib/` 8 个 probe + ISA 对比）。
> 总原则：**不移植 FastLLM kernel**。三处改动全部落在本仓库 + FastLLM 侧一行门。
> 每项独立合入、独立回滚，逐项过 AGENTS.md DCU 流程第 6 步验收门：
> 真实 shape 微测 → 数值对照 → service smoke → 同口径端到端。

## 0. 读码后的三个修正/补充（执行前必读）

1. **fp8 W 侧去 LUT 不需要碰 FastLLM 的位运算，也没有 inf/NaN 陷阱。**
   仓库已有 `fp8x4_to_f16x2x2_alu`（S108 P2，`csrc/rocm/gfx906_emu_common.cuh:209-231`）：
   `fp8_to_f16_bits` 对全部 256 码与 LUT **逐位一致**（子常态走 `kFp8SubnF16`
   常量表，NaN→0x7E00），`.s108/lutfree_probe.py` + torch.equal 门已验证。
   FastLLM 的 trick 在 0x7f/0xff 映射到 480（丢 NaN 处理）、0x78/0xf8 映射到
   ±256，所以**照抄它才会引入精度回退；用我们自己的 ALU 版零精度风险**。
   注意 probe 报告的 "exact=+inf @0x78" 不是我们 LUT 的语义（我们的 e4m3fn
   LUT：0x78→256 有限值、0x7f→NaN），以我们的 256 码全等为契约。
2. **ALU 版只支持 e4m3fn 位布局**（4 exp / 3 man）。e5m2 权重必须继续走 LUT，
   host 侧按 `w.scalar_type()` gate；要覆盖 e5m2 需另写 `fp8_to_f16_bits_e5m2`
   （bias 相同，位映射同样精确，列为后续可选项）。
3. **dense fp16 已有一条 opt-in 流式 GEMV**：`fp16_gemv_stream_m1/mn`
   （S40/S103，`vllm/model_executor/layers/utils.py:649-669`），M=1 ~793 GB/s、
   M=2/4/8 762/648/410 GB/s，但 `VLLM_DCU_FP16_GEMV_STREAM/_MN` 默认 False，
   且限 fp16、N≥2048、K%128==0。本计划先修 `bf16_emu_gemv` 本体（覆盖 bf16、
   窄 N、全形状、无 env 依赖）；流式臂是否转正/扩展 bf16 是合入后的独立决策。
4. per-channel 门**我们这边无需改动**：`gfx906_fp8.py:476` 有上界
   （M≤8→`fp8_emu_gemv`，M>8→tiled GEMM）。n=9/10 交叉点未测，可选补一个
   M=9..12 微测校准 `_GEMV_MAX_M`（不阻塞）。

---

## 0.5 施工记录（2026-11-26，S124）

台账：`.s124/README.md`；探针与原始输出：`docs/perf/data/s124/`、`tools/dcu/gemv-attrib/`。
**施工中两次被实测推翻的假设**先写在最前面，因为它们改变了本计划的取舍：

1. **P2 的「W 侧去 LUT」在现役几何上是回退，不采纳。**
   计划依据的 `fp8_block128_levers.cpp` 用的是 `__half2` 乘加（fp16 累加器）和
   `CTA-stride+tree` 两种变体，其中 ALU 那一列赢了；但把 widen 原语单独搬进
   **我们现役的 warp-per-row 流式几何**（`fp8_emu_stream_widen_ab.cpp`，逐字复刻
   `fp8_emu_gemv_stream_block_kernel` 的 slice body）测出：

   | M | LDS LUT（现役） | 精确 ALU（`fp8x4_to_f16x2x2_alu`） | 无分支 ALU |
   |---|---|---|---|
   | 1 | 0.0657 ms / 339 GB/s | 0.1390 ms / 160 GB/s | 0.1180 ms / 189 GB/s |
   | 2 | 0.0655 / 340 | 0.1421 / 157 | 0.1204 / 185 |
   | 4 | 0.1096 / 203 | 0.1694 / 132 | 0.1475 / 151 |
   | 8 | 0.2564 / 87 | 0.3703 / 60 | 0.3200 / 70 |

   即 ALU 慢 **1.44–2.17×**（M=1 2.12×、M=2 2.17×、M=4 1.55×、M=8 1.44×）：
   `ds_read_u16` 命中 LDS 只要 1 条指令，而 e4m3fn 的位映射是 3–5 条 ALU 且带
   lane 级分支（`fp8_to_f16_bits` 的 `if (e != 0)` 在 warp 内两类 lane 同时
   存在时两边都走）。同一形状下 `fp8_lut_vs_exactm.cpp`
   的 "ALU + exact-M" 列只在它自己的 `fp16 acc` 变体里领先，换成 fp32 dot2 后
   ALU 也输。**结论：W 侧保留 LUT；`-DVLLM_GEMV_W_ALU` 只作为可编译的 A/B 臂
   留在源码里（默认关），不换生产。**

2. **P3 的「合批 launch 1.39×」在 vLLM 侧不成立，但真实收益来源和文档写的不一样。**
   `docs/perf/data/s124/fused_launch_attrib.cpp`（本机 60 CU，实测
   `hipDeviceProperties.multiProcessorCount`）把 4→1 拆成三项：

   | 项 | 实测 |
   |---|---|
   | 4 次空 launch vs 1 次 | 0.0071 → 0.0022 ms，**差 4.9 us** |
   | 4 次独立 GEMV（4096/1024/1024/4096, K=4096, nt=128） | 0.1373 ms / 611 GB/s |
   | 1 次合批 | 0.1066 ms / 787 GB/s（1.29×） |
   | 分成 4 个等宽 grid（2560 各一份）后合批 | 0.1444 → 0.1066（**1.36×**） |

   4.9 us 的 launch 开销只占 137.3 us 的 3.6%，剩下 1.25× 来自**合批后一次
   wave 填满 60 CU、A 行只从 L2 读一次**，不是「省 launch 固定开销」。把 4 个
   grid 都对齐到 CU 整数倍（mode 1）比值不变（1.29×），说明也不是单纯的尾部
   wave 量化——是**每条 warp 的 A 重读**在四路并发时被 L2 命中。所以 §2.5 的解释
   要按这条写回（见 Phase 3）。

---

## Phase 1 — dense GEMV：uint4 双边装载 + 按 M 精确实例化

目标：今天 0.2634/0.4248/0.7009/1.2609 ms（M=1/2/4/8，N=17408 K=5120）
→ 0.2298/0.2707/0.4612/0.7348 ms（probe `dense_gemv_knobs.cpp` 已实测），
M≥2 反超 FastLLM 1.12–1.39×。

**改动（`csrc/rocm/bf16_emu_gemv.cu`，语义不变）**

1. `bf16_emu_gemv_dot2_kernel<MS,…>` 改为按精确 M 实例化：
   `template <int M_, …>`，M_∈1..8 各一份；`launch_dot2` 里 `switch(M)` 分发。
   消掉 `if (m < M)`（:99/:109/:116/:122）——这是 28 条分支、9 条
   `s_waitcnt vmcnt(0)` 的来源；MS 槽位（M=2 跑 4 宽 body）同时消失。
2. 双边 `uint4` 装载（W 行、A 行各一次 16B = 8 元素）。host 侧 gate，不满足
   回落现 dword 路径：
   - `K % 8 == 0`（行字节步长 2K 为 16B 倍数的充要条件，脚本已验证）；
   - `x`/`w` data_ptr 16B 对齐（防 slice 偏移）。
3. smem 归约缓冲按 M_ 分配（M=2 从 4 槽降到 2 槽，occupancy 附带收益）。
4. 先落 **dot2 route（fp16）**，即 probe 验证过的配置；bf16 的 fp32 route
   （:133-184）随后用同一 uint4/exact-M 结构单独改、单独测。
5. 参考实现以 `tools/dcu/gemv-attrib/dense_gemv_knobs.cpp` 为准移植，改完对
   循环体做 ISA diff（预期：`global_load_dwordx4`、每 m 无 `s_cbranch`、
   vmcnt 等待数≈2、instr/MAC 从 8.62 降到 ≤2）。

**验证门**

- pytest（`tests/kernels/test_gfx906_bf16_gemv.py`）：m 参数化补齐 1..8；
  新增 K%8!=0 与非对齐指针回落用例（断言走旧路径且数值不变）。
- bench：`benchmarks/kernels/` 新增 dense decode GEMV bench（不放 tests/），
  M 1..8 × N {512, 1280, 17408} × K {5120, 10240}，报 GB/s 对 read_roof
  789.7 GB/s（`tools/dcu/gemv-attrib/read_roof.cpp`）。
- xprof 旁证：M=1 FetchSize 贴 roof ~98%、MemUnitBusy 饱和。
- service smoke + `vllm bench serve` 同口径 TPOT（固定模型/TP/batch/ctx）。

**结果（S124，采纳）**

- 落地：`bf16_emu_gemv.cu` 新增 `bf16_emu_gemv_dot2_u4_kernel<M_>` /
  `bf16_emu_gemv_f32_u4_kernel<M_>`（M_ = 1..8 各一份，`switch(M)` 分发），
  `u4_gate()`（K % 8 == 0 + x/w 16 B 对齐）不满足时回落旧 MS 槽位路径；
  `VLLM_DCU_BF16_GEMV_EXACTM=0` 是回滚杆。
- ISA（M=8，fp16 passthrough）：432 → **232** 条指令，`s_cbranch` 49 → **7**，
  A/W 载入从 9× `global_load_dword` 变 9× `global_load_dwordx4`，dot2 8 → 32。
  `vmcnt(0)` 9 条（计划预期 2）——编译器给 4 个 A 载入各配了一条等待，
  指令总量与分支数达标，收益与 probe 一致，记录为「未达预期项但不阻塞」。
- **xprof 旁证（本阶段计划的验收门）**：N=17408 K=5120，65 次 dispatch 中位
  —— M=1 281.8 → 270.9 us（632.6 → 658.0 GB/s，80.1 → 83.3% roof）、
  M=8 1778.4 → 896.8 us（100.2 → 198.8 GB/s，12.7 → 25.2%）。
  `FetchSize` 恒为 W 字节的 100.1–100.7%（无多余中间张量读写）；
  `MemUnitBusy` M=8 43 → 92、`L2CacheHit` 53 → 83、`VGPR` 32 → 28、
  `SGPR` 64 → 32 —— 即 M=8 的墙不是 DRAM 而是**取数指令数**，与「uint4 双边
  装载」的假设完全一致。原始输出 `docs/perf/data/s124/xprof_{base,u4}_m{1,8}.txt`。
- 微测（N=17408 K=5120，vs `.s117` 生产臂）：M=1 1.06×、M=2 1.40×、M=3 1.08×、
  M=4 1.50×、M=5 2.03×、M=6 2.16×、M=7 2.14×、M=8 2.07×；窄 N（512/1280）
  1.5–3.2×。绝对带宽的最好单元是 M=1/N=17408/K=10240：674.5 → **743.3 GB/s**
  （read roof 789.7，即 94.1%）；N=17408/K=5120 的 M=1 是 663 → 706 GB/s。
  bf16（fp32 路）同向，1.07–4.70×（48 单元中位 2.7×）。
  两臂共 96 个单元里只有一个 <1.0×（M=3/N=17408/K=10240 的 0.99×，复测 200 次
  为 1.31×，属首轮噪声），其余 95 个 ≥1.06×。
- 数值：exact-M 换的是**每线程元素划分**，fp32 累加序随之改变 —— 32 个 dense 单元
  里 22 个的输出 sha256 与基线不同（计划里这条本来就是 tolerance 门，不是
  `torch.equal`；余下 10 格里 8 格是 N=24 的窄单元、2 格是 bf16 的
  N=1280/K=10240 M=1/2，它们只是**累加序不同、舍入到同一个 fp16 值**，
  不代表两臂走了同一条路径）。与 fp32 参考的偏差两臂相同（fp16 ≤0.37 ulp、bf16 ≤0.31 ulp），
  **臂间**最大差 ≤0.33 ulp / ≤1.1e-1 相对值。
- 服务级（TP4 生产拓扑，`.s124/ab_service.sh`）：`vllm bench serve` p512/g64
  ITL 中位 36.854 → 36.815 ms（−0.11%，噪声内）、TPOT 10.530 → 10.519 ms；
  贪心文本 md5 3/3 **逐字相同**；policy 指纹不变（`271550e94ee188e5`）。
  服务级没测到收益的原因见 §3 的「为什么服务级看不见」——P1 快的是
  unquantized GEMV，而 TP4 生产的 decode 权重腿几乎全是 FP8/W8A16。

**风险/回滚**

- 编译时间：dot2 route 从 3 槽位变 8 实例（fp16 passthrough 8 + bf16 guarded
  8；`range_safe` fast 变体维持 env-only）。TU 编译时间上升可接受，超出再拆。
- VGPR 上升（uint4 staging）→ 看 xprof occupancy/wave 数。
- 回滚：保留旧 MS 槽位 kernel 编译，对齐 gate 不满足自动回落；必要时加
  `VLLM_DCU_BF16_GEMV_EXACTM=0` 强制旧路径。

---

## Phase 2 — fp8 block-128/全部 GEMV：W 侧去 LUT + nkb==1 防护

目标：LUT 项实测 1.17–1.47×（M=1..8，`fp8_block128_levers.cpp` 同几何）。

**改动（`csrc/rocm/fp8_emu_gemm.cu`）**

1. 枚举全部 W 侧 `fp8x4_to_f16x2x2(sl, …)` 调用点（grep 命中 15 处，W 侧：
   :146 plain GEMV、:523 block GEMV、:5108 GEMM、wholea/stream 各臂），换
   `fp8x4_to_f16x2x2_alu`（S108 已给 A 侧换过：:2720-2723）。
   **逐 kernel 换、逐 kernel A/B**，顺序：wholea_ms8lf → wholea_ms8 →
   stream1/2 → block GEMV → plain GEMV/widen_a。
2. e4m3fn gate：host 侧检查 `w.scalar_type()==float8_e4m3fn` 才走 ALU 臂，
   e5m2 保留 LUT 臂（模板 bool 参数即可）。
3. 表完全退出的 kernel 删掉 `sl[256]`/`fp8_lut_stage`/stage 后的
   `__syncthreads()`（每块少一次 barrier + 512B LDS）。
4. **nkb==1 防护**：`fp8_emu_gemv_block_kernel` 的
   `for (kb = t; kb < nkb; kb += nt)`（:507）在 nkb==1 时只剩 thread 0 干活
   （probe `fp8_perchannel_nkb1.cpp`：10 GB/s vs spread-K 291.9 = 29×）。
   加 nkb==1 spread-K 分支（与 vendored FastLLM 副本
   `third_party/gfx906-kernels/src/kernels/fp8_emu_gemm.hip:499` 的补丁同构）。
   今天生产路径踩不到，但这是免费保险。

**验证门**

- 256 码全等：重跑 `.s108/lutfree_probe.py`；pytest 加 ALU-vs-LUT
  `torch.equal` 用例（e4m3fn 全 256 码 + e5m2 走 LUT 臂的 gate 断言）。
- pytest：`tests/kernels/quantization/test_gfx906_fp8_emu.py` 现有矩阵
  （block GEMV/GEMM vs fp32 reference、stream-vs-gemm parity、W8A16 split
  bitwise）全绿即可合入。
- bench：block-128 decode 形状 M 1..8（N=4352/K=5120 shard + N=17408/K=5120），
  预期与本 phase 对应 1.17–1.47×；几何项（warp-per-row）留给 Phase 4。
- service smoke（`VLLM_DCU_USE_FP8_EMU=1`）+ 端到端。

**结果（S124）**

- **第 1/2/3 条不采纳**：W 侧去 LUT 与 e5m2 gate 已实现成可编译臂
  （`-DVLLM_GEMV_W_ALU` + `check_w_alu_dtype()` + `VLLM_GEMV_W_ARM=` 标记），
  但现役几何上 ALU 慢 1.6–2.3×（数据见本文 §0.5 第 1 条），默认**关**。
  `fp8_emu_gemm.cu` 与 `fp8_dequant.cuh` 的 W 侧全部走
  `fp8x4_to_f16x2x2_w()`，切臂只需要一个 define，不用改任何算术。
- **第 4 条（nkb==1）采纳**：`fp8_emu_gemv_block_kernel` 加 spread-K 分支，
  与 vendored FastLLM 副本同构。探针 10.5 → 341.8 GB/s（29–34×）；
  pytest `test_block_gemv_nkb1_spreads_k_over_the_block` 在**旧臂 FAIL**
  （89.8 us vs 18.3 us）、新臂 PASS。
- 数值：`fp8_emu_gemm` 的 42 个 G1 单元里，10 个 FP8 单元（block GEMV ×M、
  W8A16 ×M）与基线**逐位相同**；现有 pytest 矩阵 248 passed / 2 skipped。

**风险/回滚**：streaming 臂多、改动面大 → 严格按第 1 条逐臂 A/B；每臂的
LUT 版本保留到 sign-off 后再删（现有 `wholea_ms8lf_enabled()` 等 env 就是
回滚杆）。

---

## Phase 3 — FastLLM 侧一行 + 文档写回（不阻塞 P1/P2）

1. `src/devices/rocm/gfx906_bridge.cpp:264`：
   `if (n < 1 || m < 32 || (m % 32) != 0 || k < 1)` → 加 `|| n > 8`
   （实测交叉点在 n≈9-10：n=8 vendored 仍快 1.39×，n=10 反转 1.54×）。
2. `test/ops/gfx906LinearTest.cpp` 补 n=128 用例（现只覆盖 n=1/4/8，抓不到）。
3. `docs/fastllm-native-faster-kernels.md` 三处写回：
   - §1 M=1 行 "打平（±10%）" → 实测一致慢 1.13–1.26×
     （`geom_arith_dequant_2x2.cpp`：4096² 0.0454 vs 0.0573 = 1.26×；
     17408/5120 0.2339 vs 0.2634 = 1.13×）；
   - §2.5 合批收益解释 → "消除尾部 wave + A 在 L2 只热一次"
     （618→788 GB/s，贴 789.7 read roof；不是省 launch 固定开销）；
   - §3 根因 → bridge gate 缺 n 上界（本文件 Phase 3 第 1 条）。

**结果（S124，全部完成）**

- `gfx906_bridge.cpp`：门加 `n > 8`，注释写明这是**上界**（decode GEMV），
  不是便利条件。
- `test/ops/gfx906LinearTest.cpp` 新增 `CheckPerChannelGate()`：n =
  1/2/4/8 adapted、9/10/16/128 declined，8/8 PASS；整包 `ALL PASS`。
- 文档写回已落（§1 表、§2.1「M=1 打平」段、§2.5 归因、§3 门、§5 优先级）。
  §2.5 的归因由 `docs/perf/data/s124/fused_launch_attrib.cpp` 支撑：
  4 次空 launch 只差 **4.9 us**（137.3 us 的 3.6%），剩下 1.25× 来自
  合批后一次填满 60 CU + A 在 L2 只热一次；把 4 个 grid 对齐到 CU 整数倍
  （mode 1）比值不变（1.29×），4 个等宽 grid（mode 2）是 1.36×。

---

## 3. 为什么服务级看不见 P1（也给后续优化定性）

这是本计划最重要的一条读数。P1 在微测里把 unquantized decode GEMV 拉到
706–822 us（M≥5 2×），但生产 TP4 的服务级 ITL 只有 −0.11%（噪声内）。
两件事同时成立：

1. **生产 decode 的权重腿几乎全是 FP8**。`serve_deploy.sh` 里
   `VLLM_DCU_USE_FP8_EMU=1` + `VLLM_DCU_FP8_W8A16=1`，28B FP8 checkpoint 的
   q/k/v/o、gate/up、down 都走 `fp8_emu_gemv_*`（W8A16）；`bf16_emu_gemv`
   只在未量化层（lm_head 走 S103 的 `fp16_gemv_stream_mn`、GDN 的
   `in_proj_ba` 走 emu GEMV）被调用。policy 指纹里能直接看到
   `VLLM_DCU_FP16_GEMV_STREAM=1` / `VLLM_DCU_FP16_GEMV_MN=1`。
2. **剩下那部分还被更快的专用臂接管了**。lm_head 的 M=1..8 走
   `fp16_gemv_stream_mn`（S103，762/648/410 GB/s），`bf16_emu_gemv` 只接
   `in_proj_ba`（N=24）这类窄 N 单元，单次几十 us —— 3% 的步时间都不到。

所以 P1 的真实价值是「**取消一条慢路径的上限**」而不是「今天省时间」：任何
不走 W8A16 的部署（bf16/fp16 模型、`VLLM_DCU_FP8_W8A16=0`、或者新架构上
`fp16_gemv_stream_*` 的 gate 不满足时）都直接吃这个 1.06–2.16×。这也解释了
为什么 `VLLM_DCU_FP16_GEMV_MN` 的 gate 值得在 P1 之后重新评估（计划 §0.3 说的
「流式臂是否转正/扩展 bf16 是合入后的独立决策」，现在有了更强的对比对象）。

---

## Phase 4 — 后排（先测量，再决定）

1. **几何 warp-per-row**：只值 1.10–1.31× 且与 Phase 2 耦合；P2 落地后用
   `fp8_block128_levers.cpp` 几何臂重测增量，够大才动 stream 臂结构。
2. **合批 launch**：FastLLM 的 4→1 场景在 vLLM 不成立——QKVParallelLinear
   已合并 q/k/v（4 launch → 2 launch），上限减半。先用 xsys
   `kernel_trace_stats.csv` 量 decode 一步每层实际 launch 序列和 A 的 L2
   重读，有数字再立项。

**S124 对 Phase 4 的实测修正**（数据都在 `docs/perf/data/s124/`）：

1. **几何臂：S124 已用 `fp8_block128_levers.cpp` 量过，方向变了。**
   同一张表里 `warp-per-row` 在 M=4/8 上是 180.9/122.0 GB/s，比
   `CTA-stride+tree`（LUT 141.2/82.1）快 1.28×/1.49×，但两条几何都在
   **ALU widen 下**测得；把 W 侧换回 LUT 后 warp-per-row 没有变（LUT 那一行
   180.9/122.0 与 ALU 完全一致），说明 warp-per-row 的收益**不叠加**
   de-LUT。真要做几何臂，先按 §0.5 的结论把 widen 固定在 LUT。
   **S125 订正（2026-11-26）**：原文"预估增量取 1.28–1.49×"不能当几何增益
   引用——那 1.28×/1.49× 是**探针布局 vs 现役 stream 的差**，两条臂都不暂存 A；
   给 warp-per-row 补上"每 block 暂存一次 A"（`warprow4lds`）后，与现役的差距
   只剩平台期（ISA 上 barrier 9→3、vgpr 46→24，吞吐仍 0.96–1.44×），生产布局
   矩阵加权 oracle 1.098×、形状门 1.009×（`docs/design/z100/s125-fp8-gemv-warprow.md`
   §2/§3-2、`docs/perf/data/s125/`）。
2. **合批 launch：S124 已经把「1.39× 是省 launch 开销」这个前提推翻**
   （见 §0.5 第 2 条：launch 只占 3.6%）。真正的机制是「一次填满 60 CU +
   A 在 L2 只热一次」，而 vLLM 的 2→1 只省一半的 A 重读，预估上限
   **1.13–1.18×**，且需要 `QKVParallelLinear` 之后的算子分组，属调度层，
   **不立项**直到 xsys 证明 decode 一步里 A 的重读占总时间 > 5%。

---

## 顺序与依赖

| 阶段 | 改动 | 预期 | 依赖 |
|---|---|---|---|
| P1 | `bf16_emu_gemv.cu` uint4+exact-M | **实测 1.06–2.16×（microbench）**；服务级 −0.11%（噪声内，原因见 §3） | 无 |
| P2 | `fp8_emu_gemm.cu` W 侧 ALU | **实测 0.43–0.63×（回退，不采纳）** | 无 |
| P2 | `fp8_emu_gemv_block_kernel` nkb==1 防护 | **实测 29–34×（该形状）** | 无 |
| P3 | FastLLM bridge n 上界 + 测试 + 文档 | **完成**：prefill 回收 2.09–3.36×（FastLLM 侧） | 无 |
| P4 | 几何 / 合批 | 几何：**1.28–1.49× 只是探针布局与现役的差，不是可引用增益**（S125 §3-2：对照臂必须是现役 stream；给探针补回"每 block 暂存一次 A"后只剩平台期 0.96–1.44×，加权 oracle 1.098×、形状门 1.009×）/ 合批上限 1.13–1.18× 且不立项 | xsys 数据 |

验收口径统一：microbench 用 `tools/dcu/gemv-attrib/` probe + `benchmarks/kernels/`；
数值对照用 pytest（torch.equal 或既有 tolerance）；端到端 `vllm bench serve`
同模型/TP/batch/ctx 与基线同轮对比；硬件数字一律实测
（read_roof 789.7 GB/s 为本卡当前读屋顶）。
