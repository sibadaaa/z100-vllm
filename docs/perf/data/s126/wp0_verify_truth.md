# S126 WP0 真值复核：verify 面 W8A16 tiled 调用的真实 shape、逐 shape 计时与机制

设计/施工图：[`docs/design/z100/s126-fp8-verify-tiled.md`](../../../design/z100/s126-fp8-verify-tiled.md)
原始输出：本目录（`.txt` 为脚本真实 stdout，`.json` 为逐格数据）
xprof 原始 results：`docs/perf/data/s126/xprof/<shape>/results.txt`（采集脚本 `wp0_xprof.sh`）

**一句话**：设计图把 verify 面归因到 4 个合成 shape、把机制归因到"占用率墙"
（cfg4/BN32 翻倍 CTA → 1.315×）。实测（trace 层数互核 + 全 tile 扫 + xprof）
**两个前提都不成立**：

1. 真实 shape 是 **gate_up 8704:5120 / down 5120:4352 / GDN in_proj_qkvz
   4096:5120 / 行并行 out_proj 5120:1536 / 融合 qkv 3584:5120**（TP4 每卡），
   不是文档里的 qkv 2048 / down 1280:4352 / o_proj 1280:1536；
2. 时间墙不是占用率而是**每个 CTA 的串行 K 链**（≈BN·K·0.9 ns，与 CTA 数、
   N 基本无关，见 §3）。因此 **cfg4（BN32）在真实 shape 上全部回退**
   （**0.886×** 加权回退；trace 权重 0.8866、矩阵权重 0.8864），只有一个
   shape 值得改 tile：gate_up 用 cfg1/BK32，
   **1.335×**。

**WP1 结论：加权 face 90.42/104.05 = 1.1507×，距 1.15× kill line 仅 +0.0007×
（±0.005 噪声带内）= 死平，不构成进 WP2 的依据。本轮按施工图止损，只交付 WP0
真值 + WP1 矩阵 + 机制结论；生产零改动。**

---

## 1. 真实 shape（trace 层数互核，`wp1_verdict.py`）

trace `runs/conc-tp4-20261122/conc8ms32_rank0.*.pt.trace.json.gz`（8 个 engine
step）里 tiled kernel 只有两个模板变体，按单次时长分桶后，**每桶每步的 launch
数**必须等于拥有它的层数——这是不依赖时长指纹的独立证据：

| 桶（单次） | 每步次数 | 层数/步 | 判定 shape（TP4 每卡 N:K） | 配置 |
|---|--:|--:|---|---|
| ~825 us | 65.00 | **64** | MLP 融合 gate_up `8704:5120` | cfg2 BK64/32×64 |
| ~300 us | 69.12 | **64** | MLP down_proj（行并行）`5120:4352` | cfg1 BK32/32×64 |
| ~350 us | 48.50 | **48** | GDN 融合 in_proj_qkvz `4096:5120` | cfg1 |
| ~100 us | 65.00 | **64** | 行并行 out_proj `5120:1536` | cfg1 |
| ~275 us | 12.38 | 16（+4 跨桶） | 全注意力融合 qkv `3584:5120` | cfg1 |

层数来自 `config.json`（64 层、`full_attention_interval=4` → 48 GDN + 16 full）
与 `model.safetensors.index.json` 的张量形状（gate 17408 / up 17408 融合、q
12288 / kv 1024 / GDN in_proj_qkv 10240 + in_proj_z 6144 + in_proj_ba 96）。
每层固定 4 次 tiled，逐层序列（用 `_gdn_mtp_update` / `unified_attention_3d`
当层边界）是：

```
GDN 层:  o/out_proj 5120:1536 (~113us) -> gate_up (~834) -> down (~308) -> in_proj_qkvz (~357)
ATTN 层: o_proj      5120:1536 (~111us) -> gate_up (~835) -> down (~308) -> qkv_fused  (~300)
```

64 层 × 4 = **256 次/步**，与实测 260.0（多出的 4 次属 draft 窗口）一致。
`out_proj` 桶正好 64/步，因为 GDN `out_proj` 与注意力 `o_proj` 的 checkpoint
形状都是 `[5120, 6144]`，TP4 行并行后同为 `5120:1536`。

**275/300 桶是真歧义**：qkv 297 us 与 down 307 us 只差 10 us，25 us 分桶会让
少数 launch 串桶（12.38 vs 16、69.12 vs 64）。两者都保持 auto，判定不受影响。

**与设计图 §1 的差异**（如实声明）：设计图沿用 S125 的合成四 shape（qkv 2048、
down 1280:4352、o_proj 1280:1536），与真实值差 1.5–4×；"gate_up 占 verify 面
52.1%"这个量级仍成立（52.2%）。

## 2. face 口径：104.05 不是漏算，94.13 只是 verify 那半段

S125 记的"94.13 ms/步"是**只有 verify 块**的数字，draft 窗口的 9.93 是另一
行；两者相加 104.06，与整 trace ÷ 8 步的 104.05 只差 0.01（四舍五入）。所以

- 没有漏算。S125 与设计图 §1 的 94.13 + 9.93 是自洽的，只是立项表把
  "verify 面"与"整个 tiled face"混用了；
- **本轮统一用"整个 tiled face = 104.05 ms/步"**。两种分段都收敛到同一个
  总数：窗口法 94.13+9.93=104.06；只取 5 个"满计数步"的 96.11+7.85=103.96。
  差异是分桶边界，不是丢失。

| 口径 | ms/step | 构成 |
|---|--:|---|
| S125 window：verify 块 | 94.13 | 235.6 launch/步 |
| S125 window：draft 窗口 | 9.93 | 24.4 launch/步 |
| 两者相加 | 104.06 | 260.0 launch/步 |
| **整 trace ÷ 8 步（本轮采用）** | **104.05** | 2080 launch / 8 步，与 64 层×4 + draft 4 自洽 |

face 占 C=8 step（149.31 ms）的 **69.7%**。

### 2.1 draft 侧为什么是 4 次/步而不是 24.4

结构上每步只有 **1 个 MTP draft 层**，它跑同样的 4 个线性层 → 4 次 tiled；
verify 是 64 层 × 4 = 256 次。260 = 256 + 4，与实测 260.0 逐字吻合。
S125 窗口法的 24.4 是把 verify 块开头那几次 launch 归到了前一个 draft 窗口
（注解窗与实际 launch 的边界错位），**总量并没有丢**——所以 104.06 与 104.05
能对上。本文件后续一律用"整 trace ÷ 8 步"的口径，避免再出现口径混用。

## 3. 机制：per-CTA 串行 K 链，不是占用率墙（`wp0_chain_calc.py`）

用现役 `.so` 在单卡上直呼 op（`VLLM_DCU_FP8_GEMV_MAX_M=1` 把 M≥2 全部赶到
tiled 臂），二维扫 N 与 K：

| 观测 | 数值 |
|---|---|
| N=128 固定，K 1536→10240 | 93.8→580.9 us，**56.7–61.1 ns/K**（几乎常数） |
| K=5120 固定，N=64…3840 | **293.2→295.1 us**（差 <1%） |
| 同上，N=8704（136 CTA = 2.27 wave） | 823.2 us |
| cfg4（BN32），N≤1920（1 wave 内） | 161–165 us = **BN·K·0.98 ns**（每码 ≈0.98 ns） |
| cfg4，N≥2048（>1 wave） | 320 us（回到 2 倍） |

解读：一个 CTA 处理 `BN` 行、串行过 K，每码成本 **BN=64 时 0.896 ns、BN=32
时 0.983 ns**（`57.36/64`、`31.45/32`，见 `wp0_chain_calc.txt`）；BN 减半并不
让每码变便宜，只是让每个 CTA 少做一半的码，所以单 CTA 时间恰好减半。1 wave
以内总时间 = 单 CTA 时间，与 N 无关。所以：

- **加 CTA（cfg4/BN32）只在"单 CTA 时间本来就更短"时有效**，而 BN32 的
  单 CTA 时间只有一半 → 1.8×，**但只要 N≥2048（BN32 下 64 个 CTA > 60 CU）
  链就要跑两遍，收益立刻归零**（1920→2048：165.1→321.9 us 的实测悬崖）。
  verify 面的 5 个真实 shape 里 N 最小的是 3584（qkv，112 个 BN32 CTA），
  **没有一个在崖下**——所以 cfg4 在这里全线回退，这不是调参问题而是几何
  不匹配。（`in_proj_z 1536:5120` 单独跑确有 1.80×，但生产把 qkv 2560 与 z 1536
  融合成 `in_proj_qkvz 4096:5120` 一次 launch，它已经不在崖下；`kv_proj 256:5120`
  同理被融合进 qkv。）
- **gate_up 的 1.335× 是另一件事**：cfg2（BK64）的 256 线程 × 220 VGPR =
  56320 个 VGPR，超出一个 CU 的 65536/2，**每 CU 只能驻 1 个 CTA**；cfg1
  （BK32）只需 124 VGPR（31744），**能驻 2 个**。136 CTA 在 2.27 wave 下，
  1 CTA/CU 要排 3 轮、2 CTA/CU 只要 2 轮 → 823.2→616.6 us。这也解释了
  xprof 上 gate_up 的 VGPR 是 220 而其余 shape 都是 124。

**xprof PMC（卡 2，M=32，`wp0_counters.txt`）**：

| shape | grid.x | CTA | waves | dur us | Fetch+Write MB | GB/s | GPUBusy | MemUnitBusy | VGPR | LDS B |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| gate_up (auto=cfg2) | 34816 | 136 | 2.27 | 939.7 | 44.05 | 49.2 | 100 | 11 | 220 | 26112 |
| gate_up (cfg1) | 34816 | 136 | 2.27 | 702.5 | 43.89 | 65.5 | 100 | 16 | 124 | 13824 |
| gate_up (cfg2 explicit) | 34816 | 136 | 2.27 | 940.7 | 44.05 | 49.1 | 100 | 11 | 220 | 26112 |
| down_proj 5120:4352 | 20480 | 80 | 1.33 | 351.8 | 21.88 | 65.2 | 100 | 17 | 124 | 13824 |
| GDN in_proj_qkvz 4096:5120 | 16384 | 64 | 1.07 | 412.2 | 20.63 | 52.5 | 100 | 12 | 124 | 13824 |
| out_proj 5120:1536 | 20480 | 80 | 1.33 | 131.5 | 7.94 | 63.3 | 100 | 13 | 124 | 13824 |
| q_proj 3072:5120 | 12288 | 48 | 0.80 | 337.8 | 15.52 | 48.2 | 100 | 11 | 124 | 13824 |
| in_proj_z 1536:5120 (fused away) | 6144 | 24 | 0.40 | 338.1 | 7.92 | 24.6 | 100 | 5 | 124 | 13824 |
| in_proj_z (cfg4) | 12288 | 48 | 0.80 | 185.8 | 7.93 | 44.8 | 100 | 12 | 256 | 33792 |
| gate_up 4352 split (not on face) | 17408 | 68 | 1.13 | 412.6 | 21.91 | 55.7 | 100 | 12 | 124 | 13824 |

（`grid.x` 是线程数 = 256×CTA 数；`CTA = grid.x/256`；`waves = CTA/60`——gfx906
的 CU 数由 `rocminfo` 实测为 60。`FetchSize` 单位 KB，已按 skill 的约定复核：
44.05 MB ≈ gate_up 权重 42.5 MiB + A 重读。`gate_up_cfg36` 与 `gate_up` 逐列
相同，证明 auto 在 N=8704 上确实选的是 cfg2。两行 `in_proj_z` 是"BN32 能赢"
的唯一例子，但它被生产融合掉了。）

读数：**GPUBusy 恒 100、MemUnitBusy 5–17、有效带宽 24.6–65.5 GB/s**（读屋顶
789.7 GB/s 的 3.1–8.3%）——既不是显存墙也不是 LDS 饱和；**H-occ（设计图主假设）
不成立**：down/o_proj/qkv 在 1.33/1.33/0.80 wave 下仍然不随 CTA 数变化
（§3 第一张表）。设计图 §3 的 H-occ 判定条件（waves<1 且 MemUnitBusy 低）虽然
满足，但它预言的"加波就变快"被 cfg4 在 N≥2048 的悬崖直接证伪。

**S125 split-4×MS8 参照臂在真实 shape 上更差**（`wp1_side_gates.txt`）：
gate_up 1.463×、down 1.907×、GDN 1.902×、out_proj 2.008×、qkv 1.888×
（split/tiled，>1 = 变慢）。S125 的"down 1.295× 赚"在真实 down（5120:4352）
上不成立——真实 down 的 N 是 5120 而不是 1280。

## 4. WP1-A：现役 `.so` 全 tile 矩阵（M=24/32，`wp1_matrix.txt`）

每格：直呼 op 100 it（5 次取中位）+ fp64 参考数值门。**所有 tile 与 auto
逐位相同**（`torch.equal` 全 True；BK 变了但 block_k=128 的折算窗口不变，累加
序不变——`wp1_side_gates.txt`），所以路由**不需要数值签收**，设计图 §5 的
"非逐位"前提需要订正。

| shape (N:K) | M | auto | cfg1 | cfg2 | cfg4 | cfg5 | 最优 |
|---|--:|--:|--:|--:|--:|--:|---|
| gate_up 8704:5120 | 32 | **823.2** | 616.6 | 823.0 | 793.2 | 616.6 | cfg1/cfg5 **1.335×** |
| gate_up 8704:5120 | 24 | 818.0 | 609.6 | 818.6 | 775.9 | 609.5 | 1.342× |
| down_mlp 5120:4352 | 32 | 307.1 | 307.1 | 467.9 | 406.8 | 307.1 | auto |
| gdn_qkvz 4096:5120 | 32 | 361.9 | 362.0 | 550.3 | 478.3 | 362.0 | auto |
| out_proj 5120:1536 | 32 | 113.4 | 113.4 | 171.2 | 151.5 | 113.3 | auto |
| qkv_fused 3584:5120 | 32 | 297.2 | 295.9 | 277.8 | 322.1 | 295.7 | cfg2 1.065×（<1.20 门） |

（gate_up 的 823.2/616.6 是 9 轮交错 A/B 的中位，摊布 0.3%/0.4%，
`wp1_gateup_ab.txt`；单趟矩阵给 823.0/616.3 = 1.335×，两者一致。）

**cfg4 在真实 shape 上全线回退**：down 0.76×、GDN 0.76×、out_proj 0.75×、
gate_up 1.04×（N≥2048 悬崖，见 §3）。设计图 §1 预期的 1.315× 只在
N≤1920 的合成 shape 上存在（`wp1_tp2_map.txt` §1：N=1920→2048，165.1→321.9 us，断崖在 60→64 CTA）。

**设计图 kill line 判定**（`wp1_verdict.txt`）：

| 项 | ms/step | 倍数 |
|---|--:|--:|
| 现役 face | 104.05 | 1.0000× |
| 逐 shape 门（≥1.20× 才改）后 | 90.42 | **1.1507×** |
| kill line | — | 1.15×（margin **+0.0007×**） |

即 **死平**：达标量 = 13.63 ms/步（C=8 步 149.31→135.68 ms，聚合
148.3→163.2 tok/s，+10.0%），但这点余量小于 gate_up 单格 ±0.4% 的摊布，
不构成"≥1.15× 才进施工"的充分证据。

## 5. 若采纳（留给下一轮立项的门）

只有一条腿有价值，且门要按 **N 与 VGPR 占用**选，不是按 M 窗口：

```
M in (16, 32]  && block_k == 128 && K % 128 == 0
&& (该 call 的自动 tile 是 cfg2/BN64，即 N >= 6144)  → cfg1 (BK32)
```

依据：N≥6144 时 auto 选 cfg2（大 BM/BN、220 VGPR、1 CTA/CU），136 CTA 排
2.27 wave，换成 BK32 的 124 VGPR 让 2 CTA/CU 重叠。TP2 生产拓扑（每卡
N=17408/8704/10240/6144）实测 **1.450×/1.341×/1.339×/1.518×**
（`wp1_tp2_map.txt` §2），比 TP4 的 1.335× 更大——**下一轮
应在 TP2 部署态重算 face 权重**，那是本轮未做的部分（本轮 trace 只有 TP4 的
C=8 窗口，`runs/s121-window` 的 TP4 C=4 trace 完全没有 tiled 调用）。

## 6. 环境与可复现

```bash
# 全部单卡（卡 2），不需要服务
source .bench/run_env.sh
VLLM_DCU_FP8_GEMV_MAX_M=1 .venv/bin/python docs/perf/data/s126/wp1_matrix.py     # 矩阵
VLLM_DCU_FP8_GEMV_MAX_M=1 .venv/bin/python docs/perf/data/s126/wp1_gateup_ab.py   # 交错 A/B
VLLM_DCU_FP8_GEMV_MAX_M=1 .venv/bin/python docs/perf/data/s126/wp1_verdict.py     # face 权重与 kill line
VLLM_DCU_FP8_GEMV_MAX_M=1 .venv/bin/python docs/perf/data/s126/wp1_tp2_map.py     # N 断崖 + TP2 形状
VLLM_DCU_FP8_GEMV_MAX_M=1 .venv/bin/python docs/perf/data/s126/wp0_chain_calc.py  # 机制算术
.venv/bin/python docs/perf/data/s126/wp0_counters.py                              # xprof 汇总表
bash docs/perf/data/s126/wp0_xprof.sh                                             # xprof 采集（root）
```

**基线测试**（`test_gfx906_fp8_emu.py`，本机）：**241 passed / 2 skipped /
4 failed**。4 个失败分成两类，都是本轮之前就存在的环境态（本轮零代码改动、
`.so` 仍是 `e527b339`）：

| 失败 | 归因 |
|---|---|
| `test_block_gemv_nkb1_spreads_k_over_the_block` | 现役 `.so` 是 S124 P2 之前的构建（S124 台账 §2：该门在 `build_p2` 上 PASS，在旧臂上 89.8 vs 18.3 us FAIL）；本轮测到 89.1 vs 17.7 us，与之逐字吻合 |
| `test_lut_op_matches_device_lut`、`test_prefill_route_traces_under_compile`、`test_apply_weights_w8a16_full_path` | 三者同因：本机栈上 `torch._dynamo.exc.BackendCompilerFailed: inductor ... UnicodeDecodeError: 'utf-8' codec can't decode byte 0x84`（编译缓存/环境问题，与内核无关） |

即"能跑的内核数值门全绿，失败的 4 项与本轮范围无关"。

## 7. 与设计图的差异（需要写回设计图的部分）

| 项 | 设计图 | 实测 |
|---|---|---|
| tiled face ms/step | 94.13（verify 块，draft 另记 9.93） | **104.05**（verify+draft；口径统一，非漏算） |
| 真实 shape | gate_up 8704 / qkv 2048 / down 1280:4352 / o_proj 1280:1536 | gate_up 8704 / down 5120:4352 / GDN 4096:5120 / out_proj 5120:1536 / qkv 3584 |
| 主机制 | H-occ（占用率墙，加 CTA 即变快） | **per-CTA 串行 K 链**（每码 0.90 ns@BN64 / 0.98 ns@BN32），加 CTA 只在 1 wave 内有效，且 BN32 在 N≥2048 断崖 |
| cfg4 预期 | 1.315×（加权） | **0.886×（加权回退）**（trace 权重 0.8866 / 矩阵权重 0.8864）；只有 N≤1920 时 1.8× |
| 最有价值的一腿 | cfg4 全覆盖 | gate_up 单 shape 换 cfg1，**1.335×**（TP2 上 1.45–1.52×） |
| 数值契约 | 非逐位（BK 改变累加序） | **逐位相同**（`torch.equal` 全 True） |
| tiled launch/步 | verify 235.6 + draft 24.4 | **260.0 总**（2080 launch / 8 步），其中 64 层 × 4 线性 = 256 是 verify 整趟，余 4 次属 draft；窗口法把边界上的 launch 记到 draft 侧 |
