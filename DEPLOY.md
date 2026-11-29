# z100 vLLM 生产部署 —— 运维手册

> 服务：`z100-vllm-mtp2`（systemd 系统单元，开机自启，崩溃 15 s 后自动拉起）
> 地址：`0.0.0.0:8000`，鉴权 `/mnt/game/host-serve/api-key`（Bearer token）
> 模型：`/mnt/game/models/Qwen3.8-27B-FP8`，TP=2（S101），`--dtype float16`

## 一、启动链（固化后只有一条）

```
z100-vllm-mtp2.service
  └─ ExecStart: serve_deploy.sh      # env 旋钮唯一真源
       └─ exec: launch_mtp2.sh       # CLI 参数 + DTK/HIP 运行时
            └─ vllm serve ...
```

配置分三层，各管一件事，**不要跨层抄**：

| 文件 | 管什么 | 改动方式 |
|---|---|---|
| `serve_deploy.sh` | 已采纳的 `VLLM_*`/`S59_*`/`KV_DTYPE` 旋钮 | 改默认值或单次 `X=... bash serve_deploy.sh` |
| `launch_mtp2.sh` | `vllm serve` CLI、编译缓存、HCC/DTK 环境 | 一般不动；A/B 用 `COMPILATION_CONFIG`/`SPEC_OFF` |
| systemd 单元 + drop-in | 拉起 serve_deploy；只保留 timeout/dynk/**TP 拓扑**/缓存根 | 有 root 时删 drop-in；**不要在这里设 `MAX_SEQS`**（S118：drop-in 的 `Environment=` 先于脚本默认值生效，会把 TP4 的 8 压回 2） |

S102 起，投机 k、capture sizes、retention 只在 `serve_deploy.sh` 里定义；systemd
drop-in 不再持有 `COMPILATION_CONFIG`（旧值会 shadow k=3 的图形状）。

S118 起 TP 拓扑由 drop-in `tp4-prod.conf`（`TP=4`/`DEVICES`/`VLLM_CACHE_ROOT`）固定，
并发上限与 capture 由 `serve_deploy.sh` 按 TP 条件化生成。**这两层不要互相覆盖**：
在 drop-in 里写 `MAX_SEQS=…` 会静默压掉脚本的 TP 条件默认值。

## 二、常用命令

```bash
bash start.sh              # 启动 + 等 /health + 校验 spec/指纹（~4-8 min）
bash start.sh status       # 单元/端口/健康/.so/指纹 一览
bash start.sh restart      # 重启 + 等健康
bash start.sh stop         # 停止（端口空出，清孤儿 worker）
bash start.sh logs -f      # 跟随日志
bash start.sh config       # 干跑：打印解析后的 env + 命令行（不启动）

# 空闲卡 2/3 上的 TP=2 MTP k=3 独立臂（与生产并存，默认 127.0.0.1:8002）
bash start_tp2_optimal.sh [--no-wait|status|logs|restart|stop]
bash stop_tp2_optimal.sh
```

`stop.sh` 保留为兼容入口（等价 `start.sh stop`）。

## 三、当前采纳栈（2026-11-29，S133）

| 层 | 配置 | 收益 / 说明 |
|---|---|---|
| 投机 | **MTP k=3**（模型自带 `mtp.*`） | S102：单流 56.0 tok/s / 17.9 ms TPOT（同口径 k=2 为 51.9 / 19.3）；线上 M=1→k=3 实测 29.5→43.9 tok/s、TPOT 32.1→20.9 ms |
| 图 | `FULL_DECODE_ONLY`，capture `[1,2,4,8]` | k=3 的 verify 为 4/8 行；k=4（M=5）已撞 GEMV 悬崖 |
| KV | `int8_per_token_head` | KV 容量 1.03M→1.97M token；c=4 TPOT −10%。S118 起 TP4 `MAX_SEQS=8` 下为 **1.821M** token（6.95×@262k，−6.6%）：多并发换走约 6% KV，长上下文单流的代价见 §六 |
| decode attn 内环 | **S106：TP2 放行 int8-KV HIP 内环**（`gate_fix.patch` 已落源码） | 131k ITL 164.64→77.81 ms（−52.7%）、32k −26.5%、8k −10.4%、512 −1.0%；prefill ±0.5% 零变化；接受长度逐组一致。有损数值面（Q int8，greedy 2/8 分叉、logprob max 5.7e-2）2026-11-19 实测签收；回滚 = `git checkout vllm/v1/attention/ops/triton_unified_attention.py`（基线 md5 `184ce428`） |
| prefill GEMM | `VLLM_DCU_PREFILL_INT8_PC=1`，`MIN_M=1024` | S99/S100a：8k −16.9%、32k −19.4%、131k −11.8% |
| attention | HIP inner（decode S53 + prefill S58），3D 门 4096 | 131k kernel 1491→1126 ms |
| 前缀缓存 | `--prefix-match-unit 16` + mamba checkpoint + retention 1632 | 131k 共享前缀+8k 尾 332.7→44.4 s |
| GEMV/AR | S34 栈 + S41 wholea + S40 lm_head + S44 混合融合 | S44 配对 +4.25%/+2.81% |
| GEMV 内环 | **S115：WP-B 编译期**（EXACT M==MS + full-slice 守卫折叠）+ **WP-A env** `VLLM_DCU_FP8_GEMV_CPB_SHIFT=1` | 服务四档 ITL p50：B −2.79/−2.65/−2.52/−1.97%，A 边际再 −1.72/−1.64/−1.55/−1.32%（512/8k/32k/131k，同 prompt 逐字一致）；kernel M=4 308.4→329.5 GB/s（+6.84%）。回滚：A 改 0 + restart，B 需换 `.so` |
| 调度 | Mamba partial-tail stop = 1（S100b B2 否决） | 保住 n-16 checkpoint，多轮 4.5x |
| GEMV rows 几何 | **S117 WP1**：`VLLM_DCU_FP8_GEMV_ROWS_HI=1`（M=5..8 用 rows=8/nt=512） | 逐位一致 49/49；kernel M=8 −14.2%、M=5 −17.3%。需 `build_wp1` `.so`，只开 env 是空操作 |
| GEMV split 路由 | **S117b WP-A**：`VLLM_DCU_FP8_GEMV_SPLIT=1`，`SPLIT_MAX_M=16` | `8 < M ≤ 16` 拆成 ⌈M/8⌉ 次现役 M≤8 快路调用，逐位 63/63（免签收）。同形状 A/B：C=2 step −11.1%、C=4 −14.0%；M=32（C=8）不适用 |
| M=16 单遍内核 | **S133 R2**：`VLLM_DCU_FP8_GEMV_MS16_S512=1` + `.so`→`build_r2` | slice512/depth1 单遍：C=4/8k step **114.7 → 90.3 ms（−21.4%）**、agg **171.7（≥160 门）**、2k C=4 **102.8 → 78.6 ms（−23.5%）**；C=1/C=2 哨兵逐位不变。非逐位面见 §五之二 |
| verify 路由表 | **S133 R1**：`VLLM_DCU_FP8_M16_ROUTE`（**默认 0，未采纳**——R2 支配） | exact (16,5120,1536) 单次 tiled：服务 −2.2%；保留为候选 |
| admission 步长 | **S133**：MBT 8192 → **32768**（launch_mtp2.sh） | 整波 4×8k 一个 admission 步、消除 stagger：每路最低 32.55 → **37.27（最差波）**、agg 门过；代价 64k C=1 冷 prefill TTFT **73.9 → 82.0s（+11%，压 81.92s 旧线）**。回滚 = 改回 8192 + restart（调度侧独立回滚） |
| 显存分配 | **S133**：UTIL 0.85 → **0.93**（launch_mtp2.sh） | 补偿 MBT 32768 激活 workspace 对 KV 的挤占：KV 1,444,770 → **1,727,767**（≥1.70M 门）。回滚同上 |
| AR size 门（S121） | `VLLM_DCU_CUSTOM_AR_MAX_KIB=512`（原 128） | verify 的 320 KiB payload 过门后进 custom push + RMSNorm 融合尾声：C=8 −5.99 ms、C=4 −8.59 ms。有损面 = push/RCCL 归约序（C≤2 逐位不变）。回滚：改回 128 + restart |
| attention 分段（S121） | `VLLM_GFX906_ATTN_DECODE_SEGMENTS=32`（原 0=启发式） | decode/verify split-KV 段数 16→32，attn3d 5.02→4.21 ms/步。有损面 = 分段归约序（C≤2 逐位不变）。回滚：删行或改 0 + restart |
| 小 GEMM 路由（S121） | `VLLM_DCU_SMALLM_GEMM=rocblas`（原 off） | M≤32 走 rocBLAS 取代 triton_matmul：trace 实测 triton_matmul 15.22→0 ms/步，C=4 −9.38 ms、C=8 −0.76；代价 lm_head M=16 +3.99 ms/步已计入。有损面 = 小 GEMM 累加序。回滚：删行 + restart |
| verify cfg 路由（S127） | `VLLM_DCU_FP8_VERIFY_CFG=1`（新增，默认 0） | verify 面 `(16,32] × N≥6144` 的 tiled W8A16 由 auto 的 cfg2（BK64，220 VGPR = 每 CU 驻 1 CTA）改 cfg1（BK32，124 VGPR = 驻 2）：TP4 gate_up 8704:5120 823→617 us/launch（1.335×），服务级 C=8 step **142.20→127.53 ms（−14.67，−10.3%）**、C=4 +0.16（噪声内）、C=1/C=2 逐位不变。**逐位一致、免签收**（`torch.equal` 全 True）。回滚：默认值改 0 + restart（无 `.so` 变更） |
| prefill 多行 attention（S130） | `VLLM_GFX906_ATTN_PREFILL_ROW_HIP=1`（新增，默认 1） | 多行 prefill 步把 int8-KV HIP inner 按行调用、整步归约一次（不再落 Triton 3D）：生产 C=4×8k admission **34.98 → 23.78 s（−32.0%）**、mean-TTFT **31.41 → 21.61 s**，预注册门 29.90 s，余量 8.29 s；单步价 1554–1630 vs 3396–3608 ns/千对（2.2–2.4×）。有损面 = 多行步的归约序（C≥2 本来就不是逐位可复现）；**C=1 贪心 8/8 逐位不变**。回滚：改 0 + restart（纯 python，无 `.so` 变更） |
| 并发上限（S118） | **TP 条件化**：TP4 默认 **8**、其余 **2**；capture 同步 TP4 `[1,2,4,8,16,32]` | TP4 实测 C=8 无冻结/无损坏、C≤2 逐位一致；KV 1.95M→**1.82M** token（6.95×@262k，−6.6%）。回滚 `MAX_SEQS=2 bash serve_deploy.sh` |

`MAX_SEQS` 由 `serve_deploy.sh` 按 TP 条件化持有：**TP4→8、其余→2**
（TP2 的 M=12 损坏判例不变，见 `ms2.conf` 注释）。systemd drop-in
`ms2.conf` 已不再设置 `MAX_SEQS`——drop-in 的 `Environment=` 先于脚本默认值生效，
留着它会用 2 压掉 TP4 的 8。

**改投机 k 时必须同时改三处**（S122 实测，`docs/result/z100-s122-result.md` §6）：
`SPEC_SET`（`num_speculative_tokens`）、`COMPILATION_CONFIG`（capture 集，会被
vLLM 按 `k+1` **向上舍入**，必须保证 `C·(k+1)` 仍是图尺寸）、
`PREFIX_RETENTION_INTERVAL`（必须整除随 k 变的 scheduler block：
k=2/3/4 → **1616/1632/1664**，可用 `runs/s122-m34/k_block_sizes.py` 从模型配置复算）。
只改 `SPEC_SET` 的后果是静默掉档：k=2 且 capture 仍用 `[1,2,4,8,16,24,32]` 时，
C=4 的 verify 被舍到 18 行、越过 `SPLIT_MAX_M=16` 掉进 tiled 腿，
C=4 step **84.0 → 126.4 ms（−33% 吞吐）**。生产 k=3 的 `[1,2,4,8,16,32]`
舍入后正好 `{4,8,16,32}`，不受影响。

策略指纹：**`FP 4f2bd9bfa42442a8`**（S133 后 = R2 臂同环境；S130 为 `2fa249b502f3d287`，S128 为 `295c27503a2a4252`；S133 的 FP 变更 = S512 env + MBT 32768 两个已登记键 + 休眠源码 git_dirty 项，`arms/FP_NOTES.md`）。S130 后原值：S128 为 `295c27503a2a4252`；S127 为 `9e625a523d24f0a2`，S121 为 `271550e94ee188e5`。S128 的变化**不是策略变更**：`tools/dcu/dcu_policy_fingerprint.py` 补了 `MBT` 派生键（`launch_mtp2.sh` L28 的 `--max-num-batched-tokens`）并登记了一直漏登记的 `VLLM_DCU_BF16_GEMV_EXACTM`（S124 起已在生产生效），逐键比对 `FP_FULL` 只多这两项、共享键的 effective/raw 全同、无键移除；`--selftest` 47/48→48/48。`journalctl -u z100-vllm-mtp2 | grep "policy: FP"`）。
S121（2026-11-24）之前是 `47d946a83c9d2cad`，变更来自三项 env 采纳（见 §五之二），
`.so` 未换。**口径提醒**：裸 shell 跑 `PRINT_ONLY=1 bash serve_deploy.sh` 默认 `TP=2`，
渲染出的是 TP2 指纹（如 `7ce80460bdf371f3`），**不是生产值**；生产由 systemd
drop-in 注入 `TP=4 / DEVICES=0,1,2,3`，比对时必须带上这套 env
（`verify_after_apply.sh` 已按此实现并与 journal 记录交叉核对）。
S119（2026-11-23）把树里剩下 **31 个未登记的策略名**全部补进 `KNOBS`，
`--selftest` 从 43/44 变成 **44/44**（覆盖率检查自 S99 起一直 FAIL），
`PRINT_ONLY=1 bash serve_deploy.sh` 的 `FP_FULL` 里**没有任何 `@raw`**。

> 指纹哈希从 S118 的 `4c4a46014ab29fa9` 变成 `47d946a83c9d2cad`，原因是这 31 个
> 名字从 `name@raw=<raw>` 变成了解析后的 `name=<effective>`；逐键比对
> `FP_FULL`，**生效策略没有变化**。以后再看到哈希变化，先按这个顺序查：
> ① 新增/改名的 KNOB ② 从 `@raw` 转正 ③ 真正改了值。
**门口径提醒**：S117b 台账/S118 设计图里的 34.5/51.5/109.4 ms step 锚是
`k=2 + MAX_SEQS=4` 的服务臂口径，生产（k=3/MS=8）同形状实测为
37.5/57.8/120.9 ms；判门必须同 k/MS 形状，见
[`docs/result/z100-s118-result.md`](docs/result/z100-s118-result.md) §4。

## 四、生产 `.so` 与回滚点

`vllm/_rocm_C.abi3.so` 是指向内核变体的符号链接：

| 用途 | 路径 | md5 |
|---|---|---|
| **生产（S133 R2 = build_r2，2026-11-29 采纳）** | `.s133/arms/build_r2/_rocm_C.abi3.so` | `27ac5fed` |
| 回滚 0（S124 P1+P2 = build_p1p2，S132 前生产） | `.s124/arms/build_p1p2/_rocm_C.abi3.so` | `fdb391a8` |
| 回滚 1（S117 WP1 = build_wp1，S118–S130 生产） | `.s117/arms/build_wp1/_rocm_C.abi3.so` | `e527b339` |
| 回滚 2（S115 A+B 生产臂） | `.s115/arms/build_b/_rocm_C.abi3.so` | `c6b33c90` |
| 回滚 3（S115 WP-C acc-direct） | `.s115/arms/build_c_acc/_rocm_C.abi3.so` | `2f8fbbb5` |
| 回滚 4（S113 契约修复） | `.s113/arms/build_s113/_rocm_C.abi3.so` | `03d549bd` |
| 回滚 2（S97 phsr） | `.s97/arms/build_phsr/_rocm_C.abi3.so` | `adba0acb` |
| 回滚 3（S93 dot2） | `.s93/arms/_rocm_C_dot2.abi3.so` | `7d2ed2a2` |
| 回滚 4（S91 kvint8） | `.s91/arms/_rocm_C_kvint8fix.abi3.so` | `5af8b848` |

切换内核（不改代码）：

```bash
ln -sfn /home/lyh/z100-vllm/.s113/arms/build_s113/_rocm_C.abi3.so vllm/_rocm_C.abi3.so
bash start.sh restart
```

**只回 S115 WP-A**（保留 WP-B 内核，不换 `.so`）：把 `serve_deploy.sh` 的
`VLLM_DCU_FP8_GEMV_CPB_SHIFT` 默认值由 1 改成 0 再 restart。

**回 S118 采纳前的行为（三层各自独立，见 S118 结果 §7）**：
1. env 层（无 `.so` 变更）：`VLLM_DCU_FP8_GEMV_SPLIT=0 VLLM_DCU_FP8_GEMV_ROWS_HI=0 bash serve_deploy.sh`；
2. `.so` 层：`ln -sfn /home/lyh/z100-vllm/.s115/arms/build_b/_rocm_C.abi3.so vllm/_rocm_C.abi3.so`；
3. 代码层：`git revert -m 1 1f647abc3a`（本次 merge 是单个 commit）。

**不要用 systemd drop-in 设 `COMPILATION_CONFIG`**：systemd 会剥掉 JSON 双引号，
引擎拿到 `{cudagraph_mode:FULL_DECODE_ONLY,...}` 直接启动失败（2026-11-23 实测）。

**重编或新增内核变体**（宿主 relink、编译门禁、符号校验、换装验收）的完整步骤见
[`BUILD.md`](BUILD.md) §3–§6；本文只负责「用哪个产物」和「怎么切」。

被否决的中间变体已于 2026-11-15 清理（释放 ~2.7 GB），清单与理由见
`docs/result/z100-cleanup-20261115.md`。

## 五、禁令（违反会乱码 / 挂死 / 分叉）

1. **`VLLM_DCU_CUSTOM_AR_FUSION_MLP=1`**（两出口全融合）：piecewise capture 下输出乱码
   （S38 损坏复现），脚本已硬锁 0。
2. **`VLLM_DCU_W8A16_SILU_MUL=1`**：S49 已否决，A 流量翻倍，down GEMV 534→319 GB/s。
3. **`VLLM_QWEN35_EMPTY_CORE_ATTN_OUT=1`**：`core_attn_out` 的 zeros 承重，
   greedy 流会分叉（S45 审计）。
4. **`VLLM_USE_BREAKABLE_CUDAGRAPH=1`**：数值错误 + VM fault，已判死。
5. **生产/ABAB 一律 `FUSION_DEBUG=0`**：debug 分支含数据相关集体操作，会挂死。
6. **不要用 `logprobs` 探测本栈**：会偶发 invalid token id 打死 APIServer（2026-11-15 两次）。
7. **`/stop_profile` 后不要立刻发请求**：本栈出现过 `running=1 / 0 tok/s` 假死。

## 五之二、有损面台账（S121 采纳集合）

> 登记于 2026-11-24（S121）。每一项都是 `serve_deploy.sh` 里一行可覆盖默认值，
> 回滚 = 改回注释里的原值 + restart，不改代码、不换 `.so`。
> 触发增量签收的条件见本台账末节。

### 登记项

| 旋钮 | 原值 → 新值 | 有损面 | 范围 | 材料 | 回滚 |
|---|---|---|---|---|---|
| `VLLM_DCU_CUSTOM_AR_MAX_KIB` | 128 → **512** | push/RCCL 归约序（verify 320 KiB 跨过 128 KiB 门后进 custom push） | C≥4（C≤2 哨兵逐位不变） | runs/s121-window/divergence_cases.md（C=4 全文并排） | 改回原值 + restart（≤10 min） |
| `VLLM_GFX906_ATTN_DECODE_SEGMENTS` | 0（关，走启发式） → **32** | attention 3D 分段数（split-KV 归约分块） | 全部并发（C≤2 哨兵逐位不变） | runs/s121-window/step_c8_kib512.json vs step_c8_kib128.json | 改回原值 + restart（≤10 min） |
| `VLLM_GFX906_ATTN_PREFILL_ROW_HIP` | 新增（无） → **1** | 多行 prefill 步的 attention 归约序（由一次 Triton 3D 归约改为逐行 HIP inner + 一次整步归约） | C≥2（C=1 哨兵 8/8 逐位不变） | runs/s130-row-hip-inner/RESULT.md §7（质量套件两臂 34/35、失败集合相同）+ 2k decode 锚 | 改 0 + restart（≤10 min） |
| `VLLM_DCU_SMALLM_GEMM` | off（triton_matmul） → **rocblas** | M≤32 小 GEMM 累加序（in_proj_a/b N=12、mtp.fc、lm_head M=16 一并改路由） | C≥4；C≤2 哨兵逐位不变；lm_head M=16 单次 2.73 → 4.64 ms（trace 全跨度 +3.99 ms/步，代价已计入净收益） | runs/s121-quality/REPORT.md（套件判级 B）+ 本窗哨兵 | 改回原值 + restart（≤10 min） |
| `VLLM_DCU_FP8_GEMV_MS16_S512`（S133） | 0 → **1**（+ `.so`→build_r2） | M=16 verify 批的 FP32 舍入面（slice512 半窗 staging；rel-L2 ~1.1e-07 vs split） | C=4（M=16 批）；**C=1/C=2 哨兵逐位不变（6/6）**；C=4 贪心 5/8 相同、接受长度 3.682 vs 3.887（已签收） | runs/s133-fp8-m16-shape-routing/{r2_numeric,r2_real_weights,quality/quality_verdict}.json | env 改 0 + restart（内核休眠）；连 `.so` 一起回 = 符号链接改回 build_p1p2 |
| MBT 32768 + UTIL 0.93（S133） | 8192/0.85 → **32768/0.93** | 非数值面（调度+显存）：整波 admission、KV 1,727,767（≥1.70M 门） | 全部请求；C≤2 哨兵逐位不变；**64k C=1 冷 prefill TTFT 82.0s（+11%，压 81.92s 旧线）已如实登记** | runs/s133-fp8-m16-shape-routing/arms/R2M32K*.json + PROD_adopt_*.json | MBT 改回 8192 + UTIL 改回 0.85 + restart |


### 逐项证据

- **MAX_KIB + SEGMENTS**：C=8 `148.99 → 143.00 ms`（-6.00）、C=4 `120.77 → 112.18 ms`（-8.60）；A-B-A（E1→E5→E1b）复现 ±0.05 ms。
- **MAX_KIB 分叉材料**（C=4 全文，gen=512/prompt_tok=2048/同 seeds）：512 自身复跑 **8/8**、128 自身 **6/8**、跨臂 **4/8**；强 case 4 个（seed 7700/7701，两 rep 均分叉且自身臂稳定），两侧均为重复循环的不同分支，无事实翻转、无工具结构损坏。
- **内核级分解**（双 trace，C=4，全跨度 ms/步）：`triton_matmul` **15.219 → 0.000**（−15.219：48 次 in_proj + lm_head）、`nccl` 10.108 → 0.624、`push_AR` 0.117 → 5.826、`norm_math_native` **4.052 → 0.036**（被 AR 融合尾声吸收）、`rocblas_lmhead` 0 → 3.986（SMALLM 的代价）。归因合计 −18.72 ms vs 服务 −18.20 ms（±3%）。
- **SMALLM_GEMM**：C=4 `112.23 → 102.80 ms`（-9.44，E5 臂 vs E1b 复跑）、C=8 `142.98 → 142.24 ms`（-0.75）；采纳候选 E1E5 的复跑为 C=4 102.57 / C=8 142.24（对 E5 差 -0.23 / +0.007 ms，臂间漂移）。
- **基线对照**（生产 env，同批次）：任务命中 C=1 33/35 · C=4 33/35 · C=8 34/35；一致率 C=1vsC=4 74.3%、C=1vsC=8 74.3%（同样不到 A 门 80%）。
- **内容型风险已闭环**：`tool-03` 的 prompt 改为给定数额（640/25/13）后，两臂三档全部原样保留，此前「C=4 稳定给 200」的现象消失——该条不列入本台账。
- **套件判级**（采纳配置，C=1/C=4/C=8）：C=1 工具 20/20、写作 9/10、长文 5/5、C=4 工具 20/20、写作 9/10、长文 5/5、C=8 工具 20/20、写作 8/10、长文 5/5（终局 `result_cand_v2.json`；
三档剩下的失败均为 `write-04` 思考预算吃满，两臂同现）。
- **greedy 一致率**（C=1 参照 vs 被测，终局同批次）：C=4 **71.4%**（首分叉中位 41.5 字符）、C=8 **74.3%**（40.0）。两者都未达 DESIGN §1.4 的 A 门（80%/64），机械判级 = **B**；基线（生产 env）同样只有 74.3% / 74.3%，故「一致率不足」属栈的既有属性。


### 增量签收触发条件

1. 上述任一旋钮的取值变化；
2. 任何改变归约序的内核/路由改动（split、tile、GEMV 几何、attention 分段）；
3. `.so` 换装（采纳时 `build_wp1` / `e527b339`）。

触发后只跑 `runs/s121-quality/run_suite.py` 的相关面，不重复全集。

## 六、排障

- 冷启慢：首次换指纹会重建编译缓存（225 s 属正常；S118 加 capture 16/32 后实测
  215–350 s，仍在上沿内）。
- **KV 容量代价**：TP4 `MAX_SEQS=8` 下 KV 为 1.821M token（MS=2 时 1.95M，−6.6%），
  262k 长上下文单流仍是 6.95× 并发度；若长上下文单流吞吐比多并发更重要，
  `MAX_SEQS=2 bash serve_deploy.sh` 可单独压回而不动其它采纳项。
- **生产图缓存根：已判定"无结论"，不要动**（S119，2026-11-23）。同生命周期三轮交替
  （g2 → fresh → g2，各 3 reps，C=4）：120.86 / 120.99 / 120.93 ms，中位差
  **0.13 ms（0.107%）< 2×轮内极差 0.30 ms**，且小于同根 g2a/g2b 的 0.06 ms。
  S118 记的"111.2 vs 117.8"未能复现——那个 10.8% 漂移是 k=2/MS4 形状的冷启问题，
  生产形状三次冷启只差 0.24%。**重建生产根（=一次 215–346 s 冷启）没有任何
  step 收益**；详见 `runs/s119-m0/CALIBRATION.md` §3。
- 指纹里出现 `@raw`：说明该 knob 没登记进 `tools/dcu/dcu_policy_fingerprint.py`
  的 `KNOBS`。S119 之后**整棵树已无未登记项**，所以再出现 `@raw` 只有一种可能：
  新加了一个策略 env 而没登记（`--selftest` 会同时 FAIL 并列出名字）。
- 端口占用：`qwen-image21` 容器必须保持停止（映射 0.0.0.0:8000）。
- GPU 有占用但无进程：`pgrep -af "VLLM[:]Worker"` 找孤儿 worker，kill -9 后
  `hy-smi` 归零再操作。
- 架构未就绪：启动会以 `VLLM_DCU_GCN_ARCH is not gfx906` 拒绝启动（S89 事故加固），
  等 hymgr 驱动探测完成或显式 `VLLM_DCU_GCN_ARCH=gfx906`。
- DSH/agent 负载影响：每请求 TTFT +~1.7 s（draft 预填），长输出才划算。

## 七、变更历史（细节见对应文档）

| 日期 | 采纳项 | 证据 |
|---|---|---|
| 2026-10-19 ~ 10-27 | S23/S24/S29/S30c/S33/S34 基础栈 | `docs/result/z100-*.md` |
| 2026-11-01 | S44 AR 融合、S45 silu 折入（后回退）、S46 MTP 复役 | `.s44/`、`.s46/mtp-adopt.md` |
| 2026-11-05 | S55 FULL decode graph | drop-in `full-graph.conf` |
| 2026-11-12 | S59 前缀缓存、S89 G2 MS16 | `.s89/` |
| 2026-11-14 | S97 phsr 内核 | `.s97/deploy-adopt.md` |
| 2026-11-15 | S99 int8 prefill GEMM + S100a MIN_M=1024 | `.s99/deploy-adopt.md`、`runs/s100a-minm1024/` |
| 2026-11-15 | S100b B2 否决（tail stop 保持 1） | `runs/s100b-tailoff/RESULT.md` |
| 2026-11-17 | S101 生产切 TP=2 | `/mnt/game/tp2test/REPORT-tp2-vs-tp4.md` |
| 2026-11-17 | S102 TP=2 最优 MTP k=3（capture [1,2,4,8]、retention 1632） | `runs/k-sweep-20261117/RESULT.md`、`runs/tp2-optimal/ADOPT.md` |
| 2026-11-21 | S115 GEMV 热循环指令削减上线（`.so` → build_b + `CPB_SHIFT=1`） | `runs/s115-launch/`、`docs/design/z100/s115-gemv-hotloop-diet/s115-launch.md` |
| 2026-11-23 | S118 三合一采纳：merge `s117b-split-verify`（pytest 242）+ `.so` → build_wp1 + `SPLIT=1`/`ROWS_HI=1` + TP4 `MAX_SEQS=8`/capture 六值 + drop-in 改造（`ms2` 去 MAX_SEQS、`s116-cacc`→`tp4-prod`） | `docs/result/z100-s118-result.md`、`runs/s118-adopt/` |
| 2026-11-28 | **S124 内核换装 + 代码清账**：S123–S130 十个提交入树；`vllm/_rocm_C.abi3.so` → `.s124/arms/build_p1p2`（**`fdb391a8`**，P1 bf16 exact-M GEMV + P2 fp8 nkb==1 防护；P1 换累加序 = 有损面，单元 ≤0.33 ulp、FP8 10/10 逐位）。TP4 拓扑自 S118 起已现役（drop-in `tp4-prod.conf`），本次未动 | `runs/s124-adopt/RESULT.md`（验收：health 200、FP 不变 `2fa249b502f3d287`、G2 mean-TTFT 21.642 s 过、2k 锚重锚 **36.11/56.17/102.90**（C=2 −1.13 ms = P1 收益方向）、质量 C=1 **35/35**（旧 34/35）C=4 34/35（失败移到 S121 已知偶发例 long-04）、C=1 哨兵 7/8（seed 3904 后段刀尖翻转，文本头部一致）；**哨兵基线改锚 `runs/s124-adopt/arms/sentinel_p1p2.json`**；回滚 = 符号链接回 `e527b339` + restart） |
| 2026-11-27 | **S130 采纳：多行 prefill 按行接 int8-KV HIP inner（L2.5）**——`VLLM_GFX906_ATTN_PREFILL_ROW_HIP=1`（新 env，python 门，无内核/`.so` 变更） | `runs/s130-row-hip-inner/RESULT.md`、`docs/result/z100-s130-row-hip-inner-result.md`（C=4×8k admission 34.98→23.78 s −32.0%、mean-TTFT 31.41→21.61 s；C=1 哨兵 8/8 逐位；2k 锚 37.37/56.97/102.63；指纹 `295c27503a2a4252`→`2fa249b502f3d287`，逐键只多这一项）；有损面见 §五之二 |
| 2026-11-27 | **S128 判负：MBT 旋钮不进生产**（`serve_deploy.sh`/`launch_mtp2.sh` 的 MBT 保持 8192）；仅指纹工具补键 | `runs/s128-mbt/RESULT.md`、`docs/result/z100-s128-result.md`（C=4/8k per-stream 27.8→32.5/33.2 但 mean-TTFT 31.4→34.0 s，G2/G5 不过；真墙=多行合步 per-token +15…25%）；指纹 `9e625a523d24f0a2`→`295c27503a2a4252`，逐键只多 `MBT` 与 `VLLM_DCU_BF16_GEMV_EXACTM`，**策略未变** |
| 2026-11-29 | S133：R2 slice512 内核 + MBT 32768 + UTIL 0.93（R1 路由表未采纳，默认 0） | `runs/s133-fp8-m16-shape-routing/RESULT.md`、`docs/result/z100-s133-fp8-m16-shape-routing-result.md`、commit `ad84206584`/`41ee3a070f` |
| 2026-11-26 | **S127 verify cfg 路由**：`VLLM_DCU_FP8_VERIFY_CFG=1`（新 env，python 门，无内核/`.so` 变更） | `.s127/README.md`、`docs/perf/data/s127/`（C=8 142.20→127.53 ms、C=4 +0.16、C≤2 哨兵逐位；指纹 `271550e94ee188e5`→`9e625a523d24f0a2`）；逐位一致免签收 |
| 2026-11-24 | **S121 三项 env 采纳**：`CUSTOM_AR_MAX_KIB 128→512`、新增 `ATTN_DECODE_SEGMENTS=32`、新增 `SMALLM_GEMM=rocblas` | `runs/s121-window/RESULT.md`（C=4 120.77→102.57、C=8 148.99→142.24；C≤2 哨兵逐位不变；指纹 `47d946a83c9d2cad`→`271550e94ee188e5`）；有损面见 §五之二 |
| 2026-11-23 | S119 M0 校准：31 个 `@raw` 转正（指纹 `47d946a83c9d2cad`，selftest 44/44）；T1 腿/rest 表、T2 接受长度矩阵（含文本 prompt 面）、T3 缓存根"无结论" | `docs/result/z100-s119-result.md`、`runs/s119-m0/CALIBRATION.md` |
| 2026-11-23 | S120 P1/rest 归因与测点：**未改生产默认值**；profiler 配方修复（瞬态臂+私端口+新根）；WP1 `MAX_KIB=512` 实测 C=8 −4.70 ms 待签收；WP2 lm_head M=16/32 判负；WP3 段数 32 实测 −1.27 ms 候选 | `runs/s120-p1-rest/RESULT.md`、`profiler_recipe.md`、`WP1_AR.md`、`WP2_LMHEAD.md` |
