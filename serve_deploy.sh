#!/usr/bin/env bash
# z100 生产服务 —— 环境旋钮的唯一权威来源（single source of truth）。
#
#   启动链： z100-vllm-mtp2.service -> 本文件 -> launch_mtp2.sh
#   运维：   bash start.sh {start|stop|restart|status|logs|config}
#   日志：   journalctl -u z100-vllm-mtp2 -f
#
# 本文件只收录"已采纳"的配置，每项都写成可覆盖默认值：
#     VLLM_DCU_FP8_GEMV_MAX_M=8 bash serve_deploy.sh   # 单次 A/B
# 回滚 = 去掉/改回对应行 + restart，不改代码、不换 .so（除非该行注明）。
#
# 当前采纳栈（2026-11-21，S115）：
#   MTP k=3 + FULL decode graph [1,2,4,8] + int8_per_token_head KV
#   + prefix cache 16/1632 + S99 int8 per-channel prefill GEMM（MIN_M=1024）
#   + S53/S58 HIP attention inner + S34 GEMV/AR 栈
#   + S106 decode int8-KV HIP 内环 TP2 放行（有损数值面已实测签收）
#   + S115 GEMV 热循环指令削减：WP-B（EXACT M==MS + full-slice 守卫折叠，编译期）
#     + WP-A（cpb==8 移位特化，env VLLM_DCU_FP8_GEMV_CPB_SHIFT）
#   + S117 WP1 M-split rows 几何（env VLLM_DCU_FP8_GEMV_ROWS_HI，M=5..8 用 rows=8）
#   + S117b split 路由（env VLLM_DCU_FP8_GEMV_SPLIT，8<M<=16 拆成 ceil(M/8) 次快路）
#   + S118 TP4 并发解锁（MAX_SEQS=8 + capture [1,2,4,8,16,32]）
#   + S133 M=16 slice512 单遍内核 + MBT 32768 整波 admission + UTIL 0.93
#     （C=4/8k step 90.3ms/agg 171.7；每路最低 37.27；64k C=1 TTFT 82.0s
#     +11%，KV 1.728M——明细见 launch_mtp2.sh MBT/UTIL 注释与
#     runs/s133-fp8-m16-shape-routing/RESULT.md §9）
#   生产 .so：vllm/_rocm_C.abi3.so -> .s133/arms/build_r2（md5 27ac5fed，
#   2026-11-29 S133 采纳：fp8 TU = S132 A1 内核 + S133 slice512 内核，均默认
#   关/由 env 开；其余 TU 用 build_p1p2 对象链接。回滚 = 符号链接改回
#   .s124/arms/build_p1p2/fdb391a8 + restart）
#   回滚点：  .s124/arms/build_p1p2（fdb391a8，S132 前）· .s117/arms/build_wp1（e527b339）
#             · .s115/arms/build_c_acc（2f8fbbb5）· .s113/arms/build_s113（03d549bd）
#
# 注意：systemd drop-in 仍带有同值 Environment=（full-graph/g2-ms16/drain），
# 本文件与之处处同值，因此两种启动路径等价；有 root 后可删 drop-in。
set -u
cd /home/lyh/z100-vllm

# ── 拓扑（S101：2026-11-17 起生产切 TP=2，卡 0/1；另两卡空出）──────────────
# 回滚：把下面一行改回 TP="${TP:-4}" 后 restart（4 卡生产图缓存在 vllm-cache-g2）。
# 实测对照见 /mnt/game/tp2test/REPORT-tp2-vs-tp4.md（TP2 ≈ TP4 单流 72%、c=4 53%）。
export TP="${TP:-2}"
export DEVICES="${DEVICES:-$(seq -s, 0 $((TP - 1)))}"
# ── 并发上限（S118，2026-11-23 采纳：TP 条件化）────────────────────────────
# TP2 判据不变：k>=2 + M=12 verify 批实测损坏（ms2.conf 判例），保持 2。
# TP4 判据：runs/conc-tp4-20261122 实测 C=8 无冻结无损坏、C<=2 逐位一致，
# 放行 8；M=16/32 性能属 S117 内核范畴，本项只解锁运行域。
# 回滚：MAX_SEQS=2 bash serve_deploy.sh（单次）或改本块默认值后 restart。
if [ "${TP}" = "4" ]; then
  export MAX_SEQS="${MAX_SEQS:-8}"
else
  export MAX_SEQS="${MAX_SEQS:-2}"
fi

# ── 运行时 / 图缓存 ─────────────────────────────────────────────────────────
# S89 G2：MS16 臂的 graph cache 必须与旧根隔离，否则加载到 t1int8 期图。
# S101：图缓存含 all-reduce world size 与每卡分片 shape，跨 TP 复用会静默加载
# 旧图（S89 事故模式），因此按 TP 选根，并强制覆盖 drop-in 里的
# Environment=VLLM_CACHE_ROOT=/mnt/game/vllm-cache-g2。
case "${TP}" in
  2) export VLLM_CACHE_ROOT="/mnt/game/vllm-cache-tp2" ;;
  4) export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/mnt/game/vllm-cache-g2}" ;;
  *) export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/mnt/game/vllm-cache-tp${TP}}" ;;
esac
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-2400}"
# S51：90k prefill 的 conv1d 深在飞窗口会卡死计算环，逐 conv drain。
export VLLM_GFX906_CONV_PREFILL_DRAIN="${VLLM_GFX906_CONV_PREFILL_DRAIN:-1}"
# S55：FULL decode graph 下关 dyn-k（LO=0），否则 verify 行数抖动。
export VLLM_S24_DYNK_LO="${VLLM_S24_DYNK_LO:-0}"

# ── 投机（S102，2026-11-17 采纳：TP=2 最优 = MTP k=3）───────────────────────
# 依据 runs/k-sweep-20261117/RESULT.md（同权重/同图、只改 k）：
#   k=2 -> 51.9 tok/s / 19.3 ms TPOT；k=3 -> 56.0 / 17.9；k=4（M=5）45.5 / 22.0。
#   k=3 的 verify 是 4 行，仍在 GEMV 快路；k=4 的 5 行撞内核悬崖（step +49%）。
# capture 跟着 verify 行数走（MAX_SEQS=2：draft 1/2 行 + verify 4/8 行）。
# retention 必须整除 scheduler_block_size：k=3 -> 1632（k=2 是 1616）。
_S102_SPEC='{"method":"mtp","num_speculative_tokens":3}'
# S118：capture 跟着 verify 行数走。TP4 的 MAX_SEQS=8 会组出 M=32 verify 批
# （draft 8 行 + verify 32 行），故级联到 32；TP2 保持 S102 的 [1,2,4,8]。
case "${TP}" in
  4) _S118_GRAPH='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32]}' ;;
  *) _S118_GRAPH='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' ;;
esac
export SPEC_SET="${SPEC_SET:-${_S102_SPEC}}"
export COMPILATION_CONFIG="${COMPILATION_CONFIG:-${_S118_GRAPH}}"
export PREFIX_RETENTION_INTERVAL="${PREFIX_RETENTION_INTERVAL:-1632}"

# ── 自定义 all-reduce（S33/S34，PCIe-only 4 rank）────────────────────────────
export VLLM_DCU_CUSTOM_AR="${VLLM_DCU_CUSTOM_AR:-1}"
# gfx906 上 IPC buffer 必须细粒度分配，否则 AR 直接失败。
export VLLM_DCU_CUSTOM_AR_ALLOC="${VLLM_DCU_CUSTOM_AR_ALLOC:-finegrained}"
export VLLM_CUSTOM_ALLREDUCE_ALGO="${VLLM_CUSTOM_ALLREDUCE_ALGO:-oneshot}"
# S34-WP2 AR size 门：128 KiB 是 push 微基准甜点（c4 −4.6 ms/step）。
# S121（2026-11-24 采纳，签收记录见 runs/s121-window/RESULT.md §10）：
# verify 的 320 KiB payload 跨过 128 KiB 门后进 custom push +
# RMSNorm 融合尾声，C=8 -5.99 ms / C=4 -8.59 ms（trace 归因见
# runs/s121-window/attribute_adopt.txt）。有损面 = push/RCCL 归约序。
# 回滚 = 改回 128 再 restart。
export VLLM_DCU_CUSTOM_AR_MAX_KIB="${VLLM_DCU_CUSTOM_AR_MAX_KIB:-512}"

# ── GEMV / GEMM 路由（decode 小 batch）──────────────────────────────────────
export VLLM_DCU_FP8_GEMV_STREAM_ROWS="${VLLM_DCU_FP8_GEMV_STREAM_ROWS:-4}"  # S34-WP3
export VLLM_DCU_FP8_GEMV_M1="${VLLM_DCU_FP8_GEMV_M1:-1}"
# S121（2026-11-24 采纳）：M<=32 的小 GEMM 走 rocBLAS 而不是 triton_matmul。
# trace 实测 triton_matmul 15.22 -> 0 ms/步（48 次 in_proj N=12 占 12.7，
# lm_head 占 2.5）；代价是 lm_head M=16 被同一条规则切到 rocBLAS +3.99 ms/步，
# 净收益已扣除（C=4 -9.44 ms）。有损面 = 小 GEMM 累加序（C<=2 逐位不变）。
# 回滚 = 删掉本行（= off）再 restart。
export VLLM_DCU_SMALLM_GEMM="${VLLM_DCU_SMALLM_GEMM:-rocblas}"

# S89 G2：M=12（MTP verify 形状）走 EXACT 流式臂；内核上限会 clamp 成 8。
export VLLM_DCU_FP8_GEMV_MAX_M="${VLLM_DCU_FP8_GEMV_MAX_M:-16}"
export VLLM_DCU_FP8_GEMV_WA="${VLLM_DCU_FP8_GEMV_WA:-1}"            # S41-A1 wholea
# S115 WP-A：cpb==8 移位特化（G1 逐位一致；kernel M=4 +3.12%，A 边际 +2.49%）。
# 服务级 A 边际实测 ITL −1.84%（runs/s115-launch/）。回滚 = 默认值改 0 再 restart。
export VLLM_DCU_FP8_GEMV_CPB_SHIFT="${VLLM_DCU_FP8_GEMV_CPB_SHIFT:-1}"
# S117 WP1 候选（**默认关**）：rows 覆盖只作用于 M<=4（单流 decode），M=5..8 的
# verify 批回到 auto 规则的 rows=8/nt=512。逐位一致（G1 49/49），kernel 级
# M=8 −14.2%、M=5 −17.3%；服务级 C=2（M=8 verify）step −10.0%、tok/s +7.4%，
# 6/6 输出逐字相同（runs/s117-ms64/svc/）。采纳 = 本行默认值改 1 + 把
# vllm/_rocm_C.abi3.so 指向 .s117/arms/build_wp1（e527b339）+ restart；
# 只开这个 env 而不换 .so 是空操作（现役 .so 里没有这个旋钮）。
export VLLM_DCU_FP8_GEMV_ROWS_HI="${VLLM_DCU_FP8_GEMV_ROWS_HI:-1}"
# S117b split 路由（采纳默认 1）：8 < M <= SPLIT_MAX_M 的 verify 批拆成
# ceil(M/8) 次现役 M<=8 快路调用，逐位等于分段单调用（G1 63/63，免签收）。
# 服务实测 C=4 step 132.1->109.4 ms（-17.2%）、C=2 -9.1%（runs/s117b-split/）。
# M=32（C=8@MS8）不适用（x0.97）——SPLIT_MAX_M=16 默认即实测边界。
# 回滚 = 默认值改 0 再 restart（无 .so 变更）。
export VLLM_DCU_FP8_GEMV_SPLIT="${VLLM_DCU_FP8_GEMV_SPLIT:-1}"
# S133（2026-11-29 采纳）：M=16 verify 批走 slice512/depth1 单遍内核
# （python 门同读本 env；内核门同名）。服务 C=4/8k step 114.7 -> 90.3 ms
# （-21.4%）、agg 164.6（+28.6%）；非逐位（rel-L2 ~1.1e-07 vs split，
# C=1/C=2 贪心哨兵逐位不变、C=4 独立签收）。生产 .so 同步换
# .s133/arms/build_r2（27ac5fed）。原始数据 runs/s133-fp8-m16-shape-routing/。
# 回滚 = 默认值改 0 + .so 符号链接改回 .s124/arms/build_p1p2（fdb391a8）
# + restart（两步可独立）。
export VLLM_DCU_FP8_GEMV_MS16_S512="${VLLM_DCU_FP8_GEMV_MS16_S512:-1}"
# S127（2026-11-26 采纳，签收记录见 .s127/README.md）：verify 面 (16,32] × N>=6144
# 的 tiled W8A16 从 auto 的 cfg2（BK64，220 VGPR = 每 CU 驻 1 CTA）改 cfg1
# （BK32，124 VGPR = 驻 2）。TP4 gate_up 8704:5120（verify M=32，正是生产批）
# 823 → 617 us/launch；服务级 C=8 step 142.20 → 127.53 ms（−14.67 ms，−10.3%），
# C=4 102.36 → 102.52（+0.16，噪声内），C=1/C=2 贪心逐位不变。
# 数值面：逐位一致（同 block_k=128 折算窗口、同 fp32 累加序，torch.equal 全 True），
# **免质量签收**。回滚 = 默认值改 0 再 restart（无 .so 变更）。
export VLLM_DCU_FP8_VERIFY_CFG="${VLLM_DCU_FP8_VERIFY_CFG:-1}"
export VLLM_DCU_FP16_GEMV_STREAM="${VLLM_DCU_FP16_GEMV_STREAM:-1}"  # S40-B1 lm_head
# S103 WP-D：M=2..8 的 lm_head 单趟读（同一份权重只读一遍）。
# 服务级实测：step 58.88 → 57.72 ms（-1.95%），TPOT 15.77 → 15.47。回滚 = 设 0。
export VLLM_DCU_FP16_GEMV_MN="${VLLM_DCU_FP16_GEMV_MN:-1}"
# 禁令（S45 审计）：
#   VLLM_DCU_W8A16_SILU_MUL=1 已在 S49 否决（A 流量翻倍，down GEMV 534->319 GB/s）；
#   VLLM_QWEN35_EMPTY_CORE_ATTN_OUT=1 会使贪心流分叉（core_attn_out 的 zeros 承重）。

# ── AR 融合（S44-A4 混合臂）─────────────────────────────────────────────────
export VLLM_DCU_CUSTOM_AR_FUSION="${VLLM_DCU_CUSTOM_AR_FUSION:-1}"
# 全融合（=1）在 piecewise capture 下输出乱码（S38 损坏复现），硬锁 0。
export VLLM_DCU_CUSTOM_AR_FUSION_MLP=0

# ── attention 内核（S53/S58/S80/S81）────────────────────────────────────────
export VLLM_GFX906_ATTN_DECODE_HIP_INNER="${VLLM_GFX906_ATTN_DECODE_HIP_INNER:-1}"
export VLLM_GFX906_ATTN_PREFILL_HIP_INNER="${VLLM_GFX906_ATTN_PREFILL_HIP_INNER:-1}"
# S80/S81：split-KV(3D) prefill 门 16384 -> 4096（8k −14.7%，16k −7.2%）。
export VLLM_GFX906_ATTN_PREFILL_3D_MIN_CTX="${VLLM_GFX906_ATTN_PREFILL_3D_MIN_CTX:-4096}"
# S121（2026-11-24 采纳）：decode/verify 的 split-KV 分段数 16->32。
# trace 实测 attn3d 5.02 -> 4.21 ms/步（-0.82），C=1/C=2 哨兵逐位不变。
# 回滚 = 删掉本行（或改 0 = 回到启发式）再 restart。
export VLLM_GFX906_ATTN_DECODE_SEGMENTS="${VLLM_GFX906_ATTN_DECODE_SEGMENTS:-32}"

# S130（2026-11-27 采纳）：多行 prefill 步按行调用 int8-KV HIP inner（L2.5）。
# S129 证明多行 prefill 步只能落 Triton split-KV(3D)，同一份因果注意力的代价
# 是 HIP inner 的 2.2–3.6×；而 HIP 内核的门是 `num_seqs==1`。L2.5 不重建 .so：
# 把步张量按行切片（q[token 段]、block_table[r]、seqused_k[r]、cu_seqlens[r:r+2]），
# 逐行调用同一个内核，再对整步做一次 reduce_segments。
# 数值/性能：与逐行单行调用逐位相同（runs/s130-row-hip-inner/spike_views.py，
# 7 组几何含混合 prior/16-token 尾步）；单步价 1554–1630 ns/千对 vs Triton 3D
# 3396–3608（2.2–2.4×）；生产 C=4×8k admission 34.98 -> 23.78 s（-32.0%），
# mean-TTFT 31.41 -> 21.61 s（G2 ≤29.9 s 过门）；C=1 贪心 8 种子逐位不变。
# 注意：新调用点的 reduce 必须用 TILE_SIZE=16（内核 kTile），用 32 会在
# 17≤seq_len≤288 丢掉尾段；单行路径与 decode 路径零改动。
# 回滚 = 本行改 0 再 restart（纯 python，无 .so 变更）。
export VLLM_GFX906_ATTN_PREFILL_ROW_HIP="${VLLM_GFX906_ATTN_PREFILL_ROW_HIP:-1}"

# S81：int8 KV 存储 + v_dot4 内层（有损格式，公式见 DEPLOY.md）。
export KV_DTYPE="${KV_DTYPE:-int8_per_token_head}"
# S106（2026-11-19 采纳）：decode int8-KV HIP 内环 TP2 放行。修 triton_unified_attention.py
# 的派发门（int8 缓存实收 (blk, slot, nkv, hs+pad) 转置视图，dim2=head 轴，旧门
# `stride(2)==head_size` 在 nkv=2 恒假 -> TP2 从未走过内环；新门按 k.size(1)==block_size
# 判 slot 轴。TP4 一直没问题是因为 nkv=1 靠第一分支免检）。
# 性能（runs/s106/summary.json，TP2/k=3）：131k ITL 164.64->77.81（-52.7%）、
# 32k -26.5%、8k -10.4%、512 -1.0%；prefill 四档 ±0.5% 零变化；接受长度逐组一致。
# 数值：HIP vs Triton3D max|Δ| 1.1e-4~3.5e-3（Q int8 vs fp16 的既有 S81 数值面，
# 非逐位属预期）；服务级 greedy 2/8 分叉、logprob median 1e-4 / p95 1.2e-2 /
# max 5.7e-2（1/551 分叉）。2026-11-19 用户实测复验无问题，显式签收该有损面
# （处置同 S81 当年放行）。回滚：git checkout vllm/v1/attention/ops/triton_unified_attention.py
# （基线 md5 184ce428）；补丁存 .s106/gate_fix.patch，数据在 runs/s106/。
# 注：本刀是纯 Python 源码改动，没有 env 旋钮；放行与否只取决于这份源码。

# ── prefill GEMM（S99/S100a，当前最大收益项）────────────────────────────────
# S99：per-channel int8 权重 + in-op fp8 staging；8k −16.9%，32k −19.4%。
export VLLM_DCU_PREFILL_INT8_PC="${VLLM_DCU_PREFILL_INT8_PC:-1}"
# S100a：MIN_M 2048 -> 1024，使 1616/1712/2032 的 mamba 对齐分块也走 int8。
export VLLM_DCU_PREFILL_INT8_PC_MIN_M="${VLLM_DCU_PREFILL_INT8_PC_MIN_M:-1024}"

# ── 前缀缓存（S59，三开关必须同时生效）──────────────────────────────────────
export S59_PREFIX_CACHE="${S59_PREFIX_CACHE:-1}"

# ── 调度器 ──────────────────────────────────────────────────────────────────
# S100b B2 已否决：1 = 保留 partial-tail 的 n-16 SSM checkpoint（多轮命中率 4.5x）；
# 0 只省单轮冷 prefill，会让 turn2 重算 2.4k token，生产保持 1。
export VLLM_GFX906_MAMBA_PARTIAL_TAIL_SPLIT="${VLLM_GFX906_MAMBA_PARTIAL_TAIL_SPLIT:-1}"

exec bash ./launch_mtp2.sh "$@"
