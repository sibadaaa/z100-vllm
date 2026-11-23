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

## 三、当前采纳栈（2026-11-23，S118）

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
| 并发上限（S118） | **TP 条件化**：TP4 默认 **8**、其余 **2**；capture 同步 TP4 `[1,2,4,8,16,32]` | TP4 实测 C=8 无冻结/无损坏、C≤2 逐位一致；KV 1.95M→**1.82M** token（6.95×@262k，−6.6%）。回滚 `MAX_SEQS=2 bash serve_deploy.sh` |

`MAX_SEQS` 由 `serve_deploy.sh` 按 TP 条件化持有：**TP4→8、其余→2**
（TP2 的 M=12 损坏判例不变，见 `ms2.conf` 注释）。systemd drop-in
`ms2.conf` 已不再设置 `MAX_SEQS`——drop-in 的 `Environment=` 先于脚本默认值生效，
留着它会用 2 压掉 TP4 的 8。

策略指纹：**`FP 47d946a83c9d2cad`**（`journalctl -u z100-vllm-mtp2 | grep "policy: FP"`）。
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
| **生产（S117 WP1 = build_wp1，S118 采纳）** | `.s117/arms/build_wp1/_rocm_C.abi3.so` | `e527b339` |
| 回滚 1（S115 A+B 生产臂） | `.s115/arms/build_b/_rocm_C.abi3.so` | `c6b33c90` |
| 回滚 2（S115 WP-C acc-direct） | `.s115/arms/build_c_acc/_rocm_C.abi3.so` | `2f8fbbb5` |
| 回滚 3（S113 契约修复） | `.s113/arms/build_s113/_rocm_C.abi3.so` | `03d549bd` |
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
| 2026-11-23 | S119 M0 校准：31 个 `@raw` 转正（指纹 `47d946a83c9d2cad`，selftest 44/44）；T1 腿/rest 表、T2 接受长度矩阵（含文本 prompt 面）、T3 缓存根"无结论" | `docs/result/z100-s119-result.md`、`runs/s119-m0/CALIBRATION.md` |
| 2026-11-23 | S120 P1/rest 归因与测点：**未改生产默认值**；profiler 配方修复（瞬态臂+私端口+新根）；WP1 `MAX_KIB=512` 实测 C=8 −4.70 ms 待签收；WP2 lm_head M=16/32 判负；WP3 段数 32 实测 −1.27 ms 候选 | `runs/s120-p1-rest/RESULT.md`、`profiler_recipe.md`、`WP1_AR.md`、`WP2_LMHEAD.md` |
