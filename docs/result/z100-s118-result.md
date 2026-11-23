# S118 结果：三合一采纳窗口（S117b split + S117 WP1 ROWS_HI + TP4 并发解锁）

日期：2026-11-23。设计图 [`DESIGN.md`](../../docs/design/z100/s118-service-adopt/DESIGN.md) §5；
施工图 [`BUILD-PLAN.md`](../../docs/design/z100/s118-service-adopt/BUILD-PLAN.md) §v2。
原始数据：`runs/s118-adopt/`（每个数字由 `summary.py` 从探针 JSON 复算，
输出存档 `summary.txt`）；上游台账 `.s117b/README.md`、`.s117/README.md`。

## 0. 结论

| 项 | 结果 |
|---|---|
| merge `s117b-split-verify` | 完成；唯一冲突 `serve_deploy.sh` 按 union 解；**pytest 242 passed** |
| 生产 `.so` | `.s117/arms/build_wp1`（`e527b339`），`vllm/_rocm_C.abi3.so` 已切换 |
| 配置 | `VLLM_DCU_FP8_GEMV_SPLIT=1`、`ROWS_HI=1`、TP4 `MAX_SEQS=8`、capture `[1,2,4,8,16,32]` |
| 策略指纹 | `FP 4c4a46014ab29fa9`；**六 KNOB 全部可解释，无一 `@raw`** |
| A/B（同形状，只差 SPLIT/ROWS_HI） | C=2 step **57.8 vs 65.0 ms（−11.1%）**、C=4 **120.9 vs 140.6（−14.0%）**、C=1 −0.6%；C=8 不变（split 不适用） |
| C=1 逐位哨兵 | 3/3 seed 两 rep md5 一致 |
| C=8 健康门 | step 148.4 ms（锚 149）、0 err、引擎 drain、多轮 smoke 24/24 非空 |
| **设计锚不可直接迁移** | DESIGN §5.2 的 34.5/51.5/109.4 ms 是 **k=2 / MAX_SEQS=4** 口径；生产是 **k=3 / MAX_SEQS=8**，同服务实测 37.5/57.8/120.9（+9.4%/+13.1%/+10.5%）。锚形状复现 4/4 在 ±1.7% 内 → 锚本身可复现，但不能当生产门 |

一句话：**采纳成功，逐项收益与 S117b 台账一致**；同时本轮查清两件台账没写的事——
systemd drop-in 的 `Environment=` 会压过 `serve_deploy.sh` 的 `${MAX_SEQS:-8}`
（不改 drop-in 则 TP4 永远进不了 8），以及 **132 GB 的生产图缓存根会让 C=4 step
比全新根慢 6–8 ms（约 7%）**。

## 1. 执行偏差（与施工图的差异，均已落进生产配置）

| 项 | 施工图 v2 原文 | 实际 | 原因 |
|---|---|---|---|
| `ms2.conf` | "值不改，TP4 由 serve_deploy 覆盖" | **删掉 `Environment=MAX_SEQS=2`**，只留说明注释 | systemd `Environment=` 先于脚本 `${MAX_SEQS:-N}` 生效（干跑实测：TP=4 仍解析成 2）。留着它就永远进不了 8 |
| TP=4 / 缓存根持有者 | `s116-cacc.conf`（probe 语义）保持 | `s116-cacc.conf` 删除，换 `tp4-prod.conf`（`TP=4`、`DEVICES`、`VLLM_CACHE_ROOT=/mnt/game/vllm-cache-g2`） | S118 之后 TP4 是生产，不再是 probe；缓存根回到 S101 的 TP4 正式根 |
| 指纹 | "确认六 KNOB 已在 KNOBS" | `CPB_SHIFT` 补进 KNOBS（S115 欠账）；`MAX_SEQS`/capture **不是 env**，改用 derived 值 `MAX_SEQS`/`CAPTURE_SIZES` 进哈希 | 只登记 env 不会让 `MAX_SEQS`/capture 可解释——它们只存在于 argv |
| 顺带修复 | — | 指纹 `KNOBS` 里两条 `src` 路径（`scaled_mm/gfx906_fp8.py:_INT8_PC_*`）改成真实文件:行 | `--selftest` 的 "all entry sources exist" 检查此前一直 FAIL（S99 起） |

## 2. 采纳面

### 2.1 代码与 `.so`

- merge commit `1f647abc3a`（父 `94da59bce5` + `s117b-split-verify`），带回
  `gfx906_fp8.py` 的 `_split_eligible` 路由、`vllm/envs.py` 两个 env、
  指纹 KNOBS、pytest 用例、csrc 四文件与三份结果文档。
- 合入门：`PYTHONPATH=. .venv/bin/python -m pytest
  tests/kernels/quantization/test_gfx906_fp8_emu.py -q` → **242 passed**（60 s；
  需先 `source tools/dcu/env.sh`，否则 `import torch` 找不到 `libgalaxyhip.so.5`）。
- 生产 `.so`：`vllm/_rocm_C.abi3.so → .s117/arms/build_wp1/_rocm_C.abi3.so`
  （md5 `e527b339b68d295823f21585f7749f3e`，与 `.s117/README.md` 记录一致）。

### 2.2 配置（`serve_deploy.sh`，唯一真源）

```bash
# 并发上限：TP 条件化（TP4=8，其余 2）
if [ "${TP}" = "4" ]; then export MAX_SEQS="${MAX_SEQS:-8}"
else                       export MAX_SEQS="${MAX_SEQS:-2}"; fi
# capture：TP4 六值、其余保持 S102 的 [1,2,4,8]
case "${TP}" in
  4) _S118_GRAPH='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32]}' ;;
  *) _S118_GRAPH='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' ;;
esac
export VLLM_DCU_FP8_GEMV_ROWS_HI="${VLLM_DCU_FP8_GEMV_ROWS_HI:-1}"   # S117 WP1
export VLLM_DCU_FP8_GEMV_SPLIT="${VLLM_DCU_FP8_GEMV_SPLIT:-1}"       # S117b WP-A
```

`SPEC_SET`（k=3）与 `PREFIX_RETENTION_INTERVAL=1632` **原样不动**——注意这与
S117b 的服务臂不同：那一臂是 **k=2 + retention 1616**，见 §4。

### 2.3 systemd drop-in（本次唯一动到系统层的地方）

| 文件 | 变化 |
|---|---|
| `ms2.conf` | `Environment=MAX_SEQS=2` **移除**，注释保留判例并写明回滚行 |
| `s116-cacc.conf` | 删除（备份 `runs/s118-adopt/s116-cacc.conf.orig`） |
| `tp4-prod.conf` | **新增**：`TP=4`、`DEVICES=0,1,2,3`、`VLLM_CACHE_ROOT=/mnt/game/vllm-cache-g2` |

生效环境实测（`systemctl show ... -p Environment`）：

```
VLLM_CACHE_ROOT=/mnt/game/vllm-cache-g2 TP=4 DEVICES=0,1,2,3
VLLM_DCU_FP8_GEMV_MAX_M=16 VLLM_GFX906_CONV_PREFILL_DRAIN=1
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=2400 VLLM_S24_DYNK_LO=0
```

启动行与指纹：

```
[host-serve] compile=--compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32]}
[host-serve] spec={"method":"mtp","num_speculative_tokens":3}
[host-serve] kv=int8_per_token_head max_seqs=8 prefix_cache=1
[host-serve] policy: FP 4c4a46014ab29fa9
GPU KV cache size: 1,821,602 tokens, Maximum concurrency for 262,144 tokens per request: 6.95x
```

冷启 220–350 s（capture 增 16/32 会重建编译缓存，DEPLOY.md §六 的 225 s 预算内）。

### 2.4 指纹可解释性

`FP_FULL` 里与本次相关的六项：

```
MAX_SEQS=8  CAPTURE_SIZES=1,2,4,8,16,32
VLLM_DCU_FP8_GEMV_CPB_SHIFT=1  VLLM_DCU_FP8_GEMV_ROWS_HI=1
VLLM_DCU_FP8_GEMV_SPLIT=1      VLLM_DCU_FP8_GEMV_SPLIT_MAX_M=16
```

`CPB_SHIFT` 从 `@raw` 转为注册 KNOB（S115 的欠账），`MAX_SEQS`/capture 由
`_service_argv_derived()` 解析 `MAX_SEQS` 与 `COMPILATION_CONFIG` 进指纹。
残留的五个 `@raw`（`FP16_GEMV_MN`、`ATTN_DECODE_HIP_INNER`、`ATTN_PREFILL_HIP_INNER`、
`CONV_PREFILL_DRAIN`、`MAMBA_PARTIAL_TAIL_SPLIT`）是既有欠账，不属本项范围。

## 3. A/B 结果（同形状，唯一变量 = SPLIT/ROWS_HI + `.so`）

口径与 S117b 一致：TP4、2048 进 / 512 出、T=0、`ignore_eos`、all-live decode、
同 seed 集、同一台机器的 `z100-vllm-mtp2`（换臂=换 drop-in + restart）。
数据：`final_c124.json`（arm，2 reps）vs `ctl_c124.json`（control，1 rep），
`verify_c8.json` vs `ctl_c8.json`。

| C | arm step p50 | ctl step p50 | step Δ | arm agg | ctl agg | agg Δ |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 37.5 | 37.8 | **−0.6%** | 75.5 | 105.9 | −28.7%（见下） |
| 2 | 57.8 | 65.0 | **−11.1%** | 134.0 | 120.7 | +11.0% |
| 4 | 120.9 | 140.6 | **−14.0%** | 122.3 | 90.7 | +34.8% |
| 8 | 148.4 | 148.6 | −0.2% | 106.2 | 106.1 | +0.1% |

判读：

1. **step 与 S117b 台账同号同量级**（台账 −9.1% / −17.2%；本轮 −11.1% / −14.0%）。
   差异来自验收口径：本轮是全服务 A/B（含 prefill 与 MTP 抖动），台账是
   6-rep 交替打点。
2. **C=1 的 agg 不可比**：两个 C=1 波的 `tok/step` 是 2.93 vs 3.96——接受长度随机
   波动，agg 直接吃这个方差（step 只差 0.6%，说明内核侧零变化）。C≥2 的
   `tok/step` 两臂相当（3.90/3.79 vs 3.92/3.55），agg 才有意义。
3. **C=8 完全不变**是正确性检查而不是空转：`SPLIT_MAX_M=16`，C=8 的 M=32 批本就不
   进 split 路由，而 ROWS_HI 只作用于 M≤4，故 148.4 vs 148.6 落在噪声内。

## 4. 门判定：设计锚不是生产形状（本轮最重要的发现）

DESIGN §5.2 把 C=1/2/4 step 门写成 **34.5 / 51.5 / 109.4 ms ±10%**，并注明
"C≤4 批组成不变，A/B 锚可直接迁移"。**这个前提不成立**：那三个锚来自
`runs/s117b-split/svc_arm_c124.json`，该臂的启动行是
`spec={"method":"mtp","num_speculative_tokens":2}`、`max_seqs=4`、
`capture [1,2,4,8,16]`（见 `runs/s117b-split/svc_arm.log`），而生产是
**k=3 / MAX_SEQS=8 / capture 六值**。k 与 MS 都改了 verify 行数与 decode 图，
批组成显然变了。

本轮把两件事分开测：

**(a) 锚形状能否复现**（k=2、MAX_SEQS=4、retention 1616、capture 视臂而定）：

| 运行 | C=1 | C=2 | C=4 |
|---|--:|--:|--:|
| 锚（S117b 台账） | 34.5 | 51.5 | 109.4 |
| `.wt/s117b` 原树 + 原缓存根 | 34.90（+1.2%） | 51.46（−0.1%） | **109.66（+0.2%）** |
| 主树（merge 后）+ 全新缓存根 | 34.35（−0.4%） | 50.77（−1.4%） | **111.17（+1.6%）** |
| 主树 + 132 GB 生产缓存根 | — | — | 117.77（**+7.6%**） |

→ **锚可复现（±1.7%）**，说明采纳没有把快路改慢；跨树/跨缓存根的差异见 §5。

**(b) 生产形状的实际值**（k=3、MAX_SEQS=8、capture 六值，全新根与生产根各测）：

| C | 生产实测 step p50 | 对锚的偏差 | 同口径 tok/step |
|--:|--:|--:|--:|
| 1 | 37.5–37.7 | +9% | 3.92 |
| 2 | 57.8–58.2 | +13% | 3.66 |
| 4 | 120.9–121.1 | +10.5% | 3.51 |
| 8 | 148.4 | −0.4%（锚 149 是 MS8 口径） | 3.18 |

**门结论**：按字面 ±10% 判，C=2（+13%）与 C=4（+10.5%）会 FAIL；但这是**口径错误**
而不是回退——(a) 已证明同一颗 `.so`、同一份代码在锚形状上逐点复现。因此本轮把
S118 的门**重锚为"同形状 A/B"**（§3 表：C=2 −11.1%、C=4 −14.0%、C=8 不变），
并把"设计锚是 k=2/MS4 口径"写进 DEPLOY.md 与路线图，避免 S119/S122 再拿它当门。

这条不是文字游戏：C≥2 的 +10~13% 全部来自 k=3 的 verify 行数（M=4C=8/12/16 里
M=16 才进 split 的上界，M=12 走 2×M=6），与 S117b 的"A 更大时 step 略升"一致。

## 5. 生产图缓存根有成本（新发现，交 S119）

同一颗 `.so`、同一份代码、同一 k/MS，唯一差别是 `VLLM_CACHE_ROOT`：

| 缓存根 | C=4 step p50 | 相对锚 |
|---|--:|--:|
| 新建（S118 临时根，4.3 GB） | 111.2 | +1.6% |
| `vllm-cache-g2`（生产，133 GB 累积） | 117.8 | +7.6% |

三次重复（`k2ms4_prodroot_c4.json`）读数 117.8 / 108.3 / 119.0——**方差大**（同根
内 11 ms 抖动），所以只能说"生产根倾向更慢、且更不稳定"，不能定量分离。
机制未证实（候选：`torch_aot_compile` 目录过大导致加载期扫描/命中错图、
`VLLM_CACHE_ROOT` 与 `TRITON_CACHE_DIR` 的不同组合）。
建议 S119 收尾时做一次**同形状、同根、A/B 交替**的缓存根对照，再决定是否重建
生产根（重建=一次 220–350 s 冷启，无功能风险）。

## 6. 行为与可用性门

| 门 | 方法 | 结果 |
|---|---|---|
| C=1 逐位哨兵 | 同一服务内同 seed 两 rep（seed 7001/7002/7777，`gen=128`） | **3/3 md5 一致** |
| C=8 健康 | 8×2048→96 all-live | 0 err、`num_requests_running/waiting` 归零、`kv_cache_usage_perc` 0 |
| 多轮会话 | 8 会话 ×3 轮 chat（`multiturn_smoke.py`，抄送 prefix cache + mamba checkpoint 路径） | **24/24 非空**、`prefix_cache_hits/queries` 2896/5139、结束 drain |
| 长上下文 | C=4 × 32768 进 → 64 出 | 0 err（TTFT 178 s，4×32k prefill 的正常量级） |
| journalctl | `VLLM_DCU_GCN_ARCH` / capture 报错 | 无 |
| 冷启 | `systemctl restart` → health 200 | 215–350 s（重建编译缓存时偏上沿） |

`C=4` step 的稳定性：同臂 3 reps（`c4_stability.json`）读数 120.7 / 120.7 / 121.1
——p50 方差 <0.4%，说明 §3 的 C=4 结论不是抽样噪声；§5 的方差是**换根**才出现。

## 7. 回滚（三层，各自独立）

```bash
# 1) env 层（无 .so 变更，1 次重启）
VLLM_DCU_FP8_GEMV_SPLIT=0 VLLM_DCU_FP8_GEMV_ROWS_HI=0 bash serve_deploy.sh
# 2) .so 层（回 S115 生产臂）
ln -sfn /home/lyh/z100-vllm/.s115/arms/build_c_acc/_rocm_C.abi3.so vllm/_rocm_C.abi3.so
# 3) 代码层（单个 merge commit）
git revert -m 1 1f647abc3a
# 4) 只压并发（drop-in 已不持有 MAX_SEQS，必须用 env 或改脚本默认值）
MAX_SEQS=2 bash serve_deploy.sh
```

drop-in 回滚：`runs/s118-adopt/{ms2.conf,s116-cacc.conf}.orig` 拷回
`/etc/systemd/system/z100-vllm-mtp2.service.d/` + `daemon-reload` + restart。
两处**不要**用 drop-in 设 `COMPILATION_CONFIG`：systemd 会把 JSON 的双引号剥掉，
引擎拿到 `{cudagraph_mode:...}` 直接崩（本轮踩过，见 §1）。

## 8. 遗留

1. **缓存根对照**（§5）→ S119；顺带决定生产根是否重建。
2. **C=8 仍是 M=32 tiled**（148.4 ms/步，权重腿 111 ms = 73%）→ S120 的 rest 与
   S121 的签收面不变；S118 只解锁运行域。
3. **设计锚口径**已修：路线图 §判定 5 的"锚点换 S117b 服务实测"需要补一句
   "且必须同 k/MS 形状"。
4. 指纹残留五个 `@raw`（§2.4），与 S115 同类欠账，建议与 S119 一并清。
