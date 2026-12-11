# S117b 结果：split-verify 路由过门，MS16 复活与 split-K 双判负

日期：2026-11-23。设计图 [`DESIGN.md`](../../docs/design/z100/s117b-split-verify/DESIGN.md)（v2）；
施工图 [`BUILD-PLAN.md`](../../docs/design/z100/s117b-split-verify/BUILD-PLAN.md)。
台账：`.s117b/README.md`（逐项证据 + 坑）；原始数据：`runs/s117b-split/`；
探针源码：`.s117b/probe/ms16_depth2_probe.hip`。本文件的每个数字都由
`runs/s117b-split/{split_g1.py,ab_report.py,verdict.py}` 或探针自身打印。

**生产零改动收工**：`vllm/_rocm_C.abi3.so` 全程指回 `.s115/arms/build_c_acc`
（md5 `2f8fbbb5`）；瞬态 A/B unit（`z100-s117b-{ctl,arm,tp2,tp2ctl}`）全部
stop + reset-failed；生产 unit 按用户指示保持停止（本轮开工即由用户停服独占 4 卡）。
快照：`runs/s117b-split/svc_state.txt`。

> **已采纳（2026-11-23，S118）**：分支 `s117b-split-verify` 已 merge 进主线
> （`1f647abc3a`），`VLLM_DCU_FP8_GEMV_SPLIT=1` 进 `serve_deploy.sh` 默认值。
> 生产形状（k=3、MAX_SEQS=8）上的同形状 A/B：C=4 step −14.0%、C=2 −11.1%、
> C=8 不变。**口径提醒**：本文下面的 109.4/51.5/34.5 ms 是 k=2 + MAX_SEQS=4
> 的服务臂，不是生产形状；见 [z100-s118-result.md](z100-s118-result.md) §4。

---

## 0. 结论

| 项 | 结果 | 判读 |
|---|---|---|
| **WP0/WP1 split 路由** | G1 **63/63 逐位**；TP4 C=4 step p50 **132.1 → 109.4 ms（−17.2%）**，C=8 **131.8 → 107.2（−18.6%）**，C=2 −9.1%，C=1 −1.7% | **过门，可采纳**（python-only，无 `.so` 变更，免签收） |
| WP1 agg 门 | 99.2 tok/s（设计图假设 118） | **未达**：118 假设快路接受长度 3.93，实测 2.7（随机 token-id prompt 的基线本身只有 2.6） |
| **WP2 MS16 复活** | depth2 修正臂 **89.5 GB/s**（探针）< S117 depth1 的 **115.7**；slice512/depth1 **148.4**（生产口径 116） | **判负**：kbw 的 depth2 假设在 MS16 上反向；只有 slice 减半有效，且仍不如 split |
| **WP3 split-K tiled** | S=2 最好 ×1.03，S=4 全部 ×≤0.75 | **判负**：没有值得写内核的空间 |
| WP4 MS16 内核化 | 未启动（WP2 未过门） | 按施工图条件门取消 |
| **WP5 TP2 M=12** | TP2 C=4 在 ctl 与 split 两臂都 **0 err、12/12 输出可读**；split 使 step **208.4 → 138.8 ms（−33%）** | **假设无法证伪也无法证实**：本构建没复现 ms2.conf 的损坏，只记录"带 SPLIT 的 TP2 C=4 稳定正确且更快" |

**一句话**：C=4 的 M=16 verify 是仅剩没吃到"快路面"的形状，拆成 2 个 M≤8
调用（零内核改动、逐位等于现役快路）在 TP4 上拿到 **step −17.2%**；设计图寄望
的 MS16 单遍复活被本轮探针双重否掉——**slice 减半有效、双缓冲有害**，与
kbw 模型的预测正好相反。

## 1. WP0/WP1：split 路由

改动 3 个文件（`gfx906_fp8.py` 路由 + `envs.py` 两个 env + 策略指纹登记）
外加一个 pytest 用例；默认关，关着时逐位等于今天。

### 1.1 G1 逐位门

7 shape × M∈{9,12,16,24,32}，`routed` 与手写分段调用 `torch.equal`：

```text
SPLIT=1              : 35/35 逐位相同
SPLIT=1 + ROWS_HI=1  : 28/28 逐位相同
```

分段跑的就是现役 M≤8 内核、行内累加顺序不变 → **不需要质量签收**。
新增 `test_block_w8a16_split_route_is_bitwise` 把这条钉进 pytest
（含"S​PLIT_MAX_M 以下不路由"的反向断言），全套
`tests/kernels/quantization/test_gfx906_fp8_emu.py` **242 passed**。

### 1.2 微测（7 shape × checkpoint 调用数）

| M | tiled ms/step | split ms/step | 收益 |
|--:|--:|--:|--:|
| 9 | 161.98 | 56.88 | **×2.85** |
| 12 | 160.95 | 65.95 | **×2.44** |
| 16 | 161.50 | 80.95 | **×2.00** |
| 24 | 173.14 | 118.31 | ×1.46 |
| 32 | 174.81 | 180.60 | ×0.97 |

`SPLIT_MAX_M` 默认 16 的依据就是 M=32 的 ×0.97。

### 1.3 服务 A/B（生产同配置，独占 4 卡）

TP4、`:8000`、`MAX_SEQS=4`、capture `[1,2,4,8,16]`、2048 进/512 出、T=0、MTP k=3；
ctl = `build_c_acc`+SPLIT=0，arm = `build_wp1`+SPLIT=1+ROWS_HI=1，两臂同一份 python 源。

| C | step p50 | agg tok/s |
|--:|--:|--:|
| 1 | 35.1 → 34.5（−1.7%） | 73.7 → 75.1 |
| 2 | 56.7 → 51.5（−9.1%） | 103.9 → 115.0 |
| 4 | **132.1 → 109.4（−17.2%）** | **78.6 → 99.2** |
| 8 | **131.8 → 107.2（−18.6%）** | 68.7 → 79.8 |

C=8 也变快是设计图没预期的：`MAX_SEQS=4` 下 8 个请求仍以 ≤16 行成批，
`SPLIT_MAX_M=16` 同样命中。跨进程逐字 6/14 是该探测口径（随机 token-id prompt
+ MTP accept 抖动）的正常值，同一臂两个 rep 之间也会分叉，不作门。

## 2. WP2：MS16 复活探针（判负）

同一个二进制跑全表（含 MS8 生产锚 167.5 GB/s，标定 ×1.279），三次连跑取中位、
三轮差 <0.3%：

| 臂 | 探针 GB/s | 生产口径 | agg@C=4 |
|---|--:|--:|--:|
| MS16 RW2 rows16 nt512 **d1 s1024**（S117 最好） | 115.7 | 90.5 | 132.6 |
| MS16 RW2 rows16 nt512 **d1 s512** | **148.4** | **116.1** | **154.3** |
| MS16 RW2 rows16 nt512 **d2 s512**（kbw 候选） | 89.5 | 70.0 | 111.8 |
| MS16 RW2 rows32 nt1024 d1 s512 | 137.9 | 107.9 | 147.8 |
| MS16 RW2 rows32 nt1024 d2 s512 | 137.1 | 107.2 | 147.2 |
| MS16 RW4 rows64 nt1024 d1 s512 | 30.5 | 23.9 | 47.7 |

**depth2 有害的机制是 LDS→占用率，不是寄存器**：实测 VGPR 64–65（mopt 模型
估 75 是高估，priv=0 无溢出），但 rows=16 臂的 LDS 从 32 KiB 涨到 48 KiB，
blocks/CU 从 2 掉到 1，重叠收益被并行度损失吃光。slice512 才是真杠杆
（+28%），且 `X1` 数值对照（随机 fp16 激活 + 随机 e4m3 权重）显示
slice1024/d1 与 slice512/d2 的逐行 fp32 和 max rel diff **2.489e-07**。

结论：MS16 值得做的形态是 **slice512 + depth1**（agg 154），但既低于 split 的
同口径 agg（131.8→按实测 step 折算 142），又要新内核 + 新累加序 + 签收 →
**不内核化**，只留作将来 rest 大幅下降后的备选。

## 3. WP3：split-K tiled（判负）

用 S 条并行 stream 模拟 in-grid 调度（单流 back-to-back 只会测出"同样工作 S 次
launch"，第一版就栽在这），再实测 S 份 fp32 partial 的加法开销：

| 臂 | full ms/step | split ms/step | 收益 |
|---|--:|--:|--:|
| M=16 S=2 | 163.9 | 161.4 | ×1.015 |
| M=16 S=4 | 163.9 | 219.1 | ×0.748 |
| M=32 S=2 | 175.1 | 170.4 | ×1.028 |
| M=32 S=4 | 175.1 | 232.4 | ×0.753 |

远低于"立项内核化"的 ×1.35 门。这同时修正了 S117 WP0 §3 的读法：tiled 的
时间与 N 无关，但**不随 K 切分下降** → 卡住它的是每 block 沿 K 串行的
延迟/占用，不是 grid 太小；加并行块无用，只有换掉这条路径（split 走 M≤8 快路）
有效。

## 4. WP5：TP2 M=12 假设

卡 2/3、`:8002`、`MAX_SEQS=4`、capture `[2,3,4,6,8,12]`、独立图缓存根：

| 臂 | step p50 | agg tok/s | 输出 |
|---|--:|--:|---|
| TP2 ctl（SPLIT=0） | 208.4 ms | 42.8–47.1 | 12/12 可读、0 err |
| TP2 split（SPLIT=1） | **138.8 ms（−33%）** | 55.8–69.6 | 12/12 可读、0 err |

ms2.conf 记录的"输出与输入无关 + 卡死"在本构建上**没有复现**（ctl 侧也正常），
所以"split 修好了它"无法被证实——只记为"带 SPLIT 的 TP2 C=4 三次复跑稳定正确
且快 33%"。`MAX_SEQS=2` 限制不在本轮撤销范围。

## 5. 门表

| 门 | 标准 | 实测 | 结论 |
|---|---|---|---|
| G1 逐位 | 与分段单调用全等 | 63/63 | PASS |
| G2 服务 step | C=4 ≤130 ms | 109.4 ms | PASS |
| G2' C=4 agg | ≥118 tok/s | 99.2（A 实测 2.7，非假设 3.93） | 未达，口径需改 |
| G3 接受长度 | ≥3.8 | 2.71（该 prompt 口径基线 2.6） | 口径不适用 |
| C=1/C=2 | 不回退 | −1.7% / −9.1% | PASS |
| 回滚 | 一条 env / 一条软链 | 就绪 | PASS |

## 6. 采纳建议与回滚

采纳 = `serve_deploy.sh` 把 `VLLM_DCU_FP8_GEMV_SPLIT` 默认改 1
（`SPLIT_MAX_M=16` 可留默认）+ `vllm/_rocm_C.abi3.so` 指
`.s117/arms/build_wp1`（或把 ROWS_HI 与 SPLIT 一起进下一轮），改完 restart。
监控项：C=4/C=8 step p50 与 tok/step（后者应与今天一致，因为逐位）。

回滚三层：env 改 0（无 `.so` 变更）→ 软链回 `build_c_acc` → 重启。
瞬态 unit 已全部清理，无残留。

## 7. 关键坑

1. **同一进程 `torch.ops.load_library()` 两个同名 `_rocm_C.abi3.so` 会死在
   动态链接器**（`do_coredump` 挂 10 分钟，不是 Python 异常）。选臂靠 PYTHONPATH。
2. **split-K 必须用并行 stream 模拟**，单流 back-to-back 等于没测。
3. **depth2 的失效是 LDS 占用率**，不是 VGPR（实测 64–65 无溢出）。
4. **`probe_conc.py` 的 prompt 是随机 token-id**：跨进程同 seed 不保证逐字，
   逐字门必须在同一台服务上交替打点。
5. **服务 A/B 必须独占**：本轮 `z100-vllm-mtp2` 与瞬态 `z100-s117b-ctl` 抢过
   `:8000`，两端 `/health` 都变 000，白跑一轮。

## 8. 补正（2026-11-23，路线图修订时复算）

§2 结论句"但既低于 split 的同口径 agg"**算术颠倒**：各臂按己方接受长度建模，
MS16 slice512 agg **154.3**（A=3.5，tiled 面）**高于** split **131.8**（A=3.93）
**+17.1%**；按 A/B 实测 step 折算（split 143.7 @A=3.93）也仍更高。复算脚本：
主 checkout `runs/s117b-split/roadmap_impact.py` §1（存档 `roadmap_impact.txt`）。

"不内核化"的结论**维持**，理由修正为工程成本（新内核 + 新累加序 + 签收 +
标定不确定度），slice512 改记为 **S121 候选**——C=4 >160 的唯一已知路径
（+S120 后建模 181.6–203.9 @A=3.93 口径）。路线图
`docs/design/z100/z100-conc-roadmap.md` 判定 4/5 已按此修订。
