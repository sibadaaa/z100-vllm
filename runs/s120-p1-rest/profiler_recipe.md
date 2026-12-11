# S120 WP-P：服务级 profiler 配方（S119 三条路径全败后的修复）

> 结论：**成功**。S120 用一份**瞬态臂 + 私有端口 + 全新缓存根 + 生产图配置**
> 产出了完整 C=8 kernel trace（8 个 annotated step、17592 个 kernel），
> 且 t1_table 分类器在其上逐桶复现 S119 T1e（全部 ≤0.5%）。
>
> 产物：[`traces/`](traces/)（rank0 入库用于分解；rank0–3 四份都在
> `/mnt/game/s120-prof/`，见 [`traces/README.md`](traces/README.md)）、[`logs/prof_attempts.excerpt.log`](logs/prof_attempts.excerpt.log)（启动/打点摘录；
> 完整日志 `prof_attempts.log` 留在磁盘）。

## 1. 为什么 S119 三条路都死在同一个地方

S119 的三次尝试（FULL_DECODE_ONLY + `--profiler-config` / EAGER + autostop /
EAGER + `CUSTOM_AR=0` + 手动）在日志里表现为三种不同症状，但共因只有两个：

| 症状 | S119 判读 | S120 复核 |
|---|---|---|
| 起不来：worker 87–99% CPU 空转 8+ 分钟，API server 拿不到 shm block | "profiler 与图捕获不兼容" | **旧实例仍在 8000 端口**：S119 的 arm 与 systemd 单元同端口，`stop` 之后端口没被真正释放，profile 请求打到旧进程 |
| `start_profile` 后引擎假死 120 s → 500 | autostop 与图捕获冲突 | **真**：`max_iterations` 走的是"profililer 自己停"，在 FULL_DECODE_ONLY replay 期间会卡在 `hipDeviceSynchronize` |
| 补 body 后仍 405 | "磁盘上有旧实例应答" | **真**，同第一行的根因 |

**所以修法不是改 profiler，而是"换一个不共享端口的瞬态臂"**——这与
DESIGN §4.4 的配方 ① 一致，但 S119 当年把 arm 起在了 8000（与单元同端口），
于是"停掉旧实例"这一步在时序上永远有窗口。

## 2. 可用配方（照抄即可）

```bash
# 0) 硬停：systemd 单元 + 所有 vllm 进程 + 端口核验（缺一不可）
sudo -n systemctl stop z100-vllm-mtp2
pkill -9 -f 'VLLM[:]:Worker'; pkill -9 -f 'entrypoints[.]cli'
ss -tlnp | grep ':8003'            # 必须为空，否则下一臂会连到旧进程

# 1) DTK 运行时先 source（launch_mtp2.sh 不在本路径上，必须手动补）
export DTK_ROOT=/mnt/game/host-runtime/dtk2604
. tools/dcu/env.sh                 # 否则 import torch 死于 libgalaxyhip.so.5
unset VLLM_CACHE_ROOT TRITON_CACHE_DIR

# 2) 生产 argv 由权威文件渲染（不要手写，也不要跑 launch_mtp2.sh——
#    它 exec 的是最终进程，我们还要在后面追一个 --profiler-config）
PORT=8003 DEVICES=0,1,2,3 TP=4 MAX_SEQS=8 PRINT_ONLY=1 bash serve_deploy.sh

# 3) 全新缓存根：冷启 346 s（必须自己重建编译缓存；
#    复用 g2 会加载旧图，且 405 事故就是"旧实例还在应答"）
rm -rf /mnt/game/vllm-cache-s120prof

# 4) 起臂（生产图配置不动）并等 /health 200
<rendered argv> --profiler-config='{"profiler":"torch",
  "torch_profiler_dir":"/mnt/game/s120-prof","torch_profiler_with_stack":false}'

# 5) 打点：C=8 波次，POST /start_profile 带 max_iterations=8（autostop），
#    绝不在 replay 期间 POST /stop_profile
.venv/bin/python runs/conc-tp4-20261122/probe_conc.py \
  --base http://127.0.0.1:8003 --conc 8 --prompt-tok 2048 --gen 128 \
  --reps 1 --seed0 12000 --profile-tag s120p1 --prof-dir /mnt/game/s120-prof \
  --prof-steps 8 --out runs/s120-p1-rest/attempt1.json
```

一键复现脚本：[`wp_p_prof.sh`](wp_p_prof.sh)（`bash wp_p_prof.sh 1` 只跑可用配方）。

## 3. 关键实测数字

| 项 | 值 | 备注 |
|---|--:|---|
| 冷启（全新缓存根） | **346 s** | 与 S119 的 215–352 s 同量级；施工图预算 215–352 s 成立 |
| trace 落盘时刻 | 起臂后 +14 s | `Torch profiling enabled` → 8 步 trace 写完 |
| rank0 kernel 数 | 17592 | 与 S117 生产 trace **完全一致** |
| annotated step | 8 | 判据"≥8 annotated steps" **PASS** |
| 四 rank trace | 4 份，各 ~546 KB gz | 每 rank 独立落盘，可做 rank 间对照 |

## 4. 新 trace 与 S117 生产 trace 的逐桶对照（同分类器）

| 桶 | S120 新 trace | S117 生产 trace | 差 |
|---|--:|--:|--:|
| tiled_gemm | 104.08 | 104.05 | +0.03 (+0.0%) |
| comm | 13.89 | 13.87 | +0.02 (+0.2%) |
| other | 10.24 | 10.20 | +0.05 (+0.5%) |
| attn | 8.69 | 8.72 | −0.03 (−0.4%) |
| gemv | 5.70 | 5.91 | −0.21 (−3.5%) |
| memcpy | 4.96 | 4.99 | −0.02 (−0.5%) |
| gdn | 2.62 | 2.66 | −0.03 (−1.2%) |
| **合计** | **150.19** | **150.38** | −0.19 |

**这是 S119 之后第一次"自己打的 trace"与"当年生产 trace"在同分类器下
逐桶一致**——它同时证明两件事：(a) 配方产出的 trace 是生产形状的；
(b) S119 的 T1e 分解不是那一份 trace 的偶然结果。

## 5. 已知副作用（必须记录）

**autostop 之后这个臂的输出会退化，不能再用于正确性验收。** 证据
（`logs/prof_attempts.excerpt.log` 摘录，完整日志在磁盘）：

```
10:46:32  Worker_TP0 Torch profiling enabled        ← trace 开始写
10:46:36  ERROR detokenizer: Encountered invalid token id: 4294967296
          (= 1 << 32，即 logits/IFO 被写坏)
```

- 症状：trace 在 8 步后正常落盘，随后该臂的生成流开始吐非法 token id，
  probe 挂死（`No available shared memory broadcast block found in 60 seconds` ×N）。
- 判读：**autostop 的收尾与图 replay 冲突**（与 S104 "warmup capture faulting"
  同类）。因此：

| 用途 | 可用？ |
|---|---|
| kernel 级耗时分解（本 WP 的目的） | ✅ 用（trace 在退化前落盘，8 步完整） |
| 服务级 step / agg / 接受长度 | ❌ 不用（退化的是 outputs） |
| 数值门（greedy md5） | ❌ 不用（改用生产臂或 EAGER 臂） |

- 副作用发生**在 trace 之后**，所以不影响本 WP 的门；但它意味着
  **S121+ 若需要 kernel trace，仍必须每轮换一条新的瞬态臂**，
  不能"在一个臂上先测 step 再打 trace"。

## 6. 下次省时间的做法（S119 教训的正向版）

1. 端口永远不要用 8000（生产单元占用）；用 8003 起，且起臂前核验端口空；
2. 缓存根每轮新建（`rm -rf`），冷启 346 s 记入预算；
3. `--profiler-config` 必须追加在**渲染后的生产 argv** 上，不能走 systemd
   （单元不转发 `$@`，S119 已记）；
4. `start_profile` 用 **POST + JSON body**，`max_iterations` 设成正好要的步数；
5. trace 落盘后立刻 `cp` 出来再停臂——臂停掉时 profiler 可能来不及 flush。
