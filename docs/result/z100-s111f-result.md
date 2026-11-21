# S111f 结果：S111 查漏补缺（W8A16 导入序 + T4 只读微测 + F 拆解 + V3 v2 + O4 凭证）

日期：2026-11-20。施工图：
[`docs/design/z100/s111-gap-fill/z100-s111-gap-fill-construction.md`](../design/z100/s111-gap-fill/z100-s111-gap-fill-construction.md)；
台账：[`.s111f/README.md`](../../.s111f/README.md)；原始数据：[`runs/s111f/`](../../runs/s111f/)。

## 1. 结论（先看）

1. **S111 那条"导入序导致 `w16=0`"的归因是错的，本刀证伪并给出了真因。**
   导入序缺陷确实存在、也确实修好了（一行、fail-open、三条回归全过），但修完
   之后 **cand 臂的 `w16` 仍然为 0**，且 ITL 与 control 逐位同速
   （54.14 vs 54.17 ms，差 −0.05%）、accept 都是 3.824。
   真因是 **`vllm/compilation/wrapper.py` 用 `dynamic=False` +
   `skip_all_guards_unsafe` 编译**，把 shape guard 全丢掉；`apply_weights` 里的
   `x_2d.shape[0] <= 8` 是 Python 分支，Dynamo 按 trace 时的 M（profile 的 8192）
   把它特化成常量烧进图，decode 复用的永远是 `mm` 那条腿。
   三层证据：S111 自己的 cand7 日志已写着 `avail=True` 却 `w16=0`；
   受控单进程实验（唯一变量 = guard filter）三个组合两活一死；
   服务级反证（同 `.so` 同 env，只把 `--enforce-eager` 打开）`w16: 0 → 59660`。
2. **S110 维持"不采纳、默认关"，但这次理由第一次是对的**：不是"新臂没跑所以不敢
   采纳"，而是"**当前编译口径下这个 Python 分支不可能在 decode 被选中**"。
   要让它生效必须把 M 分支移出被 trace 的区域（派发逻辑改动），按雷区不在本刀
   范围，需另立设计图。
3. **顺带拿到 S110 内核第一个端到端价**（口径已标注，不是收益证明）：
   eager + 关闭 custom AR 下，`w16=0 → 59660`，ITL **138.04 → 127.47 ms（−7.66%）**。
   该组 accept 塌到 1.000（MTP 脱离图捕获退化），所以**不能当采纳凭证**。
4. **T4 灰区判死（不需要真去建内核）。** 2×2 kill-switch 消融（三臂影子构建）：
   fp8 的 **A staging 全额只有 4.30 ms（13.1%）**，LUT widen 是 10.13 ms（31.0%），
   两者争用仅 0.63 ms（4.3%）。所以"切片把 A 读降到 0"的**上界** = 28.41 ms，
   **连预筛线 25.92 都到不了**。S111 §4.2 的 naive 外推 21.46 ms 被证伪：
   它把 int8 的 −34.4% 当成了 fp8 的比值，而 fp8 的 A 侧成本只有 int8 的三分之一。
5. **F 拆解出来了，而且它不是单个大头。** 两臂 decode 步三桶（`.s111f/c/closure.py`）：

   | 桶 | fp8 | int8 |
   |---|---:|---:|
   | attention | 0.39 | 0.38 |
   | AR | 2.01 | 1.92 |
   | GEMV/GEMM | 41.31 | 35.37 |
   | 其他 kernel | 4.55 | 7.90 |
   | 迭代内 host gap | 2.08 | 0.39 |
   | **F = ITL − GEMV** | **15.66** | **18.75** |

   交叉闭合成立：step 差 −4.42、GEMV 差 −5.94、F 差 +3.09，
   扣掉 int8 独有量化器 1.74 ms 后只剩 **+1.35 ms（2.7%）→ CLOSED**。
   **没有单桶 > 8 ms 的可立项项**：F 是碎片化长尾，最大一桶是"迭代外 host"
   6.6–8.2 ms。下一刀若攻 F 只能做 host 派发合并，不是找热点内核。
   （注意：p512g64 的 attention 只有 0.38 ms，本表**不可外推**到长 ctx。）
6. **V3 换门成功、恢复判别力。** 固定集 32 例（md5 `1a6ecb48…`）＋tokenizer 校准
   ±0.5%；组内 3 次重复 spread = **0.000**；基线 512 **2.972** / 8192 **3.163** /
   32768 **2.940** / 131072 **3.167**，±2% 窗口。同档 8 例 accept 从 1.939 走到
   4.000，**组内离散远大于门宽** —— 门有判别力了。S106 §3.1 的 accept 列正式
   作废（只作历史），ITL 列不受影响。
7. **O4：从"不可判"升级为"永久不可判"，且不再需要另立设计图。**
   `o3_control.json` 全盘无副本，且**无法重建**（重建只能造出"当前现役的副本"，
   那不是基线）。但两个候选臂的 `check.log` 完整在盘（`ptok` 与
   `first_div = 12/17/28/1/1` 与 §4 表逐条一致），所以 **§4/§4b 的判别结论继续
   有效**，只有"基线可复现"这一条永久作废。O4 维持不可发布（终审）。
   现役 capture 已落盘即归档（`runs/s111f/e/`，`MD5SUMS` + `chmod a-w`）。

## 2. 判定表

| 项 | 口径 | 结果 | 判定 |
|---|---|---|---|
| WP-A 导入序回归 | 3 场景（生产 so / 臂 so / 无扩展） | False / True / False 不抛 | **修复有效** |
| WP-A 硬前置 census | 服务内计数器 | control `w16=0`、cand **`w16=0`** | **新臂仍未生效** |
| WP-A T1 两臂 | p512g64 greedy ×3 | ITL 54.17 vs 54.14（−0.05%）、accept 3.824 同 | 无差 |
| WP-A 受控实验 | 单进程，唯一变量 = guard filter | dropped→`mm`；keep→`w8a16` | **真因确证** |
| WP-A 服务反证 | eager vs compiled | `w16` 59660 vs 0 | **真因确证** |
| WP-A 内核端到端价 | eager 两臂（accept 退化） | 138.04 → 127.47（−7.66%） | 仅机制价 |
| WP-B A staging 份额 | `KILL_ASTAGE`（M=4） | 4.30 ms / 13.1% | — |
| WP-B LUT 份额 | `KILL_LUT`（M=4） | 10.13 ms / 31.0% | — |
| WP-B 争用 | 两者同去 vs 分别去 | 0.63 ms / 4.3% | — |
| WP-B 上界 | 32.71 − 4.30 | **28.41 ms > 25.92** | **灰区维持，不立项** |
| WP-C F 三桶 | rank0 trace，decode 中位 | 见 §1.5 | 完成 |
| WP-C 闭合 | F 差 vs GEMV 差 | +1.35 ms（2.7%） | **CLOSED ≤10%** |
| WP-D V3 v2 | 32 例固定集 | spread 0.000，四档基线 | **门恢复判别力** |
| WP-E O4 凭证 | 全盘搜索 + 指纹 | 原件不存在、不可重建 | **永久不可判** |

## 3. WP-A：为什么"修了导入序还是没跑"

### 3.1 修的是什么

`vllm/model_executor/kernels/linear/scaled_mm/gfx906_sdot4.py` 模块头，与
`vllm/platforms/rocm.py` / `gfx906_fp8.py` 同款 fail-open：

```python
import contextlib
...
with contextlib.suppress(ImportError):
    import vllm._rocm_C  # noqa: F401
```

没动派发逻辑、env 语义、内核代码。三条回归：生产 `.so` → `False`（无 op，正确）；
S110 臂 `.so` → `True`；扩展缺失 → `False` 且不抛。

### 3.2 为什么它不够（本刀最重要的负结果）

S111 §1.1 写"导入序导致 op 未注册"。本刀先在 S111 自己的数据里找到反证：
cand7 的日志明确是 `[s111-census] import _W8A16I=True avail=True op=True
custom_op=True`，而同一个进程里 `w16=0` —— 导入序 overlay 已经生效，新臂仍然没跑。

受控实验（`.s111f/a/diag_one_case.py`，每例独立进程，只改 `guard_filter_fn`）：

| first_M | probe_M | guard filter | 实际发射的内核 |
|---:|---:|---|---|
| 8192 | 4 | **dropped**（vLLM 生产口径） | `w8a8_sdot4`（死） |
| 8192 | 4 | keep | `w8a16i_gemv`（活） |
| 1 | 4 | keep | `w8a16i_gemv`（活） |

服务级反证（同 `.so`、同 env、同影子树，只加 `--enforce-eager`）：

```
compiled (生产口径): w16=0
eager             : w16=8  →  真正压测后 w16=59660
```

**机制**：`vllm/compilation/wrapper.py:120-146`

```python
options["guard_filter_fn"] = torch.compiler.skip_all_guards_unsafe  # 丢全部 guard
torch.compile(..., fullgraph=True, dynamic=False, options=options)
```

`dynamic=False` + 丢 guard ⇒ trace 时具体的 M 被当成常量，`m <= 8` 的 Python
分支只在 trace 那一刻成立一次；profile 阶段跑的是 M=8192，于是图里焊死的是
`mm` 腿。**这是"符号 M 下的 Python 分支 + guard 被丢"的组合，不是开关没到进程。**

### 3.3 出口

按施工图预注册三分支：全绿 → 采纳候选；G4 红 → 永久关闭；仍 `w16=0` →
"导入序修复失败，上报用户"。实际是**第四种**：导入序修复成功、但 `w16` 仍为 0，
因为阻塞项不是导入序。预注册没覆盖这一情形，按最保守的类比处置：

**S110 维持"不采纳、默认关"**；采纳入口从"修导入序"改判为"**把 M 分支移出被
trace 的区域**"（例如让 op 内部按运行时 M 分派，而不是在 Python 里按 shape 分支）。
那是派发逻辑改动，需另立设计图，本刀不做。

## 4. WP-B：T4 判死

三臂影子构建（只落 `.s111f/arms/`，生产 `.so`/软链/服务零改动）：

| 臂 | md5 | M=4 每步 |
|---|---|---:|
| base（现役） | `9ce7f53d…` | 32.71 ms |
| kill_astage | `29bd34d3…` | 28.41 ms |
| kill_lut | `7941c6c3…` | 22.57 ms |
| kill_both | `84aa7df9…` | 18.90 ms |

- A staging 份额 **4.30 ms（13.1%）**；LUT 份额 **10.13 ms（31.0%）**；
  两者之和 14.43 vs 同去 13.80 ⇒ 争用 **0.63 ms（4.3%）** —— 争用项**存在但很小**，
  这正是 S111 唯一没量的那一项，现在量完了；
- 切片 A 的**收益项就是 A staging 那 4.30 ms**，所以它的上界是
  `32.71 − 4.30 = 28.41 ms`，**高于预筛线 25.92**（差 2.49 ms），加争用后 29.04 ms。

**判定：灰区维持，不立项** —— 而且是"上界都不够"，不是"风险太大不敢试"。
S109 GGA（fp8 上更差）与 S105 §4.4 split-K 不立项同时锁死。

## 5. WP-C：F 是碎片化长尾

口径：p512g64 greedy、`--temperature 0`；ITL 锚 fp8 56.93/57.00/56.99、
int8 54.11/54.12/54.12（离散 ≤0.1%）；trace 按引擎自己的
`execute_context_*_generation_1` 注解切 decode 步。

失败与排障记录（供后人少走弯路）：

- torch profiler 默认活动的 trace 里**一个 kernel 都没有**（只有 `python_function`），
  必须显式 `"torch_profiler_activities":["CPU","CUDA"]`；
- `ignore_frontend:true` 才只出 worker trace（否则多一个 30 MB 的 async_llm trace）；
- `hipprof` 的 session 模式（`--session/--session-client`）在本机需要
  `/tmp/hipprof_session_1000_<name>`，该文件未被创建，动态 attach 不可用 ——
  本刀因此走 vLLM 自己的 `/start_profile` + `/stop_profile`，不做动态 attach。

结果见 §1.5。**关键判读**：F 的 15.7–18.8 ms 里没有单桶 >8 ms 的"热点"，
所以"下一刀先拆 F"这个方向对，但拆完的结论是"**F 没有一个大头可砍**"——
它由迭代外 host（6.6–8.2 ms）+ int8 量化器（1.74 ms）+ GDN/MTP 更新（0.9–1.9 ms）
+ 几十个 ≤0.4 ms 的小内核组成。要动只能动 host 派发合并，且必须先证明
那 6.6–8.2 ms 里调度器占多少（本刀没拆到那一层）。

## 6. WP-D：V3 v2

见施工图与 `.s111f/README.md` §5。要点：

- 首版固定集用 4 chars/token 猜长度，实测填充体 4.86 chars/token，
  "8192" 只到 6626 token —— **已改成用模型 tokenizer 迭代校准**，现 32 例
  全部命中目标 ±1 token（这是"不许心算"条款的一次真实拦截）；
- 组内 spread = 0.000（比"≤1%"更严）；
- 同档 8 例 accept 1.939…4.000，门宽 ±2% 远小于组内离散 ⇒ 判别力恢复。

## 7. WP-E：O4 凭证

见施工图与 `.s111f/README.md` §6。要点：原件不存在且**不可重建**，
故记"永久不可判"；候选臂 `check.log` 完整 ⇒ §4/§4b 判别结论仍可引用；
现役 capture 已归档只读。

## 8. 交付物

| 文件 | 用途 |
|---|---|
| `.s111f/README.md` | 台账：七个 WP + 门线引用 + 白名单 md5 基线 |
| `.s111f/wp0_snapshot.txt` / `whitelist_md5.txt` | 零改动基线 |
| `.s111f/arms/build_{killastage,kill_lut,kill_both}/` | WP-B 影子臂（不落生产） |
| `.s111f/a/diag_one_case.py` | WP-A 受控实验（唯一变量 = guard filter） |
| `runs/s111f/{a,b,c,d,e}/` | 各 WP 原始数据 |
| `runs/s111f/d/v3_prompts.json`(+`.md5`) / `v3_gate_v2.py` | V3 v2 固定集与判定 |
| `runs/s111f/c/{f_breakdown.json,f_breakdown.md}` | F 三桶 + 闭合 |
| `runs/s111f/e/`（只读 + `MD5SUMS`） | O4 归档 |
| `BUILD.md` §3.1 / §3.6 | relink 孪生源入库 + 写前 realpath 雷区 |
| `gfx906_sdot4.py` | 唯一代码改动（导入序，fail-open） |

## 9. 零改动复核

| 项 | 开工 | 收工 |
|---|---|---|
| 生产 `.so` md5 / 软链 | `9ce7f53d…` → `.s104/arms/build_mnfix` | **同左** |
| `fp8_emu_gemm.cu` / `w8a8_sdot4.cu` | `4798be62…` / `0aa1481d…` | **同左** |
| `triton_unified_attention.py` | `b99c29fa…` | **同左** |
| `z100-vllm-mtp2` | active / 200 | **active / 200** |
| 卡 2/3 测试单元 | — | 已停净（`:8001` 无监听） |

仓库改动只有四处：`gfx906_sdot4.py`（WP-A 一行）、`BUILD.md`（WP-F）、
`z100-s106-result.md` / `s23-o6-o3o4-e2e.md`（增补引用，不改正文）。

## 10. 后续建议（不属本刀）

1. **S110 若要复活，唯一入口是"把 M 分支移出 trace 区域"** —— 让
   `w8a16_sdot4i_mm` 内部按运行时 M 分派（op 体内已有 GEMV/GEMM 二分，把
   W8A16 选择也放进去即可），而不是在 `apply_weights` 里写 Python 分支。
   这条要单独立设计图，并重跑 WP-A §3 的全部门。
2. **F 的下一刀要拆到 host 那一层**：本刀证明 F 没有内核大头，6.6–8.2 ms
   的"迭代外 host"是最大单桶，但它含 HTTP/调度/采样器，需要单独一小时级别的
   拆解才有结论。
3. **长 ctx 的 F 必须另测**：p512g64 的 attention 只有 0.38 ms，131k 下
   attention 是另一个量级，本表不可外推。

> **后续（2026-11-20 建模更新）**：上述第 1 条（dispatch 内移）已升级为
> S112 施工图的第一优先级 WP-A，并合并 kbw 内核设计（双缓冲+slice2048，
> `runs/k-opt-20261120/kbw.py`）、动态 k 表（kdyn.py）与 TP4 锚定
> （`docs/design/z100/s112-w8a16i-revival-kboundary/s112-construction.md`）。
> 本刀 §2.4 的 guard 特化机理是 S112 WP-A 的直接依据。
