<!-- Generated summary of runs/s130-row-hip-inner/; the run dir is the primary
     record. Every number here was printed by a script in that dir. -->

# S130 交付：多行 prefill 接入 int8-KV HIP inner（按行拆调用，L2.5）——**过门并采纳**

日期：2026-11-27。设计图 [`DESIGN.md`](../design/z100/s130-row-hip-inner/DESIGN.md)、
施工图 [`BUILD-PLAN.md`](../design/z100/s130-row-hip-inner/BUILD-PLAN.md)。
完整台账 `runs/s130-row-hip-inner/RESULT.md`（含全部脚本、JSON 与臂日志）。

## 0. 一页结论

| WP | 结果 | 关键数字 |
|---|---|---|
| WP0 | 视图可行性**位级通过**；[1,16] 尾步**结案**（不是门的问题） | 4 组几何切片调用 vs 单行调用 `torch.equal` 全 True；尾步实为 2 行 20 token |
| WP1 | 校准：1×4096 fresh / 1×4080 fresh，3 reps 全 valid | 935.5 / 914.4 tok/s |
| WP2 | L2.5 落地 + 微测门**过**（预算 15%，实测 0.3–2.2%） | 1554–1630 vs Triton 3396–3608 ns/千对（**2.2–2.4×**） |
| WP3 | 服务级 A/B：**G2 过门** | mean-TTFT **31.41 → 21.61 s**（−31.2%），gate ≤29.90，余量 8.29 s |
| WP4 | 签收 + 采纳 | C=1 哨兵 8/8 逐位；C=4 质量 34/35 两臂一致；生产 `ALL PASS` |

**生产状态**：unit active、health 200、`.so` 仍 `e527b339`（零 `.so` 变更）、
指纹 `295c27503a2a4252` → **`2fa249b502f3d287`**，逐键只多
`VLLM_GFX906_ATTN_PREFILL_ROW_HIP=1`。

## 1. 机制（为什么这是纯 python 改动）

S129 已证多行 prefill 步用不上 int8-KV HIP inner（门是 `num_seqs == 1`），
只能落 Triton split-KV 3D，同一份因果注意力贵 **2.2–3.6×**。HIP 内核本身是
单序列寻址的（`q_len = cu_query_lens[1]-cu_query_lens[0]`、`seq_len = seq_lens[0]`、
`block_tables` 平铺索引），所以把步张量按行切片后逐行调用**就是**单行调用：

```
for r in rows:  inner(q[r0:r1], block_table[r:r+1], seqused_k[r:r+1],
                      cu_seqlens_q[r:r+2], segm_*[r0:r1])
reduce_segments[...](num_seqs=len(rows), TILE_SIZE=16)
```

无需重建 `.so`。段缓冲按总 token 分配，行切片不越界；`reduce_segments` 本就是
`num_seqs` 通用实现。

**一个必须记住的坑**：新调用点的 reduce 必须用 **`TILE_SIZE=16`**（内核 kTile），
不是 Triton 3D 生产者的 32。用 32 时归约的活跃段数在 `17 ≤ seq_len ≤ 288` 会少于
内核实际写入的段数，尾段被丢弃（实测 s=17/288 的参考误差 0.28/0.34，用 16 后回到
9e-4 量级）。单行路径与 decode 路径一行未改。

## 2. WP2 微测门（同一 walk 的配对价）

| 步几何 | L2.5 ms | Triton 3D ms | 倍率 | L2.5 ns/千对 | Triton 3D ns/千对 |
|---|--:|--:|--:|--:|--:|
| 2×16320 | 413.9 | 904.7 | 2.19× | 1554 | 3396 |
| 4×8160 | 208.1 | 460.2 | 2.21× | 1563 | 3455 |
| 8×4032 | 106.0 | 234.7 | 2.21× | 1630 | 3608 |
| 生产步 4×(8160/8176/8192/4096) | 183.4 | 433.2 | 2.36× | 1462 | 3453 |
| 生产步 2×1664 | 12.4 | 49.8 | 4.03× | 864 | 3478 |

L2.5 相对「逐行单行调用之和」只贵 **0.3–2.2%**（4 组几何），远在 15% 预算内；
有效价 24.8–25.9k ns/千对（16 层步价）对盈亏平衡 57 032 还有 2.2× 余量。

## 3. WP3 服务级 A/B（生产形状 MBT=8192、C=4×8192、gen=2）

两臂同生命周期、同请求流、warm × 3 reps × 中位；完整性用**字节 offset tail +
步 token 守恒**判定，6/6 rep 全 valid。

| step | L2.5 关 | L2.5 开 | Δ ms | Δ% |
|---|--:|--:|--:|--:|
| 2×8160 | 7170 | 5551 | −1618 | −22.6% |
| 3×8176 | 8453 | 5720 | −2734 | −32.3% |
| 4×8192 | 8582 | 5763 | −2819 | −32.8% |
| 3×6560 | 7491 | 4793 | −2698 | −36.0% |
| 2×1664 | 2829 | 1649 | −1180 | −41.7% |
| 1×16 | 460 | 301 | −159 | −34.6% |
| **合计** | **34 984** | **23 776** | **−11 208** | **−32.0%** |

| 指标 | 关 | 开 |
|---|--:|--:|
| mean-TTFT（4 流中位） | 31.41 s | **21.61 s** |
| adm_rate | 936.2 tok/s | **1378.7 tok/s** |
| 单流 TTFT min/med/max | 24.21 / 33.15 / 35.08 s | 17.08 / 22.75 / 23.91 s |

G2（≤29.90 s）**过门，余量 8.29 s**；实测 21.61 s 比 S129 的 L3 投影
（23.40–25.72 s）还好 1.8–4.1 s —— 因为逐行调用拿到的是每行自己的
(q_len, prior) 价，而不是投影用的统一 26.6k。

## 4. 签收

| 门 | 结果 |
|---|---|
| C=1 贪心逐位（8 seeds，安静引擎 + 争用重试） | **8/8 md5 相同** |
| 质量套件 48 流口径（tool/writing/long_ctx） | 两臂 **34/35 与 34/35**，失败集合完全相同（`write-03` @C=1、`long-01` @C=4） |
| C=1 vs C=4 一致率 / 首分叉 | 两臂均 **24/35 = 68.6% / 37 字符**（栈既有属性，S121 起两臂都不到 80%） |
| 两臂 C=4 逐例文本 | 31/35 逐字相同，差异 4 例全在 long_ctx（分叉位置两臂本就不同） |
| decode 锚 2k 1/2/4 | 37.37 / 56.97 / 102.63（锚 36.75/57.30/102.37，±1 ms 内） |

**争用口径**（新发现，已写进脚本）：C=1 请求若与别的波共享一个 step，那一步就是
多行 step，输出合法地依赖归约序 —— 在 **L2.5 关闭**的臂上同样复现（1/8 seed
在负载下漂移）。所以逐位门必须先 quiesce，且不匹配时静置重试两次。

## 5. 工具修复（WP0 交付）

- `runs/s130-row-hip-inner/probe_cell.py`：日志按**字节 offset** 增量读 + 步 token
  守恒校验；不完整 rep 标 `invalid` 不入中位。S129 的 10/42 波次截断由复读整文件 +
  180 s 超时造成，此处两者都消除（另修了并发爬坡时 anchor 取 `ctx_req == conc` 的
  死锁）。
- `runs/s130-row-hip-inner/attrib.py`：`step_work(prior, L)` 与 S129 独立审查逐值
  相同（4/4 用例），uniform-L 只在首块步允许。
- `runs/s130-row-hip-inner/probe_prod.py`：每次调用默认随机 seed base —— 沿用固定
  seed 会命中前缀缓存，把波压成 64 token（实测）。
- 生产 `ITER_DETAILS=0`，journal 里没有 `Iteration(...)` 行，所以 `--unit` 模式用
  `--no-steps` 只判客户端 mean-TTFT（该门本来就是客户端数字）。

## 6. 回滚

`serve_deploy.sh` 里 `VLLM_GFX906_ATTN_PREFILL_ROW_HIP=1` 改 **0** 再 restart
（纯 python 门，无 `.so` 变更，缓存不必重建）。单行路径与 decode 路径零改动，
关掉即回到 S129 的 31.41 s 基线。
