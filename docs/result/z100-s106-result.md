# S106 结果：decode 注意力 HIP 内环 TP2 放行（做完，**不采纳**）

日期：2026-11-18。施工图：
[`docs/design/z100/s106-attn-kvint8-tp2-gate/z100-s106-attn-kvint8-tp2-gate-construction.md`](../design/z100/s106-attn-kvint8-tp2-gate/z100-s106-attn-kvint8-tp2-gate-construction.md)；
台账：[`.s106/README.md`](../../.s106/README.md)；原始数据：[`runs/s106/`](../../runs/s106/)；
门改动补丁：[`.s106/gate_fix.patch`](../../.s106/gate_fix.patch)；汇总：[`runs/s106/summary.json`](../../runs/s106/summary.json)。

## 1. 结论（先看）

1. **门确实修对了，效果比施工图预估大一个量级**：TP2 decode 首次走
   `gfx906_attnd_decode_inner_kvint8`，服务日志出现
   `int8-KV decode inner loop enabled`、`k_head_stride` 回退行消失。
2. **decode 步时（ITL）在大 ctx 上腰斩**：131k **164.64 → 77.81 ms
   （−52.7%）**，32k **85.41 → 62.80（−26.5%）**，8k **65.82 → 58.95
   （−10.4%）**，512 **57.62 → 57.02（−1.0%）**。施工图预估 131k 只有
   −10.4%，实测是它的 5 倍 —— 原因是施工图按"注意力只占 1.8%"的外推，
   而实测 Triton 3D 在 131k 每步吃 87 ms。
3. **prefill 速度零变化**（同口径逐项复测）：2048/8192/32768/131072 全部
   在 **±0.5%** 内（−0.06% / −0.44% / −0.27% / +0.11%）。这符合预期：
   本刀只动 decode 门，prefill 侧本来就已经走 int8 内环（S81 之后一直是
   `int8-KV prefill inner loop enabled`），本刀没碰它。
4. **但数值门红，按施工图"2 处数值面各自过门"的纪律，不采纳**：
   - kernel-vs-fp32 参考（同一份 int8 K/V + 同一套 int8 Q 量化）：
     **1.27e-3 ~ 1.75e-3**，20 个角点全过 5e-3 线（内核本身合格）；
   - **HIP vs 当前生产 Triton 3D 路径：max|Δ| 1.1e-4 ~ 3.5e-3**，
     且 **不是逐位一致**——施工图 G-A1 写的是 "max|Δ| = 0 vs Triton 3D"，
     这个期待**在构造上就不成立**：int8-KV 内核在 Q prologue 里把 Q 按
     per-(token,head) 量化成 int8（`attnd_inner_kvint8.hip` #L148-171），
     Triton 3D 路径把 K/V 反量化回 fp16 后用 fp16 Q 做 `tl.dot`。两者
     在 Q 上的数值面不同，这是 S81 内核的既有性质，不是本刀引入；
   - 服务级 greedy 探针：**8 个 prompt 里 2 个分叉**（p2 翻译句、p5
     量化术语）；per-token logprob（4 个 prompt × 160 token，551 个
     对齐位置）：median **1.0e-4**、p95 **1.2e-2**、max **5.7e-2**，
     第 2 个 prompt 在第 70 个 token 分叉。
5. **处置**：源码已回滚到开工态（`triton_unified_attention.py` md5
   `184ce428…`），补丁存在 `.s106/gate_fix.patch`，供后续"int8-KV 内核
   Q 量化关门 / 或把 Triton 侧也对齐 Q 量化"的专项复用。生产 `.so`
   全程未动（`9ce7f53d…`），生产单元保持 inactive。

## 2. 施工图勘误（必须先看，决定了改法）

施工图把 op 收到的张量写成 `(blk, nkv, slot, hs+pad)` 并据此给了替代门
`k.stride(1) % 8 == 0`。**实测 op 收到的是转置后的视图**：

`TritonAttentionImpl._pth_key_value_caches`（`triton_attn.py:779-789`）
先 `kv_cache.transpose(1, 2)` 再 `split`：

```text
logical kv : (4, 2, 1632, 520)   strides (1697280, 848640, 520, 1)
op 收到 k  : (4, 1632, 2, 260)   strides (1697280, 520, 848640, 1)
             dim1=slot  dim2=head  stride(2)=848640（页级 head stride）
```

于是：

- 症状判断对：旧门 `k.stride(2) == head_size` 在 nkv=2 时恒假，TP2 从未
  走过 int8 内环；
- 施工图给的替代条件照抄会**把 slot 轴当成 head 轴**（`stride(1)`=520 是
  slot stride）。门能"过"，但诊断表会与主门不同义，nkv=1 时还会误判。
- 本刀改成按 op 实收视图写：`k.size(1) == block_size`（slot 轴在 dim1）、
  `k.size(2) == num_kv_heads`（head 轴在 dim2），stride/对齐条件仍在
  `_kvint8_inner_gate` 里（`stride(1) % 4`、`stride(0) % 4`、`stride(3)==1`），
  并在 kernel 侧只读确认 `slot_dim2` 嗅探对这个视图落到
  `slot_dim2=False` 分支（`nkv=size(2)=2`、`token_stride=stride(1)=520`、
  `head_stride=stride(2)=848640`、`block_size=size(1)=1632`）。

## 3. 实测数字

### 3.1 decode 服务 A/B（卡 2/3、TP=2、MTP k=3、int8_per_token_head KV）

同实例口径：两臂都走 `serve_deploy.sh` 全量 env（63 个旋钮），只换
`VLLM_CACHE_ROOT`（独立根 `/mnt/game/vllm-cache-s106`）、卡对、端口、
API key；两臂之间只差门那几行。p512g64 ×3 两臂离散度 0.15% / 0.25%
（G7 线 3%）。长 ctx 各 3 次（含重复臂）。

| ctx | 臂 | ITL 中位（ms/步） | TPOT（ms/token） | TTFT 稳态（ms） | 接受长度 |
|---:|---|---:|---:|---:|---:|
| 512 | 基线（Triton 3D） | 57.62 | 16.46 | 405 | 3.611 |
| 512 | **门修后（HIP int8）** | **57.02（−1.04%）** | **16.29（−1.04%）** | 409（+1.0%） | 3.611 |
| 8192 | 基线 | 65.82 | 27.16 | 11184 | 2.462 |
| 8192 | **门修后** | **58.95（−10.44%）** | **24.33（−10.44%）** | 11154（−0.26%） | 2.462 |
| 32768 | 基线 | 85.41 | 48.81 | 43827 | 1.750 |
| 32768 | **门修后** | **62.80（−26.47%）** | **35.89（−26.47%）** | 43455（−0.85%） | 1.750 |
| 131072 | 基线 | 164.64 | 47.04 | 327563 | 3.667 |
| 131072 | **门修后** | **77.81（−52.74%）** | **22.23（−52.74%）** | 328120（+0.17%） | 3.667 |

- **接受长度完全一致**（3.611 / 2.462 / 1.750 / 3.667），因为 MTP 的
  verify 输出在贪心解码下与步时无关；两臂 TTFT 稳态差 ≤1%，说明 prefill
  未被牵连。
- 131k 稳态吞吐（1000/TPOT）：**21.26 → 44.98 tok/s**。
- p99 ITL：131k **166.2 → 78.8**、32k **97.4 → 64.0**、8k **85.2 → 59.4**，
  尾部同向改善，不是均值把噪声吃掉。
- ITL 随 ctx 的斜率：基线 **819.7 µs/1k** → 门修后 **159.2 µs/1k**
  （用 .venv/bin/python 由 512 与 131072 两点实算）。

### 3.2 prefill 速度（同口径逐项复测）

`vllm bench serve --dataset-name random` 的随机数据集**不吃 `--seed`**
（它用 `DEFAULT_SEED` 重建），所以第一轮 prefill 扫描的 r2/r3 全是**同一条
prompt**、TTFT 掉到 0.45 s —— 那是 prefix cache 命中，不是 prefill。改用
`.s106/bench_prefill_tok.py`：每次送一组随机 token id（`max_tokens=1`），
`cached_tokens=0` 由服务端回执确认，e2el 即 prefill wall time。

| 输入长度 | 基线（Triton 3D decode） | 门修后 | 差 | 吞吐 |
|---:|---:|---:|---:|---:|
| 2048 | 3.46 s（3 次中位） | 3.46 s | **−0.06%** | 592 → 593 tok/s |
| 8192 | 11.06 s | 11.01 s | **−0.44%** | 741 → 744 tok/s |
| 32768 | 53.76 s | 53.62 s | **−0.27%** | 610 → 611 tok/s |
| 131072 | 380.63 s | 381.05 s | **+0.11%** | 344 → 344 tok/s |

结论：**本刀对 prefill 无影响**（预期内 —— 本刀只动 decode 门；prefill
侧自 S81 起就在走同一个 int8 内环，两臂日志都是
`int8-KV prefill inner loop enabled`）。

### 3.3 内核微测（单次注意力调用，block 1632、segs 16、20 次平均）

| ctx | m | HIP int8 内环 | Triton 3D | 差 |
|---:|---:|---:|---:|---:|
| 512 | 1 | 0.366 ms | 0.398 ms | −7.9% |
| 512 | 4 | 0.290 ms | 0.393 ms | −26.2% |
| 8192 | 1 | 0.319 ms | 0.554 ms | −42.4% |
| 8192 | 4 | 0.317 ms | 0.753 ms | −57.9% |
| 32768 | 1 | 0.666 ms | 1.517 ms | −56.1% |
| 32768 | 4 | 0.738 ms | 2.669 ms | −72.3% |

与步时对照：每步 18 个 unified-attn 调用（16 层 + draft + verify 的行数），
32k 微测 x18 预估省 34.8 ms、实测省 22.6 ms（其余项被框架开销吃掉一部分），
131k 微测省得更多（该形状微测未跑，超出 256 段缓冲之外，按步时反推
**87 ms**）。**微测只解释机制，服务级才是判据**（施工图 §6 一致）。

### 3.4 数值门

| 门 | 定义 | 实测 | 结论 |
|---|---|---|---|
| G-A1 kernel 自身 | HIP vs fp32 参考（同 int8 K/V、同 int8 Q） | 20 角点 **1.274e-3 ~ 1.753e-3**（线 5e-3） | 绿 |
| G-A1 逐位 | HIP vs Triton 3D，`max\|Δ\| = 0` | **1.106e-4 ~ 3.540e-3，非逐位** | **红（且该门在构造上不可达）** |
| G-A2 嗅探单测 | nkv∈{1,2} × pad∈{0,4,16} × block∈{16,832,1632} + fp16 负例 | **20/20 PASS**（`.s106/wpA2_sniff.py`） | 绿 |
| G-A3 服务路由 | `enabled` 行出现、`skipped: 'k_head_stride'` 消失 | 两臂日志各确认（见 §5） | 绿 |
| G-A4 服务 A/B | p512g64 ×3、离散度 <3% | −1.04%、离散度 0.25% / 0.15% | 绿 |
| G-A5 c=2 不变 | `num_seqs == 1` 未动，c=2 仍走 Triton | 门函数直接断言 `num_seqs=2 -> False`；c=2 smoke 2 请求均正常返回 | 绿 |
| G-A6 生产零改动 | `.so` md5、生产单元、4 卡 | `9ce7f53d…` 不变、`inactive`、NRestarts=1 未增长 | 绿 |
| **服务级 greedy**（施工图 §4 WP-A4 未列，本会话补） | 8 prompt greedy | **2/8 分叉**（p2 第 60 字符、p5 第 28 字符） | **红** |
| **per-token logprob** | 4 prompt × 160 token | median 1.0e-4 / p95 1.2e-2 / max 5.7e-2，1 处 token 分叉（p2 @70） | **红（超出噪声）** |

**为什么 G-A1"逐位 = 0"不可达**：int8-KV 内核把 Q 量化成 int8，Triton 3D
路径用 fp16 Q。两条路径的 Q 数值面不同，差值量级正好是 fp16→int8 舍入
（实测 rel(q8)=1.75e-3 自身即在门内，但 vs fp16-Q 的参考是 1.0e-2）。
这是 S81 内核的既有设计（TP4 nkv=1 时代同样存在），不是本刀引入；但
**生产是 TP2，本刀第一次把它带进生产派发**，所以按数值门必须拦。

## 4. 施工内容

| WP | 产物 |
|---|---|
| WP-A0 | `.s106/wp0_snapshot.txt` |
| WP-A1 | `runs/s106/baseline/serve_*.log`、`runs/s106/bench/baseline_*`、`.s106/launch_prod.sh` |
| WP-A2 | 门改动见 `.s106/gate_fix.patch`（`.pre_a2` / `.post_a2` 两份全文） |
| WP-A3 | `.s106/wpA2_sniff.py`（20 例嗅探单测）、`.s106/wpA3_corner.py`（20 角点 + 微测）、`runs/s106/{sniff,corner}.json`、`runs/s106/micro/` |
| WP-A4 | `runs/s106/bench/{baseline_k3,gatefix_k3,*}*`、`runs/s106/gatefix/serve_*.log` |
| 收工 | `.s106/wpA5_snapshot.txt`、`runs/s106/summary.json`、`.s106/README.md` |

门改动的实质（`vllm/v1/attention/ops/triton_unified_attention.py`）：

```python
# decode int8-KV 主门（原两行）
-            and (num_kv_heads == 1 or k.stride(2) == head_size)
-            and (num_kv_heads == 1 or v.stride(2) == head_size)
+            # int8 缓存到 op 时是 (blk, slot, nkv, hs+pad)：dim2 是 head 轴，
+            # stride(2) 是页级 head stride，永远不等于 head_size
+            and k.size(1) == block_size
+            and v.size(1) == block_size
```

`_hip_inner_layout_mismatch` 增加 `kvint8` 参数：int8 分支报
`slot_axis` / `head_axis` 两条同义检查，对齐线用 4（int8 页是 4 字节对齐）
而不是 8；两处调用点按 `use_per_token_head_scales` 传参，让诊断行与真正
跑的门同义（否则改门后诊断要么永不触发、要么误报）。

## 5. 凭证

| 项 | 开工 | 收工 |
|---|---|---|
| `triton_unified_attention.py` | `184ce428…` | `184ce428…`（已回滚） |
| `vllm/_rocm_C.abi3.so` | `.s104/arms/build_mnfix`、`9ce7f53d…` | 同左 |
| `z100-vllm-mtp2` | inactive / NRestarts=1 | 同左 |
| 8000 端口 | 空 | 空 |
| 4 卡 | 0% | 0%（收工时 intake 实例已停） |

路由日志：

```text
# 基线臂（开工态门）
gfx906 decode HIP inner loop skipped: layout condition 'k_head_stride' does not hold
# 门修后
gfx906 int8-KV decode inner loop enabled: head=256, block_size=1632, segments=256
gfx906 int8-KV decode inner loop enabled: head=256, block_size=1632, segments=16
```

## 6. 后续（若要把这条收益拿回来）

1. **对齐 Q 的数值面**（首选）：让 int8-KV 内核读 fp16 Q，或让 Triton 3D
   路径也按 per-(token,head) int8 量化 Q（后者会拖慢 fallback）。前者只需改
   `attnd_inner_kvint8.hip` 的 Q prologue 与 QK 点积形态（int8 K × fp16 Q
   不能用 `v_dot4`，要么把 K 反量化回 fp16，要么 Q 保留 int8 但换更细的
   量化位宽）；需要重测 `v_dot4` 路径的吞吐，可能吃掉一半收益。
2. **只放行 32k+**：`−26% / −53%` 的收益集中在长 ctx，短 ctx 只有 −1%。
   但数值门与 ctx 无关，分 ctx 放行不能解决分叉问题。
3. **接受有损**：把 greedy 分叉率（2/8）与 logprob 漂移当作 int8 KV 格式
   的既定代价显式签收（S81 当年就是这么上的生产，代价是
   logprob 最大偏 0.036 nat / 0 翻转）。本会话实测漂移 median 1e-4、
   p95 1.2e-2、1/551 分叉，比当年 S81 记录更好，但**不是 0**。

---

## 7. 复活着色（2026-11-19 补记，S111 复验）

本刀的"不采纳"是按**当时门禁**的正确判定；此后门禁变更 + 用户显式签收，
改动以单独流程重新进栈并采纳（`serve_deploy.sh` L99–111 注释、2026-11-19 用户复验）。
S111 对生产现役（即带本刀门的那套源码）重跑 V1–V5，凭证如下
（原始数据 `runs/s111/t2/`，台账 `.s111/README.md` §4）。

### 7.1 作废门

**G-A1「vs Triton 3D 逐位一致」作废** —— 构造上不可达：HIP 内环把 Q 按
per-(token,head) 量化成 int8，Triton 3D 用 fp16 Q（S81 既有性质）。S111 复测
直接量化了这一点：生产口径下 `hip_rel(q8) = 1.28e-3 ~ 1.75e-3`，而
`hip_rel(q16) = 8.3e-3 ~ 8.5e-3` —— 两个数分别对应"用同一 int8 Q 比较"与
"用 fp16 Q 比较"，后者才是那条门在做的事，它测的是 Q 量化面，不是内核正确性。
由 **V1（vs fp32 参考，20 角点，≤5e-3）** 替代。

### 7.2 补验凭证

| 项 | 结果 | 数据 |
|---|---|---|
| V1 vs fp32 参考（生产口径 `VLLM_GFX906_ATTN_DECODE_HIP_INNER=1`） | 26 角点 0 失败，worst **1.657e-3 ≤ 5e-3** | `runs/s111/t2/v1_corner_hipon.log` |
| V2 模型评估 | 8 prompt greedy 电池跑通、无空输出/复读；**对照臂 = 自身数值面，判别力为零**，仅作冒烟 | `runs/s111/t2/quality/` |
| V3 接受长度 | 131k **3.667**（窗口 3.667±2% ✅）、512 **3.611** ✅；8k/32k 的 accept 随随机 prompt 变化（同 ctx ×3 完全重复 2.462 / 1.912），**该门在此口径下无判别力**，记 N/A | `runs/s111/t2/prod_*.json`、`var_*.json` |
| V4 logprob | 现役 vs 本刀 gatefix capture：可比特数 560，median **4.67e-5 ≤ 1e-3**、p95 **1.18e-2 ≤ 2e-2** | `runs/s111/t2/v4_prefix.txt` |
| V5 收益复现 | 131k ITL **78.03 vs 77.81（+0.3%）**、32k **62.86 vs 62.80**、8k **58.87 vs 58.95**、512 **56.95 vs 57.02**，四档全在 ±3% | `runs/s111/summary.txt` |

### 7.3 状态

**S106 维持"采纳"**（2026-11-19 用户签收的有损面），本刀补的是凭证、不改判。
长 ctx 收益计入生产基线：131k ITL 锚点 77.8–78.0 ms、32k 62.8、8k 58.9、512 57.0。

---

## 附：V3 门 v2 定义（S111f 增补，2026-11-20）

本节只**引用**，不修改上文任何历史正文。

S111f WP-D 查清：`vllm bench serve --dataset-name random` 用 `DEFAULT_SEED`
重建 prompt，重复同一条命令 = 同一条 prompt，因此 §3.1 的 accept 列
（3.611 / 2.462 / 1.750 / 3.667）测的是**随机文本难度**，在任何固定集上都
不可能复现。按"换数据集 = 换门"的纪律，V3 改为 v2：

- **固定 prompt 集**：`runs/s111f/d/v3_prompts.json`（md5 `1a6ecb48…`），
  8 条基文本 × 4 档 ctx = 32 例，无 RNG，token 数用模型 tokenizer 校准到 ±0.5%；
- **抽样**：512:8 例 / 8192:8 例 / 32768:4 例 / 131072:2 例；
- **组内**：3 次重复必须逐位相同（实测 spread = 0.000）；
- **通过条件**：每档均值与每一例都在基线 ±2% 内；
- **v2 基线**（现役 fp8，`runs/s111f/d/prod_v3_full.json`）：
  512 **2.972**、8192 **3.163**、32768 **2.940**、131072 **3.167**。

`runs/s111f/d/v3_gate_v2.py` 是唯一的判定实现。**§3.1 的 accept 列不再是
可复现对照**，其 ITL 列不受影响。

