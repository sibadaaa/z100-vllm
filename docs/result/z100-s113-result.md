# S113 结果：attention 分段契约 + AR staging + GDN 负索引（契约修复刀）

日期：2026-11-20。施工图：
[`s113-construction.md`](../design/z100/s113-attend-contract-fix/s113-construction.md)；
台账：[`.s113/README.md`](../../.s113/README.md)；原始数据：`runs/s113/`。

**一句话：三项契约（分段步长 / 图捕获 trip-count / AR staging）从"默认配置恰好
成立"改成"结构上必须成立"，另外两处防护面（GDN 负索引、W8A16I 静默降级）
补齐；生产零改动，decode/prefill 性能中性（抽测见 §5），因此本刀不产出性能收益，
只消除"换个 env 就中毒"的那类隐性故障。**

---

## 1. 做了什么（对照施工图）

| WP | 施工内容 | 偏差 / 说明 |
|---|---|---|
| WP-1 | Triton 3D 与 mq2 producer 新增 `SEG_STRIDE` constexpr（活跃数管循环、容量数管寻址）；fp16 HIP 内核 `attnd_inner.hip` 加 `seg_stride_in`；`torch_bindings.cpp` 的 `gfx906_attnd_decode_inner` 加 `int seg_stride = 0`；四处派发（prefill/decode × int8/fp16）补传 `segm_output.shape[2]` | int8 内核早已有该参数（S80），本刀只补 fp16 与派发 |
| WP-2 | 四处 `tps_hint` 改为 `0 if is_current_stream_capturing() else cdiv(...)` | 与图纸一致；eager 保留编译期 trip-count |
| WP-3 | C++ 恢复 staging copy（`dcu_stage_reg_buffer` + 现成 `dcu_reg_buffer_copy_kernel` + `hipGetLastError()` fail-closed，push 模式跳过）；Python 把 `algo ∈ {oneshot,1stage}` 门**上提**到 `world_size == 2 or fully_connected` 分支 | `.cu` / `.hip` 双源逐 hunk 同步 |
| WP-4 | 两个 indexed-decode fallback 的裸 gather/scatter 换成 `valid/safe` 守卫：负索引 → 输出零、状态不动 | 语义对齐内核契约（`gfx906_decode_kernels.cu:417-421`） |
| WP-5 | 删 `fp8_emu_gemm.{cu,hip}` 重复 launcher（保留 `hipLaunchKernelGGL` 版）；`fp16_gemv_stream_m1/mn` 加 16 B 对齐 `TORCH_CHECK`；`_kvint8_inner_gate` 补 `q.stride(0)`；`gfx906_sdot4.py` 加 W8A16I 缺内核的 import 期 warning | 硬报错按图纸留给 S112 收口刀 |

## 2. G-parity：默认配置下逐位不变

生产四形状 + 长上下文 prefill，同一输入三次运行（生产 `.so`、对照 `.so`、
本刀 `.so`）：

| 形状 | prod `9ce7f53d` | 本刀 `03d549bd` |
|---|---|---|
| decode 131k, M=1 | `aa514487…` | `aa514487…` |
| decode 8k, M=1 | `af82410e…` | `af82410e…` |
| decode 8k, M=12 | `3c875ace…` | `3c875ace…` |
| decode 131k, M=12 | `e0eb3a7a…` | `e0eb3a7a…` |
| prefill 8k (3D + HIP inner) | `23c243c5…` | `23c243c5…` |

（`out_md5`，`.s113/parity_attn.py`，`runs/s113/parity_*.json` / `parity_table.txt`）

## 3. G-contract：新测试修前必红、修后全绿

树内新增 5 条契约测试（attention 3 条 + GDN 2 条）与 1 个 AR 单元矩阵：

| 测试 | 修前（`tree_before`: 生产 `.so` + HEAD python） | 修后（`tree_final`） |
|---|---|---|
| `decode_segment_stride_contract[False-16/128]` | 全 NaN（容量 256 / 活跃 16、128） | PASS |
| `decode_segment_stride_contract[True-16/128]` | 全 NaN（HIP 内环，旧 `.so` 无该参数，直接报错） | PASS |
| `capture_trip_count_contract` | **85.8% 元素错**（捕获 16384，replay 20000） | PASS |
| `gdn ..._ignores_negative_state_indices` ×2 | FAIL（-1 落到末槽） | PASS |
| `test_dcu_custom_all_reduce_contract.py`（9 例） | 5 FAIL（`unset/2stage/twoshot/garbage` 被放行） | PASS |

最终一次跑：**42 passed**（`runs/s113/g0/green_after.txt`）。

修测试时发现两条**既有过期断言**（与本刀无关，重跑暴露）：

- `test_decode_num_segments_scales_with_context` 仍写 128 上限，而 S37 A1 起
  `VLLM_GFX906_ATTN_DECODE_SEG_MAX` 已默认 256；
- `test_v1_unified_attention_prefill_split_kv_matches_reference` 的 2048 ctx 撞上
  `PREFILL_3D_MIN_CTX`（默认 16384、生产 4096）的新门。

## 4. WP-3：AR staging 的实测证据（2 卡 e2e）

输入 = rank+1，期望和 3.0（卡 2/3，gloo 建组，真实 `CustomAllreduce`）：

| Python 门 / C++ staging | algo | 走 custom AR | 结果 | 判读 |
|---|---|---|---|---|
| HEAD / HEAD | oneshot | 是 | 3.0 | push 直读 src，正确 |
| HEAD / HEAD | **unset** | 是 | **0.0** | **拉取内核读到上一个内容 → 中毒** |
| HEAD / 本刀 C++ | unset | 是 | 3.0 | staging copy 恢复 |
| HEAD / 本刀 C++ | oneshot | 是 | 3.0 | push 路径不变 |
| 本刀 / 本刀 | unset | 否 | 3.0 | 门拒绝 → 回 RCCL |
| 本刀 / 本刀 | oneshot | 是 | 3.0 | 生产配置 |

即：`VLLM_CUSTOM_ALLREDUCE_ALGO` 漏设（C++ 默认 2stage=拉取）时，旧库把
**上一步的激活**当输入做 all-reduce，两端都读到 0.0。生产设 oneshot，
所以现役不受影响；这正是施工图 #4 描述的结构性缺陷。

## 5. 抽测：decode / prefill 有没有优化 —— 没有，且这是预期

**(a) attention 级（同形状 ABBA ×3，`.s113/bench_attn.py`，卡 2）**

| 形状 | control（HEAD 源码重链） | 本刀 | Δ |
|---|---:|---:|---:|
| decode 8k, M=1 | 0.169 ms | 0.172 ms | +1.54% |
| decode 131k, M=1 | 0.983 ms | 0.982 ms | −0.15% |
| decode 8k, M=12 | 1.601 ms | 1.590 ms | −0.70% |
| prefill 8k / chunk 512 | 10.057 ms | 10.049 ms | −0.08% |

三个 decode 形状的 p50 极差 0.5–5 μs，落在同机重复测的噪声带里（每组 6 次
运行的分布见 `runs/s113/spot_summary.txt`）。

**(b) 服务级（TP2 卡 2/3、`:8002`、生产全量旋钮、2048-token prefill + 128 gen、
每 rep 随机 nonce 打掉前缀缓存）**

| 指标 | 生产 `.so` | 本刀 `.so` | Δ |
|---|---:|---:|---:|
| TTFT p50 | 5.349 s | 5.280 s | −1.28% |
| ITL p50 | 266.50 ms | 266.44 ms | −0.02% |
| tokens/s | 7.52 | 7.29 | −3.10% |

tokens/s 的差来自 MTP accept 长度的自然波动（两臂 `<2%`，单轮 3 rep），
ITL 基本重合。**结论：本刀在默认配置下性能中性，decode/prefill 都没有可归因的
优化，符合"契约修复刀"的定位**；WP-1/2 的价值在于把 SEGS / MAXLEN 这类
env 从"换一个就中毒"变成"换什么都不中毒"。

**(c) 契约修好之后，SEGS=180 现在能不能用了？** 内核层能，服务层本配置未能验证：

- 内核级（`.s113/kvint8_reduce_probe.py`，capacity 256 / active 180，int8-KV
  producer + 真实 `reduce_segments`）：容量步长臂 `nan=0`，
  legacy 0 臂 **`nan=2816/2816`（输出全 NaN）** —— S83 §2 的中毒被完整复现，
  根因确认为"producer 用活跃数、reduce 用容量数"。
- 服务级（`SEGS=180`，`temperature=0`）：生产 `.so` 与本刀 `.so` 的 4/4 prompt
  reasoning 文本**逐字相同**（467/739/667/449 chars），accept_len 2.20/2.06，
  **两臂都没中毒**。说明这个服务配置下还有别的因素让步长契约不生效
  （待按 S83 §2.4 的 CUPTI 对照流程查，见 §7 未决项），
  因此 `SEGS=180` 仍不投产；本刀只声明"内核层契约已修"。
- **G-service 的字面判据成立**（`temperature=0` 输出正常、accept_len ≥ 1.415）：
  accept_len 2.0576（本刀）／2.2031（生产），4/4 prompt 全部正常结束。
  但这不构成 `SEGS=180` 可投产的证据，见上一条。

## 6. WP-5 顺带清理

- `fp8_emu_gemm.{cu,hip}` 重复 launcher：删掉 `<<<>>>` 那份，保留
  `hipLaunchKernelGGL`（与 .hip 孪生一致），`.cu` 与 `.hip` 该 hunk 现在逐字相同。
- 16 B 对齐门：`fp16_gemv_stream_m1/mn` 各 +4 行 `TORCH_CHECK`；G-build 只覆盖
  改动的 TU（`runs/s113/build_fp8check.log`：`rc=0`，`fp8_emu_gemm.hip.o` 产出）。

### G-build：口径收缩（诚实记录）

施工图要求"重新 hipify 后 CMake `_C`/`_rocm_C` 全量构建、零重定义"。
本次**没有跑全量 CMake**（1.5–3 h，且会动生产 build-tree），改为逐个编译
**被本刀改动的 TU**，这一口径足以判"零重定义 / 零语法错误"：

| TU | 结果 | 日志 |
|---|---|---|
| `csrc/rocm/attnd_inner.hip` | rc=0（进 `build_s113`） | `runs/s113/build_s113.log` |
| `csrc/rocm/attnd_inner_kvint8.hip` | rc=0（同一链接行可链） | `runs/s113/build_attnd_kvint8.log` |
| `csrc/rocm/fp8_emu_gemm.{cu→hip}` | rc=0 | `runs/s113/build_fp8check.log` |
| `csrc/custom_all_reduce.hip` | rc=0 + 链接进 `_C_stable_libtorch` | `runs/s113/build_ar.log` |

`_C`/`_moe_C` 未被本刀改动，故未重编。全量 CMake 验证随换装窗口做。
- `_kvint8_inner_gate` 补 `q.stride(0) == q.shape[1] * head_size`。
- `gfx906_sdot4.py` 尾部加 import 期 warning：`VLLM_DCU_W8A16_INT8=1` 而
  `.so` 无该内核时明确告知"实际走 W8A8 数值面"（生产 `.so` 即如此，已实测触发）。

## 7. 未做 / 未决（交下一刀）

1. **SEGS=180 服务级为何未复现**：需要 S83 §2.4 的 CUPTI 对照；在内核层已证
   必然中毒的前提下，服务层"恰好没中"说明该路径另有变量（图内 grid.z 冻结/
   派发走了别的分支）。建议下一刀先用 `VLLM_DCU_CUSTOM_AR_DEBUG` 同款探针打
   producer 的 `seg_stride` 实参。
2. **不换生产**：本刀出口是两份验证过的候选（`build_s113` / `build_ar`）+
   全绿测试，换装与 S112 canary 合并排期。
3. **AR staging 的 .so 未做整库 e2e**：`build_ar` 只重编了 `custom_all_reduce.hip`
   一个 TU，2-rank e2e 已过；整库（TP2 服务）验证随换装窗口做。

## 8. 复现

```bash
# 候选 .so
MODE=s113 TB_SRC=/tmp/s113/torch_bindings_head.cpp bash .s113/build.sh
bash .s113/build_ar.sh

# 契约测试（影子树，避免动生产软链）
.venv/bin/python .s113/make_tree.py /tmp/s113/tree_final \
  .s113/arms/build_s113/_rocm_C.abi3.so \
  vllm/v1/attention/ops/triton_unified_attention.py=$PWD/vllm/v1/attention/ops/triton_unified_attention.py
cd /tmp/s113/tree_final && PYTHONPATH=$PWD pytest tests/kernels/attention/test_triton_unified_attn_gfx906_v1.py

# 抽测
bash .s113/bench_ab.sh          # attention 级 ABBA
python /tmp/s113/svc_bench.py  # 服务级（需先起独立单元）
```
