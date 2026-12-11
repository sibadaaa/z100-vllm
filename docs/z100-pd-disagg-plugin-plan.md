# Z100 PD 分离（Prefill/Decode 分解）——vLLM 插件形态实施计划

状态：**计划（未实施）** · 2026-11-26
通用方案总纲：[`pd-universal-connector-plan.md`](pd-universal-connector-plan.md)（本文是其第一个落地实例/profile）
基线：生产栈 S115（MTP k=3 + int8_per_token_head KV + TP2 卡 0/1 + prefix cache 16/1632）
配套脚本：[`tools/pd_disagg_payload_calc.py`](../tools/pd_disagg_payload_calc.py)（本文全部 payload 数字可由它复现）

---

## 0. 目标与非目标

### 0.1 目标

1. **纯外挂插件**实现 PD 分离：独立 wheel（`z100-pd`）注册一个 KV Connector V1，
   P / D 各自独立起 `vllm serve`，不修改 vLLM 内核任何接口与内核代码。
2. **卡数不同**：P 侧 `TP_P` 与 D 侧 `TP_D` 可不同（1/2/4 任意组合，含 XPYD 多 P 副本），
   按 KV head / GDN v-head 级做跨 TP 映射。
3. **异构**：P/D 两侧允许不同硬件与不同 KV 格式（如同机 gfx906 不同卡、int8-P ↔ fp16-D，
   以及为 gfx906 ↔ gfx942/NVIDIA 留好协议面），通过握手协商 + pack/unpack 格式层适配。
4. **生产兼容**：MTP k=3、int8 KV、prefix cache、graph cache 隔离、
   `serve_deploy.sh` 单一旋钮源（回滚 = 改回值 + restart）全部保持。

### 0.2 非目标

- **跨机 PD**。本机唯一网卡是 Realtek RTL8111 千兆（`lspci` 实测），无 RDMA；
  一次 8k handoff payload 约 200 MiB/卡量级（见 §2.3），千兆链路秒级不可接受。
  传输层留 TCP 接口，但跨机不承诺。
- **TP=8**。attn 仅 4 个 KV head，TP>4 需要 head 复制/DCP 路径（nixl 有先例），
  本机只有 4 卡，直接排除。
- 多模态 encoder 分离、KV 双向回传（多轮对话 D→P 复用，未来项）。
- **吞吐提升承诺**。对齐上游文档（`docs/features/disagg_prefill.md`）：
  "Disaggregated prefill DOES NOT improve throughput"。价值主张是
  TTFT/ITL 分调、decode 尾延迟稳定、以及异构卡位（见 §1 判据）。

---

## 1. 结论摘要（先看这个）

1. **本模型的传输面不是"只传 KV"**。Qwen3.8-27B 是混合架构：
   64 层 = 48 层 GDN 线性注意力 + 16 层 full attention。
   GDN 状态是**每请求一份**（不随 prompt 长度增长），fp32 下 @TP2 = **77.6 MiB/卡**，
   比 8k prompt 的 full-attn KV（32.5 MiB/卡）还大；短 prompt 时占比 70%+。
   现成"纯 KV 连接器"思路对本模型不成立，必须 **KV page + GDN 状态双面传输**。
   重算 GDN 等于重跑 prefill，违背 PD 初衷——传输是唯一选项。
2. **单机内是唯一现实部署**。4 卡 gfx906（kfd `gfx_target_version 90106`），PCIe 互连，
   千兆网卡（§0.2）。传输引擎 T1 = HIP IPC 共享页（同机，零拷贝优先），
   T2 = P2P memcpy 兜底；跨机接口预留不承诺。
   `HSA_FORCE_FINE_GRAIN_PCIE` 目前**未**在生产脚本显式置值（只在 launch_mtp2.sh
   env 透传名单里），IPC 方案的分配粒度须 M0 实测（S89 事故模式：不实测不下结论）。
3. **int8 scale 随 page 免费随行**。`int8_per_token_head` 的 fp32 scale 内嵌在 KV page
   同一 storage（`triton_attn.py customize_spec`），整页搬运不需单独的 scale 流。
4. **P_TP ≠ D_TP 映射有充分先例**（nixl `tp_mapping.py` 支持 GQA dedup 双向），
   但 gfx906 无 NIXL，本插件独立实现等价映射（D4），参数化单测覆盖全组合。
5. **插件挂接点全部现成**：`vllm.general_plugins` entry point（本仓库 pyproject.toml
   已有声明先例）→ `KVConnectorFactory.register_connector()`；开发期可直接用
   `kv_connector_module_path` 免装 wheel。Connector V1 API（scheduler/worker 双角色）
   完整，MambaSpec 自带 `tp_replicated` / MTP spec-block 语义。
6. **最大技术悬念只有一个**：GDN 状态在 hybrid KV manager 下的搬运挂接点
   （M1 spike 第一问，预案见 R1）。其余按既定 API 走。

**M0 判据（fail-fast）**：PD 是否值得做，由下式决定——
`TTFT 增益 = P 侧 prefill 时间 − (handoff 传输时间 + D 侧装入开销)`。
payload 已算死（§2.3），PCIe P2P 有效带宽与生产 prompt 分布的实测在 M0；
增益 ≤ 0 则停在 M0，不进入 M1（fail-closed）。

---

## 2. 现状盘点（自包含事实基座）

### 2.1 硬件（可追溯命令）

| 事实 | 值 | 来源 |
|---|---|---|
| GPU | 4 卡 Hygon DCU Z100，gfx906 | kfd `nodes/*/properties` = `90106` |
| 互连 | PCIe（无 XGMI） | serve_deploy.sh `VLLM_DCU_CUSTOM_AR`（gfx906 PCIe-only 多 rank） |
| 网卡 | Realtek RTL8111 千兆 ×1 | `lspci \| grep -i ethernet` |
| 生产卡位 | TP2 占卡 0/1，卡 2/3 空闲（S101） | serve_deploy.sh |
| fine-grain PCIe | 未显式置值（透传名单里有） | launch_mtp2.sh:223 |

### 2.2 模型与生产栈

- 模型 `/mnt/game/models/Qwen3.8-27B-FP8`，arch `Qwen3_5ForConditionalGeneration`。
- 64 层：48 `linear_attention`(GDN) + 16 `full_attention`（interval=4）；
  attn nkv=4、head_dim=256；GDN 16 k-heads / 48 v-heads、dk=dv=128、conv_kernel=4。
- KV：`int8_per_token_head`（S81/S106），scale 内嵌 page（§1.3）。
- MTP k=3：草稿层是 **full_attention** 层（`qwen3_5_mtp.py` `layer_type="full_attention"`）
  → 草稿 KV 就是普通 KV page，无需特殊通道。
- GDN 状态 shape（vLLM 自身计算器，TP1 fp32，含 MTP num_spec=3）：
  conv `(6, 10240)` + tmp `(48, 128, 128)`；`MambaSpec.tp_replicated=False`
  → 按 v-heads/conv_dim TP 分片。
- TP 可行性：TP∈{1,2,4} 时 attn(4 heads) 与 GDN(48 v-heads, conv_dim 10240) 全部整分；
  TP8 不整分（§0.2 排除）。

### 2.3 传输量（脚本输出，非手算）

`tools/pd_disagg_payload_calc.py` 输出（2026-11-26 实跑）：

- 每 token full-attn KV（全 heads）：int8 **33,280 B**（fp16 65,536 B）；
  每 (head, token) 内容 int8 = 520 B（512 B 数据 + 2×4 B scale）。
- GDN 状态每请求每卡：TP1 155.2 MiB（fp32）/ 77.6 MiB（fp16）；
  **TP2 77.6 MiB（fp32）/ 38.8 MiB（fp16）**；TP4 38.8 MiB（fp32）/ 19.4 MiB（fp16）。

单请求单卡 handoff（int8 KV + fp32 GDN）：

| 场景 | attn KV | GDN 状态 | 合计 |
|---|---|---|---|
| TP2, L=2048 | 32.5 MiB | 77.6 MiB | **110.1 MiB** |
| TP2, L=8192（生产 MBT） | 130.0 MiB | 77.6 MiB | **207.6 MiB** |
| TP2, L=32768 | 520.0 MiB | 77.6 MiB | 597.6 MiB |
| TP4, L=8192 | 65.0 MiB | 38.8 MiB | **103.8 MiB** |

P_TP ≠ D_TP 每 token 每卡（int8）：P@TP2→D@TP4 = 发 16,640 B / 收 8,320 B；
P@TP4→D@TP2 = 发 8,320 B / 收 16,640 B（GQA dedup：TP_D 侧重读同 head）。

**判读**：
- GDN 状态传输格式 fp32→fp16 是最大压缩旋钮（TP2 下 77.6→38.8 MiB，省一半），
  属 S 级优化项，走 S106 式数值面签收，不进 M2 主线。
- 8k handoff ≈ 200 MiB/卡（TP2）→ 传输时间 = payload ÷ 有效带宽，
  **带宽必须 M0 实测**（提供 probe 脚本），不允许引用记忆值。

### 2.4 vLLM 树现状（挂接点全部就位）

| 能力 | 位置 | 备注 |
|---|---|---|
| Connector V1 API | `vllm/distributed/kv_transfer/kv_connector/v1/base.py` | scheduler/worker 双角色、`get_num_new_matched_tokens` / `update_state_after_alloc` / `build_connector_meta` / `start_load_kv` / `save_kv_layer` / `get_finished` / `request_finished` |
| 工厂注册 | `.../kv_connector/factory.py:31` | `register_connector(name, module_path, class_name)`；外部类亦可走 `kv_connector_module_path`（factory.py:103-115） |
| entry point | `vllm/plugins/__init__.py:18,77`，pyproject.toml:53 | `vllm.general_plugins`，本仓库已有声明先例 |
| hetero-TP 先例 | `.../nixl/tp_mapping.py` | P_TP≠D_TP 双向 + GQA dedup + MLA/DCP（语义参照，不引依赖） |
| SSM 传输先例 | `.../v1/ssm_conv_transfer_utils.py`、`base.py clip_ssm_state_blocks` | 状态截断/装载语义 |
| MambaSpec | `vllm/v1/kv_cache_interface.py:1035` | `tp_replicated` / `num_speculative_blocks` / `prefill_checkpoint_*` |
| 测试基座 | `tests/v1/kv_connector/nixl_integration/` | accuracy / edge-case / spec-decode / `run_xpu_disagg_accuracy_test.sh`（跨平台模板） |
| 路由器基座 | `examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py` | XpYd 代理 |
| KV 格式层 | `vllm/v1/attention/backends/triton_attn.py`（int8 page 布局）、`vllm/v1/kv_cache_layout.py` | pack/unpack 的参照实现 |

---

## 3. 关键决策（D1–D8）

- **D1 形态**：独立 wheel `z100-pd`，零内核改动。注册走 `vllm.general_plugins`
  entry point（`register()` 内调 `KVConnectorFactory.register_connector`）；
  开发期用 `--kv-transfer-config '{"kv_connector":"Z100PDConnector",
  "kv_connector_module_path":"z100_pd.connector","kv_role":"kv_producer",...}'`
  兜底，免装 wheel 直指源码。
- **D2 传输面**：attn KV page + GDN 状态双面传输。GDN 状态传输格式 M2 用 fp32
  （数值面最稳），fp16 传输为独立 S 级优化（签收制）。
- **D3 传输引擎**：`Transport` 抽象，两档实现 + 一档预留：
  T1 HIP IPC 共享页（同机零拷贝，配合 fine-grain PCIe，M0 实测定案）；
  T2 P2P memcpy（IPC 不可用兜底）；T3 TCP（跨机预留，非目标）。
- **D4 映射**：head 级映射独立实现（attn 4 KV heads、GDN 48 v-heads、conv 按 dim），
  语义对齐 nixl `tp_mapping.py`（含 GQA dedup、`local_consumers` 防早释放计数），
  但不依赖 nixl（gfx906 无 NIXL）。参数化单测覆盖 (P_TP, D_TP) 全组合。
- **D5 格式层**：握手协商 `{tp, dtype, kv_dtype, block_size, spec_config, layout,
  model 指纹}`；M1/M2 要求两侧同构（同 dtype/layout/blk）；M3 引入 pack/unpack
  （int8+scale ↔ fp16、z100 布局 ↔ NHD），使异构可用。
- **D6 约束（握手 fail-fast）**：两侧权重同源同 config；block_size 一致（M3 前）；
  `speculative_config` 一致（GDN conv 长度含 `num_spec`，P 关 MTP / D 开 k=3 会让
  conv shape 不一致，握手直接拒绝）；`max_model_len` 不要求一致但 M0 判据要覆盖。
- **D7 路由**：改造 `disagg_proxy_demo.py` 为 `z100_pd.proxy`（同机 127.0.0.1）：
  P 请求带 `kv_transfer_params={do_remote_decode:true}`；P 应答返回
  `kv_transfer_params`（engine_id / block_ids / 状态句柄）→ Router 原样带给 D
  （`do_remote_prefill:true`）；流式直通；`return_token_ids` 复用上游
  "decode 复用 prefill token ids" 能力免二次 tokenize。
- **D8 验收**：沿 S106 判例风格——C≤2 哨兵逐位一致、强 case 并排、A-B-A 复现；
  PD accuracy 用 plugin 版 harness（改造 nixl_integration，去 NIXL 依赖）；
  服务级以 `vllm bench serve` 同口径为准（AGENTS 诊断流程第 6 步）。

---

## 4. 目标架构

### 4.1 进程视图

```
              ┌──────────────────────────────────────────────┐
              │  Router  z100_pd.proxy  (127.0.0.1:8000)     │
              │  P: do_remote_decode=true  D: do_remote_prefill=true
              └──────────────┬───────────────────────────────┘
              ┌──────────────┴──────────────┐
   ┌──────────▼──────────┐        ┌─────────▼───────────┐
   │ P 实例 vllm serve   │        │ D 实例 vllm serve   │
   │ tp=2 (卡 0,1)       │        │ tp=2/4 (卡 2,3 / 2,3+空闲) │
   │ kv_role=kv_producer │        │ kv_role=kv_consumer │
   └──────────┬──────────┘        └─────────┬───────────┘
              └── Transport T1/T2: KV page + GDN state + 元数据 ──┘
```

卡位矩阵（本机 4 卡，P/D 不共卡——27B 单卡装不下两实例）：

| 方案 | P | D | 特点 |
|---|---|---|---|
| A（主推） | TP2 卡 0,1 | TP2 卡 2,3 | 生产 TP2 平移，P/D 对称 |
| B | TP1 卡 0 | TP1 卡 2 | 最省卡，TTFT 变差，冒烟用 |
| C | TP4 全卡 | TP1 单卡 | prefill 最快、decode 容量降（MAX_SEQS 判例在案） |
| D | TP2 ×2 副本（XPYd） | TP2 | 吞吐型，M4 |

### 4.2 插件包结构

```
z100_pd/
  __init__.py            # register(): KVConnectorFactory.register_connector(...)
  config.py              # kv_connector_extra_config 解析（transport/映射/格式/超时）
  topology.py            # 握手元数据 + head→rank 映射（D4，纯 python 可单测）
  layout.py              # z100 int8 page 视图 ↔ 传输格式 pack/unpack（M3）
  transfer/
    base.py              # Transport 抽象（connect/send/recv/reg_handle/close）
    ipc.py               # T1 HIP IPC 共享页（同机零拷贝）
    p2p.py               # T2 hipMemcpyPeerAsync
    tcp.py               # T3 预留
  connector.py           # Z100PDConnector（双角色组装，选 kv_role）
  scheduler_side.py      # get_num_new_matched_tokens / update_state_after_alloc /
                         # build_connector_meta / request_finished / get_finished
  worker_side.py         # start_load_kv / wait_for_layer_load / save_kv_layer /
                         # wait_for_save（GDN 状态 group 级一次性搬，attn KV 逐层）
  proxy.py               # XpYd 路由器（D7）
tests_pd/                # 或并入 tests/v1/kv_connector/z100_pd/（M1 定）
```

### 4.3 请求流（一次请求的生命周期）

1. Router 选 P（负载/前缀亲和），P 执行 chunked prefill（MBT 上限不变）。
2. P `request_finished`：把 `{engine_id, per-group block_ids, GDN 状态句柄,
   传输队列}` 写进应答 `kv_transfer_params`；同时后台开始推数据（push 模式，
   不阻塞 P 的下一批）。
3. Router 把 `kv_transfer_params` 原样带给 D（`do_remote_prefill=true`）。
4. D `get_num_new_matched_tokens` 返回全 prompt 长度 → 分配等长 blocks；
   `start_load_kv` 先装 GDN 状态（一次），再逐层 attn KV（`wait_for_layer_load`
   与层执行重叠，流水化）。
5. D 续 decode（MTP verify 循环不变）；P 侧按 `local_consumers` 计数等 D 确认
   后才释放 blocks（防早释放，nixl 语义）。
6. 多轮对话：下一轮全 prompt 重新走 P；D 侧 prefix cache 可命中 D 自己的历史；
   D→P KV 回传为未来项。

### 4.4 已知悬念（进 M1 spike 清单）

- **S1（最优先）**：GDN 状态在 hybrid KV manager 下的搬运时机——
  `save_kv_layer` 只覆盖 attention 层，GDN group 的状态导出/导入挂在哪个既有
  接口（对照 nixl 对 MambaSpec group 的处理 + `ssm_conv_transfer_utils.py`）。
  预案 R1。
- **S2**：IPC 句柄生命周期 vs graph capture（S89 隔离模式是否需要按 transport
  选根）。预案 R2。
- **S3**：D 侧 async_scheduling 与 `do_remote_prefill` 的组合开关
  （对照 nixl_connector_usage.md 的推荐 flags，M1 实测）。

---

## 5. 任务板与关键路径

| 阶段 | 内容 | 验收判据 | 预估 |
|---|---|---|---|
| **M0** 拓扑测速 | P2P/IPC 有效带宽微测（fine-grain on/off 两臂）；生产 prompt 长度分布统计；判据表回填 | 判据表产出：`TTFT 增益 = prefill − 传输 − 装入` > 0 才放行 M1；不达标 fail-closed 停项 | 0.5–1 天 |
| **M1** 最短闭环 | TP1→TP1（卡 0→卡 2），float16 KV 基线（先绕开 int8 数值面），TCP 传输；S1/S3 spike 回答 | 同请求"单机 PD vs 单实例"输出 logits/token 序列对照一致；PD accuracy harness 跑通 | 2–3 天 |
| **M2** int8 + TP 映射 | head→rank 映射单测（全组合参数化）；int8 KV page + fp32 GDN 状态；TP2→TP2 / TP2→TP4 / TP4→TP2 | C≤2 哨兵逐位一致；强 case 并排；A-B-A 复现；映射单测全绿 | 3–5 天 |
| **M3** 异构格式层 | pack/unpack：int8+scale ↔ fp16、z100 布局 ↔ NHD；（独立项）GDN 状态 fp16 传输 | pack 数值单测（allclose + max|Δ| 记录）；P(int8)→D(fp16) 同机跑通 accuracy | 3–5 天 |
| **M4** XPYD + 压测 | Router XpYd、负载均衡；真实流量回放（1CAT）；并发域扫（C=2/4/8） | 服务级 TTFT / ITL / 完成率同口径对比报告（`vllm bench serve`） | 2–3 天 |
| **M5** 生产化 | `serve_deploy.sh` 旋钮（`PD_ROLE`/`PD_TRANSPORT`/`PD_PEER`…）；DEPLOY.md 记录；systemd 双实例编排；回滚臂（.pd/ 产物根隔离，S89 模式） | 改回值 + restart 回滚演练 ≤10 min；生产 smoke 全绿 | 1–2 天 |

关键路径：M0 判据 → M1 闭环 → M2（int8 数值面是生产门槛）→ M4/M5。
M3 可与 M2 并行（不同人/不同支线）。

---

## 6. 验证与测试方案

1. **单测**：`topology.py` 映射表（(P_TP, D_TP) ∈ {1,2,4}² 参数化）；
   `layout.py` pack/unpack 数值（allclose + max|Δ| 落盘）；握手 fail-fast 分支。
2. **集成**：plugin 版 disagg accuracy（改造
   `tests/v1/kv_connector/nixl_integration/test_disagg_accuracy.py`，去 NIXL 依赖）：
   边界（超长/空 prompt/前缀命中/MTP on）。
3. **数值判例**（S106 风格）：哨兵逐位（C≤2）、强 case 并排全文、A-B-A 复现、
   指纹记录进 DEPLOY.md。
4. **服务级**：`vllm bench serve` 同口径（同模型/上下文/并发/输出长度），
   PD vs 单实例基线；完成率与尾延迟（p99 ITL）必须同报。
5. 每步完成定义（AGENTS 诊断流程第 6 步）：
   **真实 shape 微测 → 数值对照 → 服务 smoke → 同口径端到端**，四步不齐不算完。

---

## 7. 风险与预案

| # | 风险 | 预案 |
|---|---|---|
| R1 | GDN 状态搬运挂接点未验证（S1） | 回退方案：connector 经 `register_kv_caches` 直接拿 GDN group 张量，P 侧 forward 后主动 pack、D 侧 `start_load_kv` 装回；多一次拷贝但语义可控 |
| R2 | IPC × graph cache × fine-grain PCIe 相互作用 | 图缓存按 (TP, PD, transport) 选根隔离（S89 事故模式）；IPC 分配粒度 M0 实测两臂 |
| R3 | 两侧 spec config 不一致导致 conv shape 不匹配 | D6 握手 fail-fast；运维侧 systemd 双实例由同一模板生成 spec 参数 |
| R4 | P 侧 blocks 早释放 / D 侧 load 失败 | `local_consumers` 计数 + 确认超时重传；失败请求降级为 D 本地重 prefill（kv_load_failure_recovery 模式，example 已有） |
| R5 | 千兆网卡跨机不可用 | 明确非目标；T3 接口预留；未来上 RoCE NIC 再评估 |
| R6 | PD 不提升吞吐甚至变差 | M0 判据表 fail-closed；价值主张诚实对齐上游（TTFT/尾延迟/异构卡位） |
| R7 | int8 数值面在 PD 路径出现新偏差 | M1 先 fp16 绕开；M2 单独签收 int8 判例；scale 随 page 免费随行（§1.3） |

---

## 8. 明确不做

- 不修改 vLLM 内核与任何既有 connector；
- 不做跨机 RDMA / TP8 / 多模态分离 / D→P KV 回传（未来项）；
- M2 前不支持 block_size 两侧不一致；
- 不在无 M0 判据的情况下进入实现（fail-closed）。

---

## 附 A：M0 探测清单（命令级）

```bash
# GPU/拓扑
for n in /sys/class/kfd/kfd/topology/nodes/*/properties; do grep -H gfx_target_version $n; done
# 网卡（跨机可行性一票否决）
lspci | grep -iE "ethernet|infiniband|network"
# P2P 有效带宽微测：按 kernel-microbenchmark/model-microbenchmark 技能流程，
# 固定真实 shape（110.1 / 207.6 MiB 两档 payload，TP2/TP4），
# fine-grain PCIe 两臂（HSA_FORCE_FINE_GRAIN_PCIE=1 / unset），
# 输出 GB/s 与 ms，回填 §1 判据表
# prompt 分布：1CAT / 真实流量统计 prompt 长度直方图
```

## 附 B：payload 复现

```bash
export LD_LIBRARY_PATH="/mnt/game/host-runtime/dtk2604/.hyhal/rocm_smi/lib:\
/mnt/game/host-runtime/dtk2604/lib:/mnt/game/host-runtime/dtk2604/llvm/lib:\
/opt/dtk/lib:${LD_LIBRARY_PATH:-}"
.venv/bin/python tools/pd_disagg_payload_calc.py
```
