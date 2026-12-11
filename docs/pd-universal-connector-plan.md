# 通用 PD 分离方案 —— `pd-universal` vLLM 插件设计

状态：**设计稿（未实施）** · 2026-11-26
定位：**模型无关 / 硬件无关 / 拓扑无关 / 部署无关** 的 Prefill–Decode 分离插件。
z100（gfx906 + Qwen3.5 混合架构）只是本方案的第一个落地实例，其特化排期见
[`docs/z100-pd-disagg-plugin-plan.md`](z100-pd-disagg-plugin-plan.md)。

---

## 0. 设计原则（通用性的定义）

| 编号 | 原则 | 含义 |
|---|---|---|
| P1 | **Spec 驱动，零模型知识** | 连接器不认识任何具体模型；传输面完全由 `KVCacheConfig.kv_cache_groups` 的 spec 类型（`AttentionSpec` 族 / `MambaSpec` 族）推导。新模型零代码接入，或明确 fail-fast。 |
| P2 | **四层解耦** | 协议层 / 拓扑映射层 / 格式适配层 / 传输引擎层互相独立，各自有注册表与测试矩阵。 |
| P3 | **能力协商 fail-fast** | P/D 握手交换能力描述符；不支持的组合（格式、拓扑、spec）直接报错并列出支持矩阵，**绝不静默出错**。 |
| P4 | **平台中立** | 核心代码不引用任何 vendor 符号；平台差异全部落在传输引擎与格式 profile 里。CUDA / ROCm / DCU / CPU 兜底同一套协议。 |
| P5 | **证据驱动支持矩阵** | "支持"= 对应 spec 类型 × 拓扑组合 × 格式对有测试在案（仿 `nixl_connector_compatibility.md`）；矩阵之外即不支持。 |

## 1. 总体架构（四层）

```
┌──────────────────────────────────────────────────────────────┐
│ Router（独立进程，XpYd）: 前缀亲和路由 / 负载均衡 / 健康检查      │
├──────────────────────────────────────────────────────────────┤
│ L1 协议层  UniversalPDConnector（KVConnectorBase_V1 双角色）     │
│    scheduler: get_num_new_matched_tokens / update_state_after_alloc │
│               / build_connector_meta / request_finished       │
│    worker:    start_load_kv / wait_for_layer_load / save_kv_layer │
│               / wait_for_save / get_finished                  │
├──────────────────────────────────────────────────────────────┤
│ L2 拓扑映射层  复用/扩展 vLLM TransferTopology（utils.py:429）    │
│    head 级 P↔D 分片映射 · GQA dedup · MLA 复制 · DCP · PP rank  │
├──────────────────────────────────────────────────────────────┤
│ L3 格式适配层  FormatAdapter 注册表                              │
│    (src_fmt, dst_fmt) → pack/convert/unpack；不支持组合 fail-fast │
├──────────────────────────────────────────────────────────────┤
│ L4 传输引擎层  Transport 注册表 + 自动协商                        │
│    ipc(同机) > p2p(同机) > ucx/rdma(跨机可选) > cpu-tcp(通用兜底) │
└──────────────────────────────────────────────────────────────┘
```

四层各自的"通用边界"：
- L1 是唯一与 vLLM 内部耦合的层（全是既有公开接口，零内核改动）。
- L2 是纯 Python，可在无 GPU 环境全组合单测。
- L3 的数值对照用 CPU tensor 即可测。
- L4 每个引擎独立 wheel 依赖（缺依赖不注册，降级到下一个引擎）。

## 2. 模型无关：spec 驱动的传输面

### 2.1 传输单元

连接器在 worker 初始化时（`register_kv_caches` + `kv_cache_config`）遍历
`kv_cache_groups`，为每个 group 生成**传输描述符**：

| spec 类型 | 传输单元 | 粒度 |
|---|---|---|
| `FullAttentionSpec` / `ChunkedLocalAttentionSpec` / `RSWASpec` | KV blocks | 逐块、逐层流水 |
| `MLAAttentionSpec`（含 DS 布局变体） | 压缩 KV blocks | 逐块；`state_content_bytes` 打包语义 |
| `MambaSpec`（GDN / Mamba1 / Mamba2） | 请求级 recurrent 状态 | 逐请求一次，非逐 token |
| `is_eagle_group` 组 | 与普通组同（MTP 草稿层 KV） | 逐块 |
| `enable_kv_transfer=False` 组 | **跳过** | 引擎侧自行重建 |

由此自动覆盖：稠密 MHA、MLA、SWA（`sliding_window` 字段在 spec 上，可做窗口裁剪优化）、
Qwen3-Next/Qwen3.5 类混合架构、Mamba 系、MTP/EAGLE 草稿层。

### 2.2 Mamba/线性注意力状态的规范化（打通两侧 spec config 不一致）

`MambaSpec` 的 conv 长度含 `num_speculative_blocks`（MTP/EAGLE 的 scratch）。
传输时按"**逻辑状态**"规范化：`clip_ssm_state_blocks`（base.py 既有工具）裁掉
spec scratch，只传运行态。效果：

- P 不开投机、D 开 MTP k=3 → **允许**（握手按逻辑状态匹配，而非原始 shape）。
- P 开 k=3、D 开 k=5 → 允许（D 侧补分配 scratch）。
- 两侧投机类型不同（EAGLE ↔ MTP）→ fail-fast（draft 层结构不同）。

### 2.3 SWA（滑动窗口）

v1 传输全量块（最简单且总是正确）；窗口裁剪（只传 `sliding_window` 内的块）
作为 L2 优化项，由 spec 的 `sliding_window` 字段判定，不在基础承诺内。

## 3. 拓扑无关：P/D 各自独立的并行策略

### 3.1 支持矩阵

| 维度 | 规则 |
|---|---|
| `TP_P ≠ TP_D` | head 级映射，双向支持。`TP_D > TP_P`：D 多卡分读 P 一卡的不同 head（GQA dedup：kv_heads < TP_D 时去重同 head 读）；`TP_P > TP_D`：D 一卡从 P 多卡聚合。语义对齐 nixl `tp_mapping.py`（含 `rank_offset_factor` / `local_consumers`），独立实现、不引 NIXL。 |
| MLA | KV 全 rank 复制语义，任意 TP 组合（`TransferTopology.is_mla` 分支）。 |
| `TP > kv_heads` | 依赖 spec 的 `max_tp_shards`/复制语义；组合是否支持由矩阵判定。 |
| DCP | `dcp_size` 进握手（MLA 限定，对齐 TransferTopology 现状）。 |
| PP | `remote_pp_rank` 维度保留（TransferTopology 已含），v1 只承诺 PP=1。 |
| XPYD | 多 P 副本、多 D 副本；路由层负责选择，连接器按 engine_id 多远程注册。 |

### 3.2 约束（握手 fail-fast 项）

- 两侧**权重同源同 config**（模型指纹 = 架构 + 参数形状 + 量化方案）。
- `block_size` 一致（v1）；repack 适配器列为 M4+ 扩展。
- vLLM 版本：connector 构造契约锁定 `supports_kw("kv_cache_config")` 三参签名；
  兼容矩阵记录已验证版本。
- HMA（hybrid kv cache manager）：连接器实现 `SupportsHMA`
  （`request_finished_all_groups` / `aggregate`），混合模型默认路径可用。

## 4. 硬件无关：格式适配层（L3）

### 4.1 格式描述符与适配器注册表

```python
KVFormat = (
    layout: "nhd" | "hnd" | "z100_pth" | "mla_ds" | ...,   # page 内存布局
    dtype: torch.dtype,                                     # kv 内容 dtype
    scale: "inline_pad" | "separate" | "none",              # 量化 scale 分布
    block_size: int,
)
```

`FormatAdapter` 按 `(src_fmt, dst_fmt)` 注册；内置起步集：

| 适配器 | 用途 | 典型组合 |
|---|---|---|
| `identity` | 同构快路径 | 同平台同配置 |
| `dtype_convert` | 纯 dtype 转换 | fp16 ↔ bf16 ↔ fp8 |
| `layout_repack` | 布局重排 | nhd ↔ hnd、z100 转置视图 ↔ nhd |
| `scale_extract_inline` | 内嵌 scale ↔ 独立 scale 流 | int8_per_token_head ↔ 通用量化页 |
| `quant_dequant` | 量化 ↔ 高精度（走收端或推端） | int8+scale → fp16 |

### 4.2 转换位置的权衡（可配置）

| 策略 | 优点 | 缺点 | 默认 |
|---|---|---|---|
| 收端转换 | P 侧零开销；转换与层执行流水重叠 | 占 D 侧算力/带宽解压 | **默认** |
| 推端转换 | D 侧收到即用；P 在 prefill 尾部本有空隙 | 占 P 侧尾部时间 | 可选 |
| 异步双缓冲 | 两者兼顾 | 实现复杂 | M5+ 优化 |

量化↔高精度转换有数值面（如 int8 → fp16 是无损上采样、fp8 → fp16 精确、
反之有损），走判例签收制（§9 判据），不支持组合直接 fail-fast。

## 5. 部署无关：传输引擎与握手（L4）

### 5.1 Transport 接口与注册表

```python
class Transport(Protocol):
    def publish(self) -> TransportOffer        # 地址/能力，进握手
    def negotiate(self, offers) -> Transport   # 取双方交集最高优先级
    def send(self, stream_id, desc, blocks) / recv(...)  # 或注册式零拷贝
    def close() ...
```

| 引擎 | 场景 | 依赖 | 优先级 |
|---|---|---|---|
| `ipc` | 同机、驱动支持句柄共享（HIP IPC / CUDA IPC） | 无外部依赖 | 1 |
| `p2p` | 同机、IPC 不可用（P2P memcpy） | 无 | 2 |
| `ucx` / `rdma` | 跨机、有 RDMA NIC（GPUDirect 视平台） | ucx / ibverbs（可选 wheel extra） | 3 |
| `cpu_tcp` | 跨机兜底（CPU staging，任何硬件可用） | 无 | 4 |

缺依赖的引擎自动不注册；全部不满足 → fail-fast 并打印双方 offer 列表。
单机部署自动命中 `ipc`/`p2p`，千兆网卡等弱网环境明确给出带宽预估警告。

### 5.2 握手与发现

两级，都可配：
- **引擎核心通道**（默认）：`KVConnectorHandshakeMetadata`（base.py:147，可序列化）
  经 vLLM engine core 聚合广播，零额外端口。
- **独立 side-channel**（可选，参照 nixl 的 ZMQ 模式）：跨机/跨编排更灵活。

握手载荷 = 能力描述符 + 状态机：
`{engine_id, model 指纹, tp/dcp/pp, per-group 传输描述符, kv_format, block_size,
transport offers, 投机配置}` → 校验（§3.2 + §2.2）→ 映射表计算（L2）→ 传输选择（L4）。

### 5.3 数据流模式

| 模式 | 流程 | 取舍 |
|---|---|---|
| **pull**（默认） | D 拿到请求（`do_remote_prefill` + engine_id/blocks）后主动拉 | P 无需知道 D；失败语义简单；D 侧等待 = 传输时间 |
| push | P `request_finished` 后即推 | 隐藏传输延迟（与路由/排队重叠）；需 `local_consumers` 计数防早释放 |

两种模式共用同一套描述符与传输层，仅调度时机不同（对齐 nixl push/pull 双变体经验）。

### 5.4 可靠性

- per-request 元数据随行：`{engine_id, per-group block_ids, 状态句柄, 格式指纹}`。
- `local_consumers` 计数 + 确认超时 → P 延迟释放。
- load 失败（超时/校验错）：请求降级为 **D 本地重 prefill**（kv_load_failure_recovery
  模式，example 已有先例），路由层标记该 P 副本降权。

## 6. 路由层（独立组件，不在 vLLM 进程内）

- XpYd FastAPI proxy（改造 `disagg_proxy_demo.py` 路径）：
  请求带 `do_remote_decode:true` 发 P；读应答 `kv_transfer_params` 原样带给 D
  （`do_remote_prefill:true`）；流式直通；`return_token_ids` 复用让 D 免二次 tokenize。
- 路由策略：round-robin / 最少在途 / **前缀亲和**（多轮对话命中 P 侧 prefix cache）。
- 部署为独立进程（docker compose / systemd 单元），不通过 `vllm.endpoint_plugins`
  注入 API server（避免网络面扩散）。

## 7. 插件形态与配置

### 7.1 分发

```
pd-universal/                     # 独立 wheel
  pd_universal/
    __init__.py                   # register(): KVConnectorFactory.register_connector(...)
    connector.py                  # L1 双角色组装
    topology/                     # L2 映射（纯 python）
    formats/                      # L3 适配器注册表
    transports/                   # L4（ipc/p2p 内置；ucx/rdma extras）
    handshake.py                  # 能力描述符 + 校验
    proxy.py                      # 路由器（可选入口 pd-universal-proxy）
  pyproject.toml                  # [project.entry-points."vllm.general_plugins"]
```

开发期免装 wheel：`kv_connector_module_path="pd_universal.connector"`。

### 7.2 配置

```bash
# P（producer）
--kv-transfer-config '{"kv_connector":"UniversalPDConnector","kv_role":"kv_producer",
  "kv_connector_extra_config":{"transport":"auto","mode":"pull",
                               "handshake":"engine_core","port":9100}}'
# D（consumer）
--kv-transfer-config '{"kv_connector":"UniversalPDConnector","kv_role":"kv_consumer",
  "kv_connector_extra_config":{"transport":"auto","mode":"pull",
                               "format_policy":"auto","block_size_policy":"require_match"}}'
```

`extra_config` 全表：`role` · `transport`(auto|ipc|p2p|ucx|rdma|cpu_tcp) ·
`mode`(pull|push) · `handshake`(engine_core|zmq) · `format_policy`(auto|require_same) ·
`block_size_policy`(require_match|repack) · `convert_side`(receiver|sender) ·
`timeouts`/`retries` · `proxy_*`。

## 8. 支持矩阵（文档承诺的形式）

随插件维护 `COMPATIBILITY.md`（仿 nixl_connector_compatibility.md），行 = spec 类型
（Full/MLA/SWA/Mamba/GDN/EAGLE），列 = 维度（TP_P≠TP_D、DCP、格式对、传输引擎、平台
cuda/rocm/dcu、vLLM 版本）。**矩阵之外 = 不支持**，握手按矩阵 fail-fast。

## 9. 分阶段计划

| 阶段 | 内容 | 验收判据 |
|---|---|---|
| **M0** 骨架 | 插件包 + entry point 注册 + 握手描述符 + `identity` 适配器 + `p2p` 传输；单机同构 TP1→TP1 稠密模型 | 同请求"PD vs 单实例"输出逐 token 一致；去 NIXL 的 disagg accuracy harness 跑通 |
| **M1** spec 全覆盖 | L2 生成器覆盖 5 类 spec 组（纯 CPU 单测矩阵）；混合模型（GDN）与 MLA 模型集成跑通 | 单测矩阵全绿（无 GPU 环境可跑）；混合/MLA accuracy 对照 |
| **M2** 拓扑矩阵 | TP_P≠TP_D 双向 + GQA dedup + MLA 复制；（可选）spec config 不一致经状态规范化 | 映射参数化单测全组合；双卡异 TP 集成 |
| **M3** 格式层 | dtype/layout/scale 适配器 + `convert_side` 策略 | 适配器数值对照（max|Δ| 落盘 + 判例签收）；量化→fp16 accuracy |
| **M4** 部署面 | XPYD + 路由器（前缀亲和）+ 传输自动协商 + `cpu_tcp` 兜底 | XpYd 服务级 `vllm bench serve` 同口径对比；跨机 smoke |
| **M5** 生产化 | COMPATIBILITY.md、文档、配置样例、回滚演练 | 任一实例（如 z100 profile）全链路签收 |

关键路径：M0 → M1 → M2 →（M3 ∥ M4）→ M5。M0 完成即有可演示闭环，fail-fast 信息从 M0 起全程生效。

## 10. 测试策略（通用性靠测试矩阵背书）

1. **纯 CPU 单测层**（无 GPU 也能跑，CI 主力）：L2 映射全组合 × L3 格式对 × spec 类型。
2. **单机双进程集成**：改造 `tests/v1/kv_connector/nixl_integration/`
   （去 NIXL 依赖），平台参数化（cuda / rocm / dcu，按当前平台 skip）。
3. **数值判例**：哨兵逐位（低并发）、强 case 并排、A-B-A 复现、指纹入档。
4. **服务级**：`vllm bench serve` 同口径（同模型/上下文/并发/输出长度），
   TTFT / p99 ITL / 完成率同报——通用性声明必须有一条服务级证据链。

## 11. 风险

| # | 风险 | 预案 |
|---|---|---|
| R1 | hybrid/状态组在 worker 侧的搬运挂接点（save/load 时机） | 预案：经 `register_kv_caches` 直取组张量主动 pack/unpack；z100 实例已列为 M1 spike 第一问 |
| R2 | 跨 vendor 无 GPUDirect → `cpu_tcp` 慢 | 明确定位为兜底；文档给带宽预期；`ucx/rdma` extras 扩展点预留 |
| R3 | 收端转换占 decode 算力 | `convert_side` 可配；判据表量化转换开销后再选默认 |
| R4 | spec config 不一致的组合爆炸 | 只承诺"逻辑状态规范化"一种（§2.2），其余 fail-fast |
| R5 | connector API 面随 vLLM 演进漂移 | 锁定三参构造契约 + COMPATIBILITY 记录版本；升级跑全矩阵 |
| R6 | PD 不提升吞吐（上游明示） | 价值主张诚实：TTFT/尾延迟分调、异构卡位、跨硬件复用；不承诺吞吐 |
| R7 | HMA/hybrid 语义演进 | 实现 `SupportsHMA`，混合模型默认路径进矩阵，不走 `--disable-hybrid-kv-cache-manager` 旁路 |

## 12. 非目标

- 不内置任何具体模型/硬件知识（z100 等只作为 profile 与测试实例存在）；
- 不做 KV 语义压缩（SWA 窗口裁剪、跨请求 KV 复用 D→P 回传为未来项）；
- 不承诺跨 vLLM 大版本兼容（矩阵说了算）；
- 不承诺吞吐提升；
- PP > 1 的 PD（接口保留，不承诺）。
