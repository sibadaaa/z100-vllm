# SPDX-License-Identifier: Apache-2.0
"""PD 分离传输量计算：Qwen3.8-27B（Qwen3.5 混合架构）单请求 handoff payload。

只做算术与调用 vLLM 自身的 spec 计算器，不依赖 GPU。所有写入计划文档
（docs/z100-pd-disagg-plugin-plan.md）的 payload 数字都必须由本脚本输出。

运行（torch 需要 DTK 运行库，用生产 dtk2604 根）：

    export LD_LIBRARY_PATH="/mnt/game/host-runtime/dtk2604/.hyhal/rocm_smi/lib:\
/mnt/game/host-runtime/dtk2604/lib:/mnt/game/host-runtime/dtk2604/llvm/lib:\
/opt/dtk/lib:${LD_LIBRARY_PATH:-}"
    .venv/bin/python tools/pd_disagg_payload_calc.py [MODEL_PATH]

模型事实（来自 config.json，脚本会重新读取而非记忆）：
  - 64 层 = 48 linear_attention(GDN) + 16 full_attention（interval=4）
  - full attention: num_key_value_heads=4, head_dim=256
  - GDN: 16 k-heads / 48 v-heads, head_k_dim=head_v_dim=128, conv_kernel=4
  - 生产 KV: int8_per_token_head（int8 内容 + 每 (head,token) 2 个 fp32 scale，
    scale 内嵌在 KV page 同一 storage —— 见 triton_attn.py customize_spec）
  - GDN 状态: conv(6,10240)+tmp(48,128,128) fp32 @TP1（conv 长度含 MTP k=3 的
    num_spec=3），按 v-heads/conv_dim TP 分片（MambaSpec.tp_replicated=False）
"""

import json
import sys
from pathlib import Path

MODEL = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/game/models/Qwen3.8-27B-FP8")

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vllm.model_executor.layers.mamba.mamba_utils import (  # noqa: E402
    MambaStateShapeCalculator,
)
from vllm.v1.kv_cache_interface import KVQuantMode, MambaSpec  # noqa: E402

with open(MODEL / "config.json") as fh:
    cfg = json.load(fh)
t = cfg["text_config"]

n_layers = t["num_hidden_layers"]
n_full = sum(1 for x in t["layer_types"] if x == "full_attention")
n_lin = sum(1 for x in t["layer_types"] if x == "linear_attention")
nkv, hdim = t["num_key_value_heads"], t["head_dim"]
nk_lin, nv_lin = t["linear_num_key_heads"], t["linear_num_value_heads"]
dk, dv = t["linear_key_head_dim"], t["linear_value_head_dim"]
ck = t["linear_conv_kernel_dim"]
MTP_K = 3  # 生产 S115 栈


def fmt(n: float) -> str:
    for u in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TiB"


def gdn_state_spec(tp: int, dtype: torch.dtype) -> MambaSpec:
    conv_shape, tmp_shape = MambaStateShapeCalculator.gated_delta_net_state_shape(
        tp, nk_lin, nv_lin, dk, dv, ck, MTP_K
    )
    return MambaSpec(
        shapes=(conv_shape, tmp_shape),
        dtypes=(dtype, dtype),
        block_size=1,
        mamba_type="gdn",
        num_heads=nv_lin // tp,
    )


# int8_per_token_head 每 (head, token) 内容 = K int8 + V int8 + 2 个 fp32 scale
# （公式来源：vllm/v1/attention/backends/triton_attn.py TritonAttentionBackend.
#   customize_spec: content = (hs_k+hs_v)*dtype_sz + 2*scale_bytes）
assert KVQuantMode.INT8_PER_TOKEN_HEAD.is_per_token_head
content_int8 = (hdim + hdim) * 1 + 2 * 4
content_fp16 = (hdim + hdim) * 2
kv_tok_int8 = n_full * nkv * content_int8
kv_tok_fp16 = n_full * nkv * content_fp16

print(f"model: {MODEL}")
print(f"layers: total={n_layers} full_attention={n_full} linear(GDN)={n_lin}")
print(f"kv heads={nkv} head_dim={hdim}; content/head/token: "
      f"int8={content_int8}B fp16={content_fp16}B")
print(f"full-attn KV per token (all heads): int8={kv_tok_int8}B "
      f"({fmt(kv_tok_int8)}) fp16={kv_tok_fp16}B ({fmt(kv_tok_fp16)})")
print()

for tp in (1, 2, 4):
    for name, dt in (("fp32(gfx906生产)", torch.float32), ("fp16", torch.float16)):
        spec = gdn_state_spec(tp, dt)
        per_layer = spec.state_content_size_bytes
        print(f"GDN state/req @TP{tp} {name}: "
              f"conv{spec.shapes[0]}+tmp{spec.shapes[1]} = {per_layer}B/layer "
              f"x{n_lin} = {fmt(per_layer * n_lin)}")

print()
print("--- handoff payload per request, per TP-rank (int8 KV + fp32 GDN) ---")
for tp in (1, 2, 4):
    heads_rank = max(nkv // tp, 1)
    kv_rank_tok = n_full * heads_rank * content_int8
    spec = gdn_state_spec(tp, torch.float32)
    gdn_rank = spec.state_content_size_bytes * n_lin
    for L in (2048, 8192, 32768):
        tot = kv_rank_tok * L + gdn_rank
        print(f"TP{tp} L={L:>5}: attn_KV={fmt(kv_rank_tok * L)} + "
              f"GDN={fmt(gdn_rank)} -> {fmt(tot)}")

print()
print("--- P_TP != D_TP（int8 KV，每 token 每卡）---")
for p_tp, d_tp in ((2, 4), (4, 2), (1, 2), (2, 1)):
    print(f"P@TP{p_tp} -> D@TP{d_tp}: P 每卡发 "
          f"{n_full * (nkv // p_tp) * content_int8}B/token, D 每卡收 "
          f"{n_full * (nkv // d_tp) * content_int8}B/token")

print()
print("--- TP 可行性（attn heads=4, GDN v-heads=48, conv_dim=10240）---")
for tp in (1, 2, 4, 8):
    attn_ok = nkv % tp == 0
    gdn_ok = nv_lin % tp == 0
    print(f"TP{tp}: attn {'整分' if attn_ok else '需复制/DCP'} "
          f"({nkv // tp if attn_ok else '-'}/卡), GDN v-heads "
          f"{'整分' if gdn_ok else '不整分'} "
          f"({nv_lin // tp if gdn_ok else '-'}/卡)")
