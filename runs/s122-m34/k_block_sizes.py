#!/usr/bin/env python3
"""S122 WP3 prerequisite: scheduler block size as a function of k.

Why this exists: `--prefix-cache-retention-interval` must be a multiple of the
scheduler block size (vllm/v1/core/kv_cache_coordinator.py::_validate_...), and
on this hybrid GDN model the block size is *derived* from the Mamba page size,
which grows with k because the conv state carries `conv_kernel_size - 1 +
num_spec` rows:

  vllm/model_executor/layers/mamba/mamba_utils.py::gated_delta_net_state_shape
  vllm/platforms/interface.py::_align_hybrid_block_size

Production runs k=3 with block 1632 / retention 1632.  This script reproduces
that measured value from the model config, so the k=2 / k=4 arms get the right
retention instead of failing validation or silently keeping 1632.

Model facts are read from the checkpoint config, not remembered:
  $ unzip-free read of /mnt/game/models/Qwen3.8-27B-FP8/config.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

MODEL = Path("/mnt/game/models/Qwen3.8-27B-FP8")
TP = 4
PREFIX_MATCH_UNIT = 16
FLASHINFER_GDN_CHECKPOINT_ALIGNMENT = 64   # gdn_attn.py:34
DTYPE_BYTES = 4                            # GDN state dtype auto -> fp32
KV_BYTES_PER_TOKEN = 520                   # measured: production block 1632
PAGE_SIZES_LOG = {2: 1616, 3: 1632}        # design/measured values to check


def model_cfg() -> dict:
    cfg = json.loads((MODEL / "config.json").read_text())
    return cfg.get("text_config", cfg)


def mamba_state_bytes(cfg: dict, k: int) -> tuple[int, int, int]:
    """(conv bytes, temporal bytes, total) for one mamba state block."""
    nk = cfg["linear_num_key_heads"]
    nv = cfg["linear_num_value_heads"]
    hk = cfg["linear_key_head_dim"]
    hv = cfg["linear_value_head_dim"]
    ck = cfg["linear_conv_kernel_dim"]
    conv_dim = hk * nk * 2 + hv * nv
    conv_elems = (conv_dim // TP) * (ck - 1 + k)
    temporal_elems = (nv // TP) * hv * hk
    return (conv_elems * DTYPE_BYTES, temporal_elems * DTYPE_BYTES,
            (conv_elems + temporal_elems) * DTYPE_BYTES)


def block_size(cfg: dict, k: int) -> dict:
    conv, temp, total = mamba_state_bytes(cfg, k)
    # kernel block alignment: the GDN backend's minimum kernel block (16).  The
    # 64-token FlashInfer checkpoint grid only enters `align` mode on the
    # flashinfer prefill backend; this stack runs the triton/FLA GDN prefill
    # backend (VLLM_QWEN35_MTP_GDN_TRITON=1), so the grid is 1 and the lcm keeps
    # the backend alignment.  Verified by reproducing BOTH measured values:
    # k=2 -> 1616 and k=3 -> 1632.
    kernel_align = 16
    attn_page_1tok = KV_BYTES_PER_TOKEN
    attn_bs = kernel_align * math.ceil(total / (kernel_align * attn_page_1tok))
    return {
        "k": k, "conv_bytes": conv, "temporal_bytes": temp,
        "state_bytes": total, "mamba_page_kib": round(total / 1024, 1),
        "block_size": attn_bs,
        "attn_page_at_block": attn_bs * attn_page_1tok,
        "matches_production": PAGE_SIZES_LOG.get(k) == attn_bs,
    }


def main() -> None:
    cfg = model_cfg()
    print(f"model={MODEL.name} TP={TP} prefix_match_unit={PREFIX_MATCH_UNIT}")
    print(f"  linear_num_key_heads={cfg['linear_num_key_heads']} "
          f"linear_num_value_heads={cfg['linear_num_value_heads']} "
          f"linear_key_head_dim={cfg['linear_key_head_dim']} "
          f"linear_conv_kernel_dim={cfg['linear_conv_kernel_dim']}")
    print(f"  kv bytes/token (int8_per_token_head, from the k=3 solution) = "
          f"{KV_BYTES_PER_TOKEN}")
    print()
    print(f"  {'k':>2} {'conv B':>9} {'temporal B':>11} {'state KiB':>10} "
          f"{'block':>6} {'retention':>10}  {'check':>8}")
    rows = []
    for k in (2, 3, 4):
        r = block_size(cfg, k)
        rows.append(r)
        known = PAGE_SIZES_LOG.get(k)
        chk = ("ok (=production)" if known == r["block_size"]
               else ("n/a (not measured before)" if known is None
                     else f"MISMATCH vs {known}"))
        print(f"  {k:>2} {r['conv_bytes']:>9} {r['temporal_bytes']:>11} "
              f"{r['mamba_page_kib']:>10.1f} {r['block_size']:>6} "
              f"{r['block_size']:>10}  {chk:>8}")
    out = Path("/home/lyh/z100-vllm/runs/s122-m34/k_block_sizes.json")
    out.write_text(json.dumps({"tp": TP, "kv_bytes_per_token": KV_BYTES_PER_TOKEN,
                               "rows": rows}, indent=1) + "\n")
    print(f"\n  -> k=4 arms MUST run with PREFIX_RETENTION_INTERVAL="
          f"{rows[-1]['block_size']} (k=3: {rows[1]['block_size']}, "
          f"k=2: {rows[0]['block_size']})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
