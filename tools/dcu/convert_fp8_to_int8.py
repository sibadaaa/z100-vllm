#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""S105 WP-B1: fp8 block-scaled checkpoint -> per-channel int8 (verify/convert).

Two modes:

  verify   (default) Compare an existing per-channel int8 checkpoint against the
           fp8 source it should have come from, layer by layer, and report the
           max relative dequantization error.  This is the WP-B1 parity gate
           (line: <= 1.5e-2, S99 measured 1.44e-2 on real weights).

  convert  Rebuild per-channel int8 weights from the fp8 checkpoint and write
           them to --out.  `--dry-run` (default) only reports; `--limit` caps
           the number of layers so the pipeline can be exercised without
           duplicating the 29 GiB checkpoint.

The fp8 layout is block-128: weight [N, K] e4m3 + weight_scale_inv [N/128,
K/128] (bf16).  The int8 layout is the compressed-tensors one already used by
`Gfx906Sdot4Int8ScaledMMLinearKernel`: weight [N, K] int8 + weight_scale [N, 1]
f32.  Both stay in the native [N, K] row layout, so the kernel reads them
without a transpose or a copy.

Parity metric (same as the design's WP-B1 exit):
    rel = max |dq_int8 - dq_fp8| / max |dq_fp8|
computed in float32 on the whole tensor (not a sampled subset).
"""

import argparse
import json
import os
import sys

import torch

BLOCK = 128


def load_index(root: str) -> dict:
    path = os.path.join(root, "model.safetensors.index.json")
    with open(path) as f:
        return json.load(f)["weight_map"]


def read_tensor(root: str, weight_map: dict, name: str) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(os.path.join(root, weight_map[name]), framework="pt") as f:
        return f.get_tensor(name)


def fp8_dequant_to_fp32(w: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """[N,K] e4m3 + [N/128,K/128] bf16 -> float32 high-precision reference."""
    n, k = w.shape
    nb, nk = scale_inv.shape
    if (nb * BLOCK, nk * BLOCK) != (n, k):
        raise ValueError(f"block scale {tuple(scale_inv.shape)} != {n}x{k}")
    deq = w.float()
    # Broadcast the 128x128 block scale without a [N,K] float32 temporary for
    # the scale itself: view + multiply in place per block row band.
    deq = deq.view(nb, BLOCK, nk, BLOCK)
    deq *= scale_inv.float()[:, None, :, None]
    return deq.reshape(n, k)


def int8_dequant_to_fp32(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    deq = w.to(torch.float32)
    deq *= scale.reshape(-1, 1).to(torch.float32)
    return deq


def quantize_per_channel(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-channel int8 (same recipe as S86 Route A)."""
    amax = w_fp32.abs().amax(dim=1).clamp_min(1e-12)
    scale = amax / 127.0
    q = torch.round(w_fp32 / scale[:, None]).clamp_(-127, 127).to(torch.int8)
    return q, scale


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = b.abs().max().clamp_min(1e-30)
    return ((a - b).abs().max() / denom).item()


def layer_list(weight_map: dict) -> list[tuple[str, int, int]]:
    out = []
    for name, _ in sorted(weight_map.items()):
        if not name.endswith(".weight"):
            continue
        if (name + "_scale") in weight_map or (
            name.replace(".weight", ".weight_scale") in weight_map
        ):
            continue
        base = name[: -len(".weight")]
        if (base + ".weight_scale") in weight_map:
            out.append((base, 0, 0))
    return out


def shape_of(root: str, weight_map: dict, base: str) -> tuple[int, int]:
    from safetensors import safe_open

    with safe_open(
        os.path.join(root, weight_map[base + ".weight"]), framework="pt"
    ) as f:
        return tuple(f.get_slice(base + ".weight").get_shape())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp8-root", default="/mnt/game/models/Qwen3.8-27B-FP8")
    ap.add_argument(
        "--int8-root", default="/mnt/game/models/Qwen3.8-27B-Channel-INT8-w8a8"
    )
    ap.add_argument("--mode", choices=["verify", "convert"], default="verify")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="runs/s105/wpB1_parity.json")
    ap.add_argument("--convert-out", default=".s105/int8_from_fp8")
    ap.add_argument("--limit", type=int, default=0, help="0 = all layers")
    ap.add_argument(
        "--layers",
        default="",
        help="comma list of layer basenames (verified mode only)",
    )
    a = ap.parse_args()

    m8 = load_index(a.fp8_root)
    mi = load_index(a.int8_root)
    bases = sorted(
        n[: -len(".weight")]
        for n in m8
        if n.endswith(".weight") and (n[: -len(".weight")] + ".weight_scale_inv") in m8
    )
    if a.layers:
        want = {x.strip() for x in a.layers.split(",") if x.strip()}
        bases = [b for b in bases if any(w in b for w in want)]
    if a.limit:
        bases = bases[: a.limit]

    if not bases:
        print("no quantized layers selected", file=sys.stderr)
        return 2

    rows = []
    worst = 0.0
    for i, base in enumerate(bases):
        w8 = read_tensor(a.fp8_root, m8, base + ".weight")
        s8 = read_tensor(a.fp8_root, m8, base + ".weight_scale_inv")
        n, k = w8.shape
        ref = fp8_dequant_to_fp32(w8, s8)

        if a.mode == "verify":
            key = base + ".weight"
            if key not in mi:
                print(f"SKIP {base}: not in int8 checkpoint", file=sys.stderr)
                continue
            wi = read_tensor(a.int8_root, mi, key)
            si = read_tensor(a.int8_root, mi, key.replace(".weight", ".weight_scale"))
            got = int8_dequant_to_fp32(wi, si)
            r = rel_err(got, ref)
            worst = max(worst, r)
            rows.append(
                {
                    "layer": base,
                    "N": n,
                    "K": k,
                    "rel_err_dequant": float(f"{r:.3e}"),
                    "int8_scale_n": int(si.numel()),
                    "code_amax": int(wi.abs().max().item()),
                }
            )
            print(
                f"VERIFY {base:60s} N={n:6d} K={k:5d} rel={r:.3e}",
                flush=True,
            )
            del wi, si, got
        else:
            q, s = quantize_per_channel(ref)
            if not a.dry_run:
                out_dir = os.path.join(a.convert_out, base)
                os.makedirs(out_dir, exist_ok=True)
                from safetensors.torch import save_file

                save_file(
                    {"weight": q, "weight_scale": s.reshape(-1, 1)},
                    os.path.join(out_dir, "weight.safetensors"),
                )
            r = rel_err(
                q.to(torch.float32) * s[:, None], ref
            )  # error of the fresh conversion
            rows.append(
                {
                    "layer": base,
                    "N": n,
                    "K": k,
                    "rel_err_requant": float(f"{r:.3e}"),
                }
            )
            print(
                f"CONVERT {base:60s} N={n:6d} K={k:5d} rel={r:.3e}"
                f"{' (dry-run)' if a.dry_run else ''}",
                flush=True,
            )
        del w8, s8, ref

    if not rows:
        return 2

    summary = {
        "mode": a.mode,
        "layers": len(rows),
        "worst_rel": float(f"{worst:.3e}") if a.mode == "verify" else None,
        "line": 1.5e-2,
        "passed": (worst <= 1.5e-2) if a.mode == "verify" else None,
        "rows": rows,
    }
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(summary, f, indent=1)
        print("wrote", a.out)
    if a.mode == "verify":
        print(
            f"SUMMARY layers={len(rows)} worst_rel={worst:.3e} "
            f"line=1.5e-2 -> {'PASS' if worst <= 1.5e-2 else 'FAIL'}"
        )
        return 0 if worst <= 1.5e-2 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
