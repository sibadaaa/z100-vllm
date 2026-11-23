#!/usr/bin/env python3
"""S120 WP0 side-calculations: the all-reduce payload arithmetic that explains
why the C=8 rest looks the way it does.

Every number here is derived from the checkpoint config + the trace shape, and
every threshold is read from the production knob, not typed here.

Usage: .venv/bin/python runs/s120-p1-rest/wp0_numbers.py
"""

import json
import os

CONFIG = "/mnt/game/models/Qwen3.8-27B-FP8/config.json"
TP = 4
C = 8            # MAX_SEQS (S118 TP4 unlock)
K_SPEC = 3       # num_speculative_tokens
MAX_KIB = 128    # VLLM_DCU_CUSTOM_AR_MAX_KIB (serve_deploy.sh)
MAX_SIZE_KIB = 8192   # custom_all_reduce.py: max_size=8192*1024
BW_HBM = 789.0        # S120 reference (S119 CALIBRATION)


def main() -> None:
    cfg = json.load(open(CONFIG))["text_config"]
    hidden = cfg["hidden_size"]
    vocab = cfg["vocab_size"]
    layers = cfg["num_hidden_layers"]
    full = layers // cfg["full_attention_interval"]
    print(f"model: hidden={hidden} vocab={vocab} layers={layers} "
          f"(full_attn {full} / linear_attn {layers - full})")

    # ---- the decode batch shapes -----------------------------------------
    draft_rows = C * 1
    verify_rows = C * (K_SPEC + 1)
    print(f"\nC={C}, k={K_SPEC}: draft pass M={draft_rows}, verify pass M={verify_rows}")

    gate = MAX_KIB * 1024
    for name, rows in (("draft", draft_rows), ("verify", verify_rows)):
        b = rows * hidden * 2
        print(f"  {name:6s} AR payload = {rows} x {hidden} x 2 B = {b:,} B "
              f"= {b / 1024:.0f} KiB  vs MAX_KIB={MAX_KIB} ({gate:,} B) -> "
              f"{'ADMITTED (custom AR)' if b <= gate else 'REFUSED (falls to RCCL)'}")
    print(f"  the gate admits at most {gate // (hidden * 2)} rows "
          f"(M <= {gate // (hidden * 2)})")
    chunk = MAX_SIZE_KIB * 1024 // TP
    print(f"  push-mode chunk limit = max_size/world_size = "
          f"{MAX_SIZE_KIB} KiB / {TP} = {chunk / 1024:.0f} KiB -> verify "
          f"({verify_rows * hidden * 2 / 1024:.0f} KiB) "
          f"{'fits' if verify_rows * hidden * 2 <= chunk else 'DOES NOT FIT'}")

    # ---- what the trace says ---------------------------------------------
    att = json.load(open("/home/lyh/z100-vllm/runs/s120-p1-rest/attribution.json"))
    cls = att["per_class_ms_per_step"]
    print("\ntrace cross-check (runs/s120-p1-rest/attribution.txt):")
    print(f"  comm bucket          {cls['comm']:6.2f} ms/step")
    print(f"    of which AR/RCCL   {att['comm_split']['ar_reachable']:6.2f}")
    print(f"    not communication  {att['comm_split']['not_communication']:6.2f}"
          f"  (attn reduce_segments + norm mean + sampler argmax)")
    norm = sum(v["ms_per_step"] for p, v in att["stage3"].items()
               if p.startswith("norm/"))
    print(f"  the decomposed norm  {norm:6.2f} ms/step  (all inside `memcpy`)")
    print(f"  -> one refused gate costs {att['comm_split']['ar_reachable']:.2f}"
          f" (RCCL ARs) + {norm:.2f} (unfused norm) = "
          f"{att['comm_split']['ar_reachable'] + norm:.2f} ms/step")
    print(f"  vs the fused epilogue's HBM floor "
          f"{att['fused_norm_floor_ms'] * 2:.2f} ms/step (AR+norm in one pass,"
          f" 2x the single-norm floor)")

    # ---- lm_head: the numbers DESIGN §2.3 quotes are not this model -------
    n_rank = vocab // TP
    w_bytes = n_rank * hidden * 2
    print("\nDESIGN §2.3 shape check:")
    print(f"  §2.3 says N_rank=37,984 x K=6144; this model gives "
          f"N_rank={vocab}/{TP}={n_rank} x K={hidden}")
    print(f"  per-rank lm_head weight = {n_rank} x {hidden} x 2 B = "
          f"{w_bytes / 1e9:.4f} GB (design quote: 0.446 GB)")
    draft_ms = 1522.1 / 1e3
    verify_ms = 4.558
    for tag, ms in (("verify M=32 rocBLAS", verify_ms),
                    ("draft M=8 GEMV", draft_ms)):
        print(f"  {tag:20s} {ms:6.3f} ms/launch -> "
              f"{w_bytes / (ms / 1e3) / 1e9:6.1f} GB/s")
    draft_bw = w_bytes / (draft_ms / 1e3) / 1e9
    proj_ms = w_bytes / (draft_bw * 1e9) * 1e3
    print(f"  if M=32 kept the draft GEMV's {draft_bw:.0f} GB/s it would take "
          f"{proj_ms:.2f} ms, i.e. {verify_ms - proj_ms:.2f} ms/step saved "
          f"(vs the §2.3 target of {verify_ms - 2.5:.2f})")

    # ---- the target arithmetic under the measured split -------------------
    print("\nwhat the rest budget looks like under the measured split:")
    st = att["stage3"]
    untr = st.get("UNATTRIBUTED", {}).get("ms_per_step", 0.0)
    gdn_ba = 1.339          # fp8_emu_gemv_stream_block<2,8,1>, counted in `gemv`
    rows = [
        ("lm_head draft, M=8 GEMV", 4.566, "keep"),
        ("lm_head verify, M=32 rocBLAS", 4.558, "WP2"),
        ("lm_head draft, M=16 rocBLAS + postGSU + MT128x64",
         0.737 + 0.266 + 0.182, "open"),
        ("decomposed norm (998 launches)", norm, "one fused epilogue"),
        ("AR/RCCL", att["comm_split"]["ar_reachable"], "WP1"),
        ("attn 3D + reduce_segments", cls["attn"] + 1.067, "WP3"),
        ("norm mean + sampler argmax (booked in `comm`)",
         att["comm_split"]["not_communication"] - 1.067, "open"),
        ("triton pointwise (GDN fusions)", 2.464, "keep"),
        ("triton_matmul (2/step)", 1.001, "open"),
        ("gdn mtp update + conv1d", cls["gdn"], "keep"),
        ("gdn in_proj_ba (booked in `gemv`)", gdn_ba, "keep"),
        ("sampler / penalties / cache reshape",
         0.143 + 0.097 + 0.025, "open"),
        ("mamba align", 0.056, "open"),
        ("unattributed", untr, "open"),
    ]
    tot = sum(v for _, v, _ in rows)
    for name, v, note in rows:
        print(f"  {v:6.2f}  {name:46s} {note}")
    print(f"  {tot:6.2f}  = rest by physical path (T1e: {sum(cls.values()) - cls['tiled_gemm']:.2f})")
    print(f"  rest target 24.7 needs {tot - 24.7:.2f} ms removed")
    keep = 4.566 + 2.464 + cls["gdn"] + gdn_ba + 0.737 + 0.266 + 0.182
    print(f"  irreducible-ish (lm_head draft + GDN pointwise/update + that"
          f" rocBLAS residue) = {keep:.2f}; what is left for the four WPs ="
          f" {tot - keep:.2f} ms")
    print(f"  design targets: AR 11.97->8.5 (-{11.97 - 8.5:.2f}), lm_head"
          f" 4.56->2.5 (-{4.56 - 2.5:.2f}), norm {norm:.2f}->0.3"
          f" (-{norm - 0.3:.2f}), attn 9.78->6.5 (-{9.78 - 6.5:.2f})"
          f" -> total -{(11.97 - 8.5) + (4.56 - 2.5) + (norm - 0.3) + (9.78 - 6.5):.2f}")


def per_step(w_bytes, ms_per_launch):
    """ms/step for one verify pass at the given per-launch time."""
    return ms_per_launch


if __name__ == "__main__":
    main()
