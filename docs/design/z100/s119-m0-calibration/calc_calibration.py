#!/usr/bin/env python3
"""S119 M0 calibration: measured table (TP4 production shape) + fit residual.

2026-11-23 rewrite.  Every anchor below now comes from a direct measurement in
``runs/s119-m0/`` (production shape: k=3 / MAX_SEQS=8 / SPLIT=1 / build_wp1);
the previous version's TP2 two-point extrapolations are kept only as a
comparison column so the old error stays visible.

Provenance
  step(M)        runs/s119-m0/step_prod.json   (C x 2048in/512out, 2 reps, T=0)
  leg(M)         runs/s119-m0/bw_tiled_prod_rep{1,2}.json   (micro, 7-shape blend)
                 runs/s119-m0/split_m16_prod_rep{1,2}.json  (M=16 split route)
                 C=8 at M=32 -> trace leg 104.05 ms, NOT the micro 174.81 ms
                 (the DESIGN §1.3 call table over-counts 400 vs 260 calls/step;
                  see t1_table.py §T1f)
  rest(M)        = step - leg on the SAME route (a derived quantity, not a
                 separate measurement; the evidence is the leg's <=15% gate)
  W_rank         6.0817 GB fp8 (runs/conc-tp4-20261122/weight_bytes.py)

Run: .venv/bin/python docs/design/z100/s119-m0-calibration/calc_calibration.py
"""

from __future__ import annotations

import json
import statistics

RUN = "/home/lyh/z100-vllm/runs/s119-m0"
W_RANK = 24_699_207_680 / 4          # bytes, = 6.0817 GB
W_RANK_GB = W_RANK / 1e9

# ── measured service steps (median over the reps in the file) ───────────────
def service_steps(path: str) -> dict[int, dict]:
    out: dict[int, list[dict]] = {}
    for a in json.load(open(path))["agg"]:
        out.setdefault(a["conc"], []).append(a)
    return {
        c: {
            "step": statistics.median(x["mean_step_p50_ms"] for x in v),
            "tok": statistics.median(x["mean_tok_per_step"] for x in v),
            "agg": statistics.median(x["agg_tps_all_live"] for x in v),
            "reps": len(v),
        }
        for c, v in out.items()
    }


STEPS = service_steps(f"{RUN}/step_prod.json")

# ── measured legs ───────────────────────────────────────────────────────────
def leg(m: int) -> tuple[float, str]:
    if m == 16:
        vals = [json.load(open(f"{RUN}/split_m16_prod_rep{r}.json"))
                ["summary"]["16"]["split_ms_per_step"] for r in (1, 2)]
        return statistics.median(vals), "split"
    if m == 32:
        # t1_table.py §T1e: fp8 tiled-GEMM class only, so the scope matches the
        # 7-shape micro probe (lm_head GEMV stays inside rest).
        return 104.05, "trace"
    vals = [json.load(open(f"{RUN}/bw_tiled_prod_rep{r}.json"))
            ["summary"][str(m)]["ms_per_step"] for r in (1, 2)]
    return statistics.median(vals), "micro"


M_OF_C = {1: 4, 2: 8, 4: 16, 8: 32}


def main() -> None:
    print("== 1) 实测腿（TP4 生产形状，7 shape 混合，每点 2 reps）==")
    print(f"  {'M':>3} {'leg ms':>8} {'GB/s':>7}  来源")
    for m in (1, 2, 4, 8, 16, 24, 32, 40):
        ms, src = leg(m)
        print(f"  {m:>3} {ms:>8.2f} {W_RANK_GB * 1e3 / ms:>7.1f}  {src}")

    print("\n== 2) 服务 step / leg / rest（rest 是派生量：step − 同路由服务腿）==")
    print(f"  {'C':>2} {'M':>3} {'step':>7} {'tok/step':>8} {'leg':>7} "
          f"{'GB/s':>6} {'rest':>7} {'rest%':>6}  来源")
    for c in (1, 2, 4, 8):
        m = M_OF_C[c]
        s = STEPS[c]
        ms, src = leg(m)
        rest = s["step"] - ms
        print(f"  {c:>2} {m:>3} {s['step']:>7.2f} {s['tok']:>8.3f} {ms:>7.2f} "
              f"{W_RANK_GB * 1e3 / ms:>6.1f} {rest:>7.2f} "
              f"{100 * rest / s['step']:>5.1f}%  leg={src}")

    print("\n== 3) 旧外推作废：LSQ 拟合现在只做残差对照 ==")
    pts = [(M_OF_C[c], STEPS[c]["step"] - leg(M_OF_C[c])[0]) for c in (1, 2, 4, 8)]
    n = len(pts)
    sx = sum(m for m, _ in pts)
    sy = sum(r for _, r in pts)
    sxx = sum(m * m for m, _ in pts)
    sxy = sum(m * r for m, r in pts)
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a = (sy - b * sx) / n
    print(f"  四点 LSQ: rest(M) ≈ {a:.2f} + {b:.4f}·M   （S118 前的三点拟合是 "
          "16.27 + 0.6957·M）")
    print(f"  {'M':>3} {'实测 rest':>10} {'拟合':>8} {'残差':>8}")
    for m, r0 in pts:
        print(f"  {m:>3} {r0:>10.2f} {a + b * m:>8.2f} {a + b * m - r0:>+8.2f}")
    resid = max(abs(a + b * m - r0) for m, r0 in pts)
    print(f"  最大残差 {resid:.2f} ms = 实测 rest 的 "
          f"{100 * resid / max(r for _, r in pts):.0f}%")
    print("  → 拟合只作 sanity；**交付表用四点实测，任何 M 都不外推**（1CAT 纪律）。")
    print("  注意 M=16 与 M=32 的 rest 接近（39.87 vs 44.91 ms，后者含 lm_head），"
          "M=16 一线明显高于线性内插 —— 线性模型在这段必然过冲。")

    print("\n== 4) S119 交付后的模型更新点 ==")
    print("  kopt.py      BW_MEAS/rest(): 换 TP4 实测（本轮已改，见该文件 S119 段）")
    print("  kbw.py       frontier: M=16/24/32/40 实测点进边界（本轮已改）")
    print("  onecat_model.py  BW_KERNEL/rest_tp4(): 换实测（本轮已改）")
    print("  S122 calc_budget / S123 calc_chain: rest 常量换实测")

    print("\n== 5) 接受长度口径提醒（S119 T2）==")
    print("  M=16 tiled: A(id)=3.73, A(text)=2.67 —— 立项/预算若只用 id 面，")
    print("  会在真实文本 prompt 上高估 27% 的 tok/step。两面的 agg 都要报。")


if __name__ == "__main__":
    main()
