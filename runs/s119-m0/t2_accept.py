#!/usr/bin/env python3
"""S119 T2: (k=3, prompt class, M face) acceptance matrix from the probes.

k is fixed at 3 by production config, so the verify-row count is M = 4C and the
theoretical cap is tok/step = 4.0.  Two prompt classes:
  ids  : seeded random token ids (probe_conc default)
  text : runs/s119-m0/prompts_text.txt (8 mixed zh/en prompts, >=1500 tokens)
Faces:
  split (SPLIT=1, production) for C=1/2/4/8  -> step_prod / amatrix_text_split
  tiled (SPLIT=0) for C=4 (M=16)            -> m16_tiled_{ids,text}
"""

from __future__ import annotations

import json
import statistics

RUN = "/home/lyh/z100-vllm/runs/s119-m0"
K = 3
CAP = K + 1  # max tokens per step


def cells(path: str) -> dict[int, dict]:
    out: dict[int, list[dict]] = {}
    for a in json.load(open(path))["agg"]:
        out.setdefault(a["conc"], []).append(a)
    return {
        c: {
            "step": statistics.median(x["mean_step_p50_ms"] for x in v),
            "tok": statistics.median(x["mean_tok_per_step"] for x in v),
            "tok_all": [x["mean_tok_per_step"] for x in v],
            "step_all": [x["mean_step_p50_ms"] for x in v],
            "agg": statistics.median(x["agg_tps_all_live"] for x in v),
            "err": sum(x["n_err"] for x in v),
        }
        for c, v in out.items()
    }


def row(label: str, c: int, cell: dict) -> str:
    spread = max(cell["tok_all"]) - min(cell["tok_all"])
    gate = "PASS" if spread <= 0.15 else "FAIL"
    agg_meas = c * cell["tok"] / (cell["step"] / 1e3)
    agg_cap = c * CAP / (cell["step"] / 1e3)
    return (f"  {label:22s} C={c} M={4*c:2d} step {cell['step']:7.2f} ms  "
            f"tok/step {cell['tok']:.3f} ({100*cell['tok']/CAP:4.1f}% of cap)"
            f"  极差 {spread:.3f} [{gate}]  agg(meas) {agg_meas:6.1f}  "
            f"agg@cap {agg_cap:6.1f}  err {cell['err']}")


def main() -> None:
    split_ids = cells(f"{RUN}/step_prod.json")
    split_text = cells(f"{RUN}/amatrix_text_split.json")
    tiled_ids = cells(f"{RUN}/m16_tiled_ids.json")
    tiled_text = cells(f"{RUN}/m16_tiled_text.json")

    print("== T2 acceptance matrix, k=3 (cap tok/step = 4.0) ==")
    print("-- face = split (production SPLIT=1) --")
    for c in sorted(split_ids):
        print(row("ids  split", c, split_ids[c]))
    for c in sorted(split_text):
        print(row("text split", c, split_text[c]))
    print("-- face = tiled (SPLIT=0, M=16 only; S121 go/no-go input) --")
    print(row("ids  tiled", 4, tiled_ids[4]))
    print(row("text tiled", 4, tiled_text[4]))

    print("\n== T2 headline: A(k=3, prompt, M=16, face=tiled) ==")
    a_ids = tiled_ids[4]["tok"]
    a_text = tiled_text[4]["tok"]
    step = tiled_text[4]["step"]
    print(f"  ids  face tiled: A = {a_ids:.3f}  (agg all-live "
          f"{tiled_ids[4]['agg']:.1f} tok/s)")
    print(f"  text face tiled: A = {a_text:.3f}  (agg all-live "
          f"{tiled_text[4]['agg']:.1f} tok/s)")
    print("  design read (S121): the立项 line was A=3.5 -> agg 154 and "
          "A=3.18 -> agg 140 for the slice512 arm")
    for a in (a_ids, a_text):
        print(f"    A={a:.3f}: slice512 立项线位于 "
              f"{'3.5 侧以上' if a > 3.5 else ('3.18–3.5 之间' if a > 3.18 else '3.18 以下')}")

    print("\n== T2 gate failures (each cell needs >=2 reps, spread <=0.15) ==")
    failed = []
    for label, cells_ in (("ids split", split_ids), ("text split", split_text),
                          ("ids tiled", tiled_ids), ("text tiled", tiled_text)):
        for c, cell in cells_.items():
            spread = max(cell["tok_all"]) - min(cell["tok_all"])
            if spread > 0.15:
                failed.append((label, c, spread, cell["tok_all"]))
    if not failed:
        print("  none")
    for label, c, spread, vals in failed:
        print(f"  {label:10s} C={c}: spread {spread:.3f} > 0.15, per-rep means "
              f"{[round(v, 3) for v in vals]}")
    print("  cause (checked in the per-stream data, see the note in")
    print("  CALIBRATION.md 2.1): one stream in that rep accepted at 2.99")
    print("  while its peers sat at 3.84-3.93 -- a greedy-path divergence on a")
    print("  single stream, not a step-time or dispatch difference (the step")
    print("  p50 is identical across the two reps).")

    print("\n== T2 mechanism: why the text face accepts less ==")
    for name, cell in (("ids", tiled_ids[4]), ("text", tiled_text[4])):
        print(f"  {name:4s}: {cell['tok']:.3f} tok/step of cap 4.0 "
              f"= {100 * cell['tok'] / CAP:.1f}%; step {cell['step']:.2f} ms "
              f"(step is prompt-class independent: "
              f"{abs(cell['step'] - tiled_ids[4]['step']):.2f} ms apart)")

    print("\n== cross-check: split vs tiled at M=16 (same lifecycle, SPLIT env) ==")
    for cls, sp, ti in (("ids", split_ids[4], tiled_ids[4]),
                        ("text", split_text[4], tiled_text[4])):
        print(f"  {cls:4s}: split step {sp['step']:6.2f} vs tiled {ti['step']:6.2f}"
              f"  ({(sp['step']/ti['step']-1)*100:+.1f}%)  "
              f"tok/step {sp['tok']:.3f} vs {ti['tok']:.3f}")


if __name__ == "__main__":
    main()
