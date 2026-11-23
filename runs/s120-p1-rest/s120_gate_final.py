#!/usr/bin/env python3
"""S120 gate, final: derive the rest gate from MEASURED deltas, not design targets.

WP0 attributed the rest into physical paths; WP1 and WP2 then measured two of
the four work items, one of which (WP2) came back negative.  So the gate has to
be rebuilt from what actually moved:

  WP1  AR size gate 128 -> 512 KiB: C=8 step -4.70 ms, and WP0 showed the AR
       band is 11.97 of the 13.87 `comm` bucket.  The saving is booked as
       measured (-4.70), not as the notional "11.97 -> 8.5" (-3.47).
  WP2  lm_head M=32: NEGATIVE (M=16 slot is 1.41x slower, M=32 2.8x slower);
       the 4.558 ms stays.
  norm fusion / triton_matmul / attn: not implemented in S120, so they are
       *projected* items and this script keeps them in a separate column --
       mixing measured and projected is exactly the error the S119 ledger
       warns about.

Usage: .venv/bin/python runs/s120-p1-rest/s120_gate_final.py
"""

from __future__ import annotations

import json
import statistics

RUN = "/home/lyh/z100-vllm/runs/s120-p1-rest"
REST8 = 46.33          # T1e (and reproduced by attribute_rest.py stage 1)
STEP8 = 148.96
LEG32 = 104.05
A8 = {"id": 3.406, "text": 2.688}
A4 = {"id": 3.791, "text": 2.713}
LEG16 = 80.94
REST16 = 39.87
W_GB = 6.0817


def agg(c, a, step_ms):
    return c * a / (step_ms / 1e3)


def med_step(kib: int, conc: int) -> float:
    d = json.load(open(f"{RUN}/ar_kib{kib}_c{conc}.json"))
    return statistics.median(s["step_ms_p50"] for w in d["waves"] for s in w["streams"])


def show(name: str, rest: float, leg: float = LEG32, c: int = 8, a=None) -> None:
    a = a or A8
    step = leg + rest
    base_rest = REST8 if c == 8 else REST16
    bi = agg(c, a["id"], leg + base_rest)
    bt = agg(c, a["text"], leg + base_rest)
    i, t = agg(c, a["id"], step), agg(c, a["text"], step)
    print(f"  {name:42s} rest {rest:6.2f} step {step:6.2f} -> "
          f"agg id {i:6.1f} / text {t:6.1f}  "
          f"({100 * (i / bi - 1):+5.1f}% / {100 * (t / bt - 1):+5.1f}%)")


def main() -> None:
    c8_base = med_step(128, 8)
    c8_new = med_step(512, 8)
    c4_base = med_step(128, 4)
    c4_new = med_step(512, 4)
    wp1_8 = c8_base - c8_new
    wp1_4 = c4_base - c4_new
    print("== measured (this session) ==")
    print(f"  WP1 C=8: {c8_base:.2f} -> {c8_new:.2f} ms = -{wp1_8:.2f} ms/step"
          f" ({100 * wp1_8 / c8_base:+.2f}% on step)")
    print(f"  WP1 C=4: {c4_base:.2f} -> {c4_new:.2f} ms = -{wp1_4:.2f} ms/step"
          f" ({100 * wp1_4 / c4_base:+.2f}% on step)")
    print("  WP2: NEGATIVE (see WP2_LMHEAD.md)")
    print(f"  -> rest(32) {REST8:.2f} -> {REST8 - wp1_8:.2f}"
          f"  (no other measured item moves it)")
    print(f"  -> rest(16) {REST16:.2f} -> {REST16 - wp1_4:.2f}")

    print("\n== the gate that the measurements support today ==")
    show("current (128 KiB)", REST8)
    show("with WP1 @512 measured", REST8 - wp1_8)
    show("+ norm fusion (projected -4.59)", REST8 - wp1_8 - 4.59)
    show("+ triton_matmul (projected -1.00)", REST8 - wp1_8 - 4.59 - 1.001)
    show("+ WP3 attn (projected -3.28)", REST8 - wp1_8 - 4.59 - 1.001 - 3.28)

    print("\n== C=4 chain (same, measured) ==")
    show("C=4 current", REST16, leg=LEG16, c=4, a=A4)
    show("C=4 with WP1 @512", REST16 - wp1_4, leg=LEG16, c=4, a=A4)

    print("\n== the P0-stacked face (BW=225 GB/s, leg = W/BW) ==")
    leg225 = W_GB / 225 * 1e3
    show("P0 + 128 KiB", REST8, leg=leg225)
    show("P0 + WP1 @512", REST8 - wp1_8, leg=leg225)
    show("P0 + WP1 + all projected", REST8 - wp1_8 - 4.59 - 1.001 - 3.28, leg=leg225)
    print(f"  500 gate (id) needs step <= {8 * A8['id'] / 500 * 1e3:.2f} ms;"
          f" (text) {8 * A8['text'] / 500 * 1e3:.2f} ms")

    print("\n== verdict ==")
    print(f"  the ONLY measured improvement available today is WP1:"
          f" -{wp1_8:.2f} ms/step at C=8, -{wp1_4:.2f} at C=4")
    print(f"  rest 46.33 -> {REST8 - wp1_8:.2f}; the design's 24.7 needs"
          f" -{REST8 - 24.7:.2f}, i.e. {(REST8 - 24.7) / wp1_8:.1f}x what"
          f" the one adopted item delivers")
    print("  24.7 stays unreachable; even the projected sum"
          f" (-{wp1_8 + 4.59 + 1.001 + 3.28:.2f}) lands at"
          f" {REST8 - wp1_8 - 4.59 - 1.001 - 3.28:.2f}")


if __name__ == "__main__":
    main()
