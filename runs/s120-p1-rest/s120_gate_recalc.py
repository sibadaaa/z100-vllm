#!/usr/bin/env python3
"""S120 WP0: re-price the C=8 / C=4 gates under the WP0 attribution.

Same arithmetic and inputs as `runs/s120-p1-rest/s120_targets_check.py` (design
ledger: trace leg 104.05 ms, T2 acceptance, probe step 148.96 ms).  What
changes is the rest target: WP0 attributed both "unattributed" buckets to
physical paths, and the sum of every reduction the design actually names is
much smaller than the 46.33 -> 24.7 delta.  So this script DERIVES the gate
from the parts instead of assuming it.

Usage: .venv/bin/python runs/s120-p1-rest/s120_gate_recalc.py
"""

W_GB = 6.0817

LEG32 = 104.05           # trace leg, T1e criterion
LEG16_SPLIT = 80.94
REST16 = 39.87
STEP8 = 148.96
A8 = {"id": 3.406, "text": 2.688}
A4 = {"id": 3.791, "text": 2.713}
REST8 = 46.33            # trace criterion, in-graph + between-graph kernels
DESIGN_TARGET = 24.7

# measured starting points (runs/s120-p1-rest/attribution.txt)
CUR = {
    "AR/RCCL": 11.97,
    "lm_head verify M=32": 4.558,
    "decomposed norm": 4.89,
    "triton_matmul": 1.001,
    "attn 3D + reduce_segments": 9.78,
}
# what each work item claims it can reach (DESIGN v2 targets, except the two
# rows marked "new": they are not in the design and are WP0 additions)
TODO = [
    ("WP1  AR 11.97 -> 8.5", "AR/RCCL", 8.5, "design"),
    ("WP2  lm_head 4.558 -> 2.5", "lm_head verify M=32", 2.5, "design"),
    ("--   norm 4.89 -> 0.3 (single fused epilogue)", "decomposed norm", 0.3, "new"),
    ("--   triton_matmul 1.00 -> 0 (route to rocBLAS/GEMV)", "triton_matmul", 0.0, "new"),
    ("WP3  attn 9.78 -> 6.5", "attn 3D + reduce_segments", 6.5, "design"),
]
# open items that need no new kernel but need a decision each
OPEN = {
    "lm_head draft M=16 rocBLAS + postGSU": 1.185,
    "norm mean + sampler argmax (booked in `comm`)": 0.832 + 0.110,
    "sampler / penalties / cache reshape": 0.143 + 0.097 + 0.025,
    "mamba align": 0.056,
    "unattributed": 0.34,
}
KEEP = {
    "lm_head draft M=8 GEMV": 4.566,
    "gdn mtp update + conv1d": 2.66,
    "gdn in_proj_ba": 1.339,
    "triton pointwise (GDN fusions)": 2.464,
}


def agg(c, a, step_ms):
    return c * a / (step_ms / 1e3)


def show(name, rest, leg=LEG32, c=8, a=None):
    a = a or A8
    step = leg + rest
    i, t = agg(c, a["id"], step), agg(c, a["text"], step)
    base_i, base_t = agg(c, a["id"], leg + (REST8 if c == 8 else REST16)), \
        agg(c, a["text"], leg + (REST8 if c == 8 else REST16))
    print(f"  {name:44s} rest {rest:6.2f} step {step:6.2f} -> "
          f"agg id {i:6.1f} / text {t:6.1f}  "
          f"({100 * (i / base_i - 1):+5.1f}% / {100 * (t / base_t - 1):+5.1f}%)")


def main() -> None:
    print("== what the design names vs what it needs ==")
    need = REST8 - DESIGN_TARGET
    named = sum(CUR[k] - v for _, k, v, origin in TODO if origin == "design")
    new = sum(CUR[k] - v for _, k, v, origin in TODO if origin == "new")
    openv = sum(OPEN.values())
    print(f"  rest {REST8:.2f} -> {DESIGN_TARGET} needs -{need:.2f} ms/step")
    print(f"  the three design WPs (AR/lm_head/attn) give -{named:.2f}")
    print(f"  the two WP0 additions (norm fusion, triton_matmul) give -{new:.2f}")
    print(f"  every still-open small item gives -{openv:.2f}")
    print(f"  named + additions + open = -{named + new + openv:.2f},"
          f" short by -{need - (named + new + openv):.2f}")
    # the only remaining material is the band the design treats as fixed
    keep = sum(KEEP.values())
    short = need - (named + new + openv)
    print(f"  the shortfall must come out of the {keep:.2f} ms band the design"
          f" treats as fixed (draft lm_head GEMV + GDN + pointwise)")
    print(f"  -> {100 * short / keep:.1f}% of that band would have to go,"
          f" and no work item covers it")
    print(f"  -> 24.7 is NOT a gate this ledger can support; the highest"
          f" ledger-supported gate is rest {REST8 - named - new:.2f}")

    print("\n== cumulative build-up (each row adds one item) ==")
    rest = REST8
    gates = []
    for name, key, target, origin in TODO:
        rest -= CUR[key] - target
        gates.append((name, rest))
        print(f"  rest {rest:6.2f}  (-{CUR[key] - target:5.2f})  {name}")

    print("\n== C=8: the gates those rows support (leg fixed at trace 104.05) ==")
    show("current", REST8)
    show("WP0 gate: WP1+WP2+norm+triton_matmul", gates[3][1])
    show("WP0 gate + WP3", gates[4][1])
    show("design v2 (NOT supported by the trace)", DESIGN_TARGET)

    print("\n== 60% service gate (BUILD-PLAN §3: measured reduction >= 60% of predicted) ==")
    for name, g in (("WP0 gate", gates[3][1]), ("WP0 gate + WP3", gates[4][1])):
        print(f"  {name:16s} predicted -{REST8 - g:5.2f} -> measured must be"
              f" >= -{0.6 * (REST8 - g):5.2f} ms  (rest <= {REST8 - 0.6 * (REST8 - g):5.2f})")

    print("\n== C=4 chain (rest(16) = 39.87, same criterion) ==")
    for name, rest8 in (("current", REST8),
                        ("WP0 gate", gates[3][1]),
                        ("WP0 gate + WP3", gates[4][1])):
        # the C=4 chain starts from rest(16)=39.87, not rest(32); scale the
        # predicted saving by the same absolute ms (the items are per-step)
        r16 = REST16 - (REST8 - rest8)
        show(f"C=4 {name}", r16, leg=LEG16_SPLIT, c=4, a=A4)

    print("\n== the P0-stacked face (BW=225 GB/s, leg = W/BW) ==")
    leg225 = W_GB / 225 * 1e3
    for name, rest8 in (("current", REST8), ("WP0 gate", gates[3][1]),
                        ("WP0 gate + WP3", gates[4][1]),
                        ("design v2", DESIGN_TARGET)):
        show(name, rest8, leg=leg225)
    print(f"  500 gate needs step <= {8 * A8['id'] / 500 * 1e3:.2f} ms (id)"
          f" / {8 * A8['text'] / 500 * 1e3:.2f} ms (text)")

    print("\n== what is left if every gate-relevant item is won ==")
    left = {**KEEP, **OPEN}
    print(f"  irreducible + open = {sum(left.values()):.2f} ms/step")
    for k, v in sorted(left.items(), key=lambda x: -x[1]):
        print(f"    {v:5.2f}  {k}")
    print(f"  that is the floor of this decomposition: rest >= {sum(left.values()):.2f}")
    print(f"  (design 24.7 would require every one of them to vanish)")


if __name__ == "__main__":
    main()
