"""S125 WP1 package arithmetic: what could a warp-row arm actually buy?

The weighted gain over every production shape is below the 1.20x kill line, but
two small shapes win on their own, and one probe arm (staging killed) bounds
what ANY A-staging change could buy.  This script puts those three numbers side
by side so the decision does not rest on a single average:

  per-shape   every production shape picks its own best warp-row variant
              (an oracle router -- an upper bound, not a proposal)
  gated       the router enables warp-row only where that shape's own measured
              gain clears 1.20x (what a real shape gate could do)
  staging-kill stream-kA: the shipped stream body with the per-slice A staging
              deleted.  Not implementable (A has to come from somewhere), so it
              is the ceiling on what removing staging/barriers can buy.

Inputs (all measured):
  docs/perf/data/s125/wp1_matrix_raw.txt   probe, per shape/arm/M
  docs/perf/data/s125/real_gemv_base.json shipped .so, same shapes
  docs/perf/data/s125/wp0_wp1_verdict.txt step-level shares from the traces
"""

from __future__ import annotations

import json
import re

DATA = "docs/perf/data/s125"
PROD = ["gate_up", "qkv", "down", "o_proj"]
ARMS = ["warprow1", "warprow4", "warprow4lds", "wr4ldsR2", "wr4ldsR4"]
GATE = 1.20
# fp8 GEMV ms/step and kernel ms/step, per measured trace (WP0 table)
CASES = [("C=4 (S121 trace, TP4 verify M=16 -> split 8+8)", 74.06, 122.55),
         ("C=8 (deployed, verify M=32 -> tiled GEMM)", 1.34, 150.38)]


def parse_probe(path):
    rows, cur = [], None
    for line in open(path):
        if line.startswith("### "):
            m = re.match(r"### (\S+): N=(\d+) K=(\d+)", line)
            if m:
                cur = (m.group(1), int(m.group(2)), int(m.group(3)))
            continue
        p = line.split()
        if cur and len(p) == 6 and p[0] in ARMS + ["stream", "stream-kA"]:
            try:
                rows.append(dict(shape=cur[0], N=cur[1], K=cur[2], arm=p[0],
                                 M=int(p[1]), ms=float(p[3]),
                                 vs_stream=float(p[5])))
            except ValueError:
                pass
    return rows


def main():
    probe = parse_probe(f"{DATA}/wp1_matrix_raw.txt")
    real = json.load(open(f"{DATA}/real_gemv_base.json"))
    cost = {(r["label"], r["M"]): r["ms"] for r in real}
    w8 = {lab: cost[(lab, 8)] for lab in PROD}

    def cell(lab, M, arm):
        g = [r for r in probe if r["shape"] == lab and r["M"] == M
             and r["arm"] == arm]
        return g[0] if g else None

    out = []
    out.append("per-shape best warp-row arm (gain over the shipped stream arm)")
    out.append(f"  {'shape':10s} {'M':>2s} " +
               "".join(f"{a:>12s}" for a in ARMS) + "   best")
    best = {}
    for lab in PROD:
        for M in (5, 6, 7, 8):
            cells = {a: cell(lab, M, a)["vs_stream"] for a in ARMS
                     if cell(lab, M, a)}
            if not cells:
                continue
            a_best = max(cells, key=cells.get)
            best[(lab, M)] = (a_best, cells[a_best])
            out.append(f"  {lab:10s} {M:2d} " +
                       "".join(f"{cells.get(a, float('nan')):12.3f}"
                               for a in ARMS) +
                       f"   {a_best} {cells[a_best]:.3f}")

    def weighted(M, pick):
        """pick(shape, M) -> gain actually realized for that shape."""
        num = den = 0.0
        for lab in PROD:
            s = cell(lab, M, "stream")["ms"]
            g = pick(lab, M)
            num += w8[lab] * s / g
            den += w8[lab] * s
        return den / num

    out.append("")
    out.append("three readings of the same probe (weighted over the four shapes,")
    out.append("weights = that shape's measured M=8 cost on the shipped .so)")
    out.append(f"  {'M':>2s}  {'per-shape oracle':>17s}  {'gated >=1.20x':>14s}  "
               f"{'staging-kill ceiling':>21s}")
    for M in (5, 6, 7, 8):
        oracle = weighted(M, lambda lab, m: best[(lab, m)][1])
        gated = weighted(M, lambda lab, m: (best[(lab, m)][1]
                                            if best[(lab, m)][1] >= GATE else 1.0))
        ka = [cell(lab, M, "stream-kA") for lab in PROD]
        num = sum(w8[lab] * s["ms"] for lab, s in zip(PROD, ka))
        den = sum(w8[lab] * s["ms"] * s["vs_stream"] for lab, s in zip(PROD, ka))
        out.append(f"  {M:2d}  {oracle:17.3f}  {gated:14.3f}  {den / num:21.3f}")

    out.append("")
    out.append("step-level projection from the measured traces")
    for M in (5, 6, 7, 8):
        for name, pred in (
                ("per-shape oracle", lambda lab, m: best[(lab, m)][1]),
                ("gated >=1.20x", lambda lab, m: (best[(lab, m)][1]
                                                  if best[(lab, m)][1] >= GATE
                                                  else 1.0))):
            g = weighted(M, pred)
            line = f"  M={M} {name:17s} GEMV-face {g:.3f}x ->"
            for tag, gemv_ms, kern_ms in CASES:
                saved = gemv_ms * (1 - 1 / g)
                line += (f"  {tag.split(' ')[0]}: -{saved:5.2f} ms/step "
                         f"({100 * saved / kern_ms:4.1f}% of kernel)")
            out.append(line)

    txt = "\n".join(out)
    print(txt)
    with open(f"{DATA}/wp1_shape_gate.txt", "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
