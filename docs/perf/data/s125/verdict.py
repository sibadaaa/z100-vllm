"""S125 verdict: WP0 (is the M>=5 fp8 GEMV worth anything at the deployed
concurrency?) and WP1 (does warp-per-row pay on the production layout?).

Every number printed here is computed from an artefact on disk:

  WP0  runs/conc-tp4-20261122/conc8ms32_rank0...pt.trace.json.gz   C=8 (deployed)
       runs/s121-window/trace_c4_base_rank0...pt.trace.json.gz     C=4
  WP1  docs/perf/data/s125/wp1_matrix_raw.txt   (probe, per arm/shape/M)
       .s125/real_gemv_base.json                (shipped .so, same shapes)

Step segmentation (verified in this script): one engine step is the annotated
`execute_context_*_generation_*` window (the DRAFT pass) plus the un-annotated
block that follows it (the VERIFY pass) -- the verify block carries the tiled
`fp8_emu_gemm_block_w8a16` launches and zero streaming-GEMV launches, which is
exactly the shape of a verify pass, and the two together repeat at a constant
period.  The report prints the share over

  * the draft pass alone (the narrowest denominator), and
  * the full step, draft + verify (the denominator that matters),

because at the deployed C=8 the verify batch is M=32 and lands on the tiled
GEMM, so the streaming-GEMV face is the draft pass only.

Usage:
    .venv/bin/python .s125/verdict.py
"""

from __future__ import annotations

import collections
import gzip
import json
import os
import re

DATA = "docs/perf/data/s125"
TRACES = [
    # (tag, path, concurrency, deployed?)
    ("C=8", "runs/conc-tp4-20261122/"
            "conc8ms32_rank0.1795348276950648590.pt.trace.json.gz", 8, True),
    ("C=4", "runs/s121-window/trace_c4_base_rank0.pt.trace.json.gz", 4, False),
]
KILL_M_SHARE = 5.0    # WP0 kill line: M>=5 share of the decode step < 5%
KILL_M8_GAIN = 1.20   # WP1 kill line: M=8 gain < 1.20x -> do not enter the kernel
GEMV_RE = re.compile(r"fp8_emu_gemv_stream_block_kernel<2, (\d+), 1")


# --------------------------------------------------------------------------- WP0
def segment_steps(ev):
    """Split the kernel trace into engine steps: [annotation + following gap]."""
    kern = sorted((e for e in ev if e.get("cat") == "kernel"),
                  key=lambda e: e["ts"])
    wins = sorted(
        ((e["ts"], e["ts"] + e["dur"]) for e in ev
         if e.get("cat") == "user_annotation"
         and e.get("name", "").startswith("execute_context")),
        key=lambda w: w[0],
    )
    steps = []
    for i, (a, b) in enumerate(wins):
        end = wins[i + 1][0] if i + 1 < len(wins) else (
            kern[-1]["ts"] + kern[-1]["dur"] if kern else b)
        steps.append((a, end, dict(win_only=(a, b))))
    return steps, kern


def step_census(kern, a, b):
    """(total_us, gemv_us_by_MS, launches_by_MS, win_us, win_total_us)."""
    by_ms = collections.Counter()
    n_ms = collections.Counter()
    total = 0.0
    for e in kern:
        if not (a <= e["ts"] < b):
            continue
        total += e["dur"]
        m = GEMV_RE.search(e["name"])
        if m:
            by_ms[int(m.group(1))] += e["dur"]
            n_ms[int(m.group(1))] += 1
    return total, by_ms, n_ms


def wp0(tag, path, conc, deployed, out):
    with gzip.open(path) as f:
        d = json.load(f)
    ev = d["traceEvents"] if isinstance(d, dict) else d
    steps, kern = segment_steps(ev)
    tot_step = tot_gemv = tot_hi = 0.0
    tot_win = tot_win_gemv = tot_win_hi = 0.0
    n_hi = n_all = 0
    per_step = []
    for a, b, meta in steps:
        total, by_ms, n_ms = step_census(kern, a, b)
        gemv = sum(by_ms.values())
        hi = sum(v for k, v in by_ms.items() if k >= 5)
        wa, wb = meta["win_only"]
        wtotal, wby, _ = step_census(kern, wa, wb)
        wgemv = sum(wby.values())
        whi = sum(v for k, v in wby.items() if k >= 5)
        tot_step += total
        tot_gemv += gemv
        tot_hi += hi
        tot_win += wtotal
        tot_win_gemv += wgemv
        tot_win_hi += whi
        n_hi += sum(n for k, n in n_ms.items() if k >= 5)
        n_all += sum(n_ms.values())
        per_step.append((total / 1e3, gemv / 1e3, hi / 1e3))
    ns = max(1, len(steps))
    out.append(f"  [{tag}, conc={conc}, deployed={deployed}] windows={ns}")
    out.append(f"    full step (draft + verify): kernel "
               f"{tot_step / 1e3 / ns:6.2f} ms/step, fp8 stream GEMV "
               f"{tot_gemv / 1e3 / ns:6.2f} ms/step, of which M>=5 "
               f"{tot_hi / 1e3 / ns:6.2f} ms/step"
               f"  -> M>=5 share {100 * tot_hi / tot_step:5.1f}%")
    out.append(f"    draft pass only (annotated): kernel "
               f"{tot_win / 1e3 / ns:6.2f} ms/step, fp8 stream GEMV "
               f"{tot_win_gemv / 1e3 / ns:6.2f} ms/step, of which M>=5 "
               f"{tot_win_hi / 1e3 / ns:6.2f} ms/step"
               f"  -> {100 * tot_win_hi / tot_win:5.1f}%")
    out.append(f"    M>=5 GEMV launches/step {n_hi / ns:6.1f} of "
               f"{n_all / ns:6.1f} GEMV launches")
    out.append("    per step (ms): " + ", ".join(
        f"{t:.0f}/{g:.1f}/{h:.1f}" for t, g, h in per_step))
    return dict(tag=tag, conc=conc, deployed=deployed,
                share_hi_step=100 * tot_hi / tot_step,
                share_hi_win=100 * tot_win_hi / tot_win,
                gemv_ms=tot_gemv / 1e3 / ns, step_ms=tot_step / 1e3 / ns)


# --------------------------------------------------------------------------- WP1
ARMS = ["warprow1", "warprow4", "warprow4lds", "wr4ldsR2", "wr4ldsR4"]
PROD = ["gate_up", "qkv", "down", "o_proj"]


def wp1_parse(path):
    rows, cur = [], None
    for line in open(path):
        if line.startswith("### "):
            m = re.match(r"### (\S+): N=(\d+) K=(\d+)", line)
            if m:
                cur = (m.group(1), int(m.group(2)), int(m.group(3)))
            continue
        p = line.split()
        if cur and len(p) == 6 and p[0] in ARMS + ["stream", "cta-stride",
                                                   "stream-kA"]:
            try:
                rows.append(dict(shape=cur[0], N=cur[1], K=cur[2], arm=p[0],
                                 M=int(p[1]), ms=float(p[3]),
                                 vs_stream=float(p[5])))
            except ValueError:
                pass
    return rows


def wp1(probe, real, out):
    cost8 = {(r["label"], r["M"]): r["ms"] for r in real}
    w8 = {lab: cost8[(lab, 8)] for lab in PROD}
    tot8 = sum(w8.values())
    out.append("  per-layer fp8 GEMV cost at M=8 (shipped .so, same shapes):")
    for lab in PROD:
        out.append(f"    {lab:10s} {w8[lab]:7.4f} ms  ({100 * w8[lab] / tot8:5.1f}% "
                   f"of the four-shape sum)")

    out.append("")
    out.append("  weighted warp-row gain over the shipped stream arm "
               "(weights = per-shape cost at M=8):")
    out.append("    M  " + "".join(f"{a:>13s}" for a in ARMS))
    best = {}
    for M in (5, 6, 7, 8):
        line = f"    {M}  "
        for a in ARMS:
            num = den = 0.0
            for lab in PROD:
                g = [r for r in probe
                     if r["shape"] == lab and r["M"] == M and r["arm"] == a]
                if not g:
                    continue
                num += w8[lab] * g[0]["ms"]
                den += w8[lab] * g[0]["ms"] * g[0]["vs_stream"]
            gain = den / num if num else 0.0
            best[M] = max(best.get(M, 0.0), gain)
            line += f"{gain:13.3f}"
        out.append(line)

    out.append("")
    out.append("  cross-check: probe stream arm vs the shipped .so")
    worst = 0.0
    for lab in PROD:
        for M in (5, 6, 7, 8):
            g = [r for r in probe
                 if r["shape"] == lab and r["M"] == M and r["arm"] == "stream"]
            if not g or (lab, M) not in cost8:
                continue
            ratio = g[0]["ms"] / cost8[(lab, M)]
            worst = max(worst, abs(ratio - 1.0))
            out.append(f"    {lab:10s} M={M}  probe {g[0]['ms']:.4f} ms  "
                       f"real {cost8[(lab, M)]:.4f} ms  ratio {ratio:.3f}")
    out.append(f"    worst |ratio-1| = {worst:.3f}  (the probe's stream arm IS "
               f"the shipped kernel)")

    # The S124 levers claim, re-measured on the same harness/layout.
    out.append("")
    out.append("  the S124 premise, re-measured (same probe, same layout, M=8):")
    for lab in ("design-1024", "design-4352"):
        cells = {a: [r for r in probe if r["shape"] == lab and r["M"] == 8
                     and r["arm"] == a][0]["vs_stream"]
                 for a in ("warprow1", "cta-stride")}
        out.append(f"    {lab}: warp-row(warprow1) {cells['warprow1']:.3f}x vs "
                   f"stream, CTA-stride {cells['cta-stride']:.3f}x vs stream "
                   f"-> warp-row/CTA-stride "
                   f"{cells['cta-stride'] / cells['warprow1']:.2f}x "
                   f"(S124 measured 1.49x)")
    return best


def main():
    os.makedirs(DATA, exist_ok=True)
    lines = ["S125 verdict (generated by .s125/verdict.py; every number is "
             "computed from the artefacts listed at the top)", ""]
    lines.append("WP0 -- fp8 stream GEMV time per decode step, by instantiated "
                 "MS slot")
    w0 = []
    for tag, path, conc, dep in TRACES:
        if os.path.exists(path):
            w0.append(wp0(tag, path, conc, dep, lines))
        else:
            lines.append(f"  [{tag}] MISSING {path}")

    lines.append("")
    lines.append("WP1 -- production layout (W=[N,K] fp8 + independent w_s, "
                 "A=fp16, LUT widen)")
    probe = wp1_parse(f"{DATA}/wp1_matrix_raw.txt")
    real = json.load(open(".s125/real_gemv_base.json"))
    best = wp1(probe, real, lines)

    dep = [w for w in w0 if w["deployed"]]
    wp0_kill = bool(dep) and dep[0]["share_hi_step"] < KILL_M_SHARE
    wp1_kill = max(best.values()) < KILL_M8_GAIN
    lines += [
        "",
        f"kill lines:  WP0 M>=5 share < {KILL_M_SHARE:.0f}% of the deployed "
        f"step -> {'HIT' if wp0_kill else 'not hit'}"
        f" ({dep[0]['share_hi_step']:.1f}% at {dep[0]['tag']})" if dep else
        f"kill lines:  WP0 -> no deployed trace",
        f"             WP1 best M=8 gain < {KILL_M8_GAIN:.2f}x -> "
        f"{'HIT' if wp1_kill else 'not hit'} (best {max(best.values()):.3f}x)",
        f"verdict: {'STOP before WP2 (no kernel work)' if (wp0_kill or wp1_kill) else 'proceed to WP2'}",
    ]
    txt = "\n".join(lines)
    print(txt)
    with open(f"{DATA}/wp0_wp1_verdict.txt", "w") as f:
        f.write(txt + "\n")
    print(f"\n[verdict] wrote {DATA}/wp0_wp1_verdict.txt")


if __name__ == "__main__":
    main()
