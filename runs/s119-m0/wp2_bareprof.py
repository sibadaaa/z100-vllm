#!/usr/bin/env python3
"""S119 WP2 fallback: class decomposition with a *bare* start/stop session.

The autostop form (`max_iterations=8`) wedges this stack: the worker logs
"Torch profiling enabled", the engine then stops draining its shared-memory
queue and /start_profile returns 500 after 120 s (two reproducible attempts on
2026-11-23, one eager and one on the production recipe).  A *bare*
/start_profile + /stop_profile pair does work (verified: 200/200, traces
landed), so this probe keeps a decode-only workload running while a bare
session is opened for `--window` seconds and then closed by hand.

Numbers from here are a class *breakdown* only; they never enter the headline
step table (DESIGN §6.4 #6).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.request

sys.path.insert(0, "/home/lyh/z100-vllm/runs/conc-tp4-20261122")
import probe_conc as pc  # noqa: E402


def post(base: str, path: str, body: dict | None = None) -> str:
    # Always send a body: urllib turns data=None into a GET, and the profile
    # endpoints are POST-only (observed as a silent 405 in the 08:10 wave).
    data = json.dumps(body if body is not None else {}).encode()
    req = urllib.request.Request(
        base + path, data=data,
        headers={"Authorization": f"Bearer {pc.key()}",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return f"{r.status}"
    except Exception as exc:  # noqa: BLE001
        return f"ERR {exc}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--conc", type=int, required=True)
    ap.add_argument("--prompt-tok", type=int, default=2048)
    ap.add_argument("--gen", type=int, default=512)
    ap.add_argument("--seed0", type=int, default=9100)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--window", type=float, default=8.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    barrier = threading.Barrier(a.conc + 1)
    streams = [pc.Stream(a.base, a.prompt_tok, a.gen, a.seed0 + i, barrier)
               for i in range(a.conc)]
    barrier.wait(timeout=60)
    deadline = time.perf_counter() + 900
    while time.perf_counter() < deadline:
        if all(s.t_first is not None for s in streams):
            break
        time.sleep(0.2)
    time.sleep(0.3)
    print(f"[bareprof] all streams in decode; bare start_profile", flush=True)
    print("  start ->", post(a.base, "/start_profile"), flush=True)
    time.sleep(a.window)
    print("  stop  ->", post(a.base, "/stop_profile"), flush=True)
    for s in streams:
        s.join()
    sums = [s.summary() for s in streams]
    steps = [x["step_ms_p50"] for x in sums if x["step_ms_p50"]]
    rec = {
        "tag": a.tag, "conc": a.conc, "prompt_tok": a.prompt_tok,
        "gen": a.gen, "window_s": a.window,
        "step_p50_ms": (sum(steps) / len(steps)) if steps else None,
        "tok_per_step": (sum(x["tok_per_step"] for x in sums) / len(sums)),
        "streams": sums,
    }
    json.dump(rec, open(a.out, "w"), indent=1)
    print(f"[bareprof] step_p50 {rec['step_p50_ms']:.1f} ms "
          f"tok/step {rec['tok_per_step']:.2f} -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
