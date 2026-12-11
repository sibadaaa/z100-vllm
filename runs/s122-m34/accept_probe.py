#!/usr/bin/env python3
"""S122 WP1: per-position acceptance at C=8 on the real prompt faces.

Same caliber as runs/k-sweep-20261117/bench_k.py (spec-decode counters scraped
from /metrics, token-exact usage block), but parameterised for what S122 needs:
arbitrary concurrency, arbitrary prompt face, and a per-wave before/after delta
so nothing leaks between reps.

Metrics (vllm/v1/spec_decode/metrics.py):
  vllm:spec_decode_num_drafts_total
  vllm:spec_decode_num_draft_tokens_total
  vllm:spec_decode_num_accepted_tokens_total
  vllm:spec_decode_num_accepted_tokens_per_pos_total{position=i}

Definitions used here:
  p_i  = d(accepted@pos i) / d(drafts)          per-position survival
  A    = 1 + d(accepted) / d(drafts)            mean accepted length (incl bonus)
  tok/step = A (committed tokens per engine step); compare with the stream-side
  estimate (n_tokens-1)/(n_chunks-1) which is what probe_conc reports.

Usage:
  .venv/bin/python runs/s122-m34/accept_probe.py --base http://127.0.0.1:8010 \
      --conc 8 --gen 256 --reps 2 --out runs/s122-m34/acc_k3_ids.json
  ... --prompt-file runs/s122-m34/prompts_long_ctx.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import threading
import time
import urllib.request
from pathlib import Path

MODEL = "qwen3.8-27b"
KEY_FILE = "/mnt/game/host-serve/api-key"
METRIC_RE = re.compile(r"^(vllm:spec_decode_[a-z_]+)(\{[^}]*\})?\s+([-0-9.eE+]+)$")
POS_RE = re.compile(r'position="(\d+)"')


def key() -> str:
    try:
        return Path(KEY_FILE).read_text().strip()
    except OSError:
        return ""


def get_metrics(base: str) -> dict[str, float]:
    req = urllib.request.Request(base + "/metrics")
    k = key()
    if k:
        req.add_header("Authorization", f"Bearer {k}")
    with urllib.request.urlopen(req, timeout=30) as r:
        txt = r.read().decode("utf-8", "ignore")
    out: dict[str, float] = {}
    for line in txt.splitlines():
        m = METRIC_RE.match(line.strip())
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
        if name.endswith("_per_pos_total"):
            pm = POS_RE.search(labels)
            if pm:
                name = f"{name}@{pm.group(1)}"
        out[name] = out.get(name, 0.0) + val
    return out


def prompt_ids(n: int, seed: int) -> list[int]:
    import random

    rng = random.Random(seed)
    return [rng.randrange(1000, 30000) for _ in range(n)]


class Stream:
    def __init__(self, base: str, prompt, gen: int, seed: int,
                 barrier: threading.Barrier):
        self.base, self.prompt, self.gen, self.seed = base, prompt, gen, seed
        self.stamps: list[float] = []
        self.t_first = self.t_end = None
        self.usage: dict = {}
        self.text = ""
        self.err: str | None = None
        self.barrier = barrier
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self) -> None:
        body = json.dumps({
            "model": MODEL, "prompt": self.prompt, "max_tokens": self.gen,
            "temperature": 0.0, "seed": self.seed, "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": True,
        }).encode()
        req = urllib.request.Request(
            self.base + "/v1/completions", data=body,
            headers={"Authorization": f"Bearer {key()}",
                     "Content-Type": "application/json"})
        try:
            self.barrier.wait(timeout=120)
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=3600) as r:
                for raw in r:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    try:
                        ev = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("usage"):
                        self.usage = ev["usage"]
                    ch = ev.get("choices") or []
                    if not ch:
                        continue
                    piece = ch[0].get("text") or ""
                    if piece:
                        now = time.perf_counter() - t0
                        if self.t_first is None:
                            self.t_first = now
                        self.stamps.append(now)
                        self.t_end = now
                        self.text += piece
        except Exception as e:  # noqa: BLE001
            self.err = repr(e)

    def summary(self) -> dict:
        gaps = [(b - a) * 1e3 for a, b in zip(self.stamps, self.stamps[1:])]
        n = (self.usage or {}).get("completion_tokens") or len(self.stamps)
        dec = (self.t_end - self.t_first) if (self.t_first and self.t_end) else 0.0
        return {
            "seed": self.seed,
            "ttft_ms": None if self.t_first is None else self.t_first * 1e3,
            "tokens": n,
            "n_chunks": len(self.stamps),
            "decode_ms": dec * 1e3,
            "step_ms_p50": statistics.median(gaps) if gaps else None,
            "tok_per_step_stream": (n - 1) / max(len(self.stamps) - 1, 1),
            "tpot_ms": (dec * 1e3 / max(n - 1, 1)) if dec else None,
            "tps": (max(n - 1, 1) / dec) if dec else None,
            "text_md5": hashlib.md5(self.text.encode()).hexdigest(),
            "err": self.err,
        }


def run_wave(base: str, conc: int, gen: int, seed0: int, prompt_texts,
             n_prompt: int) -> dict:
    barrier = threading.Barrier(conc + 1)
    streams = []
    for i in range(conc):
        seed = seed0 + i
        prompt = (prompt_texts[seed % len(prompt_texts)] if prompt_texts
                  else prompt_ids(n_prompt, seed))
        streams.append(Stream(base, prompt, gen, seed, barrier))
    before = get_metrics(base)
    t0 = time.perf_counter()
    barrier.wait(timeout=120)
    for s in streams:
        s.th.join()
    wall = time.perf_counter() - t0
    after = get_metrics(base)
    d = {k: after.get(k, 0.0) - before.get(k, 0.0)
         for k in set(before) | set(after)}
    sums = [s.summary() for s in streams]
    ok = [s for s in sums if s["err"] is None and s["tokens"]]
    drafts = d.get("vllm:spec_decode_num_drafts_total", 0.0)
    acc = d.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    dtok = d.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    pos = {}
    for name, val in d.items():
        if "@" in name:
            pos[int(name.split("@")[1])] = val
    per_pos = [(pos[i] / drafts if drafts else None) for i in sorted(pos)]
    a = (1 + acc / drafts) if drafts else None
    steps = [s["step_ms_p50"] for s in ok if s["step_ms_p50"]]
    tps = [s["tps"] for s in ok if s["tps"]]
    tok_stream = [s["tok_per_step_stream"] for s in ok]
    t_firsts = [s["ttft_ms"] for s in ok if s["ttft_ms"] is not None]
    return {
        "conc": conc, "gen": gen, "seed0": seed0,
        "prompt_face": "text" if prompt_texts else "ids",
        "wall_s": wall,
        "n_ok": len(ok), "n_err": conc - len(ok),
        "drafts": drafts, "draft_tokens": dtok, "accepted": acc,
        "accepted_per_draft": (acc / drafts) if drafts else None,
        "A": a, "per_pos_p": per_pos,
        "streams": sums,
        "step_ms_p50_med": statistics.median(steps) if steps else None,
        "tok_per_step_stream_med": statistics.median(tok_stream) if tok_stream else None,
        "tok_per_step_stream_all": tok_stream,
        "tpot_ms_med": statistics.median(
            [s["tpot_ms"] for s in ok if s["tpot_ms"]]) if ok else None,
        "agg_tps_sum_streams": sum(tps) if tps else None,
        "agg_tps_all_live": (
            sum(s["tokens"] for s in ok)
            / ((max(s["decode_ms"] for s in ok) / 1e3))
            if ok else None),
        "ttft_ms_med": statistics.median(t_firsts) if t_firsts else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8010")
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=9200)
    ap.add_argument("--prompt-tok", type=int, default=2048)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--k", type=int, default=None, help="labels only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    prompt_texts = None
    if a.prompt_file:
        prompt_texts = [ln.rstrip("\n") for ln in
                        Path(a.prompt_file).read_text(encoding="utf-8").splitlines()
                        if ln.strip()]
        if not prompt_texts:
            raise SystemExit(f"empty prompt file: {a.prompt_file}")

    res = {
        "base": a.base, "k": a.k, "conc": a.conc, "gen": a.gen,
        "prompt_face": "text" if prompt_texts else "ids",
        "prompt_file": a.prompt_file,
        "prompt_sha256": (hashlib.sha256(
            "\n".join(prompt_texts).encode()).hexdigest()
            if prompt_texts else None),
        "waves": [],
    }
    for rep in range(a.reps):
        seed0 = a.seed0 + rep * 1000
        w = run_wave(a.base, a.conc, a.gen, seed0, prompt_texts, a.prompt_tok)
        res["waves"].append(w)
        pp = [None if x is None else round(x, 4) for x in w["per_pos_p"]]
        print(f"[acc rep={rep}] {w['prompt_face']} C={w['conc']} "
              f"drafts={w['drafts']:.0f} A={w['A']:.4f} "
              f"tok/step(stream)={w['tok_per_step_stream_med']:.3f} "
              f"step={w['step_ms_p50_med']:.2f} per_pos={pp} "
              f"agg={w['agg_tps_all_live']:.1f} err={w['n_err']}", flush=True)

    A = [w["A"] for w in res["waves"] if w["A"]]
    ts = [w["tok_per_step_stream_med"] for w in res["waves"]
          if w["tok_per_step_stream_med"]]
    res["A_med"] = statistics.median(A) if A else None
    res["A_spread"] = (max(A) - min(A)) if A else None
    res["tok_per_step_med"] = statistics.median(ts) if ts else None
    pos_med = []
    for i in range(max((len(w["per_pos_p"]) for w in res["waves"]), default=0)):
        vals = [w["per_pos_p"][i] for w in res["waves"]
                if w["per_pos_p"] and w["per_pos_p"][i] is not None]
        pos_med.append(statistics.median(vals) if vals else None)
    res["per_pos_p_med"] = pos_med
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"[acc] A_med={res['A_med']:.4f} spread={res['A_spread']:.4f} "
          f"per_pos_med={[round(x, 3) if x else None for x in pos_med]}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
