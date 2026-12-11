#!/usr/bin/env python3
"""Multi-concurrency decode probe for the z100 TP4 service.

bench mode
    Launch C simultaneous streaming completions (fixed token-id prompt,
    T=0, ignore_eos -> all-live decode), report per-stream TTFT / TPOT /
    ITL / step cadence / acceptance proxy plus wave-aggregate throughput.

    Every stream has a stable (seed -> prompt, seed) pair, so the captured
    greedy text can be diffed across arms/concurrency levels: any
    "output unrelated to input" corruption shows up as a hash mismatch
    against the C=1 reference.

    ``--prompt-file`` (S119 WP0) replaces the random token-id prompt with raw
    text lines; the default path is unchanged.

profile mode
    Same launch; once every stream is inside decode, POST /start_profile
    with max_iterations (autostop, avoids a cross-process stop_profile
    while graphs replay), then attribute device time per kernel class.

Trace segmentation uses vLLM's GPU-side execute_model annotations; class
mapping is shared with runs/diag-tp2-decode-20261117/probe_tp2_decode.py.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import re
import statistics
import threading
import time
import urllib.request

KEY_FILE = "/mnt/game/host-serve/api-key"
MODEL = "qwen3.8-27b"

CLASSES = [
    ("attn_inner", r"attnd_inner|gfx906_attn"),
    ("attn_other", r"unified_attention|reduce_segments|reshape_and_cache|"
                   r"paged_attention|flash_attn|attention"),
    ("gdn", r"gdn|delta_rule|conv1d|sigmoid_gating|causal_conv"),
    ("gemv", r"gemv"),
    ("gemm", r"gemm|rocblas|Cijk|silu_and_mul|w8a8|fp8_emu|wholea|matmul"),
    ("norm", r"rms_norm|layernorm|rope|norm"),
    ("comm", r"all_reduce|allreduce|all_gather|nccl|rccl|custom_ar|"
             r"reduce_scatter"),
    ("memcpy", r"Memcpy|Memset|copy_|FillFunctor|elementwise"),
]


def classify(name: str) -> str:
    for cls, pat in CLASSES:
        if re.search(pat, name, re.I):
            return cls
    return "other"


def key() -> str:
    with open(KEY_FILE) as fh:
        return fh.read().strip()


def prompt_ids(n: int, seed: int) -> list[int]:
    import random

    rng = random.Random(seed)
    return [rng.randrange(1000, 30000) for _ in range(n)]


def post(base: str, path: str, body: dict | None = None) -> str:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body or {}).encode(),
        headers={"Authorization": f"Bearer {key()}",
                 "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return f"{r.status} {r.read()[:200].decode(errors='replace')}"
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def scrape_spec_counters(base: str) -> dict[str, float]:
    """Pull vLLM spec-decode counters from /metrics (best effort)."""
    out: dict[str, float] = {}
    try:
        req = urllib.request.Request(base + "/metrics")
        with urllib.request.urlopen(req, timeout=10) as r:
            text = r.read().decode(errors="replace")
    except Exception:  # noqa: BLE001
        return out
    for line in text.splitlines():
        if not line.startswith("vllm:") or line.startswith("#"):
            continue
        name, _, val = line.rpartition(" ")
        if "spec" in name or "accept" in name:
            try:
                out[name] = float(val)
            except ValueError:
                pass
    return out


class Stream:
    """One streaming completion; records chunk arrival stamps + text.

    ``prompt_text`` (S119 WP0) switches the request to a raw text prompt
    instead of the fixed random token-id list; ``None`` keeps the historical
    behaviour byte for byte.
    """

    def __init__(self, base: str, n_prompt: int, gen: int, seed: int,
                 barrier: threading.Barrier | None = None,
                 prompt_text: str | None = None,
                 temperature: float = 0.0,
                 top_p: float | None = None):
        self.base = base
        self.seed = seed
        self.prompt_text = prompt_text
        self.temperature = temperature
        self.top_p = top_p
        self.stamps: list[float] = []
        self.t_first: float | None = None
        self.t_end: float | None = None
        self.tokens = 0
        self.usage = {}
        self.text = ""
        self.err: str | None = None
        self.barrier = barrier
        self.th = threading.Thread(target=self._run,
                                   args=(n_prompt, gen), daemon=True)
        self.t_start: float | None = None
        self.th.start()

    def _run(self, n_prompt: int, gen: int) -> None:
        prompt = (self.prompt_text if self.prompt_text is not None
                  else prompt_ids(n_prompt, self.seed))
        req_body = {
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": gen,
            "temperature": self.temperature,
            "seed": self.seed,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
        }
        # S131: only added when requested, so the default (T=0) request body
        # stays byte-identical to the pre-S131 probe.
        if self.top_p is not None:
            req_body["top_p"] = self.top_p
        body = json.dumps(req_body).encode()
        req = urllib.request.Request(
            self.base + "/v1/completions", data=body,
            headers={"Authorization": f"Bearer {key()}",
                     "Content-Type": "application/json"})
        try:
            if self.barrier is not None:
                self.barrier.wait(timeout=60)
            self.t_start = time.perf_counter()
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
                        now = time.perf_counter()
                        if self.t_first is None:
                            self.t_first = now - self.t_start
                        self.stamps.append(now)
                        self.t_end = now - self.t_start
                        self.tokens += 1
                        self.text += piece
        except Exception as e:  # noqa: BLE001
            self.err = repr(e)

    def join(self, timeout: float = 3600) -> None:
        self.th.join(timeout)

    def summary(self) -> dict:
        gaps = [(b - a) * 1e3 for a, b in zip(self.stamps, self.stamps[1:])]
        n_tok = (self.usage or {}).get("completion_tokens") or self.tokens
        dec = (self.t_end - self.t_first) if (self.t_first and self.t_end) \
            else 0.0
        return {
            "seed": self.seed,
            "ttft_ms": None if self.t_first is None else self.t_first * 1e3,
            "n_chunks": len(self.stamps),
            "tokens": n_tok,
            "decode_ms": dec * 1e3,
            "tok_per_step": (n_tok - 1) / max(len(self.stamps) - 1, 1),
            "step_ms_p50": statistics.median(gaps) if gaps else None,
            "step_ms_p90": (sorted(gaps)[int(len(gaps) * 0.9)]
                            if len(gaps) > 1 else None),
            "step_ms_mean": statistics.fmean(gaps) if gaps else None,
            "tpot_ms": (dec * 1e3 / max(n_tok - 1, 1)) if dec else None,
            "tps": (max(n_tok - 1, 1) / dec) if dec else None,
            "text_md5": hashlib.md5(self.text.encode()).hexdigest(),
            "text_head": self.text[:120],
            "err": self.err,
        }


def run_wave(base: str, conc: int, n_prompt: int, gen: int, seed0: int,
             profile: dict | None = None,
             prompt_texts: list[str] | None = None,
             temperature: float = 0.0,
             top_p: float | None = None) -> dict:
    barrier = threading.Barrier(conc + 1)
    streams = [Stream(base, n_prompt, gen, seed0 + i, barrier,
                      prompt_text=(prompt_texts[(seed0 + i) % len(prompt_texts)]
                                   if prompt_texts else None),
                      temperature=temperature, top_p=top_p)
               for i in range(conc)]
    barrier.wait(timeout=60)  # release all requests at once
    t0 = time.perf_counter()

    if profile is not None:
        # wait until every stream has entered decode
        deadline = t0 + 1200
        while time.perf_counter() < deadline:
            if all(s.t_first is not None for s in streams):
                break
            time.sleep(0.2)
        time.sleep(0.2)
        print(f"[profile] all streams in decode; start_profile "
              f"max_iterations={profile['steps']}", flush=True)
        print("  ->", post(base, "/start_profile",
                           {"profile_prefix": profile["tag"],
                            "max_iterations": profile["steps"]}), flush=True)
        # autostop via max_iterations; do NOT POST /stop_profile while
        # decode graphs replay (DEPLOY.md ban).

    for s in streams:
        s.join()
    t1 = time.perf_counter()

    sums = [s.summary() for s in streams]
    t_firsts = [s.t_first for s in streams if s.t_first is not None]
    t_ends = [s.t_end for s in streams if s.t_end is not None]
    total_tok = sum(x["tokens"] for x in sums)
    errs = [x["err"] for x in sums if x["err"]]
    wave = {
        "conc": conc,
        "prompt_tok": n_prompt,
        "prompt_mode": "text" if prompt_texts else "ids",
        "gen": gen,
        "seed0": seed0,
        "wave_wall_ms": (t1 - t0) * 1e3,
        "streams": sums,
        "errors": errs,
        "all_live_decode_ms":
            (max(t_ends) - min(t_firsts)) * 1e3
            if t_firsts and t_ends else None,
    }
    if profile is None:
        time.sleep(1.0)  # let the scheduler drain before next wave
    return wave


def agg_metrics(wave: dict) -> dict:
    """Derived wave-level numbers (computed here, not by hand)."""
    streams = [s for s in wave["streams"] if not s["err"]]
    out = {"conc": wave["conc"], "n_err": len(wave["errors"])}
    if not streams:
        return out
    tot = sum(s["tokens"] for s in streams)
    dec_ms = [s["decode_ms"] for s in streams]
    tpot = [s["tpot_ms"] for s in streams]
    tps = [s["tps"] for s in streams]
    steps = [s["step_ms_p50"] for s in streams]
    tokps = [s["tok_per_step"] for s in streams]
    # S132 WP0: G0 口径要求每路最低值与原始 streams 一起归档；mean 保留作对照。
    tps_ok = [x for x in tps if x is not None]
    tpot_ok = [x for x in tpot if x is not None]
    ttfts = [s["ttft_ms"] for s in streams if s["ttft_ms"] is not None]
    out.update({
        "n_ok": len(streams),
        "total_tokens": tot,
        "agg_tps_all_live": (tot / (wave["all_live_decode_ms"] / 1e3)
                             if wave["all_live_decode_ms"] else None),
        "agg_tps_sum_streams": sum(tps),
        "mean_tpot_ms": statistics.fmean(tpot),
        "mean_stream_tps": statistics.fmean(tps),
        "min_stream_tps": min(tps_ok) if tps_ok else None,
        "max_stream_tps": max(tps_ok) if tps_ok else None,
        "min_stream_tpot_ms": min(tpot_ok) if tpot_ok else None,
        "min_stream_ttft_ms": min(ttfts) if ttfts else None,
        "max_stream_ttft_ms": max(ttfts) if ttfts else None,
        "mean_step_p50_ms": statistics.fmean(steps) if all(steps) else None,
        "mean_tok_per_step": statistics.fmean(tokps),
        "mean_ttft_ms": statistics.fmean(
            s["ttft_ms"] for s in streams if s["ttft_ms"] is not None),
        "max_decode_ms": max(dec_ms),
    })
    return out


# ---------------------------------------------------------------- trace side


def load_trace(path: str):
    d = json.load(gzip.open(path))
    ev = d["traceEvents"]
    kern = [e for e in ev
            if e.get("cat") == "kernel" and "dur" in e and e["dur"] > 0]
    kern.sort(key=lambda e: e["ts"])
    ann = [e for e in ev
           if e.get("cat") == "gpu_user_annotation"
           and "generation_" in e.get("name", "")]
    ann.sort(key=lambda e: e["ts"])
    return kern, ann


def analyze_trace(path: str) -> dict:
    kern, ann = load_trace(path)
    tot = sum(e["dur"] for e in kern)
    by_class = collections.defaultdict(float)
    by_name = collections.defaultdict(float)
    cnt = collections.Counter()
    for e in kern:
        by_class[classify(e["name"])] += e["dur"]
        by_name[e["name"]] += e["dur"]
        cnt[e["name"]] += 1
    # per-annotation steps (annotation name carries tokens executed)
    steps = []
    for i, a in enumerate(ann):
        m = re.search(r"\((\d+)\)", a["name"])
        end = ann[i + 1]["ts"] if i + 1 < len(ann) else a["ts"] + \
            a.get("dur", 0)
        ks = [e for e in kern if a["ts"] <= e["ts"] < end]
        steps.append({
            "name": a["name"][:80],
            "tokens": int(m.group(1)) if m else None,
            "wall_ms": (end - a["ts"]) / 1e3,
            "busy_ms": sum(e["dur"] for e in ks) / 1e3,
        })
    return {
        "trace": path,
        "n_kernels": len(kern),
        "device_busy_ms": tot / 1e3,
        "span_ms": (kern[-1]["ts"] + kern[-1]["dur"] - kern[0]["ts"]) / 1e3
        if kern else 0,
        "n_ann": len(steps),
        "by_class_ms": {k: v / 1e3 for k, v in
                        sorted(by_class.items(), key=lambda x: -x[1])},
        "top_kernels": [
            {"name": k[:110], "ms": v / 1e3, "pct": 100 * v / tot,
             "n": cnt[k], "us_per_launch": v / cnt[k]}
            for k, v in sorted(by_name.items(), key=lambda x: -x[1])[:30]
        ],
        "steps_head": steps[:24],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--conc", type=int, nargs="+", default=[1])
    ap.add_argument("--prompt-tok", type=int, default=2048)
    ap.add_argument("--gen", type=int, default=512)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=7300)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="S131: sampling temperature; default 0 keeps the "
                         "historical greedy anchor comparable")
    ap.add_argument("--top-p", type=float, default=None,
                    help="S131: top_p, omitted from the request body when unset")
    ap.add_argument("--prompt-file", default=None,
                    help="S119 WP0: one prompt per line; when set, every "
                         "stream sends that raw text instead of random "
                         "token ids (stream i takes line (seed0+i) %% n)")
    ap.add_argument("--profile-tag", default=None)
    ap.add_argument("--prof-dir", default="/mnt/game/s30c-prof")
    ap.add_argument("--prof-steps", type=int, default=10)
    ap.add_argument("--analyze", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.analyze:
        res = {"traces": [analyze_trace(p) for p in a.analyze]}
        if a.out:
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            json.dump(res, open(a.out, "w"), indent=1)
        print(json.dumps(res, indent=1)[:20000])
        return

    prompt_texts = None
    if a.prompt_file:
        with open(a.prompt_file, encoding="utf-8") as fh:
            prompt_texts = [ln.rstrip("\n") for ln in fh if ln.strip()]
        if not prompt_texts:
            raise SystemExit(f"empty prompt file: {a.prompt_file}")

    res = {
        "base": a.base, "prompt_tok": a.prompt_tok, "gen": a.gen,
        "prompt_file": a.prompt_file,
        "prompt_mode": "text" if prompt_texts else "ids",
        "temperature": a.temperature, "top_p": a.top_p,
        "n_prompts": len(prompt_texts) if prompt_texts else None,
        "prompt_sha256": (hashlib.sha256(
            "\n".join(prompt_texts).encode()).hexdigest()
            if prompt_texts else None),
        "reps": a.reps, "waves": [], "agg": [],
    }
    rep0 = 0
    for r in range(a.reps):
        for c in a.conc:
            seed0 = a.seed0 + rep0 * 1000 + c * 100
            prof = None
            if a.profile_tag and r == rep0 and c == a.conc[-1]:
                prof = {"tag": a.profile_tag, "steps": a.prof_steps}
            wave = run_wave(a.base, c, a.prompt_tok, a.gen, seed0,
                            profile=prof, prompt_texts=prompt_texts,
                            temperature=a.temperature, top_p=a.top_p)
            ag = agg_metrics(wave)
            res["waves"].append(wave)
            res["agg"].append(ag)
            flat = {k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in ag.items()}
            print(f"[conc={c} rep={r}] {json.dumps(flat)}", flush=True)
        rep0 += 1

    if a.profile_tag:
        time.sleep(3.0)
        prof_dir = a.prof_dir
        tag = a.profile_tag
        traces = [os.path.join(prof_dir, f) for f in sorted(os.listdir(prof_dir))
                  if f.startswith(tag) and f.endswith(".trace.json.gz")]
        if traces:
            res["traces"] = [analyze_trace(p) for p in traces]
            for t in res["traces"]:
                print(f"\n=== {os.path.basename(t['trace'])}")
                print(f" span {t['span_ms']:.1f} ms busy "
                      f"{t['device_busy_ms']:.1f} ms ann={t['n_ann']}")
                for k, v in t["by_class_ms"].items():
                    print(f"   {k:11s} {v:9.2f} ms")
                print(" top kernels:")
                for r2 in t["top_kernels"][:15]:
                    print(f"   {r2['pct']:5.1f}% {r2['ms']:9.2f} ms "
                          f"n={r2['n']:6d} {r2['us_per_launch']:8.1f} us  "
                          f"{r2['name'][:70]}")

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
