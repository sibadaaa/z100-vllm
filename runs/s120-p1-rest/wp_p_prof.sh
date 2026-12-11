#!/usr/bin/env bash
# S120 WP-P: repair the service profiler (S119 §1.1 lost all three paths).
#
# Why a dedicated script: S119's failures came from (a) a stale server answering
# the routes, (b) autostop wedging the engine, (c) getattr-style flags not being
# forwarded.  This wrapper therefore
#   1. hard-stops every vLLM process and *verifies* the port is free,
#   2. renders the production argv through serve_deploy.sh (k=3 guard),
#   3. starts one transient arm on a private port + a private cache root,
#   4. POSTs /start_profile with a JSON body (never GET) and NO max_iterations,
#   5. POSTs /stop_profile manually after the wave, then checks the trace.
#
# Attempt order is the BUILD-PLAN §v2 WP-P list.  Each attempt appends to
# $LOG; a failed attempt tears the arm down completely before the next one.
#
# Usage: bash runs/s120-p1-rest/wp_p_prof.sh [attempt]
#        attempt = 1 | 2 | 3 (default: run 1 then 2 then 3)
set -u
REPO=/home/lyh/z100-vllm
OUT=$REPO/runs/s120-p1-rest
PROF_DIR=/mnt/game/s120-prof
LOG=$OUT/prof_attempts.log
PORT=8003
UNIT=z100-vllm-mtp2
mkdir -p "$OUT" "$PROF_DIR"
log() { echo "[wp-p $(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

free_port() {
  local pid
  pid=$(ss -tlnpH "sport = :${PORT}" 2>/dev/null | grep -oP 'pid=\K[0-9]+' | head -1)
  [ -z "$pid" ]
}

hard_stop() {
  sudo -n systemctl stop "$UNIT" 2>/dev/null || true
  for _ in $(seq 1 30); do
    pgrep -f 'VLLM[:]:Worker' >/dev/null || break
    sleep 2
  done
  pkill -9 -f 'VLLM[:]:Worker' 2>/dev/null || true
  pkill -9 -f 'entrypoints[.]cli' 2>/dev/null || true
  sleep 5
  if pgrep -f 'VLLM[:]:Worker' >/dev/null || pgrep -f 'entrypoints[.]cli' >/dev/null; then
    log "REFUSING: vllm processes survived the stop"; return 1
  fi
  free_port || { log "REFUSING: port $PORT still bound"; return 1; }
  return 0
}

render_argv() {
  # The production knobs are rendered by the authority file.  launch_mtp2.sh is
  # NOT executed (its argv would already be the final process); instead we
  # render with serve_deploy.sh and then run the argv ourselves, which means
  # the DTK runtime env that launch_mtp2.sh normally exports must be sourced
  # here first -- otherwise `import torch` dies on libgalaxyhip.so.5.
  PORT="$PORT" DEVICES=0,1,2,3 TP=4 MAX_SEQS=8 HOST=0.0.0.0 \
    PRINT_ONLY=1 bash "$REPO/serve_deploy.sh" 2>/dev/null
}

source_dtk() {
  export DTK_ROOT="${DTK_ROOT:-/mnt/game/host-runtime/dtk2604}"
  set +u
  # shellcheck disable=SC1091
  . "$REPO/tools/dcu/env.sh" >/dev/null 2>&1
  set -u
  unset VLLM_CACHE_ROOT TRITON_CACHE_DIR   # env.sh picks its own; we set ours
}

wait_health() {
  local t0=$SECONDS code
  for _ in $(seq 1 90); do
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' \
      "http://127.0.0.1:${PORT}/health")
    if [ "$code" = "200" ]; then
      log "health 200 after $((SECONDS - t0))s"; return 0
    fi
    sleep 5
  done
  log "HEALTH TIMEOUT after $((SECONDS - t0))s"; return 1
}

# $1 = extra argv tokens (already quoted), $2 = env assignments prefix
launch_arm() {
  local extra="$1"; shift
  local -a envs=("$@")
  local rendered cmd
  rendered=$(render_argv)
  cmd=$(printf '%s\n' "$rendered" | sed -n '/--- command ---/,$p' | tail -1)
  [ -n "$cmd" ] || { log "render failed"; return 1; }
  case "$cmd" in
    *num_speculative_tokens*3*) : ;;
    *) log "REFUSING: rendered argv is not k=3"; return 2 ;;
  esac
  mapfile -t _ENVS < <(printf '%s\n' "$rendered" \
    | sed -n '/resolved env/,/command/p' | grep -E '^[A-Za-z_][A-Za-z0-9_]*=')
  for _e in "${_ENVS[@]}"; do export "$_e"; done
  eval "CMD_ARR=($cmd)"
  [[ "${CMD_ARR[0]}" == "exec" ]] && CMD_ARR=("${CMD_ARR[@]:1}")
  # launch_mtp2.sh's non-policy exports (its own argv path is not used here)
  export PYTHONPATH="$REPO:/mnt/game/triton-gfx906/install"
  export TRITON_CACHE_DIR=/mnt/game/host-serve/triton-cache
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
  export TOKENIZERS_PARALLELISM=false
  export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
  export HIP_VISIBLE_DEVICES="$DEVICES"
  export PYTHONUNBUFFERED=1
  export VLLM_DCU_REQUIRE_ARCH=0
  echo "=== arm env: $(env | grep -c '^VLLM_') VLLM_* knobs, HIP=$HIP_VISIBLE_DEVICES, cache=$VLLM_CACHE_ROOT" >>"$LOG"
  log "launching: ${envs[*]} | extra=${extra}"
  env "${envs[@]}" nohup "${CMD_ARR[@]}" $extra >>"$LOG" 2>&1 &
  ARM_PID=$!
}

stop_arm() {
  [ -n "${ARM_PID:-}" ] || return 0
  kill "$ARM_PID" 2>/dev/null
  for _ in $(seq 1 40); do
    pgrep -f 'VLLM[:]:Worker' >/dev/null || break
    sleep 2
  done
  pkill -9 -f 'VLLM[:]:Worker' 2>/dev/null || true
  pkill -9 -f 'entrypoints[.]cli' 2>/dev/null || true
  sleep 5
  ARM_PID=""
}

prof_post() {                      # $1 = route, $2 = json body
  local body=${2:-{\}}
  curl -s -m 300 -X POST \
    -H "Authorization: Bearer $(cat /mnt/game/host-serve/api-key)" \
    -H "Content-Type: application/json" \
    -d "$body" "http://127.0.0.1:${PORT}$1" -w ' [%{http_code}]\n'
}

# wait until every stream is decoding: poll /metrics for running requests
wait_decode() {                    # $1 = expected streams, $2 = timeout s
  local want=$1 t0=$SECONDS running
  while [ $((SECONDS - t0)) -lt "$2" ]; do
    running=$(curl -s -m 5 "http://127.0.0.1:${PORT}/metrics" \
      | awk '/^vllm:num_requests_running/ {print int($2)}' | head -1)
    [ -n "$running" ] && [ "$running" -ge "$want" ] && { log "decode reached ($running running)"; return 0; }
    sleep 2
  done
  log "decode never reached $want running requests"; return 1
}

trace_for_tag() {                  # $1 = tag
  ls -1 "$PROF_DIR" 2>/dev/null | grep "$1" | grep 'trace.json.gz' | head -1
}

classify_trace() {                 # $1 = path to gz; prints bucket table
  "$REPO/.venv/bin/python" - "$1" <<'PY'
import collections, gzip, json, sys
p = sys.argv[1]
d = json.load(gzip.open(p))
kern = [e for e in d["traceEvents"]
        if e.get("cat") == "kernel" and e.get("dur", 0) > 0]
ann = [e for e in d["traceEvents"]
       if e.get("cat") == "gpu_user_annotation" and "generation_" in e.get("name", "")]
n = max(len(ann), 1)
def cls(nm):
    return ("tiled_gemm" if "fp8_emu_gemm_block_w8a16" in nm
            else "gemv" if "gemv" in nm
            else "gdn" if "gdn" in nm
            else "attn" if ("attention" in nm or "attnd" in nm)
            else "comm" if ("nccl" in nm or "reduce" in nm)
            else "memcpy" if ("cpy" in nm or "Memset" in nm or "elementwise" in nm)
            else "other")
tot = collections.defaultdict(float)
for e in kern:
    tot[cls(e["name"])] += e["dur"]
print(f"  annotated steps: {len(ann)}   kernels: {len(kern)}")
for k, v in sorted(tot.items(), key=lambda x: -x[1]):
    print(f"  {k:11s} {v / 1e3 / n:8.2f} ms/step")
print(f"  {'total':11s} {sum(tot.values()) / 1e3 / n:8.2f} ms/step")
PY
}

# ---------------------------------------------------------------------------
# attempt 1: transient arm, private port, fresh cache root, production graph
# ---------------------------------------------------------------------------
attempt1() {
  log "=== attempt 1: transient arm, port $PORT, fresh cache root, FULL_DECODE_ONLY"
  hard_stop || return 1
  local root=/mnt/game/vllm-cache-s120prof
  rm -rf "$root"; mkdir -p "$root"
  unset VLLM_CACHE_ROOT
  cat > /tmp/s120_prof.json <<EOF
{"profiler":"torch","torch_profiler_dir":"$PROF_DIR","torch_profiler_with_stack":false}
EOF
  launch_arm "--profiler-config=$(tr -d '\n' < /tmp/s120_prof.json)" \
    "VLLM_CACHE_ROOT=$root"
  wait_health || { stop_arm; return 1; }
  # cold-start timing marker: this arm must build its own compile cache
  log "arm up; full-decode graph + torch profiler, tag=s120p1"
  "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
    --base "http://127.0.0.1:${PORT}" --conc 8 --prompt-tok 2048 --gen 128 \
    --reps 1 --seed0 12000 --profile-tag s120p1 --prof-dir "$PROF_DIR" \
    --prof-steps 8 --out "$OUT/attempt1.json" >>"$LOG" 2>&1
  log "probe done; waiting 20 s for the dump"
  sleep 20
  local t
  t=$(trace_for_tag s120p1)
  if [ -n "$t" ]; then
    log "trace produced: $t"
    classify_trace "$PROF_DIR/$t" | tee -a "$LOG"
    cp "$PROF_DIR/$t" "$OUT/attempt1.trace.json.gz"
    stop_arm; return 0
  fi
  log "no trace with tag s120p1; profiling failed"
  stop_arm; return 1
}

# ---------------------------------------------------------------------------
# attempt 2: EAGER + manual start/stop (no autostop, JSON body)
# ---------------------------------------------------------------------------
attempt2() {
  log "=== attempt 2: EAGER=1, manual POST /start_profile + /stop_profile"
  hard_stop || return 1
  local root=/mnt/game/vllm-cache-s120prof-eager
  rm -rf "$root"; mkdir -p "$root"
  launch_arm "--profiler-config=$(tr -d '\n' < /tmp/s120_prof.json) --enforce-eager" \
    "VLLM_CACHE_ROOT=$root"
  wait_health || { stop_arm; return 1; }
  # keep one C=8 wave running while the profiler is armed by hand
  "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
    --base "http://127.0.0.1:${PORT}" --conc 8 --prompt-tok 2048 --gen 90 \
    --reps 1 --seed0 12100 --out "$OUT/attempt2.json" >>"$LOG" 2>&1 &
  local wave=$!
  sleep 45                      # all 8 streams are decoding by now (prefill ~20 s)
  log "POST /start_profile (JSON body, no max_iterations)"
  prof_post /start_profile '{"profile_prefix":"s120p2"}' | tee -a "$LOG"
  sleep 25                      # ~8 decode steps at 150 ms
  log "POST /stop_profile"
  prof_post /stop_profile '{}' | tee -a "$LOG"
  wait "$wave" || true
  sleep 25
  local t
  t=$(trace_for_tag s120p2)
  if [ -n "$t" ]; then
    log "trace produced: $t"
    classify_trace "$PROF_DIR/$t" | tee -a "$LOG"
    cp "$PROF_DIR/$t" "$OUT/attempt2.trace.json.gz"
    stop_arm; return 0
  fi
  log "no trace with tag s120p2"
  stop_arm; return 1
}

# ---------------------------------------------------------------------------
# attempt 3: measurement-only EAGER arm with CUSTOM_AR=0
# ---------------------------------------------------------------------------
attempt3() {
  log "=== attempt 3: measurement-only EAGER arm, CUSTOM_AR=0"
  hard_stop || return 1
  local root=/mnt/game/vllm-cache-s120prof-noar
  rm -rf "$root"; mkdir -p "$root"
  launch_arm "--profiler-config=$(tr -d '\n' < /tmp/s120_prof.json) --enforce-eager" \
    "VLLM_CACHE_ROOT=$root" "VLLM_DCU_CUSTOM_AR=0" "VLLM_DCU_CUSTOM_AR_FUSION=0"
  wait_health || { stop_arm; return 1; }
  "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
    --base "http://127.0.0.1:${PORT}" --conc 8 --prompt-tok 2048 --gen 90 \
    --reps 1 --seed0 12200 --out "$OUT/attempt3.json" >>"$LOG" 2>&1 &
  local wave=$!
  sleep 45
  prof_post /start_profile '{"profile_prefix":"s120p3"}' | tee -a "$LOG"
  sleep 25
  prof_post /stop_profile '{}' | tee -a "$LOG"
  wait "$wave" || true
  sleep 25
  local t
  t=$(trace_for_tag s120p3)
  if [ -n "$t" ]; then
    log "trace produced (MEASUREMENT ONLY: CUSTOM_AR=0, AR numbers from the production trace)"
    classify_trace "$PROF_DIR/$t" | tee -a "$LOG"
    cp "$PROF_DIR/$t" "$OUT/attempt3.trace.json.gz"
    stop_arm; return 0
  fi
  log "no trace with tag s120p3"
  stop_arm; return 1
}

main() {
  source_dtk || { log "FATAL: DTK env not sourceable"; exit 1; }
  log "=== S120 WP-P start; existing traces in $PROF_DIR: $(ls -1 "$PROF_DIR" 2>/dev/null | wc -l)"
  local which=${1:-all}
  if [ "$which" = "all" ] || [ "$which" = "1" ]; then
    if attempt1; then log "ATTEMPT 1 SUCCEEDED"; exit 0; fi
  fi
  if [ "$which" = "all" ] || [ "$which" = "2" ]; then
    if attempt2; then log "ATTEMPT 2 SUCCEEDED"; exit 0; fi
  fi
  if [ "$which" = "all" ] || [ "$which" = "3" ]; then
    if attempt3; then log "ATTEMPT 3 SUCCEEDED"; exit 0; fi
  fi
  log "ALL ATTEMPTS FAILED (negative result -> record in profiler_recipe.md)"
  exit 1
}

main "$@"
