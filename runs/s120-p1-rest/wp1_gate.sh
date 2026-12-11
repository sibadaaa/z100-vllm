#!/usr/bin/env bash
# S120 WP1 gate: place the greedy gate where it can actually hold.
#
# WP1's md5 noise floor was measured first: the SAME 128 KiB arm re-run with the
# same seeds reproduces only 6/24 C=8 streams (ar_kib128_repeat_c8.json).  At
# C=8 on this stack the emitted text is not bit-reproducible, so "greedy md5
# zero fork" cannot be evaluated there -- S117 had already recorded 2/8 at
# C=8 vs C=1 and treated it as corruption, which this measurement reframes.
#
# Therefore this script measures, per gate value:
#   C=1 x2 reps, C=2 x2 reps  -> within-arm repeatability (the noise floor)
# and across arms (128 vs 512) at the same seeds -> whether the AR routing
# change moves the tokens where the stack IS reproducible.
#
# Usage: bash runs/s120-p1-rest/wp1_gate.sh 128 512
set -u
REPO=/home/lyh/z100-vllm
OUT=$REPO/runs/s120-p1-rest
LOG=$OUT/wp1_gate.log
PORT=8003
UNIT=z100-vllm-mtp2
KIB_LIST=("$@")
[ ${#KIB_LIST[@]} -eq 0 ] && KIB_LIST=(128 512)
log() { echo "[wp1g $(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

export DTK_ROOT="${DTK_ROOT:-/mnt/game/host-runtime/dtk2604}"
set +u; . "$REPO/tools/dcu/env.sh" >/dev/null 2>&1; set -u
unset VLLM_CACHE_ROOT TRITON_CACHE_DIR

hard_stop() {
  sudo -n systemctl stop "$UNIT" 2>/dev/null || true
  for _ in $(seq 1 30); do pgrep -f 'VLLM[:]:Worker' >/dev/null || break; sleep 2; done
  pkill -9 -f 'VLLM[:]:Worker' 2>/dev/null || true
  pkill -9 -f 'entrypoints[.]cli' 2>/dev/null || true
  sleep 6
  pgrep -f 'VLLM[:]:Worker' >/dev/null && { log "FATAL: workers survived"; return 1; }
  return 0
}

wait_health() {
  local t0=$SECONDS code
  for _ in $(seq 1 100); do
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/health")
    [ "$code" = "200" ] && { log "health 200 after $((SECONDS - t0))s"; return 0; }
    sleep 5
  done
  log "HEALTH TIMEOUT"; return 1
}

launch_arm() {                        # $1 = MAX_KIB
  local kib=$1 rendered cmd
  rendered=$(PORT="$PORT" DEVICES=0,1,2,3 TP=4 MAX_SEQS=8 HOST=0.0.0.0 \
    PRINT_ONLY=1 VLLM_DCU_CUSTOM_AR_MAX_KIB="$kib" bash "$REPO/serve_deploy.sh" 2>/dev/null)
  cmd=$(printf '%s\n' "$rendered" | sed -n '/--- command ---/,$p' | tail -1)
  [ -n "$cmd" ] || { log "render failed"; return 1; }
  case "$cmd" in *num_speculative_tokens*3*) : ;; *) log "not k=3"; return 2 ;; esac
  mapfile -t _ENVS < <(printf '%s\n' "$rendered" \
    | sed -n '/resolved env/,/command/p' | grep -E '^[A-Za-z_][A-Za-z0-9_]*=')
  for _e in "${_ENVS[@]}"; do export "$_e"; done
  export VLLM_DCU_CUSTOM_AR_MAX_KIB="$kib"
  export PYTHONPATH="$REPO:/mnt/game/triton-gfx906/install"
  export TRITON_CACHE_DIR=/mnt/game/host-serve/triton-cache
  export VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
  export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
  export HIP_VISIBLE_DEVICES="$DEVICES" PYTHONUNBUFFERED=1 VLLM_DCU_REQUIRE_ARCH=0
  eval "CMD_ARR=($cmd)"
  [[ "${CMD_ARR[0]}" == "exec" ]] && CMD_ARR=("${CMD_ARR[@]:1}")
  log "kib=$kib -> launching on $PORT (cache $VLLM_CACHE_ROOT)"
  nohup "${CMD_ARR[@]}" >>"$LOG" 2>&1 &
  ARM_PID=$!
}

stop_arm() {
  [ -n "${ARM_PID:-}" ] || return 0
  kill "$ARM_PID" 2>/dev/null
  for _ in $(seq 1 40); do pgrep -f 'VLLM[:]:Worker' >/dev/null || break; sleep 2; done
  pkill -9 -f 'VLLM[:]:Worker' 2>/dev/null || true
  pkill -9 -f 'entrypoints[.]cli' 2>/dev/null || true
  sleep 5; ARM_PID=""
}

for kib in "${KIB_LIST[@]}"; do
  log "=== arm $kib"
  hard_stop || exit 1
  launch_arm "$kib" || exit 1
  if wait_health; then
    # C=1 twice (seed0 5000, then 5000 again -> same prompts/streams)
    for rep in a b; do
      "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
        --base "http://127.0.0.1:${PORT}" --conc 1 --prompt-tok 2048 --gen 64 \
        --reps 1 --seed0 5000 --out "$OUT/gate_kib${kib}_c1_${rep}.json" >>"$LOG" 2>&1
      log "kib=$kib C=1 $rep rc=$?"
    done
    # C=2 twice
    for rep in a b; do
      "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
        --base "http://127.0.0.1:${PORT}" --conc 2 --prompt-tok 2048 --gen 64 \
        --reps 1 --seed0 5000 --out "$OUT/gate_kib${kib}_c2_${rep}.json" >>"$LOG" 2>&1
      log "kib=$kib C=2 $rep rc=$?"
    done
  else
    log "kib=$kib arm unhealthy"
  fi
  stop_arm
done
log "=== done; summarise with wp1_gate_summary.py"
