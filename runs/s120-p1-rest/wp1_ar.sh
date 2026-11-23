#!/usr/bin/env bash
# S120 WP1: AR size-gate sweep (MAX_KIB in {64,128,256,512}), zero code.
#
# Mechanism (DESIGN §2.1 / BUILD-PLAN §v2 WP1): `VLLM_DCU_CUSTOM_AR_MAX_KIB`
# is the byte gate that decides whether an all-reduce payload takes the custom
# push kernel or falls back to RCCL.  WP0 measured the payloads:
#   draft  M=8  80 KiB   -> admitted at the production 128 KiB
#   verify M=32 320 KiB  -> REFUSED at 128 KiB -> RCCL (81 us) instead of push
#                            (29 us), same trace.  M<=12 is the 128 KiB ceiling.
# So the hypothesis is: raising the gate above 256 KiB moves the verify ARs onto
# the push path.  This script measures that at the only criterion that counts --
# the service step -- and checks greedy identity against the 128 KiB control.
#
# One arm per gate value (the knob is read at import time, so a same-lifecycle
# flip is impossible); each arm is a fresh process on a private port with the
# PRODUCTION compile-cache root, so the graph and the numerics are unchanged.
#
# Usage: bash runs/s120-p1-rest/wp1_ar.sh            # all four values
#        bash runs/s120-p1-rest/wp1_ar.sh 64 128     # a subset
set -u
REPO=/home/lyh/z100-vllm
OUT=$REPO/runs/s120-p1-rest
LOG=$OUT/wp1_ar.log
PORT=8003
UNIT=z100-vllm-mtp2
KIB_LIST=("$@")
[ ${#KIB_LIST[@]} -eq 0 ] && KIB_LIST=(64 128 256 512)
mkdir -p "$OUT"
log() { echo "[wp1 $(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

export DTK_ROOT="${DTK_ROOT:-/mnt/game/host-runtime/dtk2604}"
set +u
# shellcheck disable=SC1091
. "$REPO/tools/dcu/env.sh" >/dev/null 2>&1
set -u
unset VLLM_CACHE_ROOT TRITON_CACHE_DIR

hard_stop() {
  sudo -n systemctl stop "$UNIT" 2>/dev/null || true
  for _ in $(seq 1 30); do
    pgrep -f 'VLLM[:]:Worker' >/dev/null || break
    sleep 2
  done
  pkill -9 -f 'VLLM[:]:Worker' 2>/dev/null || true
  pkill -9 -f 'entrypoints[.]cli' 2>/dev/null || true
  sleep 5
  if pgrep -f 'VLLM[:]:Worker' >/dev/null; then
    log "FATAL: workers survived the stop"; return 1
  fi
  ss -tlnH "sport = :${PORT}" 2>/dev/null | grep -q . && { log "FATAL: port $PORT busy"; return 1; }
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

launch_arm() {                       # $1 = MAX_KIB
  local kib=$1
  local rendered cmd
  rendered=$(PORT="$PORT" DEVICES=0,1,2,3 TP=4 MAX_SEQS=8 HOST=0.0.0.0 \
    PRINT_ONLY=1 VLLM_DCU_CUSTOM_AR_MAX_KIB="$kib" bash "$REPO/serve_deploy.sh" 2>/dev/null)
  cmd=$(printf '%s\n' "$rendered" | sed -n '/--- command ---/,$p' | tail -1)
  [ -n "$cmd" ] || { log "render failed"; return 1; }
  case "$cmd" in
    *num_speculative_tokens*3*) : ;;
    *) log "REFUSING: argv is not k=3"; return 2 ;;
  esac
  mapfile -t _ENVS < <(printf '%s\n' "$rendered" \
    | sed -n '/resolved env/,/command/p' | grep -E '^[A-Za-z_][A-Za-z0-9_]*=')
  for _e in "${_ENVS[@]}"; do export "$_e"; done
  export VLLM_DCU_CUSTOM_AR_MAX_KIB="$kib"
  export PYTHONPATH="$REPO:/mnt/game/triton-gfx906/install"
  export TRITON_CACHE_DIR=/mnt/game/host-serve/triton-cache
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
  export TOKENIZERS_PARALLELISM=false
  export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
  export HIP_VISIBLE_DEVICES="$DEVICES"
  export PYTHONUNBUFFERED=1
  export VLLM_DCU_REQUIRE_ARCH=0
  eval "CMD_ARR=($cmd)"
  [[ "${CMD_ARR[0]}" == "exec" ]] && CMD_ARR=("${CMD_ARR[@]:1}")
  log "kib=$kib cache=$VLLM_CACHE_ROOT -> launching (port $PORT)"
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

run_waves() {                        # $1 = kib
  local kib=$1
  "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
    --base "http://127.0.0.1:${PORT}" --conc 8 --prompt-tok 2048 --gen 512 \
    --reps 3 --seed0 7300 --out "$OUT/ar_kib${kib}_c8.json" >>"$LOG" 2>&1
  local rc=$?
  log "kib=$kib C=8 waves rc=$rc"
  "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
    --base "http://127.0.0.1:${PORT}" --conc 4 --prompt-tok 2048 --gen 512 \
    --reps 2 --seed0 7400 --out "$OUT/ar_kib${kib}_c4.json" >>"$LOG" 2>&1
  log "kib=$kib C=4 waves rc=$?"
}

for kib in "${KIB_LIST[@]}"; do
  log "=== arm MAX_KIB=$kib"
  hard_stop || exit 1
  launch_arm "$kib"
  if wait_health; then
    run_waves "$kib"
  else
    log "kib=$kib arm never became healthy -- record as a failed arm"
  fi
  stop_arm
  log "arm MAX_KIB=$kib done"
done
log "=== all arms done; summarise with wp1_ar_summary.py"
