#!/usr/bin/env bash
# S119 WP2: profiler arm — production argv + --profiler-config appended.
#
# Why a manual arm instead of the systemd unit: launch_mtp2.sh renders its argv
# from env and does not forward "$@", and the unit needs /start_profile to
# exist, which only happens when the server was started with
# --profiler-config.  So this wrapper renders the *production* argv through
# serve_deploy.sh (PRINT_ONLY) and appends the one extra flag (.s111f WP-C
# pattern).  The systemd unit must be stopped first: same port, same cards.
#
# One instance per wave because the profiler autostop wedges the engine
# (trace_c8 precedent, DEPLOY.md bans POST /stop_profile during graph replay).
#
# Env-order traps (S119 deviations):
#  1) render through serve_deploy.sh, NOT launch_mtp2.sh: SPEC_SET (k=3) and
#     COMPILATION_CONFIG are set there; launch_mtp2.sh alone falls back to k=2.
#  2) tools/dcu/env.sh writes its own VLLM_CACHE_ROOT and DTK_ROOT default
#     /opt/dtk lacks libhipblas.so.2 -> source it first with dtk2604, then
#     export the production root on top.
set -u
REPO=/home/lyh/z100-vllm
OUT=$REPO/runs/s119-m0
PROF_DIR=/mnt/game/s30c-prof
LOG=$OUT/wp2_prof_arm.log
mkdir -p "$PROF_DIR"

export TP=4 DEVICES=0,1,2,3 PORT=8000 HOST=0.0.0.0 MAX_SEQS=8
export PROFILER_JSON="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${PROF_DIR}\",\"torch_profiler_with_stack\":false}"

# 1) DTK runtime first (env.sh overwrites VLLM_CACHE_ROOT/TRITON_CACHE_DIR)
export DTK_ROOT=/mnt/game/host-runtime/dtk2604
set +u
. "$REPO/tools/dcu/env.sh" >/dev/null 2>&1
set -u

# 2) production knobs (k=3, capture 6, cache root g2, SPLIT/ROWS_HI=1) by the
#    authority file itself; this also renders the exact argv to be launched.
unset VLLM_CACHE_ROOT
rendered=$(PORT="$PORT" DEVICES="$DEVICES" TP="$TP" MAX_SEQS="$MAX_SEQS" \
  PRINT_ONLY=1 bash "$REPO/serve_deploy.sh" 2>/dev/null)

cmd=$(printf '%s\n' "$rendered" | sed -n '/--- command ---/,$p' | tail -1)
[ -n "$cmd" ] || { echo "render failed" >&2; exit 1; }
case "$cmd" in
  *'"num_speculative_tokens\\":3'*|*'num_speculative_tokens'*3*) : ;;
  *) echo "REFUSING: rendered argv is not k=3" >&2; echo "$cmd" | cut -c1-400; exit 2 ;;
esac
# 3) export the resolved knob values so the launched process sees them (the
#    rendered argv is only the CLI half; VLLM_* knobs live in the env half).
mapfile -t _ENVS < <(printf '%s\n' "$rendered" \
  | sed -n '/resolved env/,/command/p' | grep -E '^[A-Za-z_][A-Za-z0-9_]*=')
for _e in "${_ENVS[@]}"; do export "$_e"; done
echo "[wp2-arm] exported ${#_ENVS[@]} knobs; effective SPLIT=$(readlink -f "$REPO/vllm/_rocm_C.abi3.so")" | tee -a "$LOG"

eval "CMD_ARR=($cmd)"
[[ "${CMD_ARR[0]}" == "exec" ]] && CMD_ARR=("${CMD_ARR[@]:1}")

echo "[wp2-arm] $(date -Is) profiler=${PROFILER_JSON}" | tee -a "$LOG"
echo "[wp2-arm] k=3 argv OK; cache root for the arm: $(grep -o 'VLLM_CACHE_ROOT=[^ ]*' <<<"$rendered" | head -1)" | tee -a "$LOG"

wait_health() {
  for i in $(seq 1 60); do
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health)
    if [ "$code" = "200" ]; then echo "[wp2-arm] health 200 after $((i*10))s" | tee -a "$LOG"; return 0; fi
    sleep 10
  done
  echo "[wp2-arm] HEALTH TIMEOUT" | tee -a "$LOG"; return 1
}

stop_arm() {
  kill "$1" 2>/dev/null
  for _ in $(seq 1 40); do pgrep -f 'VLLM::Worker' >/dev/null || break; sleep 2; done
  pkill -f 'VLLM::Worker' 2>/dev/null
  sleep 5
}

for c in 1 2 4; do
  tag="s119m$((4*c))"
  echo "[wp2-arm] launching C=${c} $(date -Is)" | tee -a "$LOG"
  nohup "${CMD_ARR[@]}" --profiler-config="${PROFILER_JSON}" >>"$LOG" 2>&1 &
  arm_pid=$!
  wait_health || { stop_arm "$arm_pid"; exit 1; }
  echo "=== wave C=${c} tag=${tag} $(date -Is)" | tee -a "$LOG"
  "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
    --conc "$c" --prompt-tok 2048 --gen 96 --seed0 9100 \
    --profile-tag "$tag" --prof-steps 8 \
    --out "$OUT/prof_arm_c${c}.json" >>"$LOG" 2>&1
  sleep 5
  ls -la "$PROF_DIR" | grep "$tag" | awk '{print $5, $9}' | tee -a "$LOG"
  stop_arm "$arm_pid"
done
echo "[wp2-arm] done $(date -Is)" | tee -a "$LOG"
