#!/usr/bin/env bash
# S119 WP2: class-decomposition traces via BARE start/stop sessions.
#
# Three failure modes were ruled out on 2026-11-23 before this script worked:
#  1) production recipe + --profiler-config hangs before /health (workers spin
#     at 87-99% CPU after loading cached graphs; two attempts, wp2_prof_arm.log)
#     -> the profiler and the FULL_DECODE_ONLY capture path do not compose here;
#  2) autostop (`max_iterations=8`) wedges the running engine: workers log
#     "Torch profiling enabled", the shm queue stops draining and
#     /start_profile returns 500 after 120 s (wp2_trace_eager.log);
#  3) eager + fused custom all-reduce throws in the collectives
#     ("custom allreduce only supports float32/float16/bfloat16",
#     csrc/custom_all_reduce.hip:343).
# What works: EAGER=1 + CUSTOM_AR=0 + a bare /start_profile ... /stop_profile
# pair around a live decode window (200/200, traces land).
#
# These traces are a class *breakdown* only. Absolute step/total are not
# comparable to production (eager, no fused AR) and never enter T1 headline
# numbers (DESIGN §6.4 #6).
set -u
REPO=/home/lyh/z100-vllm; OUT=$REPO/runs/s119-m0; PROF_DIR=/mnt/game/s30c-prof
LOG=$OUT/wp2_trace.log

# Preflight: a stale instance on :8000 answers /health but has no profiler
# routes, which shows up as "405 Method Not Allowed" on /start_profile and
# silently attributes the wave to the wrong server (2026-11-23 incident).
if ss -ltn 2>/dev/null | grep -q ':8000 '; then
  echo "[trace] REFUSING: port 8000 already bound" | tee -a "$LOG"; exit 2
fi
if pgrep -f 'VLLM::Worker' >/dev/null; then
  echo "[trace] REFUSING: stale VLLM workers running" | tee -a "$LOG"; exit 2
fi
export TP=4 DEVICES=0,1,2,3 PORT=8000 HOST=0.0.0.0 MAX_SEQS=8 EAGER=1
export VLLM_DCU_CUSTOM_AR=0 VLLM_DCU_CUSTOM_AR_FUSION=0
export PROFILER_JSON="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${PROF_DIR}\",\"torch_profiler_with_stack\":false}"
export DTK_ROOT=/mnt/game/host-runtime/dtk2604
set +u; . "$REPO/tools/dcu/env.sh" >/dev/null 2>&1; set -u
unset VLLM_CACHE_ROOT
rendered=$(PORT="$PORT" DEVICES="$DEVICES" TP="$TP" MAX_SEQS="$MAX_SEQS" EAGER=1 \
  VLLM_DCU_CUSTOM_AR=0 VLLM_DCU_CUSTOM_AR_FUSION=0 PRINT_ONLY=1 bash "$REPO/serve_deploy.sh" 2>/dev/null)
mapfile -t _ENVS < <(printf '%s\n' "$rendered" | sed -n '/resolved env/,/command/p' | grep -E '^[A-Za-z_][A-Za-z0-9_]*=')
for _e in "${_ENVS[@]}"; do export "$_e"; done
cmd=$(printf '%s\n' "$rendered" | sed -n '/--- command ---/,$p' | tail -1)
eval "CMD_ARR=($cmd)"
echo "[trace] launching eager+noAR+profiler $(date -Is)" | tee -a "$LOG"
nohup "${CMD_ARR[@]}" --profiler-config="${PROFILER_JSON}" >>"$LOG" 2>&1 &
arm=$!
code=000
for i in $(seq 1 60); do
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health)
  [ "$code" = 200 ] && { echo "[trace] health 200 after $((i*10))s" | tee -a "$LOG"; break; }
  sleep 10
done
[ "$code" = 200 ] || { echo "[trace] HEALTH TIMEOUT" | tee -a "$LOG"; kill -9 $arm; exit 1; }

for c in 1 2 4 8; do
  tag="s119trace_m$((4*c))"
  echo "=== bareprof C=${c} tag=${tag} $(date -Is)" | tee -a "$LOG"
  timeout 900 "$REPO/.venv/bin/python" "$REPO/runs/s119-m0/wp2_bareprof.py" \
    --conc "$c" --prompt-tok 2048 --gen 512 --seed0 9100 \
    --tag "$tag" --window 8 --out "$OUT/trace_c${c}.json" >>"$LOG" 2>&1
  sleep 4
  ls -la "$PROF_DIR" | grep "$tag" | awk '{print $5, $9}' | tee -a "$LOG"
  code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health)
  echo "[trace] post-wave C=${c} health=$code" | tee -a "$LOG"
  [ "$code" = 200 ] || break
done
echo "[trace] stopping arm $(date -Is)" | tee -a "$LOG"
kill "$arm" 2>/dev/null; sleep 5
pkill -9 -f 'VLLM::Worker' 2>/dev/null
echo "[trace] done $(date -Is)" | tee -a "$LOG"
