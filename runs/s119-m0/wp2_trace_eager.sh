#!/usr/bin/env bash
# S119 WP2: class-decomposition traces on an EAGER arm (no custom AR).
#
# Why not the production arm: appending --profiler-config to the
# FULL_DECODE_ONLY production recipe hangs before /health — the four workers
# spin at 87-99% CPU for 8+ minutes after loading the cached graphs and the API
# server never gets shared-memory blocks (two reproducible attempts, logs in
# wp2_prof_arm.log; S104 recorded the same "warmup capture faulting").
#
# Why no custom AR: in eager mode the fused all-reduce kernel throws
# ("custom allreduce only supports float32, float16 and bfloat16",
# csrc/custom_all_reduce.hip:343) and kills the wave.  With CUSTOM_AR=0 the
# collectives fall back to NCCL, so the *class split* (gemm/gemv/attn/gdn/
# memcpy/comm) is still attributed while the absolute step is not comparable.
# These traces therefore NEVER feed headline numbers (DESIGN §6.4 #6).
set -u
REPO=/home/lyh/z100-vllm; OUT=$REPO/runs/s119-m0; PROF_DIR=/mnt/game/s30c-prof
LOG=$OUT/wp2_trace_eager.log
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
  tag="s119eager_m$((4*c))"
  echo "=== eager wave C=${c} tag=${tag} $(date -Is)" | tee -a "$LOG"
  timeout 900 "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
    --conc "$c" --prompt-tok 2048 --gen 96 --seed0 9100 \
    --profile-tag "$tag" --prof-steps 8 \
    --out "$OUT/prof_eager_c${c}.json" >>"$LOG" 2>&1
  sleep 6
  ls -la "$PROF_DIR" | grep "$tag" | awk '{print $5, $9}' | tee -a "$LOG"
  code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health)
  echo "[trace] post-wave C=${c} health=$code" | tee -a "$LOG"
  [ "$code" = 200 ] || break
done
echo "[trace] stopping arm $(date -Is)" | tee -a "$LOG"
kill "$arm" 2>/dev/null; sleep 5
pkill -9 -f 'VLLM::Worker' 2>/dev/null
echo "[trace] done $(date -Is)" | tee -a "$LOG"
