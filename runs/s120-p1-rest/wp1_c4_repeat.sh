#!/usr/bin/env bash
# S120 WP1: C=4 noise floor at the *changed* path (verify M=16, 160 KiB).
# C=1/C=2 never cross the 128 KiB gate (M=4/M=8 -> 40/80 KiB), so their
# bit-identity is vacuous for a MAX_KIB change; C=4 is the lowest concurrency
# whose payload actually moves.  Run the 512 arm twice with identical seeds.
set -u
REPO=/home/lyh/z100-vllm; OUT=$REPO/runs/s120-p1-rest; PORT=8003
export DTK_ROOT=/mnt/game/host-runtime/dtk2604
set +u; . "$REPO/tools/dcu/env.sh" >/dev/null 2>&1; set -u
unset VLLM_CACHE_ROOT TRITON_CACHE_DIR
sudo -n systemctl stop z100-vllm-mtp2 2>/dev/null || true
pkill -9 -f 'VLLM[:]:Worker' 2>/dev/null || true
pkill -9 -f 'entrypoints[.]cli' 2>/dev/null || true
sleep 8
rendered=$(PORT=$PORT DEVICES=0,1,2,3 TP=4 MAX_SEQS=8 HOST=0.0.0.0 PRINT_ONLY=1 \
  VLLM_DCU_CUSTOM_AR_MAX_KIB=512 bash "$REPO/serve_deploy.sh" 2>/dev/null)
cmd=$(printf '%s\n' "$rendered" | sed -n '/--- command ---/,$p' | tail -1)
mapfile -t _ENVS < <(printf '%s\n' "$rendered" | sed -n '/resolved env/,/command/p' | grep -E '^[A-Za-z_][A-Za-z0-9_]*=')
for _e in "${_ENVS[@]}"; do export "$_e"; done
export VLLM_DCU_CUSTOM_AR_MAX_KIB=512
export PYTHONPATH="$REPO:/mnt/game/triton-gfx906/install"
export TRITON_CACHE_DIR=/mnt/game/host-serve/triton-cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export HIP_VISIBLE_DEVICES="$DEVICES" PYTHONUNBUFFERED=1 VLLM_DCU_REQUIRE_ARCH=0
eval "CMD_ARR=($cmd)"; [[ "${CMD_ARR[0]}" == "exec" ]] && CMD_ARR=("${CMD_ARR[@]:1}")
nohup "${CMD_ARR[@]}" >>"$OUT/wp1_gate.log" 2>&1 &
ARM=$!
for i in $(seq 1 100); do
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")
  [ "$code" = "200" ] && { echo "[c4r] health 200 after $((i*5))s"; break; }
  sleep 5
done
for rep in a b; do
  "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
    --base "http://127.0.0.1:${PORT}" --conc 4 --prompt-tok 2048 --gen 512 \
    --reps 2 --seed0 7300 --out "$OUT/c4rep_kib512_$rep.json" >>"$OUT/wp1_gate.log" 2>&1
  echo "[c4r] rep $rep done"
done
kill $ARM 2>/dev/null
for _ in $(seq 1 40); do pgrep -f 'VLLM[:]:Worker' >/dev/null || break; sleep 2; done
pkill -9 -f 'VLLM[:]:Worker' 2>/dev/null; pkill -9 -f 'entrypoints[.]cli' 2>/dev/null
echo "[c4r] done"
