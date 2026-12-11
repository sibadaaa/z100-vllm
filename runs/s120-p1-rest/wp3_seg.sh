#!/usr/bin/env bash
# S120 WP3 falsification test (zero code): the analytical model says the verify
# 3D kernel pays per KV token scanned per CTA.  VLLM_GFX906_ATTN_DECODE_SEGMENTS
# pins the split-KV segment count, which changes tokens/CTA and grid at a fixed
# query shape -- exactly the knob the model assumes.
set -u
REPO=/home/lyh/z100-vllm; OUT=$REPO/runs/s120-p1-rest; PORT=8003
export DTK_ROOT=/mnt/game/host-runtime/dtk2604
set +u; . "$REPO/tools/dcu/env.sh" >/dev/null 2>&1; set -u
unset VLLM_CACHE_ROOT TRITON_CACHE_DIR
for seg in "$@"; do
  sudo -n systemctl stop z100-vllm-mtp2 2>/dev/null || true
  pkill -9 -f 'VLLM[:]:Worker' 2>/dev/null || true
  pkill -9 -f 'entrypoints[.]cli' 2>/dev/null || true
  sleep 8
  rendered=$(PORT=$PORT DEVICES=0,1,2,3 TP=4 MAX_SEQS=8 HOST=0.0.0.0 PRINT_ONLY=1 \
    VLLM_DCU_CUSTOM_AR_MAX_KIB=512 VLLM_GFX906_ATTN_DECODE_SEGMENTS=$seg \
    bash "$REPO/serve_deploy.sh" 2>/dev/null)
  cmd=$(printf '%s\n' "$rendered" | sed -n '/--- command ---/,$p' | tail -1)
  mapfile -t _ENVS < <(printf '%s\n' "$rendered" | sed -n '/resolved env/,/command/p' | grep -E '^[A-Za-z_][A-Za-z0-9_]*=')
  for _e in "${_ENVS[@]}"; do export "$_e"; done
  export VLLM_DCU_CUSTOM_AR_MAX_KIB=512 VLLM_GFX906_ATTN_DECODE_SEGMENTS=$seg
  export PYTHONPATH="$REPO:/mnt/game/triton-gfx906/install"
  export TRITON_CACHE_DIR=/mnt/game/host-serve/triton-cache
  export VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
  export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
  export HIP_VISIBLE_DEVICES="$DEVICES" PYTHONUNBUFFERED=1 VLLM_DCU_REQUIRE_ARCH=0
  eval "CMD_ARR=($cmd)"; [[ "${CMD_ARR[0]}" == "exec" ]] && CMD_ARR=("${CMD_ARR[@]:1}")
  echo "[wp3 s=$seg] launching"
  nohup "${CMD_ARR[@]}" >>"$OUT/wp3_seg.log" 2>&1 &
  ARM=$!
  for i in $(seq 1 100); do
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")
    [ "$code" = "200" ] && { echo "[wp3 s=$seg] health 200 after $((i*5))s"; break; }
    sleep 5
  done
  "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
    --base "http://127.0.0.1:${PORT}" --conc 8 --prompt-tok 2048 --gen 512 \
    --reps 2 --seed0 7300 --out "$OUT/seg${seg}_c8.json" >>"$OUT/wp3_seg.log" 2>&1
  echo "[wp3 s=$seg] waves done"
  kill $ARM 2>/dev/null
  for _ in $(seq 1 40); do pgrep -f 'VLLM[:]:Worker' >/dev/null || break; sleep 2; done
  pkill -9 -f 'VLLM[:]:Worker' 2>/dev/null; pkill -9 -f 'entrypoints[.]cli' 2>/dev/null
done
echo "[wp3] done"
