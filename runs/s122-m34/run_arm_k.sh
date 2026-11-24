#!/usr/bin/env bash
# S122 WP1+WP3: one service arm per k, measured on the ADOPTED stack.
#
# Every arm is a cold start of the production launcher (serve_deploy.sh is the
# single source of truth; the S121 env set is already the default there), with
# only the k-dependent knobs overridden:
#
#   SPEC_SET                  num_speculative_tokens = k
#   COMPILATION_CONFIG        capture sizes such that AFTER vLLM rounds them up to
#                             a multiple of k+1 (adjust_cudagraph_sizes_for_spec_decode)
#                             the set still contains every verify row count:
#                               k=2 rounds [1,2,4,8,12,24] -> {3,6,12,24}
#                               k=3 rounds [1,2,4,8,16,32] -> {4,8,16,32}
#                               k=4 rounds [1,2,4,8,16,32,40] -> {5,10,20,35,40}
#                             A MISSING verify size is rounded UP (e.g. k=2 C=4
#                             would become 18), and 18 > SPLIT_MAX_M=16 silently
#                             demotes that batch to the tiled route.
#   PREFIX_RETENTION_INTERVAL scheduler block size for that k, computed by
#                             runs/s122-m34/k_block_sizes.py (k=2 1616,
#                             k=3 1632, k=4 1664) -- a stale value fails
#                             validation, it never silently passes.
#
# Measurements per arm, all on a private port:
#   step   probe_conc C=1,2,4,8 x2 reps (gen=512, ids face)  -> step / tok-flow
#   acc    accept_probe C=8 (ids, text) + C=4 (text) x2 reps  -> per-position p,
#          A, and the metric-side tokens/step
#
# Usage: bash runs/s122-m34/run_arm_k.sh k3
#        bash runs/s122-m34/run_arm_k.sh k4 --no-acc
set -u
REPO=/home/lyh/z100-vllm
OUT=$REPO/runs/s122-m34
LOG=$OUT/arms.log
PORT=8010
UNIT=z100-vllm-mtp2
PROBE=$REPO/runs/conc-tp4-20261122/probe_conc.py
ACCP=$REPO/runs/s122-m34/accept_probe.py
ARM=${1:?usage: run_arm_k.sh k3|k4 [--no-acc] [--tag LABEL]}
shift
TAG=${ARM}
DO_ACC=1
EXTRA_ENVS=()
_args=("$@")
for i in "${!_args[@]}"; do
  case "${_args[$i]}" in
    --no-acc) DO_ACC=0 ;;
    --tag) TAG="${_args[$((i+1))]}" ;;
    --env) EXTRA_ENVS+=("${_args[$((i+1))]}") ;;
  esac
done

case "$ARM" in
  k2) K=2; RET=1616; CAP='[1,2,4,8,12,24]' ;;
  # k2old: the FIRST k=2 capture set, kept so the C=4 regression it caused can be
  # reproduced (rounded set {3,6,9,18,24} has no 12 -> C=4 runs an 18-row graph,
  # which is outside SPLIT_MAX_M=16 and silently falls to the tiled route).
  k2old) K=2; RET=1616; CAP='[1,2,4,8,16,24,32]' ;;
  k3) K=3; RET=1632; CAP='[1,2,4,8,16,32]' ;;
  k4) K=4; RET=1664; CAP='[1,2,4,8,16,32,40]' ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac

log() { echo "[arm $(date +%H:%M:%S)] $TAG: $*" | tee -a "$LOG"; }

export DTK_ROOT="${DTK_ROOT:-/mnt/game/host-runtime/dtk2604}"
set +u; . "$REPO/tools/dcu/env.sh" >/dev/null 2>&1; set -u
unset VLLM_CACHE_ROOT TRITON_CACHE_DIR

# ---- make sure nothing else owns the cards --------------------------------
sudo -n systemctl stop "$UNIT" 2>/dev/null || true
for _ in $(seq 1 30); do pgrep -f 'VLLM[:]:Worker' >/dev/null || break; sleep 2; done
pkill -9 -f 'VLLM[:]:Worker' 2>/dev/null || true
pkill -9 -f 'entrypoints[.]cli' 2>/dev/null || true
sleep 6
pgrep -f 'VLLM[:]:Worker' >/dev/null && { log "FATAL: workers survived"; exit 1; }
ss -tlnp 2>/dev/null | grep -q ":${PORT} " && { log "FATAL: port $PORT bound"; exit 1; }

# ---- render the production command with this arm's overrides ---------------
export SPEC_SET="{\"method\":\"mtp\",\"num_speculative_tokens\":${K}}"
export COMPILATION_CONFIG="{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":${CAP}}"
export PREFIX_RETENTION_INTERVAL="$RET"
for _kv in "${EXTRA_ENVS[@]:-}"; do [ -n "$_kv" ] && export "$_kv"; done
rendered=$(PORT="$PORT" DEVICES=0,1,2,3 TP=4 MAX_SEQS=8 HOST=0.0.0.0 PRINT_ONLY=1 \
  bash "$REPO/serve_deploy.sh" 2>/dev/null)
cmd=$(printf '%s\n' "$rendered" | sed -n '/--- command ---/,$p' | tail -1)
[ -n "$cmd" ] || { log "render failed"; exit 1; }
case "$cmd" in *"num_speculative_tokens\\\":$K"*) : ;; *) log "spec k mismatch in render"; exit 2 ;; esac
mapfile -t _ENVS < <(printf '%s\n' "$rendered" \
  | sed -n '/resolved env/,/command/p' | grep -E '^[A-Za-z_][A-Za-z0-9_]*=')
for _e in "${_ENVS[@]}"; do export "$_e"; done
for _kv in "${EXTRA_ENVS[@]:-}"; do [ -n "$_kv" ] && export "$_kv"; done
export SPEC_SET="{\"method\":\"mtp\",\"num_speculative_tokens\":${K}}"
export COMPILATION_CONFIG="{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":${CAP}}"
export PREFIX_RETENTION_INTERVAL="$RET"
export PYTHONPATH="$REPO:/mnt/game/triton-gfx906/install"
export TRITON_CACHE_DIR=/mnt/game/host-serve/triton-cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export HIP_VISIBLE_DEVICES="$DEVICES" PYTHONUNBUFFERED=1 VLLM_DCU_REQUIRE_ARCH=0
eval "CMD_ARR=($cmd)"
[[ "${CMD_ARR[0]}" == "exec" ]] && CMD_ARR=("${CMD_ARR[@]:1}")

log "k=$K retention=$RET capture=$CAP extras=${EXTRA_ENVS[*]:-none} cache=$VLLM_CACHE_ROOT"
nohup "${CMD_ARR[@]}" >>"$OUT/arm_${TAG}.log" 2>&1 &
ARM_PID=$!

code=""
t0=$SECONDS
for _ in $(seq 1 150); do
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/health")
  [ "$code" = "200" ] && { log "health 200 after $((SECONDS - t0))s"; break; }
  sleep 5
done
if [ "$code" != "200" ]; then log "HEALTH TIMEOUT"; kill -9 "$ARM_PID"; exit 1; fi

{
  echo "### $TAG ($(date -Is)) k=$K retention=$RET capture=$CAP"
  grep -m1 "spec=" "$OUT/arm_${TAG}.log" || true
  grep -m1 "kv lcm block sizes" "$OUT/arm_${TAG}.log" || true
  grep -m1 "Setting attention block size" "$OUT/arm_${TAG}.log" || true
  grep -m1 "policy: FP " "$OUT/arm_${TAG}.log" || true
} | tee -a "$LOG"

# ---- step probes -----------------------------------------------------------
"$REPO/.venv/bin/python" "$PROBE" --base "http://127.0.0.1:${PORT}" \
  --conc 1 2 4 8 --prompt-tok 2048 --gen 512 --reps 2 --seed0 7300 \
  --out "$OUT/step_${TAG}.json" >>"$LOG" 2>&1
log "step sweep rc=$?"

# ---- acceptance ------------------------------------------------------------
if [ "$DO_ACC" = "1" ]; then
  "$REPO/.venv/bin/python" "$ACCP" --base "http://127.0.0.1:${PORT}" \
    --k "$K" --conc 8 --gen 256 --reps 2 --seed0 9200 \
    --out "$OUT/acc_${TAG}_c8_ids.json" >>"$LOG" 2>&1
  log "acc C=8 ids rc=$?"
  "$REPO/.venv/bin/python" "$ACCP" --base "http://127.0.0.1:${PORT}" \
    --k "$K" --conc 8 --gen 256 --reps 2 --seed0 9400 \
    --prompt-file "$OUT/prompts_long_ctx.txt" \
    --out "$OUT/acc_${TAG}_c8_text.json" >>"$LOG" 2>&1
  log "acc C=8 text rc=$?"
  "$REPO/.venv/bin/python" "$ACCP" --base "http://127.0.0.1:${PORT}" \
    --k "$K" --conc 4 --gen 256 --reps 2 --seed0 9600 \
    --prompt-file "$OUT/prompts_long_ctx.txt" \
    --out "$OUT/acc_${TAG}_c4_text.json" >>"$LOG" 2>&1
  log "acc C=4 text rc=$?"
  # S119's own text face, so the k arms can be compared against the historical
  # 2.688 anchor on identical prompts (same lifecycle, same face).
  "$REPO/.venv/bin/python" "$ACCP" --base "http://127.0.0.1:${PORT}" \
    --k "$K" --conc 8 --gen 256 --reps 2 --seed0 9800 \
    --prompt-file "$REPO/runs/s119-m0/prompts_text.txt" \
    --out "$OUT/acc_${TAG}_c8_s119text.json" >>"$LOG" 2>&1
  log "acc C=8 s119text rc=$?"
fi

kill "$ARM_PID" 2>/dev/null
for _ in $(seq 1 40); do pgrep -f 'VLLM[:]:Worker' >/dev/null || break; sleep 2; done
pkill -9 -f 'VLLM[:]:Worker' 2>/dev/null || true
pkill -9 -f 'entrypoints[.]cli' 2>/dev/null || true
sleep 3
log "done ($(pgrep -cf 'VLLM[:]:Worker' ) workers left)"
