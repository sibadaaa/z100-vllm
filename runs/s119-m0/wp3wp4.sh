#!/usr/bin/env bash
# S119 WP3 (M=16 tiled face) + WP4 (cache-root same-lifecycle alternation).
#
# WP3 asks for the one cell S121 needs as its go/no-go input:
#   A(k=3, prompt in {random ids, text}, face=tiled, C=4 -> M=16)
# SPLIT lives only in serve_deploy.sh's ${VLLM_DCU_FP8_GEMV_SPLIT:-1}, so the
# tiled face is reached with `systemctl set-environment` (no drop-in edit) and
# MUST be unset afterwards; M=16 with SPLIT=1 is the split face (already
# measured in step_prod.json / amatrix_text_split.json).
#
# WP4 alternates g2 -> fresh -> g2 inside ONE lifecycle of restarts, three C=4
# reps per round, and applies the pre-registered rule:
#   |med(g2) - med(fresh)| < 2 * max(intra-round spread)  ->  no conclusion,
#   production root stays (S118 §5 precedent).
# The cache root is an `Environment=` in tp4-prod.conf, which systemd applies
# ON TOP of the manager environment, so it can only be changed in the file
# (+ daemon-reload).  g2 is restored at the end unconditionally.
set -u
REPO=/home/lyh/z100-vllm; OUT=$REPO/runs/s119-m0
DROPIN=/etc/systemd/system/z100-vllm-mtp2.service.d/tp4-prod.conf
UNIT=z100-vllm-mtp2
PROD_ROOT=/mnt/game/vllm-cache-g2
FRESH_ROOT=/mnt/game/vllm-cache-s119fresh
LOG=$OUT/wp3wp4.log

log() { echo "[wp3wp4] $*" | tee -a "$LOG"; }

wait_health() {
  local t0=$SECONDS
  for _ in $(seq 1 90); do
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health)
    if [ "$code" = "200" ]; then log "health 200 after $((SECONDS - t0))s"; return 0; fi
    sleep 5
  done
  log "HEALTH TIMEOUT"; return 1
}

probe() {  # $1=conc list  $2=out  $3..=extra args
  local conc=$1 out=$2; shift 2
  "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
    --conc $conc --prompt-tok 2048 --gen 512 --reps 2 --seed0 8100 \
    "$@" --out "$out" >>"$LOG" 2>&1
  log "wrote $out"
}

set_cache_root() {  # $1 = root
  # The drop-in is root-owned: the first version called plain `sed -i`, which
  # failed silently and left every round on g2 (seen in wp3wp4.log: the fresh
  # round announced root=g2).  sudo is required here.
  sudo sed -i "s#^Environment=VLLM_CACHE_ROOT=.*#Environment=VLLM_CACHE_ROOT=$1#" "$DROPIN"
  grep '^Environment=VLLM_CACHE_ROOT=' "$DROPIN" | tee -a "$LOG"
  sudo systemctl daemon-reload
}

log "=== start $(date -Is)"
sudo systemctl stop "$UNIT" 2>/dev/null

# ── WP3: M=16 tiled face (SPLIT=0) ─────────────────────────────────────────
sudo systemctl set-environment VLLM_DCU_FP8_GEMV_SPLIT=0
log "SPLIT=0 set; starting"
sudo systemctl start "$UNIT"
wait_health || exit 1
grep -m1 'policy: FP ' <(journalctl -u "$UNIT" --since '-15 min' --no-pager) | tee -a "$LOG"
probe "4" "$OUT/m16_tiled_ids.json"
probe "4" "$OUT/m16_tiled_text.json" --prompt-file runs/s119-m0/prompts_text.txt
sudo systemctl stop "$UNIT"
sudo systemctl unset-environment VLLM_DCU_FP8_GEMV_SPLIT
log "SPLIT unset; residual: $(systemctl show-environment | grep -c SPLIT)"

# ── WP4: g2 -> fresh -> g2 in one lifecycle ────────────────────────────────
for round in g2a fresh g2b; do
  case "$round" in
    fresh) set_cache_root "$FRESH_ROOT" ;;
    *)     set_cache_root "$PROD_ROOT" ;;
  esac
  log "=== WP4 round=$round root=$(grep -oP 'VLLM_CACHE_ROOT=\K.*' <<<"$(grep '^Environment=VLLM_CACHE_ROOT=' "$DROPIN")")"
  t0=$(date +%s)
  sudo systemctl start "$UNIT"
  wait_health || { log "round $round failed"; break; }
  log "cold start $(( $(date +%s) - t0 ))s"
  probe "4" "$OUT/root_${round}.json"
  sudo systemctl stop "$UNIT"
done

# ── restore production state ───────────────────────────────────────────────
set_cache_root "$PROD_ROOT"
sudo systemctl start "$UNIT"
wait_health || log "FINAL RESTORE HEALTH FAILED"
log "=== done $(date -Is)"
