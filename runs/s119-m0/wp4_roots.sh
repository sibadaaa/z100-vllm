#!/usr/bin/env bash
# S119 WP4 (standalone): cache-root same-lifecycle alternation g2 -> fresh -> g2.
#
# WP3 already ran inside the same window; this script only redoes WP4 with the
# root switch fixed (the drop-in is root-owned, so `sudo sed -i`; the first
# attempt left every round on g2 and is recorded in wp3wp4.log as a deviation).
#
# Rule (pre-registered, BUILD-PLAN WP4): |med(g2) - med(fresh)| < 2 x max
# intra-round spread -> NO CONCLUSION, production root stays.
set -u
REPO=/home/lyh/z100-vllm; OUT=$REPO/runs/s119-m0
DROPIN=/etc/systemd/system/z100-vllm-mtp2.service.d/tp4-prod.conf
UNIT=z100-vllm-mtp2
PROD_ROOT=/mnt/game/vllm-cache-g2
FRESH_ROOT=/mnt/game/vllm-cache-s119fresh
LOG=$OUT/wp4_roots.log
log() { echo "[wp4] $*" | tee -a "$LOG"; }

wait_health() {
  local t0=$SECONDS
  for _ in $(seq 1 90); do
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health)
    if [ "$code" = "200" ]; then log "health 200 after $((SECONDS - t0))s"; return 0; fi
    sleep 5
  done
  log "HEALTH TIMEOUT"; return 1
}

set_root() {
  sudo sed -i "s#^Environment=VLLM_CACHE_ROOT=.*#Environment=VLLM_CACHE_ROOT=$1#" "$DROPIN"
  log "root -> $1 ($(grep -oP 'VLLM_CACHE_ROOT=\K.*' "$DROPIN"))"
  sudo systemctl daemon-reload
}

log "=== start $(date -Is)"
sudo systemctl stop "$UNIT" 2>/dev/null
mkdir -p "$FRESH_ROOT"

for round in g2a fresh g2b; do
  case "$round" in fresh) set_root "$FRESH_ROOT" ;; *) set_root "$PROD_ROOT" ;; esac
  t0=$(date +%s)
  sudo systemctl start "$UNIT"
  wait_health || { log "round $round failed to start"; break; }
  log "cold start $(( $(date +%s) - t0 ))s"
  "$REPO/.venv/bin/python" "$REPO/runs/conc-tp4-20261122/probe_conc.py" \
    --conc 4 --prompt-tok 2048 --gen 512 --reps 3 --seed0 8100 \
    --out "$OUT/root_${round}.json" >>"$LOG" 2>&1
  log "wrote root_${round}.json"
  sudo systemctl stop "$UNIT"
done

set_root "$PROD_ROOT"
sudo systemctl start "$UNIT"
wait_health || log "FINAL RESTORE HEALTH FAILED"
log "=== done $(date -Is)"
