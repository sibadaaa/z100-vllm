#!/usr/bin/env bash
# S119 WP1: direct-kernel microbench on the production arm (exclusive card).
#
# Runs the S117-era probes twice (rep1/rep2) under ONE production env snapshot
# so the resulting T1 legs are comparable with the S118 production shape:
#   STREAM_ROWS=4 / ROWS_HI=1 / MAX_M=16 / CPB_SHIFT=1 / SPLIT=1 / SPLIT_MAX_M=16
#
# The probes themselves are unchanged (S117/S117b artefacts); this wrapper only
# pins the env and records it next to the outputs, because a leg number without
# its routing env is exactly the "effective-policy drift" the fingerprint tool
# exists to prevent.  Two reps are separate process runs (DESIGN §2.2 "2 reps").
#
# Usage: bash runs/s119-m0/wp1_micro.sh
set -u
cd /home/lyh/z100-vllm
OUT=runs/s119-m0
SO=vllm/_rocm_C.abi3.so
DTK_ROOT="${DTK_ROOT:-/mnt/game/host-runtime/dtk2604}"

set +u
# shellcheck disable=SC1091
. tools/dcu/env.sh >/dev/null 2>&1
set -u

export VLLM_DCU_FP8_GEMV_STREAM=1
export VLLM_DCU_FP8_GEMV_STREAM_ROWS=4
export VLLM_DCU_FP8_GEMV_MAX_M=16
export VLLM_DCU_FP8_GEMV_ROWS_HI=1
export VLLM_DCU_FP8_GEMV_CPB_SHIFT=1
export VLLM_DCU_FP8_GEMV_SPLIT=1
export VLLM_DCU_FP8_GEMV_SPLIT_MAX_M=16
export VLLM_DCU_FP8_GEMV_WA=1
export VLLM_DCU_FP8_GEMV_M1=1

mkdir -p "${OUT}"
{
  echo "date=$(date -Is)"
  echo "so=$(readlink -f "${SO}")"
  echo "so_md5=$(md5sum "${SO}" | cut -d' ' -f1)"
  echo "env:"
  env | grep -E '^VLLM_DCU_' | sort | sed 's/^/  /'
} > "${OUT}/wp1_env.txt"
cat "${OUT}/wp1_env.txt"

for rep in 1 2; do
  # 1) tiled op / GEMV fast path, M = 1..40 (one call per shape).
  PYTHONPATH=. .venv/bin/python runs/s117-ms64/gemv_tp4_ms64_probe.py \
    --so "${SO}" --ms 1,2,4,8,16,24,32,40 --path tiled \
    --out "${OUT}/bw_tiled_prod_rep${rep}.json" \
    2>&1 | tee "${OUT}/bw_tiled_prod_rep${rep}.log"

  # 2) split route (python-side, so SPLIT=1 must be live in this tree).
  PYTHONPATH=. .venv/bin/python runs/s117b-split/split_g1.py \
    --so "${SO}" --ms 16 --out "${OUT}/split_m16_prod_rep${rep}.json" \
    2>&1 | tee "${OUT}/split_m16_prod_rep${rep}.log"

  # 3) rows geometry for the M<=8 fast path (ROWS_HI off so rows applies to
  #    every M, which is the geometry the S117 WP1 sweep measured).
  for rows in 4 8; do
    VLLM_DCU_FP8_GEMV_STREAM_ROWS="${rows}" \
    VLLM_DCU_FP8_GEMV_ROWS_HI=0 \
      PYTHONPATH=. .venv/bin/python runs/s117-ms64/msplit_probe.py \
        --so "${SO}" --ms 1,2,4,8 \
        --out "${OUT}/rows${rows}_m1_8_prod_rep${rep}.json" \
        2>&1 | tee "${OUT}/rows${rows}_m1_8_prod_rep${rep}.log"
  done
done

echo "WP1 done; outputs in ${OUT}/"
