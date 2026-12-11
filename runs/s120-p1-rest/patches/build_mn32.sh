#!/usr/bin/env bash
# S120 WP2 build: relink _rocm_C with an M=16 slot added to the fp16 lm_head
# streaming GEMV (fp16_gemv_stream_mn), recompiling only fp8_emu_gemm.hip.
#
# Same recipe as .s117/build_wp1.sh (BUILD.md §3.4): the untouched TUs are the
# S115 WP-C objects the production .so already links, torch_bindings.cpp is
# reused as an object (its source is unchanged by this WP), and only the one
# translation unit that holds the knob is rebuilt from source.
#
#   bash .s120/build_mn32.sh            # -> .s120/arms/build_mn32
set -euo pipefail
MAIN=/home/lyh/z100-vllm
SRC=$(readlink -m "${SRC:-$MAIN}")
HIP_SRC=$(readlink -m "${HIP_SRC:-$MAIN/.s120/fp8_emu_gemm_mn32.hip}")
OUT=$(readlink -m "${OUT:-$MAIN/.s120/arms/build_mn32}")
REUSE=${REUSE:-$MAIN/.s115/arms/build_c_acc}
S56=$MAIN/.s56/rocm_c_rebuild
B=/mnt/game/port/build-sync/temp
DTK=/mnt/game/host-runtime/dtk2604
TORCH=$MAIN/.venv/lib/python3.10/site-packages/torch
mkdir -p "$OUT"
get() { grep -m1 "^  $1 = " "$S56/stmt.txt" | sed "s/^  $1 = //"; }
rebase() {
  printf '%s' "$1" | sed 's/\\//g; s/"//g' \
    | sed "s|/usr/local/lib/python3.10/dist-packages/torch|$TORCH|g" \
    | sed "s|/opt/dtk-26.04-DCC2602-0317|$DTK|g" \
    | sed "s|/opt/dtk/hip/lib/libgalaxyhip.so.5.2.26105.2065-3f2faa34|$DTK/hip/lib/libgalaxyhip.so.5|g" \
    | sed "s|/opt/dtk/|$DTK/|g" \
    | sed "s|/src/csrc/dtk_rocprim_compat.h|$MAIN/csrc/dtk_rocprim_compat.h|g"
}
DEFINES=$(get DEFINES | sed 's/GOOGLE_GLOG_DLL_DECL=""/GOOGLE_GLOG_DLL_DECL=/g')
FLAGS=$(rebase "$(get FLAGS)")
INCLUDES=$(rebase "$(get INCLUDES)" | sed "s|-I/mnt/game/port/build-sync/temp/csrc|-I$SRC/csrc -I/mnt/game/port/build-sync/temp/csrc|")
INCLUDES="$INCLUDES -isystem $S56/sysroot/usr/include"
LINK_FLAGS=$(rebase "$(get LINK_FLAGS)")
LINK_LIBRARIES=$(rebase "$(get LINK_LIBRARIES)" \
  | sed 's|/usr/lib/x86_64-linux-gnu/libglog.so.0.4.0||' \
  | sed 's|/usr/lib/x86_64-linux-gnu/libgflags.so.2.2.2||' \
  | sed 's|/usr/lib/x86_64-linux-gnu/libunwind.so$|/usr/lib/x86_64-linux-gnu/libunwind.so.8|' \
  | sed 's|/usr/lib/x86_64-linux-gnu/librt.so$|/usr/lib/x86_64-linux-gnu/librt.so.1|')
LINK_PATH=$(rebase "$(get LINK_PATH)")
export CPLUS_INCLUDE_PATH="/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11:${CPLUS_INCLUDE_PATH:-}"
export LIBRARY_PATH="/usr/lib/gcc/x86_64-linux-gnu/11:${LIBRARY_PATH:-}"
cd "$B"
echo "[s120] hip_src=$HIP_SRC out=$OUT reuse=$REUSE"
echo "[s120] compile fp8_emu_gemm (M=16 lm_head slot)"
# Same header swap as the S117 recipe: the twin `.hip` source still includes the
# CUDA-flavoured dequant header, which pulls in cuda_runtime_api.h.
sed 's|#include "rocm/fp8_dequant.cuh"|#include "rocm/fp8_dequant_hip.cuh"|' \
  "$HIP_SRC" > "$OUT/fp8_emu_gemm.relink.hip"
$DTK/llvm/bin/clang++ $DEFINES $INCLUDES $FLAGS \
  -o "$OUT/fp8_emu.hip.o" -x hip -c "$OUT/fp8_emu_gemm.relink.hip"
for o in w8a8_sdot4.hip.o torch_bindings.cpp.o attnd_inner.hip.o \
         attn_inner_variant.hip.o sdot4_pc.hip.o; do
  cp "$REUSE/$o" "$OUT/$o"
done
echo "[s120] link"
$DTK/hip/bin/hipcc_cmake_linker_helper $DTK/llvm/bin $LINK_FLAGS \
  "$OUT/w8a8_sdot4.hip.o" "$OUT/fp8_emu.hip.o" \
  "$B/CMakeFiles/_rocm_C.dir/csrc/rocm/bf16_emu_gemv.hip.o" \
  "$B/CMakeFiles/_rocm_C.dir/csrc/rocm/attention.hip.o" \
  "$OUT/torch_bindings.cpp.o" "$OUT/attnd_inner.hip.o" \
  "$OUT/attn_inner_variant.hip.o" "$OUT/sdot4_pc.hip.o" \
  -o "$OUT/_rocm_C.abi3.so" $LINK_PATH $LINK_LIBRARIES -shared
for sym in set_gemv_arm fp8_emu_gemm_block_w8a16 int8_pc fp16_gemv_stream_mn; do
  n=$(strings "$OUT/_rocm_C.abi3.so" | grep -c "$sym" || true)
  echo "[s120] symbol $sym=$n"
done
md5sum "$OUT/_rocm_C.abi3.so"
