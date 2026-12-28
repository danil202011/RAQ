#!/bin/bash
set -eu
flags=(-O3 -march=x86-64-v3 -mtune=znver2 -std=c++17 -ffp-model=precise -ffp-contract=off -fno-math-errno -DTF1_MAX_ATTN_WIN=8192 -DNEIF2_SWA_WINS=8192,8192,8192,8192 -DNEIF2_SWA_YARN=1 -pthread -ffunction-sections -fdata-sections -DNDEBUG)
mkdir -p pipeobj
if [ "${1:-}" = deps ]; then
 for f in src/tf1/{weights_io,weights_io_compressed,kernels,model,opt/{arena_build,attn,glue,kda,qmat_dense,qmat_sparse}}.cpp; do
   clang++-18 "${flags[@]}" -c "$f" -o "pipeobj/$(basename "$f").o" &
   if [ "$(jobs -rp | wc -l)" -ge 4 ]; then wait -n; fi
 done
 wait
elif [ "${1:-}" = stock ]; then
 objs=(pipeobj/*.o)
 clean=()
 for obj in "${objs[@]}"; do if [[ "$obj" != pipeobj/attn.cpp.o ]]; then clean+=("$obj"); fi; done
 clang++-18 "${flags[@]}" -DSTOCK -Wl,--gc-sections pipe.cpp src/sparse_mem.cpp ../cmix-max-flex-1.2/src/tf1/opt/attn.cpp "${clean[@]}" -o stockpipe
else
 sed -e "s/void step(uint8_t token, float\* probs_out) {/void step(uint8_t token, float* probs_out, int first=0) {/" -e "s/^    zb_embed(\*this);/    if (!first) zb_embed(*this);/" -e "s/zb_layers(this, 1, false, 0, NL, t)/zb_layers(this, 1, false, first, NL, t)/" src/tf1/opt/model_opt.cpp >src/tf1/opt/pipe_model.inc
 clang++-18 "${flags[@]}" -Wl,--gc-sections pipe.cpp src/sparse_mem.cpp pipeobj/*.o -o pipeline
fi
