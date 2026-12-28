#!/bin/bash
set -eu
flags=(-I. -O3 -march=x86-64-v3 -mtune=znver2 -std=c++17 -ffp-model=precise -ffp-contract=off -fno-math-errno -DTF1_MAX_ATTN_WIN=8192 -DNEIF2_SWA_WINS=8192,8192,8192,8192 -DNEIF2_SWA_YARN=1 -pthread)
clang++-18 "${flags[@]}" attention.cpp ../cmix-max-flex-1.2/src/tf1/opt/attn.cpp -o original
clang++-18 "${flags[@]}" attention.cpp src/tf1/opt/attn.cpp -o threaded
RAQ_THREADS=0 ./original >expected
for mode in 0 1 2 3; do
  RAQ_THREADS=$mode ./threaded >actual
  cmp expected actual
done
