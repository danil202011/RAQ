#!/bin/bash
set -eu
source <(head -3 build-pipe.sh)
objs=()
for f in ../cpu/pipeobj/*.o; do
 if [[ "$f" != */kda.cpp.o ]]; then objs+=("$f"); fi
done
clang++-18 "${flags[@]}" -Wl,--gc-sections device.cpp src/tf1/opt/kda.cpp src/sparse_mem.cpp "${objs[@]}" -o device
for f in commands done; do test -p "$f" || mkfifo "$f"; done
timeout 2400 ./device 32768
