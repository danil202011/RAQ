#!/bin/bash
set -eu
source <(head -3 build-pipe.sh)
clang++-18 "${flags[@]}" -Wl,--gc-sections hybrid.cpp src/sparse_mem.cpp pipeobj/*.o -o hybrid
for pipe in commands done; do
  if ! test -p "$pipe"; then mkfifo "$pipe"; fi
done
timeout 2400 ./hybrid 32768
