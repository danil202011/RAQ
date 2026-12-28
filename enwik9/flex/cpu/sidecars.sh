#!/bin/bash
set -eu
source <(head -3 build-pipe.sh)
sed 's|../features.bin|../features-check.bin|;s|serial.bin|serial-check.bin|g' features.cpp > producers.cpp
clang++-18 "${flags[@]}" -Wl,--gc-sections producers.cpp src/preprocess/dictionary.cpp src/models/{ppmd,byte-model,match}.cpp src/contexts/context-hash.cpp -o ppm-test/producers
sed '/^    mixer(.*);/d' kernels.cpp > branches.cpp
sed '/^    semantic(.*);/d; /mixer(true);/d; /team.start();/d' kernels.cpp > mixbench.cpp
for name in branches mixbench; do
  clang++-18 "${flags[@]}" "$name.cpp" -o "$name"
done
