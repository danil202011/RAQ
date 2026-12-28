#!/bin/bash
set -eu
mkdir -p ppm-test
clang++-18 -O3 -march=x86-64-v3 -std=c++17 -ffp-model=precise -ffp-contract=off -fno-math-errno -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections features.cpp src/preprocess/dictionary.cpp src/models/{ppmd,byte-model,match}.cpp src/contexts/context-hash.cpp -o ppm-test/features
cd ppm-test
./features
