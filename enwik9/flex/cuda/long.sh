#!/bin/bash
set -eu
source <(head -3 build-pipe.sh)
sed -e 's/inline unsigned mask=0;/inline unsigned mask=0; inline double gpu_seconds=0;/' -e '/bridge::request(bridge::ATTN/i\ timespec t0,t1;clock_gettime(CLOCK_MONOTONIC,\&t0);' -e '/bridge::request(bridge::ATTN/a\ clock_gettime(CLOCK_MONOTONIC,\&t1);bridge::gpu_seconds+=t1.tv_sec-t0.tv_sec+(t1.tv_nsec-t0.tv_nsec)*1e-9;' channel.h > long-channel.h
sed 's/"channel.h"/"long-channel.h"/' device.cpp > long-device.cpp
sed 's/"device.cpp"/"long-device.cpp"/' long.cpp > long-test.cpp
clang++-18 "${flags[@]}" -Wl,--gc-sections long-test.cpp src/sparse_mem.cpp ../cpu/pipeobj/*.o -o five
for f in long.commands long.done; do test -p "$f" || mkfifo "$f"; done
timeout 3600 ./five
