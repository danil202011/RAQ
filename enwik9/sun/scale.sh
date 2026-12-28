#!/usr/bin/env bash
set -eu
d=.experiments/scale16
mkdir -p "$d" .experiments/tmp
export TMPDIR="$PWD/.experiments/tmp"
dd if=.experiments/enwik9 of=.experiments/traces/30.raw bs=256K skip=120 count=1 status=none
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,nounits -l 1 > "$d/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
run_pair() {
    .venv/bin/python -u -m enwik9.sun.scale "$1" > "$d/$1.log" 2>&1 &
    a=$!
    .venv/bin/python -u -m enwik9.sun.scale "$2" > "$d/$2.log" 2>&1 &
    b=$!
    status=0
    wait "$a" || status=1
    wait "$b" || status=1
    tail -n 3 "$d/$1.log" "$d/$2.log"
    return "$status"
}
run_pair laminar innovation
run_pair baseline strong
run_pair baseline8 laminar8
