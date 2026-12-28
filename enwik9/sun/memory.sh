#!/usr/bin/env bash
set -eu
mode=memory
if [[ ${CONTINUOUS:-0} == 1 ]]; then mode=continuous; fi
d=.experiments/cut100/curve/$mode
mkdir -p "$d"
export TMPDIR="$PWD/.experiments/tmp"
pids=()
for seed in 1 2; do
    .venv/bin/python -u -m enwik9.sun.memory "$seed" > "$d/seed-$seed.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [ "$status" != 0 ]; then tail "$d"/*.log; exit 1; fi
.venv/bin/python -u -m enwik9.sun.memory
