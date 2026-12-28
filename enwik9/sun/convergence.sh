#!/usr/bin/env bash
set -eu
d=.experiments/cut100/curve
mkdir -p "$d"
export TMPDIR="$PWD/.experiments/tmp"
.venv/bin/python -u -m enwik9.sun.convergence baseline > "$d/baseline.log" 2>&1 &
a=$!
.venv/bin/python -u -m enwik9.sun.convergence laminar > "$d/laminar.log" 2>&1 &
b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
if [ "$status" != 0 ]; then tail -n 12 "$d"/*.log; exit 1; fi
.venv/bin/python - <<'PY'
import json
from pathlib import Path
p=Path('.experiments/cut100/curve')
a,b=[json.loads((p/k/'curve.json').read_text()) for k in ['baseline','laminar']]
for k,x in a.items():
    y=b[k]
    print(k, [round(v-u,5) for u,v in zip(x['validation_bpb'],y['validation_bpb'])],x.get('payload'),y.get('payload'),x.get('test_bpb'),y.get('test_bpb'))
print('Original match', a['1500']['original_match'], b['1500']['original_match'])
PY
