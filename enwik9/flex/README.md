# RAQ replay against cmix-max-flex 1.2

This experiment uses the [official release](https://storage.googleapis.com/hutter-prize-max/f292523a74b644557345de76/index.html)
listed as cmix-neif-flex on the [Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html).
The source tarball SHA-256 is
`112f2c6f4aabcae43dd5d3fb5fc892c6fa37873d4ff0a3d34f9dc2300cb49521`.
Keep the upstream GPL-3.0-only source, attribution, and notices with any distributed builds.
The local source tree, binaries and data are under the ignored .experiments/flex directory.

## Method

The instrumented encoder takes raw enwik9 through Flex's dictionary, article
reorder, transforms and native prediction. Self-extraction and final executable
packaging are bypassed. Its hints, article order and weights come directly
from the release. Each 65536-byte trace holds the actual 32-bit probabilities
after the bit head, floor and semantic correction. Zero denotes a forced
bit. The replay compares stock arithmetic output against the published
archive payload beginning after the 209331-byte stub, 3253057-byte weights
and five-byte header. Every block must match before the checkpoint advances.

The trial uses the same native probabilities. The first 4096 bytes warm up
the memory. The two transferred search networks query a prior-only suffix
index populated from the Flex stream. The index initially doubles in size,
then refreshes every 4 MiB using up to 8 MiB of prior context. The recent
lookup uses the preceding shard plus observations within the current shard.
The calibration network takes Flex logits, retrieved predictions, support
and bit depth. Because the old mixer was trained against another predictor,
a causal posterior chooses among native, 2.5% and 10% logit blends, and
the calibrated forecast. Posterior state depends on depth and confidence.
No future bits enter a prediction. Model training used the benchmark corpus
in the earlier pipeline, so this is not an independent training holdout.

The trial files are open arithmetic segments except at final termination.
Replay verifies inversion using the recorded predictions and forced bits.
These files are not a standalone executable archive. The transfer ZIP is
charged separately. It contains two state dictionaries, the gate, and the
256-byte mapping. The old 100M corpus dictionary is not transferred.
A full score would also require a compatible decoder, packaging, and exact
restoration of raw XML. Native prediction is sequential CPU work. CUDA
runs only during replay. Full native trace files take 16033054656 bytes.

## Reproduction on a fresh checkout

From the repository root, use the previously built Ubuntu 24.04 image
localhost/raq-sun:18 and the joint and adaptive checkpoints described in
../sun/README.md. Put the verified release archive9 and extracted source
directory cmix-max-flex-1.2 under .experiments/flex. Do not reinstrument a
running build. Prepare the native toolchain and RAQ replay once.

    d=.experiments/flex
    python -m enwik9.flex.instrument
    python -m enwik9.flex.bundle
    g++ -O3 -std=c++17 -fPIC -shared enwik9/flex/replay.cpp -o "$d/replay.so"
    g++ -O3 -std=c++17 enwik9/sun/recent.cpp -o .experiments/adaptive/recent
    podman run --rm --network none --memory=10g -v "$PWD/$d:/flex" -w /flex/build localhost/raq-sun:18 make CC=clang++-18 prof_use -j4
    CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m enwik9.flex.check

Launch the full native job. This is a multi-day run. Rebooting loses the
live native predictor. GPU replay resumes at its last validated checkpoint
if the native files are intact.

    podman run -d --name raq-flex-native --network none --memory=16g --memory-swap=16g -v "$PWD/$d:/flex" -v "$PWD/.experiments/enwik9:/wiki:ro" -w /flex/run localhost/raq-sun:18 bash -ec 'ulimit -s unlimited; exec /flex/build/cmix -e /wiki stock > /flex/native.log 2>&1'
    .venv/bin/python -u -m enwik9.flex.follow --pilot
    systemd-run --user --unit=raq-flex-replay --working-directory="$PWD" --setenv=TMPDIR="$PWD/.experiments/tmp" --property=StandardOutput=append:"$PWD/$d/replay.log" --property=StandardError=append:"$PWD/$d/replay.log" "$PWD/.venv/bin/python" -u -m enwik9.flex.follow

The replay waits for file rename events and exits after 501032958 bytes.
The container and transient user service need a running host and active
user manager. The logs are native.log, replay.log and comparison/results.jsonl.
The current verified comparison is available with the command below.

    python -m enwik9.flex.summary

## Recovery after a power outage

The native encoder keeps its adaptive state in RAM. Its traces and the RAQ
checkpoint survive a restart, but the native model must reconstruct its
history before producing new predictions. Leave the old run directory
intact. Finish comparison through the last complete contiguous trace in
run, ignoring any unfinished .part file. Use the same binary and input for
a fresh producer in recovery, with weights.c11, .hints and .new_article_order
copied from the release. Preserve the existing comparison directory.

Run .venv/bin/python -u -m enwik9.flex.recover from the project root.
It waits for atomic trace renames, compares the full transformed stream
and each old prediction shard byte for byte, and only then launches follow
with RAQ_FLEX_RUN=recovery. The existing RAQ checkpoint is reused. In case
of divergence it stops before changing the checkpoint. This handoff is for
the first restart from run to recovery. After handoff, use RAQ_FLEX_RUN=recovery
for manual comparisons and follow invocations against the new producer.

## Five-minute live comparison

With a native producer running, copy a matching comparison/checkpoint.json
into .experiments/flex/timed-full/ before starting. Use a checkpoint behind
the producer, from the same model and trace history. From the project root run

```sh
g++ -std=c++17 -O3 -shared -fPIC enwik9/flex/window.cpp -o .experiments/flex/window.so
CUBLAS_WORKSPACE_CONFIG=:4096:8 RAQ_FLEX_RUN=recovery .venv/bin/python -u -m enwik9.flex.window
```

Set RAQ_FLEX_RUN to the producer directory name. The timer excludes catch-up.
The result goes to .experiments/flex/timed-full/window.json.

For transformed offsets [18,350,080, 18,866,176), both stock and RAQ emitted
56,128 bytes in 300 seconds (1,720 transformed bytes/s). Replay decoded the
window with recorded predictions and coder state. Standalone reconstruction
from the archive remains unverified. Applying this zero payload difference to
the 87,869,742-byte Flex reference and adding the 4,794,285-byte model gives
92,664,027 bytes including the stock stub, excluding any new decoder code.
This is a projection from a short window. It does not measure a full archive.
