# Flex CUDA experiments

The private builds target the Flex 1.2 release and the existing CPU test
fixture in ../cpu. Run with the Ubuntu 24.04 image, Clang 18, Linux futex
queues and CUDA 13.5 on an RTX 3050 Laptop GPU. Keep release licensing and
attribution with any generated code. The scripts assume one service per
working directory. Use separate directories for independent encoders.

## Hardware split

FLEX_CUDA is an opt-in bit mask. Leaving it unset uses CPU kernels.

| Bit | CUDA work | State that stays on the CPU |
|---|---|---|
| 1 | Window attention with quantized probabilities, including short windows | QKV projections and rope |
| 2 | Ordered decay, key read, delta update and query read for three heads of each of the 12 KDA layers | Convolutions, gates and normalization |
| 4 | All 16 MLP up projections, squared ReLU, quantization and down projections | Nonzero indices and online learning |
| 8 | Keep each KDA state on device until the next article reset | Per-layer first-use flags |
| 16 | Capture and replay CUDA Graphs for one-row and 64-row calls | Variable-size requests use ordinary launches |
| 32 | Fuse the up and down projections into one kernel using shared memory | Fast-weight activation selection |

The shared mapping holds four single-producer queues. A process completes
one request before reusing its slot. Futex notifications transfer ownership.
Each worker has a pinned host buffer, a nonblocking CUDA stream and a
completion event. Device transfer and wake-up time count in the timings.
The driver rejected pinning the file mapping directly. A copy through the
pinned buffer avoids that restriction. Without bit 8, KDA sends its 48 KiB state in both
directions per layer call. The MLP weights are unpacked once per worker and
held on the GPU. The MLP activations return for the fast-weight heads.
The service uses a fresh queue file and requires no network. If forcibly
interrupted, move the stale flex.queue aside only after all clients exit.

## Build and verification

Prepare the layer pipeline, hybrid benchmark and original reference.rows
as described in ../cpu/README.md. The generator needs the transformed
CPU test tree, the CPU objects and both generated model includes. Run from
the repository root. Regeneration overwrites files in the private build.

    d=.experiments/flex
    export TMPDIR="$PWD/.experiments/tmp"
    python3 enwik9/flex/cuda/prepare.py
    (cd "$d/cuda" && nvcc -O3 --fmad=false -arch=sm_86 -allow-unsupported-compiler -std=c++17 service.cu -o service)
    podman run --rm --network none --memory=12g --memory-swap=12g \
      -v "$PWD/$d:/flex" -w /flex/cuda localhost/raq-sun:18 \
      bash -ec 'make CC=clang++-18 prof_use -j4 >native-build.log 2>&1 && bash bench.sh >bench.log 2>&1'

After the commands and done FIFOs exist, run the controller on the host
in a separate terminal. It sends a stop command after all modes finish.

    (cd .experiments/flex/cuda && python3 run.py)

Divide the mode by ten, rounding down, to get the CUDA mask. The units digit gives active queue depth.
Each test uses the same prepared 32768 read rows in batches of 64. It checks
100 MiB of head outputs and semantic keys against the upstream reference.
The CPU control uses a serial last stage. GPU modes batch the last stage
and apply the adaptive updates in order. Weight decoding is outside the timer.

The first sweep used the original pinned queue implementation.

| Mask | Depth | Rows/s in test order |
|---|---:|---|
| Attention | 8 | 9608, 14784 |
| Attention + KDA | 8 | 6117 |
| Attention + MLP | 8 | 5630 |
| All | 8 | 9289, 10533 |
| All | 4 | 10201 |
| CPU | 8 | 8708 |

The second sweep used an identical 32768-row fixture with two passes.
The benchmark-only bit 64 adds an asynchronous CPU consumer. It applies the
RAQ replay blend and arithmetic coder to the main and fast heads using the
next token as its target. It receives real, completed batches through an
eight-slot mailbox. All four asynchronous trials reproduced the 5896 bytes
and both interval endpoints of a serial control. The native Flex bit mixer
remains in its original order. This test does not measure archive size.

| Mask | Configuration | Rows/s |
|---:|---|---|
| 1 | Attention | 14794, 15426 |
| 7 | Attention, KDA and MLP | 10247, 10219 |
| 15 | Also keep KDA resident | 10529, 10769 |
| 31 | Also capture CUDA graphs | 10620, 10320 |
| 63 | Also fuse the MLP | 10856, 10665 |
| 127 | Mask 63 and asynchronous CPU blend | 10557, 10698 |
| 17 | Attention with graphs | 15148, 14946 |
| 81 | Mask 17 and asynchronous CPU blend | 16319, 15429 |

These are short, variable measurements with the existing encoder running.
The additional GPU transfers showed no consistent advantage. Keep the CPU
fallback available. The read-row results do not predict native throughput.

After the controller exits, run a separate native check from the host.

    (cd .experiments/flex/cuda && FLEX_CUDA=63 RAQ_ACTIVE=8192 python3 native.py)

This uses a fresh 12 GiB offline container. It reuses the transformed input,
keeps the normal bit predictor, gates and prompts, and compares the header
and all emitted bytes against archive9, excluding the artificial prefix
termination byte. The test requires nonzero calls for each enabled GPU operation and zero
calls for the others. The native scheduler requests individual read rows and
batches of unread rows. It cannot consume the prepared read-row benchmark
as a substitute for live predictions.

## Raw input build

With the existing RAQ-instrumented build prepared as in ../README.md,
generate the raw input variant. It retains preprocessing, the bit coder
and the native trace files for RAQ. Run this build in its own directory.

    d=.experiments/flex
    python3 enwik9/flex/cuda/full.py
    podman run --rm --network none --memory=12g --memory-swap=12g \
      -v "$PWD/$d:/flex" -w /flex/cuda-full localhost/raq-sun:18 \
      make CC=clang++-18 prof_use -j3

For an opt-in raw encode, launch ../cuda/service in cuda-full on the host
and leave its stdin open. Use the same offline raw input mount as the
original run, working directory /flex/cuda-full, with FLEX_CUDA set inside
the container and unlimited stack. Run ./cmix -e /wiki stock. After the
encoder exits, send a newline to the service. Reserve space for the 16 GB
of traces. The executable and packaging are excluded from comparisons.

### Native prefix result

With FLEX_CUDA=7 the test processed 12998687 transformed bytes and matched
all 2468873 bytes of header and open payload from the published archive.
The native counters recorded 16396 attention, 49188 KDA and 65583 MLP calls.
The compression loop took 876.639 seconds and encoder peak RSS was
10172288 KiB. Most bytes precede the transformer gate, so extrapolating
this rate to the full input would be misleading. The separate raw input
binary compiled, but the complete raw archive has not been verified.

### Native controls after the outage

Both tests used the same compiler build, a 12 GiB cap, the transformed
stream and an 8192-byte timing section immediately after the census. Both
processed 13002783 transformed bytes. The 2470121-byte header and open
payload matched archive9, and the two generated files matched each other
through the extra prefix termination byte.

| FLEX_CUDA | Active seconds | Active bytes/s | Attention, KDA, MLP requests |
|---:|---:|---:|---|
| 0 | 5.955422 | 1375.6 | 0, 0, 0 |
| 63 | 19.899347 | 411.7 | 32780, 98340, 131119 |

Use CPU for the native producer. The full offload path waited on about
32 requests per active byte. The prepared 64-row benchmark amortizes these
waits across many more tokens. This section alone cannot predict a full
enwik9 runtime. The isolated native tests do not include RAQ replay.

Recheck saved results from the project root without rerunning the encoder.

    python3 enwik9/flex/cuda/verify.py .experiments/flex/cuda/verified-mask0
    python3 enwik9/flex/cuda/verify.py .experiments/flex/cuda/verified-mask63
    python3 enwik9/flex/cuda/verify.py .experiments/flex/cuda/outage-2132 --partial

The partial check verifies only the bytes actually flushed to disk. A native
restart still needs to regenerate the predictor history.

## Five-minute benchmark

Use the CUDA build above, then generate the longer fixture and compile the
timed controller. Start from the project root.

    d=.experiments/flex
    python3 enwik9/flex/cuda/long-input.py
    cp enwik9/flex/cuda/{long.cpp,long.sh,timed.py} "$d/cuda/"
    podman run --rm --network none --memory=9g --memory-swap=9g \
      -v "$PWD/$d:/flex" -w /flex/cuda localhost/raq-sun:18 \
      bash -ec 'bash long-input.sh && bash long.sh'

After the long.commands and long.done FIFOs exist, run the two passes on
the host from the project root. Negative mode stops the model host.

    (cd .experiments/flex/cuda && python3 timed.py 0 && python3 timed.py 1 && python3 timed.py -1)
    python3 enwik9/flex/cuda/results.py

Both passes use the same 8388608 consecutive transformed bytes from offset
100000000. The first 262144 prepared features match the earlier fixture.
The weights load once and each pass forks from fresh predictor state.
Mode 0 batches all four attention layers with CUDA graphs and runs the
adaptive head on stage 3. Mode 1 hands its activation codes and semantic
keys to a separate process pinned to CPU 8. Both stream actual outputs to
the asynchronous two-head blend. The first 32768 output rows are compared
directly with the release fixture. Each batch also records a CRC32C over
the two output heads and both keys for comparisons between passes.

| Mode | Rows mixed by 300 s | Rows/s | Rows after drain | Open payload bytes |
|---|---:|---:|---:|---:|
| 0 | 4787904 | 15959.7 | 4788416 | 933728 |
| 1 | 5250944 | 17503.1 | 5251328 | 1006826 |

The final stage was busy for 267.0 seconds including 44.3 seconds on the
adaptive head in mode 0. In mode 1 that stage was busy for 264.9 seconds,
and the separate head for 117.5 seconds concurrently. Queue drain time was
0.032 and 0.018 seconds. All 74819 common batch checks and all 933728
shared arithmetic bytes matched. Different lengths reflect different spans
of text. The common payload is 1.55998 bits per transformed byte.
Charging weights.c11 once adds 3253057 bytes. No executable is charged.

Each row codes the next transformed token given the initial token and
the model state. This is a continuous read-row benchmark with a lightweight
blend. Sizes exclude range termination, the seed, transformation metadata,
and any standalone archive framing. The native scheduler and full Flex and
RAQ predictors are outside this timed experiment. No full enwik9 score or
end-to-end encoding ETA follows from these rows/s.
