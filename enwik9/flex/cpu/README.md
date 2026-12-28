# CPU and block experiments

Run from the repository root with the release, traces, and comparison files
described in ../README.md. Use a separate CPU tree. Leave the live run alone.

    export TMPDIR="$PWD/.experiments/tmp"
    d=.experiments/flex/cpu
    s=enwik9/flex/cpu
    python3 "$s/prepare.py"
    cp "$s/attention.cpp" "$s/test-attention.sh" "$d/"
    for name in blocks ranges; do
      g++ -std=c++17 -O3 -march=x86-64-v3 -pthread -static "$s/$name.cpp" -o "$d/$name"
    done
    podman run --rm --network none --memory=12g --memory-swap=12g -v "$PWD/.experiments/flex:/flex" -w /flex/cpu localhost/raq-sun:18 bash -ec 'timeout 14400 ./blocks ../run/stock.cmix.temp 100000000 8388608 && ./ranges && bash test-attention.sh'
    g++ -O3 -fPIC -shared "$s/trial.cpp" -o "$d/trial.so"
    CUBLAS_WORKSPACE_CONFIG=:4096:8 timeout 7200 .venv/bin/python -u -m enwik9.flex.cpu.trial

## Local context mixer

The smaller raq.cpp baseline runs on 8 MiB at transformed offset 100000000.
Each test decodes and checks every byte. Sizes include a proposed 16-byte
header and four bytes per payload length. Payloads stay in memory.
Positive history replays the preceding bytes and requires ordered decoding.
Negative history replays the first segment, encoded once before parallel decode.
Peak RSS across runs was 2277028 KiB. Timings are single observations in seconds.

| Workers | History bytes | Bytes | Encode | Decode |
|---:|---:|---:|---:|---:|
|1|0|2351685|17.608|18.245|
|2|0|2383458|9.128|9.673|
|2|524288|2366027|10.539|18.792|
|2|-524288|2374887|11.009|11.155|
|4|0|2426407|7.029|7.211|
|4|524288|2382777|8.142|21.045|
|4|-524288|2406214|8.620|9.058|

## Flex with transferred RAQ

First 16 MiB of transformed data. Native predictions were precomputed.
Loading traces and generating shared CUDA forecasts took 103.11 seconds.
Only calibration and coding are partitioned. Each worker warms blend cells
from a preceding interval where specified, then restarts both range coders.
Replay checks coded bits using the stored forecasts and forced-bit mask.
The continuous open streams matched archive9 and the existing RAQ wires.
Sizes include one termination byte per stream and four bytes per extra offset,
assuming fixed block settings. The 4794285-byte transfer and common Flex
weights are excluded from these payload comparisons. No executable is charged.

| Workers | Warm bytes | Stock bytes | RAQ bytes | Replay seconds |
|---:|---:|---:|---:|---:|
|1|0|2986036|2985821|4.296|
|2|0|2986041|2985828|2.362|
|4|0|2986049|2985834|1.602|
|4|262144|2986049|2985829|1.644|

The separate ranges test checks actual one-byte termination and compares
stock coding alone. The stream still depends on prior Flex state, including
grammar, metadata and alias prompts. None of these replay timings measure
independent native predictors, model training, or full XML restoration.

## Attention

prepare.py generates a limited transformed-input benchmark. Use --full for
a separate cpu-full source tree with the normal entry path. RAQ_THREADS is
a bit mask. Bit 1 splits key scoring, bit 2 splits value channels, and 3
enables both with a single shared helper. Default 0 leaves the helper off.
Use only for experiments until a complete archive comparison passes.

The attention test compares raw output bytes with unmodified Flex for 128
queries per window at 2051, 4096, 8191 and 8192 positions. All modes passed.
At 8192 positions the original took 104.34 microseconds per call and mode 3
took 64.81. Timings vary with scheduling. The initial 65536-byte native
prefix matched the published open payload but never invoked the helper.

## Encoder lookahead

    CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m enwik9.flex.cpu.ahead
    CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m enwik9.flex.check

Forecast.prepare computes neural search logits and recent history before
reading any native probabilities. Forecast.finish consumes the corresponding
Flex rows. The benchmark queues 16 chunks (1 MiB, 128 MiB of float features)
and checks every output chunk against the previous continuous replay. The
default caller still handles one chunk at a time. No lookahead data is stored
in the archive. Keep the memory index causal and process chunks in order.

On the first 5 MiB, preparation took 31.896 s and finishing including trace
reads, coding, inversion and comparison took 3.095 s. These phases were
timed separately. No concurrent end-to-end speedup was measured. Larger
indices and later text can change throughput. The native encoder remains
upstream of finish and is excluded from these timings.

## Flex layer pipeline and predictor tests

The following commands use the CPU tree generated above and the same Ubuntu
container. The affinity sweep is specific to the i5-12450H here. CPUs
0, 2, 4 and 6 are separate performance cores and 8–11 are efficiency cores.
Adjust these IDs on another machine. The benchmark requires Linux fork,
shared anonymous mappings, AVX2, FMA and F16C. Use a fresh CPU directory.
The benchmark is separate from the live encoder. From the project root run

    d=.experiments/flex/cpu
    s=enwik9/flex/cpu
    python3 "$s/prepare.py"
    cp "$s"/{build-pipe.sh,pipe.cpp,features.sh,features.cpp,kernels.cpp} "$d/"
    python3 "$s/kernels.py"
    podman run --rm --network none --memory=12g --memory-swap=12g \
      -v "$PWD/.experiments/flex:/flex" -w /flex/cpu localhost/raq-sun:18 \
      bash -ec 'bash features.sh
        bash build-pipe.sh deps
        bash build-pipe.sh stock
        bash build-pipe.sh
        timeout 650 ./stockpipe 32768
        timeout 750 ./pipeline 32768
        clang++-18 -O3 -march=x86-64-v3 -std=c++17 -ffp-model=precise -ffp-contract=off -pthread kernels.cpp -o kernels
        ./kernels'

The feature benchmark starts with empty history at transformed offset
100000000 and processes 262144 bytes. It compares all 208 fp16 prior
values, token and match fields for every row. The parallel producer updates
PPMd directly at byte boundaries and runs the five match models on another
thread. The bitwise consumer still needs its own probabilities to code bits.
The real PPMd pager must be initialized only once per process.

The transformer benchmark runs one continuous sequence of read rows, with
no metadata transitions, prompt insertion, sparse-memory observations or
gating. Every row receives the previous two tokens, PPMd prior and match
fields. The first 12 layers run in batches of 16, preserving order in each
recurrent state and KV ring. Layers 12–15 run serially per row, retaining
the semantic key taps and all three fast-weight MLPs. The workers inherit
read-only weights through fork and pass rows through ten shared slots.
Only validation saves the full output. The release step and attention
implementations produce reference.rows in a separate executable. Each
candidate compares the two 208-float probability vectors and both 192-float
semantic keys byte for byte. Weight loading is outside the timed region.

Configuration 1 runs the single-process step. 4 and 8 split the layers into
that many processes. 14 pins the four stages. 24 adds one attention helper
per stage for both key scoring and value aggregation. 34 splits scoring only.
The pipeline currently accepts prepared read rows. Integration with the
native event scheduler, unread-row policy, article resets, PPMd metadata
restarts, sparse-memory state, and final bit mixer still needs separate
verification against the archive.

The semantic test extracts projection and hashing from predictor.cpp and
compares keys and bucket addresses for two concurrent branches with a fixed
confidence of 0.4. The cache updates and candidate reranking remain ordered.
The second branch's prefilter reads evidence from the first branch's rerank.
The mixer test exercises the release dot and training kernels on synthetic
inputs for 20 rows of 305 features, with 256 context slots. It checks final
weights. Row selection and the adaptive-depth gate are outside the timing.

### Measurements on the i5-12450H

The 32768-row run matched all 104857600 bytes of reference outputs in every
configuration. The benchmark container peaked at 321650688 bytes including
the reference output and build. This excludes the separate PPMd producer,
the full native predictor and GPU replay. The existing encode was left
running. Single observations and differences between runs are sensitive to
scheduling and turbo frequency.

| Configuration | Rows per second, in test order within configuration |
|---|---|
| Original transformer | 1544.4 |
| 1 | 1728.7, 1703.6 |
| 4 | 4891.8, 5215.9 |
| 8 | 6502.5 |
| 14 | 7620.8 |
| 24 | 7189.4, 7607.7, 8037.6 |
| 34 | 6135.6 |

The PPMd and match test took 0.995 s serial and 0.888 s parallel including
initialization. Main-loop times were 0.549 s serial and 0.427 s for PPMd
overlapping 0.112 s for matching. With the reference keys the semantic
projection median fell from 58.4 to 43.0 ms over 32768 pairs. Mixer medians
were both 191.0 ms for 131072 iterations. No full-archive speed or size
result follows from these component tests.

## CUDA attention and concurrent CPU workloads

Run the layer pipeline setup above first. Keep reference.rows, features.bin,
pipeobj, project.inc and the generated pipe_model.inc. These experiments
assume the laptop CPU layout above, a CUDA 13.5 toolkit and SM 8.6 GPU.
From the repository root, prepare the files and start the CPU worker.

    d=.experiments/flex/cpu
    s=enwik9/flex/cpu
    cp "$s"/{packet.h,attention.cu,hybrid.sh,sidecars.sh,run-hybrid.py} "$d/"
    python3 "$s/hybrid.py"
    export TMPDIR="$PWD/.experiments/tmp"
    (cd "$d" && nvcc -arch=sm_86 -O3 --fmad=false -allow-unsupported-compiler -std=c++17 attention.cu -o gpu-attention)
    podman run --rm --network none --memory=12g --memory-swap=12g \
      -v "$PWD/.experiments/flex:/flex" -w /flex/cpu localhost/raq-sun:18 \
      bash -ec 'bash sidecars.sh && bash hybrid.sh'

Once the commands and done FIFOs exist, run the GPU controller on the host
from the repository root in another terminal. It sends a stop command after
the sweep. The socket and FIFOs are local to the benchmark directory.

    cd .experiments/flex/cpu
    python3 -u run-hybrid.py && cmp features.bin features-check.bin

Modes 2, 4 and 8 offload three sliding-window layers. Modes 12, 14 and
18 also batch the last stage and offload its attention. The units digit
chooses the number of active slots in the eight-slot shared memory ring
(9601536 bytes allocated, 64 rows per slot). Mode 0 is the CPU control.
Each stage owns its own CUDA stream via a local socket. GPU kernels run
integer dot products, the Flex quantized exponential and ordered reductions
over physical KV slots including the short-window wrap. The host retains
the KDA recurrence, projections, MLPs and online updates. The final stage
buffers the three MLP codes and two semantic keys, then applies fast-weight
updates and evaluates both heads one row at a time. This assumes the
release settings including NEIF2_FW_OP=0 and the tested read-row schedule.

Rows/s for the 32768-row sweep on the i5-12450H and RTX 3050 Laptop GPU

| CUDA attention layers | Active slots | Transformer alone | With concurrent CPU jobs |
|---:|---:|---|---|
|0|8|8619, 7890|5718|
|3|8|9415, 9726|7237|
|4|2|10955, 11618| |
|4|4|16643, 17611|13029, 13695|
|4|8|15545, 18067, 16682|13286, 13071|

The concurrent runs start the PPMd and match test on CPUs 8–9, the two
semantic projections on 10–11 and a serial synthetic mixer on 7. These
are independent jobs that overlap for part of each run. They check outputs
separately. The transformer still reads the prepared features and compares
100 MiB of outputs against stock. Its timer includes IPC and process startup
but excludes loading weights, waiting for other jobs after its own completion
and full archive coding. No 40 GiB reservation is needed for the ring.
