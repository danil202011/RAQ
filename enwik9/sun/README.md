# RAQ experiment with Eternal Sunshine 1.0

This experiment targets the four-function readout interface of
[Deepak Singh's Eternal Sunshine](https://github.com/DeepakSingh98/eternal-sunshine/tree/435b668759abf6fd10fb0feb9889bee31670aaac).
The upstream project reports an 87,959,096-byte file with full restoration
pending. The benchmark-specific encoder expects a long native trace and
four H100s per transformer fit. See its README and SOURCE.md for the
production protocol. These measurements cover a reduced experiment only.

## Laminar reader from RAQ 394f50a

Use the pinned checkout and archive9 below in .experiments/sun. Run from the
project root with enwik9.zip present and the Python environment activated.

    python -m enwik9.sun.fit_laminar > enwik9/sun/laminar.inc
    python -m enwik9.sun.build .experiments/sun .experiments/readers --production-only
    python -m enwik9.sun.check_router .experiments/sun .experiments/readers/laminar.zip --raw-fixture
    python -m enwik9.sun.production .experiments/sun .experiments/readers/laminar.zip

Training uses the new trajectory and prior terms plus tied linear reconstruction
on 65,536 byte transitions from raw enwik9. Order-0 and order-1 counts stand in
for the unavailable forecast traces during calibration. Only the learned 4x4
projection, eight rotating frames and Gaussian codebook enter the reader.
The production reader uses the actual native and transformer inputs.

After each reset, 4096 decoded bytes estimate uncentered power and lag-one
persistence. Subsequent completed bytes use the robust two-step predictor
and s_min=0.08 rule to select 0–4 one-bit slices. The resulting prefix selects
one of 31 local corrections for the following byte. A separate cell handles
warmup. No routing symbols are transmitted.

The Torch comparison supplies matched power and persistence to isolate the
projection and routing equations from the causal calibration change. The raw
fixture exercises upstream range inversion across a reset with constant
probabilities. Neither test measures coding gains. The local reader adds
1914 bytes. Use the production recode below with laminar.zip when traces
are available.

## Production reader with RAQ 2.0

The `raq2` build targets danil202011/RAQ at `592bcd6`. It uses
the released BucketReadout and the affine correction described below.
Each byte contributes four projected errors. The first 4096 bytes of each
reset period calibrate the channel energies. Discrete water filling assigns
four internal bits across the channels. Each active channel predicts from
its previous reconstruction using exponentially weighted regression.
Laplace Lloyd-Max indices select the next local correction. Both ends
update from revealed bits and bytes. The four bits are internal state.
This adaptation uses RAQ's codebooks and allocation algorithm. Its online
predictor and calibration schedule are specific to this reader.

Use the pinned checkout below with archive9 and raw enwik9 at its root.
These commands assume the project Python environment is active.

    ref=$PWD/.experiments/sun
    podman build -t localhost/raq-sun:18 -f enwik9/sun/Containerfile enwik9/sun
    podman run --rm --network none -v "$ref:/reference" -w /reference/encoder localhost/raq-sun:18 python3 replay.py prepare /reference/enwik9
    python -m enwik9.sun.tables | diff - enwik9/sun/tables.inc
    python -m enwik9.sun.build "$ref" .experiments/readers --production-only
    python -m enwik9.sun.check_router "$ref" .experiments/readers/raq2.zip
    python -m enwik9.sun.production "$ref" .experiments/readers/raq2.zip

Ubuntu 24.04 with Clang 18.1.3 and GCC 13.3 reproduced the release
transformed stream of 501,062,281 bytes. The routing test compares 128
allocations and indices against Torch. The inversion test uses upstream
mix.cpp on 139,264 transformed bytes with constant fixture probabilities.
It checks synchronization only. The reader built locally adds 822 bytes
to the release package. Actual payload savings require the production
traces and recoding described below. An existing encoded body cannot be
decoded by swapping in this reader.

## Earlier scalar routing experiment

[readout.h](readout.h) runs the original BucketReadout with disagreement
splitting disabled. It adds a learned logit correction using a constant,
native confidence, transformer disagreement and a confidence interaction.
Global, bit-depth and local weights are updated after the bit is known.
A signed sum of errors projected onto the disagreement direction estimates
the recent advantage of the second predictor. Subtract a prediction from
the previous reconstructed state, quantize to four levels, and feed the
reconstruction back. This two-bit internal state selects a local plane for
the next byte. It adds no stream symbols. Thresholds and centroids were
chosen manually. This uses the causal innovation idea from RAQ, without
the full RAQ2 transform or learned vector codebooks.

[build.py](build.py) compiles five shared libraries with identical flags
and packages separate reader ZIPs using the original Python reader files.
Only the shared object changes. The upstream checkout is left intact.
The plane control always selects the first local plane per context.
The routed variant uses all four. New predictions change the arithmetic
intervals. A modified reader cannot decode the original archive. Production
use would require re-encoding with the same reader and updating the
upstream release-specific checks and packaging.

## Reproduction on Linux

Run from the RAQ root with PyTorch, Python 3.11 and g++ available. Allow
roughly 2 GiB for disposable frequency traces. This imports upstream
Python code and compiles its C++ headers. Use a trusted checkout.

    git clone https://github.com/DeepakSingh98/eternal-sunshine.git .experiments/sun
    git -C .experiments/sun checkout 435b668759abf6fd10fb0feb9889bee31670aaac
    unzip -p enwik9.zip enwik9 > .experiments/enwik9
    mkdir -p .experiments/tmp
    export TMPDIR="$PWD/.experiments/tmp"
    python -m enwik9.sun.build .experiments/sun .experiments/readers
    python -m enwik9.sun.forecast .experiments/sun .experiments/enwik9 .experiments/traces
    python -m enwik9.sun.forecast .experiments/sun .experiments/enwik9 .experiments/traces --holdout
    python -m enwik9.sun.measure

The CPU run saves five slices, shared traces, and model weights under
`.experiments/traces`. Reuse them by rerunning only build and measure.
The report is `.experiments/measurement.json`. All 25 decodes matched.
Sizes in bytes include the reader once and exclude common predictors and
trace files. These are differential measurements on 2 MiB of raw enwik9.

| Reader | Payload | Reader ZIP | Combined |
|---|---:|---:|---:|
| Released | 420525 | 21965 | 442490 |
| Local stock rebuild | 420525 | 21071 | 441596 |
| Plane | 419332 | 21882 | 441214 |
| RAQ 2.0 | 418957 | 22787 | 441744 |
| Laminar | 419279 | 23879 | 443158 |

Laminar saved 53 payload bytes over the plane alone and added 1997
reader bytes. The local stock build saves 894 bytes simply from rebuilding.
The older GPU results below used different forecasts and reader variants.

[forecast.py](forecast.py) imports the actual network.GPT class, setting
width 128, three layers, four heads and 128-byte contexts. A single model
trains for 1,500 steps on the first 8 MiB of raw enwik9. Forecasts use a
space at the start of each window and causal attention over earlier
bytes. The first run used an RTX 3050. Holdout inference reuses the saved
weights on CPU. Exact numbers may depend on the PyTorch build and hardware.

[bench.cpp](bench.cpp) loads the actual shared objects. It uses the local
RAQ C++ baseline in place of the upstream native predictor, with fresh
state per slice. The mixer resets every 131,072 bytes. The local range
coder uses the resulting 32-bit probabilities. Decoding starts with an
empty output and uses the same saved frequency rows, querying them with
the decoded bit prefix. All modes share these rows. This checks arithmetic
inversion and mixer synchronization with a trace. It does not test
standalone transformer regeneration or the upstream text transform.

## Measured bytes

| Offset in MiB | Input bytes | Original mixer | Plane | Routed |
|---:|---:|---:|---:|---:|
| 10 | 262,144 | 62,877 | 62,671 | 62,656 |
| 250 | 262,144 | 62,571 | 62,348 | 62,327 |
| 500 | 262,144 | 15,913 | 15,744 | 15,741 |
| 750 | 262,144 | 62,470 | 62,291 | 62,260 |
| First four combined | 1,048,576 | 203,831 | 203,054 | 202,984 |
| Rebuilt reader ZIP | — | 21,071 | 21,882 | 21,874 |
| 900 (holdout) | 1,048,576 | 216,262 | 215,831 | 215,758 |
| All five payloads | 2,097,152 | 420,093 | 418,885 | 418,742 |
| Payloads plus one reader ZIP | — | 441,164 | 440,767 | 440,616 |

All 15 trace-assisted comparisons restored the original bytes. The plane
accounts for 1,208 of the 1,351 payload bytes saved. Quantized routing
accounts for the remaining 143. The routed ZIP added 803 bytes versus the
identically built upstream ZIP. Counting that cost once leaves 548 bytes
saved. These totals exclude common artifacts including the local native
predictor, reduced transformer and forecast traces. They are differential
costs, not standalone archive sizes. The trained upstream predictors may
have different error correlations, so extrapolation to full enwik9 would
be unreliable.

The extension targets GPL-3.0-only upstream code. Retain the upstream
license, notices and corresponding source with any distributed builds.

## Production comparison against the published file

Place the [v1.0 release archive9](https://github.com/DeepakSingh98/eternal-sunshine/releases/download/v1.0/archive9)
at the root of the pinned checkout. Build the routed reader above. This
check uses the actual release body and has no GRU or proxy trace fallback.

    python -m enwik9.sun.production .experiments/sun .experiments/readers/routed.zip

The command checks the published SHA-256, checks that the only reader
component changed is readout.so, and repackages the original body and
reader in a temporary directory. The local rebuild matched all 87,959,096
bytes. This does not decompress the text or measure the candidate's payload.

With the production transformed stream, native event shards and 81
forecast files in the locations from upstream SOURCE.md, run

    python -m enwik9.sun.production .experiments/sun .experiments/readers/routed.zip --output .experiments/candidate9

Both passes use upstream native/mix.cpp. The stock arithmetic intervals
and encoded bytes must match each release section before the candidate is
accepted. The candidate carries its own range state forward, retains the
original opening and weights, and packages the new reader with its matching
payload. A full restore is still necessary to validate the final file.

Clang 18 reproduced the transformed stream in the earlier run. The
production traces are absent. There is no full production RAQ score.

## Transformed cutoff experiment

After the pinned prepare step above, use the following commands from the
project root with CUDA-enabled PyTorch and Triton. The script reuses any
saved checkpoints in the two output directories.

    d=.experiments/cut100
    mkdir -p "$d" .experiments/tmp
    export TMPDIR="$PWD/.experiments/tmp"
    g++ -O3 -std=c++17 enwik9/sun/events.cpp -o "$d/events"
    g++ -O3 -std=c++17 .experiments/sun/encoder/native/mix.cpp -ldl -o "$d/mix"
    python -m enwik9.sun.cut100 events
    python -m enwik9.sun.cut100 baseline
    python -m enwik9.sun.cut100 laminar

The first 100,000,000 transformed bytes form the sampling pool. Each
seed trains on 1,500 batches of two 2,048-byte windows with replacement.
The model uses three layers, 128 channels and two heads. The training
loss combines next-byte and second-byte cross entropy in a 4:1 ratio.
Laminar adds 0.05 times the per-dimension trajectory and prior terms.
The forecast averages seeds 1 and 2 through the upstream Triton kernel.
The upstream mixer and range coder consume local native predictor events
for bytes [100000000, 102097152). The native predictor starts cold.
Inversion uses saved event and forecast traces. Output sizes measure the
open arithmetic segment, excluding model, executable and final termination.

| Run | GPT bits per transformed byte | Segment bytes |
|---|---:|---:|
| Baseline | 3.971469 | 668334 |
| Laminar | 3.990062 | 668539 |

### Convergence on the transformed stream

After running both cutoff experiments, use `bash enwik9/sun/convergence.sh`
from the project root. Both arms run concurrently on CUDA. Checkpoints
and reports live in `.experiments/cut100/curve/{baseline,laminar}`.
The first 1500 updates follow the original schedule. A second cosine
cycle restarts at 0.0004 for 3000 more updates. The validation window
contains 131072 bytes starting at offset 110000000. Each curve.json
lists validation bits per byte for seed 1, seed 2 and the ensemble in
that order. The ensemble with Laminar scored worse at all ten checkpoints.

| Updates | Baseline bytes | Laminar bytes | Extra bytes |
|---:|---:|---:|---:|
| 500 | 670370 | 670404 | 34 |
| 1500 | 668333 | 668538 | 205 |
| 3000 | 663171 | 663600 | 429 |
| 4500 | 660881 | 661307 | 426 |

All eight arithmetic inversions passed using saved traces. The 1500-step
reruns each produced one fewer byte than before. The saved training
weights differed for all four fits despite matching seeds. The exact
source of training variation is unresolved.

### Depth loss

Run `bash enwik9/sun/depth.sh` and `bash enwik9/sun/depth.sh warmdepth`
after preparing the cutoff experiment. The two seeds train concurrently.
The loss uses the normalized outputs of blocks 1, 2 and 3 at the same
sampled positions, with each preceding state detached. The warmdepth
variant removes the auxiliary loss after 1000 steps, chosen after
inspecting the depth validation curve. That variant is exploratory.

| Updates | Baseline | Temporal | Depth | Depth first 1000 |
|---|---:|---:|---:|---:|
| 500 | 670370 | 670404 | 670343 | 670341 |
| 1500 | 668333 | 668538 | 668387 | 668334 |
| 3000 | 663171 | 663600 | 663598 | 663405 |
| 4500 | 660881 | 661307 | 661357 | 661043 |

All sizes are open segment bytes. Both depth runs use the same loss
at step 500. Their two-byte discrepancy illustrates GPU run variation.

### Learned causal memory

After the convergence run, use these commands from the project root.

    bash enwik9/sun/memory.sh
    CONTINUOUS=1 bash enwik9/sun/memory.sh

Each worker freezes one 4500-step baseline and trains a 64-dimensional
lookup, similarity temperature and mixture gate for 1500 updates on the
first 100 million transformed bytes. For query t, key j contributes the
byte at j+1 only when j < t. The memory spans the current context window.
The quantized run uses two-bit Gaussian Lloyd-Max bins from RAQ and
straight-through gradients. Both heads optimize next-byte log loss.
The implementation evaluates dense attention and does not pack the keys.
The continuous control trains its own head without quantization.

| Run | Validation BPB | Test GPT BPB | Mixed text bytes |
|---|---:|---:|---:|
| Off | 3.74879 | 3.59101 | 660881 |
| Two-bit | 2.90788 | 3.08902 | 651364 |
| Continuous trained separately | 2.91163 | 3.09264 | 651132 |

Reports are in .experiments/cut100/curve/{memory,continuous}/comparison.json.
The continuous entry inside the memory report disables quantization
only at inference. The separately trained control is in the second report.
Tests check suffix independence, disabled output equality and sampled
training probabilities against the full forecast. Replay with memory off
reproduced the baseline wire exactly. Arithmetic verification uses traces.

### Corpus memory with a search-only transformer

After the cutoff event build, run these commands in order.

    python -m enwik9.sun.world prepare
    python -m enwik9.sun.world 1
    python -m enwik9.sun.world 2
    python -m enwik9.sun.world test

The first 80M transformed bytes configure a balanced binary partition
of next-byte profiles. Each split uses a principal direction, median
threshold and RAQ one-bit levels. This is a fitted address tree, not
the Laminar loss. The chronological address array stores the data.
The 255 hyperplanes alone cannot recover the byte sequence. The test
index stores 99,999,993 int32 offsets into that array. The decoder
could rebuild these from a decoded prefix. This test assumes access
to that prefix and does not implement a standalone decoder.

A seven-byte suffix selects 64 neighbors in sorted address order.
The transformer scores common-prefix lengths and two histogram backoffs.
It cannot emit a byte directly. Both seeds train from scratch for 1500
steps on the following 20M bytes against the fixed 80M index. Evaluation
extends the index to 100M before coding the next 2 MiB. The fixed control
uses only the initial score biases. Both runs passed arithmetic replay.
The learned model scored 3.21659 bits per byte alone and 634748 mixed
bytes. Fixed lookup scored 4.40708 bits per byte and 630283 mixed bytes.
Reports are in .experiments/cut100/curve/world/results.json.

### Parameter storage and learned retrieval geometry

Run after world preparation. The CPU store test and the long GPU run can
overlap. The geometry variant needs the completed store.

    python -m enwik9.sun.plane_store
    for mode in long geometry; do
        for job in 1 2 test; do
            WORLD_MODE=$mode python -m enwik9.sun.world "$job" || exit 1
        done
    done

For each block of 256 bytes the normal has coefficients w[i] equal to
byte[i] minus byte[i-1] modulo 256, starting from zero. The query vector
has ones through the desired position, then zeros. Its dot product with
the normal modulo 256 recovers the byte. The file stores all coefficients
via XZ preset 3. This reversible change of basis costs one coefficient
per byte before XZ. It is separate from the learned geometry. The file
alone restored all 100M transformed bytes and occupied 46,117,688 bytes.
Direct XZ at the same preset used 39,326,792 bytes.

The geometry experiment reconstructs values from this file and reuses
the sorted pointer index and byte permutation. It trains 64 two-bit
projections of continuation profiles jointly with the search model via
next-byte log loss and straight-through gradients. A similarity term
for the first differing context byte reranks the fixed candidates.
The lookup index and lossless storage coefficients receive no gradients.
Two seeds run sequentially to limit GPU memory.

| Search | Updates | Mixed bytes on the same 2 MiB |
|---|---:|---:|
| Fixed | 0 | 630283 |
| Original | 1500 | 634748 |
| Longer | 4500 | 631648 |
| Learned geometry | 4500 | 631496 |
| Same trained weights with geometry disabled | 4500 | 634493 |

The mixed payload excludes the prefix and all index/model storage. Check
the long and geometry results.json files under .experiments/cut100/curve/world.

### Shared reversible code

After the original world preparation run with WORLD_MODE unset, execute

    for job in train pack test fresh; do
        python -m enwik9.sun.shared "$job" || exit 1
    done

Two search transformers share 255 branch orientations trained with a
straight-through gradient on next-byte loss. The fitted splitting planes
stay fixed. Swapping child labels preserves a bijection. Training uses
the original 80M index to select candidates. After 4500 updates, packing
exports the inverse permutation and an XZ stream of the new addresses.
The 100M retrieval index is rebuilt in this address order. Ranking uses
the same eight signs for similarity at the first differing byte.
The stream carries sequence order. Branch parameters alone cannot restore it.

The prefix restored exactly from 39,415,860 bytes including the mapping,
versus 39,326,792 with direct XZ preset 3. No storage loss was optimized.
Both evaluation slices use the same frozen 100M memory and model weights.
For the fresh slice the harness shifts input positions by 32M to preserve
the forecast grid and reuse the cold-start event writer and coder interval.
Its replay receipts therefore use coordinates relative to the original cutoff.

| Actual transformed offset | Fixed | Learned without similarity | Shared |
|---|---:|---:|---:|
| 100000000 | 630350 | 630041 | 629772 |
| 132000000 | 672471 | 671801 | 671532 |

These are open segment payload bytes. All six inversions used event and
forecast traces. See .experiments/cut100/curve/world/shared/results.json
and fresh132/results.json for details.

### Joint order objective and recoverable prefix

Run after the shared experiment with WORLD_MODE unset.

    mkdir -p .experiments/prefix
    g++ -std=c++17 -O3 -march=native enwik9/raq.cpp -o .experiments/prefix/raq
    for job in train pack test fresh; do
        JOINT_ORDER=1 python -m enwik9.sun.shared "$job" || exit 1
    done
    python -m enwik9.sun.order_codec raw shared joint
    python -m enwik9.sun.order_codec attach joint
    python -m enwik9.sun.order_codec decode .experiments/prefix/joint.mapped > .experiments/prefix/restored

Training adds the sum of eight marginal bit entropies conditioned on
the previous byte to each predictor loss. This approximates a factorized
storage model. It does not differentiate through the actual range coder.
All three ORD1 files restored exactly. The entropy objective reduced
the coded address stream from 29,276,839 to 29,135,368 bytes. The local
range coder on unpermuted bytes did better at 27,884,785 bytes. ORD2
keeps those same eight verified blocks and replaces the identity table
with the learned inverse permutation. The header includes the 256-byte
table. The decoder needs the file and local raq executable only. The
addresses function reconstructs the searchable sequence. The large
pointer index is regenerated separately. The mapped blocks were compared
byte for byte with the verified raw file and the reconstructed mapping
was checked against both full XZ address streams.

| Transformed offset | Joint fixed | Shared search | Joint search |
|---|---:|---:|---:|
| 100000000 | 630364 | 629772 | 629656 |
| 132000000 | 672433 | 671532 | 671499 |

These are open, trace-assisted segments. The prefix file does not
include the segments or neural model. It stores the first 100M transformed
bytes only. Original XML restoration and full archive size remain untested.

### Adaptive memory and conditional mixer training

Start with the joint runs above and their saved traces.

    d=.experiments/adaptive
    mkdir -p "$d"
    g++ -O3 -std=c++17 enwik9/sun/recent.cpp -o "$d/recent"
    g++ -O3 -std=c++17 -I.experiments/sun/mixer enwik9/sun/mixer_trace.cpp -o "$d/record"
    python -m enwik9.sun.adaptive generate
    python -m enwik9.sun.adaptive 100 132 148
    "$d/record" .experiments/cut100/100000000.bin .experiments/cut100/curve/world/joint/search/q-100000000.f32 > "$d/states"
    python -m enwik9.sun.mix_fit train
    python -m enwik9.sun.mix_fit calibrated
    python -m enwik9.sun.mix_fit adaptive

The recent index starts empty on each slice and survives mixer resets.
It retrieves up to 64 earlier occurrences matching the last two bytes,
keeping the longest exact suffix up to seven bytes. Probabilities use
only continuations consistent with the bit prefix already decoded.
The fixed blend uses half the recent probability weighted by count/(count+8).

The training trace covers the first 524288 bytes of the 100M slice.
The two calibration networks share an initialization and training rows.
One sees native and search logits and depth. The other also sees recent
probability, support and suffix length. The frozen search models stay
unchanged. Training differentiates through all 16 mixer expert forecasts
and the final mixture with recorded historical state held fixed. This
approximates bit cost and omits gradients through future updates and
integer rounding. Maximum probability discrepancy against the recorded
stock mixer was 2.39e-7. Actual evaluation recomputes all states online
via upstream mix.cpp with local native events.

| Offset | Static | Fixed blend | Calibrated | Calibrated + recent |
|---|---:|---:|---:|---:|
| 100M (training overlap) | 629656 | 634240 | 627547 | 624301 |
| 132M | 671499 | 674093 | 670245 | 667638 |
| 148M | 639022 | 641454 | 637482 | 634339 |

All values count open arithmetic segment bytes for 2 MiB transformed
input each. Replay uses traces. The separate test below runs without them.

### Trace-free sample

    g++ -O3 -std=c++17 -I.experiments/sun/mixer enwik9/sun/stream.cpp -o "$d/stream"
    dd if=.experiments/sun/encoder/native/run/archive9.cmix.temp of="$d/sample" bs=1 skip=148000000 count=2048
    python -m enwik9.sun.stream pack "$d/sample" "$d/demo.zip"
    python -m enwik9.sun.stream restore "$d/demo.zip" "$d/restored"
    cmp "$d/sample" "$d/restored"

Restore requires the code, pinned upstream sources, compiled stream helper
and compatible CUDA/PyTorch environment. It uses only the ZIP for data,
rebuilding the sorted index from its embedded 100M dictionary. Run with
deterministic algorithms and cuBLAS workspace enabled as in stream.py.
The first attempt without deterministic settings diverged. Portability
across different devices or software versions is unverified. This test
starts with a space, regenerates neural and native probabilities and
uses a terminated local range stream. It does not reproduce the benchmark
segment protocol or reverse the source XML transform. The 767-byte stream
for 2048 bytes plus model, dictionary and packaging took 44588984 bytes.
