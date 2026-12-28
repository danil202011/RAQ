# RAQ2 and exact Wikipedia compression

## What the repository actually reconstructs

The audio path in [raq_codec_24k.py](../raq_codec_24k.py) maps pairs of
mel frames to Haar coordinates. Each learned code supplies a local precision,
force, transport and gates. SingleRAQString.decode assembles a block
tridiagonal system and solves it by Cholesky elimination and back substitution.
The same code can reconstruct different vectors because its neighbors change
the solution. Later stages code the remaining residual. The learned refinement
and vocoder also contribute to the perceived quality.

The [universal 1D path](../raq2/solvers.py) uses a cheaper approximation.
It selects a basis, fits channel predictors, allocates a budget according to
the marginal reduction in innovation MSE, gates poor predictions, normalizes
the residual by its local RMS, and feeds reconstructed Lloyd–Max values back.
RTS smoothing is optional. Its reported rate omits fitted parameters and local
RMS values. Its gate needs the current vector. A standalone decoder needs
these quantities transmitted or reproducible. Even exact E8 unwrapping
recovers a fine lattice point under a prediction-error condition. Recovering
the original input additionally requires an injective mapping or corrections.

[Theory §9.1](../THEORY_UNIVERSAL.md) compares **distortions at a fixed
rate** under a high-rate Gaussian model. Under D proportional to 2^(-2R),
a 16-fold distortion gain corresponds to two bits per coordinate saved at
equal distortion within that approximation. It gives no lossless file ratio.
See [Gaussian rate distortion](https://web.stanford.edu/class/ee398a/BookWiegandSchwarz.pdf#page=101)
and [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668).

## Test the graph before the quantizer

Run from the repository root using the project Python environment.

    unzip -p enwik9.zip enwik9 > /tmp/enwik9.raw
    python -m enwik9.geometry < /tmp/enwik9.raw

The diagnostic fits a scalar transport on the first 250,000 bytes and
evaluates the next 250,000 online. Each byte is a categorical one-hot vector
centered on the training frequency vector. Connect position t to the last
position j with the same preceding k bytes. The target at j is already
decoded. Fit rho = sum(dot(x_t,x_j))/sum(dot(x_j,x_j)) on matched pairs.
Report 1 - sum(||x_t-rho*x_j||²)/sum(||x_t||²) on matched test pairs only.
k=0 uses j=t-1.

| k | Coverage | Exact copy | Energy reduction |
|---:|---:|---:|---:|
| 0 | 100% | 5.5% | ~0% |
| 2 | 99.6% | 40.1% | 13.6% |
| 4 | 91.3% | 59.4% | 32.7% |
| 8 | 47.5% | 70.7% | 47.6% |
| 16 | 13.2% | 88.5% | 77.2% |
| 32 | 5.3% | 94.2% | 88.2% |

### Proposed experiment

Use the graph to reconstruct a distribution over the next byte. For each
suffix length, form a node from historical continuation counts. Each decoded
bit constrains probability mass on one half of a byte-prefix partition.
Along the suffix chain, smooth noisy estimates toward shorter contexts.
For a given bit prefix, let m_k be an empirical smoothed log-odds and
w_k its estimated precision. Solve the small tridiagonal system minimizing

    sum_k w_k (z_k - m_k)^2 + sum_k g_k (z_k - z_previous)^2

Use disjoint occurrence sets for local estimates to avoid counting the same
observation at every order. Estimate link strength g from past disagreement,
weakening links at changes in continuation statistics. Include a root prior.
Use the finest supported sigmoid(z) for arithmetic coding. Update after
decoding each bit. Compare to hard longest match, ordinary count interpolation,
and the existing mixer on identical slices. The graph probe alone cannot
establish an improvement over a match model.

Apply §7.1 to the state memory budget. For a Bernoulli logit perturbation e,
expected extra bits under the original probability p are approximately
p(1-p)e²/(2 ln 2). Weight each channel's water-filling gain by visit frequency,
this curvature and squared sensitivity of the output logit to the channel.
Validate by actual held-out log loss, especially for rare large errors.
Keep the unquantized graph as a control. Compare at equal memory and include
all transmitted parameters. This graph solver remains a research proposal.

## Existing experimental codec

    g++ -O3 -march=native -std=c++17 enwik9/raq.cpp -o /tmp/raq
    python -m enwik9.fit < /tmp/enwik9.raw > /tmp/model
    python -m enwik9.fit --static < /tmp/enwik9.raw > /tmp/static
    /tmp/raq c /tmp/model < /tmp/enwik9.raw > /tmp/wiki.raq
    /tmp/raq d < /tmp/wiki.raq | cmp - /tmp/enwik9.raw
    python -m unittest enwik9.test_codec

The prototype fits square-root left/right neighbor profiles on the first
MiB. Four PCA channels use the repository's allocator and codebooks.
The archive includes fixed-point projections and parameters. C++ computes
a four-bit innovation index after decoding each byte, so the gate and RMS
are shared. Recent indices select count tables and mixer weights. A binary
range coder preserves every byte. The baseline command replaces
`c /tmp/model` with `baseline` to hold index history at zero and omit
parameters. Static sets AR coefficients to zero with the same allocation.
The program buffers the entire input and output and uses 544 MiB of
prediction tables. Maximum raw size is one billion bytes.

Measured archive bytes, with fresh context tables per slice and one model
fitted on the file prefix. The first slice overlaps fitting.

| Offset | Input bytes | Baseline | Static | Temporal |
|---:|---:|---:|---:|---:|
| 0 | 10,000,000 | 2,068,198 | 2,068,152 | 2,068,504 |
| 500,000,000 | 10,000,000 | 612,854 | 612,066 | 611,490 |

The temporal archive round-tripped on the first slice. These are exploratory
results only. The full enwik9 archive has not been measured.

## PyTorch graph and hyperplane experiment

[planes.py](planes.py) implements the suffix experiment above, separately
from the C++ codec. Run it on the uncompressed file.

    for offset in 0 250000000 500000000 750000000; do
        python -m enwik9.planes /tmp/enwik9.raw --device cuda --offset "$offset"
    done
    python -m enwik9.planes /tmp/enwik9.raw --verify 128
    python -m unittest enwik9.test_planes

Each run freezes a 1 MiB reference, fits on the following 128 KiB and
measures the next 128 KiB. Sorted packed suffix/byte keys let PyTorch
query all bit positions in parallel. Each query uses six past bytes and
only the already decoded high bits of the target. Subtracting successive
nested counts assigns each reference observation to exactly one order.

Graph mode eliminates a chain of seven nodes, retaining the precision and
mean of each quadratic message. A learned link depends on support and
disagreement. The local precision is capped log support. Plane mode uses
an affine correction to the deepest supported logit. A small network
maps support and disagreement to eight convex weights. They mix the
normals and offsets of eight learned planes acting on log odds and signs.
Both mode replaces the deepest logit with the graph solution. These are
conditional decision planes. No plane ID is transmitted.

| Predictor | Total payload bytes | Bits per target byte |
|---|---:|---:|
| Longest | 150,131 | 2.2908 |
| Count interpolation | 135,290 | 2.0644 |
| Graph | 126,214 | 1.9259 |
| Fixed plane | 136,539 | 2.0834 |
| Configured plane | 122,427 | 1.8681 |
| Graph + configured plane | 121,638 | 1.8560 |

These are arithmetic-coded conditional payloads on 524,288 target bytes.
Reference, fitting block, weights, lengths and decoder are excluded.
The static reference also omits exact matches in the fitting and test blocks.
These scores cannot be compared directly to standalone archive sizes.
The graph saved 789 bytes over configured planes across four runs.
Its 21 extra float32 parameters would cost 84 bytes per run if sent directly.

The verification option regenerates predictions serially on CPU using
the trained weights and checks decoding on a short test prefix. It uses
a separate CPU encode because batched GPU rounding can differ from serial
CPU rounding. The GPU payloads have not been independently decoded.
A portable archive would need reproducible inference and a defined method
of sharing the model and reference.

## Learned block representations and a complete archive

[semantic.py](semantic.py) trains a convolutional encoder and a 128-unit
byte GRU. Each 256-byte block yields eight binary coarse projections. Four
64-byte spans each supply two more signs after subtracting the coarse
estimate. Adaptive mode generates the two local plane normals from the
coarse signs. Two residual corrections bring the local estimates closer to
the signed planes, with elastic links weighted by neighboring code agreement.
The decoder receives the reconstructed vectors and the preceding literal bytes.
Training uses a straight-through gradient and byte cross entropy. The
transmitted rate is constant for a given mode. No labels or semantic
pretraining were used, so the latent variables may encode surface statistics.

The first 40-bit prototype had seven constant coarse signs on validation.
With a 16-bit budget and batch normalization before the sign operation,
the adaptive model used 218 distinct coarse codes on the separate test slice.

### Reproduce

From the repository root with the project Python environment active, use
the raw file produced by the geometry example. Local checkpoints are in
`enwik9/weights` (ignored by Git). The training command rebuilds them
in a separate directory. A CUDA GPU is optional.

    python -m enwik9.semantic /tmp/enwik9.raw /tmp/srq-models --device cuda
    dd if=/tmp/enwik9.raw of=/tmp/srq-test bs=1M skip=100 count=1
    python -m enwik9.semantic_eval /tmp/srq-test /tmp/srq-models
    for m in base fixed adaptive prior; do
        python -m enwik9.semantic_codec "$m" /tmp/srq-test "/tmp/$m.srq" --weights /tmp/srq-models
        python -m enwik9.semantic_codec decode "/tmp/$m.srq" "/tmp/$m.raw"
        cmp "/tmp/$m.raw" /tmp/srq-test || exit 1
    done
    python -m unittest enwik9.test_semantic

Training used the first 8 MiB, 4,000 batches of 32 random blocks per
model and one seed. The next 128 KiB was used for development. The table
uses a separate 1 MiB starting at 100 MiB. All four archives decoded
exactly in a fresh process. Values are bytes, including a 17-byte header.

| Mode | Compressed parameters | Codes | Arithmetic stream | Archive |
|---|---:|---:|---:|---:|
| Base GRU | 460,049 | 0 | 317,164 | 777,230 |
| Fixed planes | 462,153 | 8,192 | 312,549 | 782,911 |
| Adaptive planes | 465,985 | 8,192 | 313,705 | 787,899 |
| Previous block | 612,199 | 0 | 317,595 | 929,811 |

The previous-block mode runs the concept encoder on decoded history in
up to 128 independent contiguous runs. Each starts with zero history.
It embeds the analysis weights and normalization statistics in the archive.
Other modes only embed synthesis parameters. In development the previous
block mode achieved 2.471 versus 2.481 bits per byte for base in ideal
cross entropy. That advantage did not persist on the separate slice.

Permuting concept codes between test blocks increased adaptive residual
cross entropy from 2.391 to 2.582 bits per byte. This establishes dependence
on the codes, without identifying what they represent. The fixed version
saved 4,615 arithmetic bytes and spent 8,192 code bytes. Even with free
decoder weights this configuration loses to base.

The archive uses CPU inference in the same PyTorch environment at both
ends. It embeds model parameters, not the Python runtime or decoder code.
Floating point results can vary between platforms. Use trusted experimental
files only. The encoder buffers the input and arithmetic bits in memory.
This implementation is intended for bounded tests, not a full enwik9 run.

## Pretrained text vectors and shared plane codes

[embed.py](embed.py) mean-pools masked token states from
[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
into one normalized 384-dimensional representation per 256 bytes. UTF-8
replacement and tokenizer truncation affect the analysis view only.
[concept_fit.py](concept_fit.py) learns four normalized binary projections
and four 64-dimensional vectors added to the frozen GRU inputs. It uses
the first 8 MiB for fitting. The control replaces text embeddings with
square roots of normalized byte frequencies. The projection signs train
with straight-through gradients. Only the synthesis vectors, quantized
to signed bytes with one scale, are required for decoding.

Three choices were tested on four concatenated 1 MiB slices at offsets
100, 250, 500 and 750 MiB. Positive values below are estimated bytes
saved versus the frozen GRU, including code streams but before the
264-byte adapter and framing. Estimates use cross entropy, without
the integer arithmetic coder rounding.

| Sign selection | MiniLM | Byte counts |
|---|---:|---:|
| Direct, one sign pattern per block | -5,752 | -5,148 |
| Majority signs per variable run or skip | 1,143 | 1,657 |
| Minimum estimated cost per variable run | 1,700 | 2,145 |

The direct estimate uses the smaller of packed signs and zlib-compressed
XOR changes, plus one flag byte. [runs.py](runs.py) uses dynamic programming
to minimize residual costs plus eight bits per run. Each run byte selects
one of 16 sign patterns or the unconditioned GRU and one of 15 lengths
from 1 to 16,384 blocks in powers of two. Majority mode uses the sign
vote in that run, with ties going to zero, or the GRU alone. Full search
tries all 17 choices. This lets separated passages reuse the same learned
vectors without transmitting a document dictionary. Full search only needs
MiniLM during training. It is substantially more expensive than direct
selection and can choose a code unrelated to the encoder's semantic label.

### Actual archives

The 1 MiB slice at 100 MiB was encoded and decoded in separate processes.
All three neural archives include the same 460,049 bytes of base weights.
The two adapters include a scale and run stream length. Files were verified
with cmp. The Python decoder and dependencies are excluded.

| Model | Adapter and runs | Archive bytes |
|---|---:|---:|
| GRU | 0 | 777,230 |
| MiniLM trained, full search | 264 + 165 | 777,068 |
| Byte counts, full search | 264 + 246 | 777,052 |
| xz -9 | — | 320,632 |

This is a small gain from reusing codes. The experiment does not demonstrate
a semantic advantage or a full-corpus record. The test slices were also used
to explore the choice of run coding. A fresh evaluation would need new slices.

### Reproduce

The local workspace has compact adapters in the Git-ignored weights directory.
The archive commands need only the project dependencies and a base checkpoint.

    python -m enwik9.semantic_codec base /tmp/srq-test /tmp/mini.srq --weights enwik9/weights --adapter enwik9/weights/mini.pt
    python -m enwik9.semantic_codec decode /tmp/mini.srq /tmp/mini.raw
    cmp /tmp/srq-test /tmp/mini.raw
    python -m unittest discover -s enwik9 -t .

For refitting, place config.json, tokenizer.json and model.safetensors
from the linked model in /tmp/minilm. The embedding step additionally
uses transformers 4.51.3, tokenizers 0.21.4 and safetensors. The two
fitting commands save the evaluation costs alongside the adapter.
Use the same frozen base checkpoint in fitting and encoding.

    python -m enwik9.embed /tmp/minilm /tmp/enwik9.raw /tmp/vectors.pt
    python -m enwik9.concept_fit /tmp/enwik9.raw /tmp/vectors.pt /tmp/mini.pt
    python -m enwik9.concept_fit /tmp/enwik9.raw /tmp/vectors.pt /tmp/hist.pt --control
    python -m enwik9.runs /tmp/mini.pt /tmp/hist.pt

## Upstream mixer experiment

See [Eternal Sunshine integration](sun/README.md) for the readout extension,
reduced transformer benchmark, reader packaging and limitations.

## Searching for concepts with the v1 audio geometry

[search.py](search.py) adapts SingleRAQString.encode in
[the audio codec](../raq_codec_24k.py). Here a query represents a **completed**
256-byte block. Its selected plane identifies a memory of past continuations
used to predict the following block. The search has no lookahead. Neither
the current block's signs nor its optimal predictor are supplied to the
decoder. This experiment evaluates prediction cost only.

[search_features.py](search_features.py) collects two kinds of evidence.
It averages the base GRU hidden states over each completed block and
measures the cost of the same block under each of 16 adjustments from
the MiniLM-trained adapter plus the unmodified GRU. The second query
representation comes from the earlier MiniLM embedding experiment.
These are independent block representations. Computing them in parallel
is an evaluation shortcut.

### Search

1. Project to 16 coordinates and cluster the reference queries into 64
   neighborhoods. In each, use the eight least variable orthogonal axes
   as normals U, with offsets given by projecting the center c.
2. Shortlist six sheets using squared normal distance plus 0.15 times
   squared tangential distance. Keep nearest-center and first-sheet controls.
3. For each candidate solve for a reconstruction r that minimizes
   `||r-x||² + g ||r-prev||² + 5 ||Uᵀ(r-c)||²`. The gate g decreases
   with the change in the observed vector x. The orthonormal normals give a
   closed form. Rerank by reconstruction error, change mismatch and a small
   switching penalty. This uses identity transport and omits the audio
   lookahead, shock dictionary and backward pass.
4. Predict using the most economical continuation action in the retrieved
   memory. The online version sums the last 32 matching continuation losses
   with eight times the mean loss of the latest 128 blocks. It excludes
   the current outcome. A recency-only control ignores the matching history.

### Results

Four 1 MiB slices start at offsets 100, 250, 500 and 750 MiB. Fixed-bank
search fitted on the initial 8 MiB saved an estimated 1,162 bytes for GRU
reranking versus 1,151 for centers. This excludes the fitted bank's cost.

The online variant uses each slice's first 256 KiB for fitting the bank and
warming its history. It measures the remaining 768 KiB per slice. The
predictive variant first fits a ridge projection from past state to relative
next-block costs on that same warmup. Estimated bytes saved versus the
unmodified GRU over the 3 MiB scored are below. Higher is better.

| Query | Recency alone | Centers | Sheets | Sheets + reranking |
|---|---:|---:|---:|---:|
| GRU | 808 | 1,582 | 1,535 | 1,464 |
| MiniLM | 808 | 1,507 | 1,452 | 1,410 |
| GRU with predictive projection | 808 | 1,588 | 1,574 | 1,514 |

The 500 MiB slice supplied about 571 of the 657 extra bytes saved by GRU
reranking over recency. Results vary substantially by region. These are
cross-entropy estimates from replay, excluding weights, code and rounding.
No standalone archive was produced for this experiment. A real decoder
would need to reproduce the bank and the candidate scores deterministically.
Recomputing all 17 forecasts for completed blocks would be expensive.

Run from the root with the earlier MiniLM vectors and GRU checkpoints.

    python -m enwik9.search_features /tmp/enwik9.raw /tmp/search.pt
    python -m enwik9.search /tmp/search.pt /tmp/vectors.pt
    python -m enwik9.search /tmp/search.pt /tmp/vectors.pt --online
    python -m enwik9.search /tmp/search.pt /tmp/vectors.pt --predictive
    OMP_NUM_THREADS=1 python -m unittest enwik9.test_search

## Tiny next-plane predictor

[pointer.py](pointer.py) tests a decoder-side transition model. The current
sheet and previous reconstruction yield a 16-coordinate estimate. Normalize
its RMS and clamp the coordinates. A 64 by 16 signed int8 matrix predicts
a distribution over the next 64 sheets. After the next block is available,
update the corresponding softmax gradient using a rounded, saturating step.
The matrix starts at zero and takes 1,024 bytes in RAM. The independent
recent-successor control uses four uint8 IDs per sheet (256 bytes).
The experimental harness keeps both for the hybrid comparison.

For each destination, track a decayed sum of the 17 observed action costs
relative to the base GRU, smoothed with eight pseudo-observations from
recent global history. Choose the action minimizing expected cost over the
predicted destination distribution. The direct baseline uses the previous
search experiment's continuation table. The raw control keeps the plane IDs
and replaces only the pointer's reconstructed input with its original query.
The hard control uses only the single most probable destination.

Estimated savings in bytes versus the base GRU with 256 KiB warmup per
1 MiB slice. The fresh slice begins at 640 MiB. Higher is better.

| Prediction | Four earlier slices, 3 MiB scored | Fresh 768 KiB |
|---|---:|---:|
| Direct retrieval | 1,464 | 309 |
| Recent successor IDs | 1,500 | 314 |
| Most likely next plane | 1,524 | 321 |
| Weighted destinations, original query | 1,627 | 342 |
| Weighted destinations, reconstructed query | 1,626 | 346 |

The pointer fits online from previously decoded blocks, with zero transmitted
weights. The plane bank, action histories, base GRU and working tensors
require additional memory. This is a causal replay of cross entropy. It
does not include decoder code, weights or rounding, and is not an archive
size. The benefit of reconstructing the query itself remains inconclusive.

    python -m enwik9.pointer /tmp/search.pt
    python -m enwik9.search_features /tmp/enwik9.raw /tmp/fresh.pt --offset 640
    python -m enwik9.pointer /tmp/fresh.pt
    OMP_NUM_THREADS=1 python -m unittest enwik9.test_search enwik9.test_pointer

## Full enwik9 transition experiment

[transitions.py](transitions.py) learns signed int8 coefficients for each
plane. The full run uses eight incoming coordinates along each destination's
tangent basis. Scoring projects the current reconstruction into that basis.
The tangent matrix T also represents the normal projector I - T Tᵀ, so
the search need only retain one basis. The reference pointer uses 16
coordinates per destination. Both start with zero weights.

The full run processed 1,000,000,000 bytes in 954 windows. Each window
after the first fits its bank and warms the predictor on the preceding
256 KiB. Only the first 256 KiB of the file uses unconditional startup.
The base network had trained on the first 8 MiB of this file.

| Predictor | Learned transition bytes | rANS payload bytes |
|---|---:|---:|
| Base GRU | 0 | 304,083,147 |
| Pointer | 1,024 | 303,627,613 |
| Tangent | 512 | 303,647,448 |

[Window measurements](full_payloads.txt) list zero-based index and the
three lengths in table order. These include four bytes of final state per
stream per window, excluding model, decoder and framing. The rANS pass
inverted every interval using the same forecasts. It did not independently
regenerate predictions from a standalone archive. The 512-byte reduction
is in learned coefficients only. This experiment runs both predictors and
does not measure isolated differences in process memory.

| Stage | Peak process RSS (KiB) | PyTorch peak allocated GPU bytes |
|---|---:|---:|
| Features | 1,350,452 | 426,372,096 |
| Replay | 807,652 | 0 |
| Payloads | 1,677,600 | 356,863,488 |

Stages overlapped. Peaks are per process. For reproduction use PyTorch
with CUDA, Numba and Triton, and fresh temporary directories for each run.
The features stage reuses any existing numbered files.

    python -m enwik9.full_features /tmp/enwik9.raw /tmp/features
    python -m enwik9.full_replay /tmp/features /tmp/routes
    python -m enwik9.full_payload /tmp/enwik9.raw /tmp/routes /tmp/payload.txt
    OMP_NUM_THREADS=1 python -m unittest enwik9.test_transitions
