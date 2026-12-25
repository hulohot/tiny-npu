# Tiny NPU engineering progress: 83.4% fewer cycles per token

A numerical RTL accelerator now runs trained transformer inference with
independent fixed-point validation, on-chip greedy selection, a host-managed
K/V cache, double-buffered DDR/GEMM execution and streaming load commits.
The benchmark below is
a hardware cycle measurement, not a claim about mapped clock frequency,
physical power/area, or general language quality.

## 1. Trained next-token decoding: comparable throughput

**Workload:** pinned research-only TinyStories GPT-2 3M (8 layers, hidden
64, FFN 256, 16 attention heads, 50,257 vocabulary entries), Q4 fixed-point,
one new token at a 15-position input context, on-chip greedy selection,
actual previous RTL K/V bytes and independent layer/cache audits. The
same RTL-selected prefix, weights, data formats and outputs are used
throughout. Measured in Verilator 5.032 using the deterministic AXI model.

| Milestone | Simulated cycles/token | Reduction vs cache baseline |
|---|---:|---:|
| [#76](https://github.com/hulohot/tiny-npu/pull/76) Cached decode baseline | 9,908,916 | — |
| [#77](https://github.com/hulohot/tiny-npu/pull/77) SRAM 64-bit masked DMA writes | 7,174,976 | 27.6% |
| [#78](https://github.com/hulohot/tiny-npu/pull/78) Word-wide GEMM, transposed column loads | 3,806,260 | 61.6% |
| [#79](https://github.com/hulohot/tiny-npu/pull/79) Double-buffered vocabulary prefetch | 2,321,076 | 76.6% |
| [#80](https://github.com/hulohot/tiny-npu/pull/80) Elastic LOAD commits + aligned DDR payloads | 2,041,916 | 79.4% |
| [#84](https://github.com/hulohot/tiny-npu/pull/84) Streaming vocabulary GEMV + word-wide microcode fetch | 1,696,780 | 82.9% |
| [#85](https://github.com/hulohot/tiny-npu/pull/85) 256-beat aligned AXI4 reads | 1,696,704 | 82.9% |
| [#86](https://github.com/hulohot/tiny-npu/pull/86) Streamed quantized single-token projections | 1,606,712 | 83.8% |
| [#88](https://github.com/hulohot/tiny-npu/pull/88) Pipelined normalization for physical timing | 1,614,232 | 83.7% |
| [#89](https://github.com/hulohot/tiny-npu/pull/89) Registered COPY2D and physical SRAM mux repair | 1,630,512 | 83.5% |
| [#90](https://github.com/hulohot/tiny-npu/pull/90) Fully pipelined streamed GEMV | 1,630,752 | 83.5% |
| [#91](https://github.com/hulohot/tiny-npu/pull/91) Registered vector operands and instruction assembly | 1,639,046 | 83.5% |
| Staged tiled GEMM writeback | **1,647,986** | **83.4%** |

**6.01× equal-clock throughput for the same trained token-generation workload.**

At #79, 1,490,465 cycles overlap GEMM with DDR loading, with no unexpected
concurrent engine activity. A same-256-row-tile serial run takes 3,819,188
cycles, compared with 2,321,076 when prefetch is enabled. The table uses
the prior production 512-row serialized result at #78; the smaller tile
partition in #79 permits two buffers in the unchanged 64 KiB SRAM. The
[#80](https://github.com/hulohot/tiny-npu/pull/80) sustains one aligned 64-bit
receive/commit per data edge under an ideal source and available SRAM;
the measured trained run retains the ordinary deterministic AXI stalls.

All measured variants match the actual selected token and full K/V
contents byte for byte, with eight audited layer tensors and sixteen
K/V cache tensors per decode. See [throughput measurements](THROUGHPUT.md)
for cycle and traffic partitions, context-9 comparisons, and synthesis
smoke results. CI uses independent synthetic golden checks and does not
download model weights.

### Streaming vocabulary dot product and target of 100 tokens/s

Aligned single-row raw token-selection GEMMs with transposed weights and
K=8..64 in multiples of eight now cache the activation once and stream
eight signed products per 64-bit SRAM word, with a registered delta,
exact INT32 accumulation, and deterministic lowest-token tie breaking.
The other tiled GEMM cases are untouched. GEMV explicitly yields the
SRAM read port when microcode fetch requests it, preserving disjoint DDR
prefetch overlap. The instruction fetch assembles 16 bytes from two
aligned SRAM-word reads (three for an unaligned instruction).

Same 15-position context, exact weights and previous actual K/V bytes:
2,041,916 → 1,696,780 cycles/token (16.9% further reduction).
GEMM active cycles fell from 1,722,332 to 615,644; instruction fetch
cycles from 61,020 to 10,872. All eight layer snapshots, sixteen K/V
tensors, on-chip token 257 and actual token/cache bytes are identical.
The new path processes 402,056 vocabulary weight words and preserves
the exact DMA traffic (3,630,848 read bytes). The earlier benchmark's
aligned program and exact 2,041,916-cycle baseline were reproduced from
the original authorized quantized inputs, DDR payloads and actual cache.

The default read channel supplies a beat every three cycles. A separately
labeled optional continuous-R-beat sensitivity run of the same
instruction/data workload takes 901,672 cycles/token, with all golden
checks unchanged. At the **small 4×4 tile's** extracted 75.1467 MHz
estimate, those cycle counts project 44.3 and 83.3 tokens/s, respectively.
The latter is not a same-stall speedup or full-chip physical result.
The 100 tok/s target requires ≤751,467 cycles at 75.1467 MHz or
≥90.1672 MHz at 901,672 cycles; current read payload requires at least
363 MB/s sustained for 100 tokens/s. The full ASIC's actual routed Fmax
and DDR controller bandwidth are not yet established.

### Longer AXI4 reads: 92.6% fewer read-address transactions

The maximum aligned READ burst is now 256 beats (the AXI4 limit)
rather than 16; the 16-beat write limit, 4 KiB boundary, exact byte
tails, stable payloads and fault draining are unchanged. At context 15,
read-address transactions fall from 28,648 to 2,111 (92.6% fewer) while
read bytes and data beats are unchanged. Both old and new RTL return the
exact same actual token and K/V bytes and all independent layer audits.

The default-stall workload remains bandwidth limited: 1,696,780 to
1,696,704 cycles/token. In the separately labeled continuous-read
sensitivity, cycles drop from 901,672 to 795,720 (11.8% reduction);
AR waits in that model fall from 85,071 to 5,460. At the small compute
tile's 75.1467 MHz extracted frequency this would project 94.4 tok/s,
if the full accelerator achieved that clock and DDR service rate. The
100 tok/s performance objective remains a projected target, not a
measured full-chip result.

### Streamed quantized projection: the conditional 100 tok/s milestone

The same aligned single-row streaming datapath now supports ordinary
non-accumulating requantized projections with K=8..64 in multiples of
eight. The compact compiler can opt into physically transposed weight
bytes for eligible projections, preserving logical matrices and scales.
The dedicated output-byte register drains before completion. Prefill,
ineligible shapes, and accumulating operations retain the existing path.

At context 15, 40 existing projection matrices change only physical
layout. The 1,616 instructions and 3,630,848 DDR read bytes are unchanged.
Default-stall execution improves from 1,696,704 to 1,606,712 cycles/token
(5.3% further, 83.8% overall). The separately measured continuous-read
sensitivity improves from 795,720 to 705,784 cycles/token (11.3% further).
All eight layer and sixteen cache audits, actual token 257 and exported
K/V bytes are exact, as are the context-9 result and cache.

At the representative 4×4 tile's 75.1467 MHz typical-corner extracted
estimate, the continuous-read run projects 106.5 tokens/s while the
default-stall run projects 46.8 tokens/s. To sustain 100 tokens/s at
705,784 cycles/token requires a full-core clock of at least 70.5784 MHz
and actual memory service sufficient for at least 363 MB/s read payload,
plus protocol and system overhead. Neither full-core routed timing,
DDR service nor measured silicon performance is established by this test.

## 2. Earlier tiny GPT-2 full-vocabulary throughput

This is a **different workload**: the public, much smaller
`sshleifer/tiny-gpt2` two-layer hidden-width-2 checkpoint, prompt
IDs [15496, 995, 0], Q11 residual, full 50,257-logit output. Each row
below retains exactly the same raw logits (SHA-256 documented in
[THROUGHPUT.md](THROUGHPUT.md)). Do not multiply this speedup with the
trained 3M-model speedup.

| Milestone | Cycles | Reduction vs original |
|---|---:|---:|
| [#63](https://github.com/hulohot/tiny-npu/pull/63) Cycle-accounted profiler | 6,818,288 | — |
| [#64](https://github.com/hulohot/tiny-npu/pull/64) Skip padded GEMM operands | 3,794,508 | 44.3% |
| [#65](https://github.com/hulohot/tiny-npu/pull/65) Aligned 64-bit AXI DMA beats | 1,487,600 | 78.2% |
| [#66](https://github.com/hulohot/tiny-npu/pull/66) Pipeline DMA store byte gathering | 1,286,644 | 81.1% |
| [#67](https://github.com/hulohot/tiny-npu/pull/67) Pipeline GEMM operand byte reads | 1,189,168 | 82.6% |
| [#68](https://github.com/hulohot/tiny-npu/pull/68) Bounded AXI read bursts | 1,167,212 | 82.9% |
| [#69](https://github.com/hulohot/tiny-npu/pull/69) Bounded AXI write bursts | 1,024,584 | 85.0% |

**6.65× equal-clock throughput** for identical full-logit output at #69.
[#70](https://github.com/hulohot/tiny-npu/pull/70) added a different
output mode: 513,180 cycles and a four-byte on-chip selected token rather
than 201,028 full-logit output bytes, with the same argmax (16046).
That is an additional ~2× improvement for greedy selection, not an
identical-output comparison.

## 3. Architecture and verification milestones

| PR(s) | What became possible |
|---|---|
| [#43](https://github.com/hulohot/tiny-npu/pull/43), [#44](https://github.com/hulohot/tiny-npu/pull/44) | Stable CI installer; real 128-bit microcode fetch stride, program length bounds and regression failures propagate. |
| [#45](https://github.com/hulohot/tiny-npu/pull/45), [#46](https://github.com/hulohot/tiny-npu/pull/46) | SRAM-connected vector ADD/MUL/COPY and byte-accurate AXI DMA with stalls, unaligned transfers, guards and response-fault handling. |
| [#47](https://github.com/hulohot/tiny-npu/pull/47)–[#50](https://github.com/hulohot/tiny-npu/pull/50) | Signed tiled INT8 GEMM / INT32 accumulation and requantization; fixed-point GELU, affine LayerNorm, causal and unmasked softmax. |
| [#51](https://github.com/hulohot/tiny-npu/pull/51)–[#54](https://github.com/hulohot/tiny-npu/pull/54) | Independent numerical transformer block, compiler and raw weight packing, multihead attention, real toy checkpoint. |
| [#55](https://github.com/hulohot/tiny-npu/pull/55)–[#57](https://github.com/hulohot/tiny-npu/pull/57) | Mixed Q10/Q11 residual precision, full vocabulary numerical validation and actual RTL-token host autoregression. |
| [#58](https://github.com/hulohot/tiny-npu/pull/58), [#59](https://github.com/hulohot/tiny-npu/pull/59) | Real synchronous SRAM instruction storage and AXI-Lite control/status protocol. |
| [#60](https://github.com/hulohot/tiny-npu/pull/60)–[#62](https://github.com/hulohot/tiny-npu/pull/62) | Target-independent synthesis and static array/wrapper banks; coarse cell count 92,619 → 17,598 → 5,230 (not mapped area). |
| [#63](https://github.com/hulohot/tiny-npu/pull/63)–[#70](https://github.com/hulohot/tiny-npu/pull/70) | Profile-led throughput and on-chip argmax; see exact toy benchmark above. |
| [#71](https://github.com/hulohot/tiny-npu/pull/71), [#72](https://github.com/hulohot/tiny-npu/pull/72) | Reused layer and matrix/head scratch; 12-layer synthetic stack fits, then full 50,257-row vocabulary with 8-layer 64-wide model shape. |
| [#73](https://github.com/hulohot/tiny-npu/pull/73) | Actual pretrained TinyStories GPT-2 3M model imported with pinned hashes and weights-only loading; all eight layer outputs and token checked. |
| [#74](https://github.com/hulohot/tiny-npu/pull/74), [#75](https://github.com/hulohot/tiny-npu/pull/75) | COPY2D batched head copies reduce the two-token trained instruction count 1,884 → 1,372; verified eight-token prompt and actual autoregressive text. |
| [#76](https://github.com/hulohot/tiny-npu/pull/76) | Functional K/V cache reuses actual RTL-produced bytes and computes one new token after prefill. Eight generated tokens verified, total sequence 16; synthetic attention separately reaches input context 16. |
| [#77](https://github.com/hulohot/tiny-npu/pull/77)–[#79](https://github.com/hulohot/tiny-npu/pull/79) | 64-bit byte-enabled SRAM, contiguous word-wide GEMM reads, hazard-checked overlap with double-buffered vocabulary weight loads, capacity unchanged. |
| Streaming DDR + alignment | One-beat elastic receive/commit buffer, exact masks and fault drain, padding-free bus accesses to aligned weight tiles, unchanged numerical results. |
| Streaming vocabulary GEMV | Eight parallel signed dot-product lanes with pipelined delta, bounded aligned one-row fast path, word-wide microcode fetch and deliberate read-port yielding for real DMA overlap. |

At #76, the trained model generated "Once upon a time, there was a little
girl named Mia. She had a" using its own emitted tokens and cached state.
All eight selections, 64 layer snapshots, and 128 cache tensors matched
the fixed-point reference exactly. Independent FP64 selected the same
token on five of eight steps; bit-exact fixed-point verification does
not imply floating-point equivalence.

## 4. Reproduce and interpret

Normal CI and reproducible local regressions:

```bash
cmake -S sim/verilator -B sim/verilator/build
cmake --build sim/verilator/build -j8
ctest --test-dir sim/verilator/build --output-on-failure
make benchmark-deterministic
```

With the pinned local checkpoint described in the [README](../README.md),
run the trained path (new output directory per launch):

```bash
python -m python.tools.rtl_tinystories_generate tinystories-local \
  sim/verilator/build/test_npu_packed benchmark-story \
  --prompt "Once upon a time, there was a" --steps 8 \
  --kv-cache --prefetch-vocab
```

Inspect `generation.json` and each step's `rtl.log` for actual token,
pre/post cache length, cycles, engine occupancy, overlap, and
transaction counts. The last input is a 15-position context; final text
length is 16. Reference output is used only for checking, not selection.
Model and derived weight images stay local. For historical reproduction,
check out the associated milestone and use its original flags.

## Hardware-oriented arithmetic refinements

LayerNorm and softmax emit signed/unsigned 8-bit values, so they do not
need general full-width integer division. The bounded divider detects
saturation, evaluates only seven restoring quotient bits, and rounds
exactly to nearest-even. LayerNorm's sums, sum-of-squares, centered
activation and affine numerator are sized for the supported INT8 input
range and hidden width. This is an area-oriented RTL change with no extra
engine states; physical resource, frequency and area claims require mapping.

Verification: 212,534 directed/random quotient checks, all 23 RTL regression
tests, all 16 deterministic benchmark binaries matching on three runs, and
the FSM coverage check passed. Two actual trained TinyStories cached decode
fixtures (9- and 15-position contexts, the older identical 512-row serialized
programs compared on both the #80 baseline and revised RTL) returned
identical token IDs, all layer/cache snapshots, DMA profiles and cycle
counts: 3,216,168 and 3,248,660 cycles, respectively. These are deliberate
apples-to-apples numerical equivalence checks, distinct from the optimized
prefetch throughput benchmark above. No claim of a new cycle speedup.

## Physical mapping: first FPGA resource baseline

The [ECP5 mapping flow](FPGA.md) preserves the complete default 16×16
array, 64 KiB SRAM and live core interfaces. It infers 64 block RAM
primitives and maps 128 of the 256 array multipliers to hard DSPs.
The full design needs 120,848 pre-pack logic + carry LUTs versus 83,640
available on the representative ECP5-85F (144%). This is a useful mapped
resource result, **not a fitting implementation or routed frequency**.
No board bitstream, FPGA timing closure, or ASIC physical area is claimed.
The flow includes a mapping-only mode and rejects impossible routing
when the LUT capacity bound is exceeded.

## First open-PDK silicon layout

The [OpenROAD SKY130 physical design milestone](ASIC.md) generated a
real routed GDS of the existing 4×4 compute partition: 16 MACs,
0.282221 mm² die geometry, 75.1467 MHz extracted typical-corner Fmax,
zero setup/hold violations at a 25 MHz constraint, and zero final
OpenROAD detailed-router violations. This is a partition result, not
the full 16×16 NPU's frequency or foundry signoff. The full 256-MAC
core has been mapped with exactly 32 real 2 KiB dual-port SRAM macros
and has 11.852116 mm² summed cell area; the physical implementation is
still in progress. The verified memory-wrapper regression exercises
all macros and back-to-back transactions. See the linked document for
reproduction commands, layout images, and fabrication prerequisites.

## Remaining work

- Physical SRAM macro/FPGA BRAM mapping, target clock constraints, place
  and route, Fmax, resource/area/power, and board-level validation.
- Longer contexts, cache residency across launches, append-only DDR cache
  updates, and a more general hardware scheduling/runtime.
- Larger model shapes, precision calibration, quality evaluation, and
  reductions in model weight traffic. The current trained model is a
  research checkpoint, not a production-scale LLM.


### Timing-driven normalization repair

The first full placed design identified LayerNorm and softmax output
arithmetic as the dominant paths. Pipelining exact arithmetic and
banking the exp LUT reduces isolated gate-only paths (not full-core
routed timing); [ASIC timing evidence](ASIC.md) gives details. It adds
0.47% cycles to the directly comparable stalled 15-position trained
decode, and 1.06% to the continuous-read sensitivity (713,248 cycles).
All independently audited tensors and actual cache/token bytes match
the same-fixture #86 replay. The new required full-core frequency is
71.3248 MHz for 100 tok/s at sufficient memory service. At the
representative 75.1467 MHz small-tile clock, the conditional rate
would be 105.4 tok/s, not measured full-core throughput.

### SRAM feedback-path timing experiment

Full #88 placement confirms a 2.38× estimated Fmax improvement
(10.58 → 25.17 MHz), but the critical path now crosses the SRAM
read mux, unregistered COPY2D feedback and SRAM write mux in half
a clock cycle. A captured COPY2D byte and locally selected SRAM
byte lanes break that direct feedback path. A new physical run
is required to establish any resulting clock improvement. The
registered-copy latency adds 1.01% stalled cycles and 2.30%
continuous-read cycles versus #88; 729,628 continuous cycles
requires at least 72.9628 MHz for the conditional 100 tok/s target.
All 24 RTL tests and 2,052 real-macro behavioral checks pass.
The eight generated tokens and all independent layer/K/V audits
remain unchanged.

### Streamed GEMV pipeline

The SRAM repair placement estimates 26.34 MHz with just two setup
violations at 40 ns, versus 79 before it. The remaining half-cycle
path is Port B macro read through the GEMV dot-product tree. The
new pipeline separates operand capture, products, pair sums, delta,
row accumulation and final compare/quantization. Independent tests
prove 17 back-to-back one-word rows at one read and one write per
cycle, and correct final drain/dependent COPY. All 24 tests pass.
The same actual cached trained token now uses 1,630,752 stalled
cycles and 729,892 continuous cycles; all four #89/new same-fixture
replays preserve exact output/cache bytes. This adds only 0.015%
and 0.036% cycles respectively; a full physical re-evaluation
remains necessary.

### Vector and fetch capture

The GEMV pipeline has zero setup/hold violations at 40 ns in both
placement and CTS, with estimated 29.29 MHz post-CTS. Vector
arithmetic and instruction assembly still span half-cycle macro
read paths. Register the vector operands and accepted instruction
word; use direct capture for ordinary linear COPY. All 24 regressions
pass, including in-place and forward-overlap vector operations and
instructions at seven unaligned lanes spanning a 4 KiB bank boundary.
The same actual trained cached decode now uses 1,639,046 stalled and
738,762 continuous cycles; token/cache outputs match prior RTL
byte for byte. This adds 0.51% and 1.22% cycles, respectively,
with a conditional 100 tok/s target of 73.8762 MHz. New physical
results and route completion are still needed.

### Staged tiled writeback and routability

The first #90 full-core global route completes, with 402,929 routed
nets and 30.87 m of estimated wire, yet residual route congestion
and antenna violations remain; post-global-route timing estimate
is 21.11 MHz. #91's compact placement/CTS estimate is 27.62 MHz.
Its longest full-cycle path runs through tiled output selection,
requantization and SRAM write steering. Stage result addresses,
sums, scaling and output formatting; enlarge macro routing corridors
with a 36 mm² feasibility die and enable CTS/incremental route repair.
The 26.24 mm² compact experiment remains reproducible. All 24 RTL
regressions pass; 3,850 exact ordered tiled output-byte writes
and guards are checked, as is the existing one-word/cycle GEMV.
The same final trained cached decode adds 0.55% stalled and 1.19%
continuous cycles versus #91, with identical token/cache bytes.
The 8-token prefill takes 7.06% more cycles. Conditional 100 tok/s
now requires 74.7590 MHz. New physical evaluation remains pending.

### Wider words and a reachable full-core clock target

The roomy #92 full-core global route estimates 39.97 MHz with
zero setup/hold violations at 40 ns, and 99.91% less wire
overflow than #91's compact route. Detailed routing is pending.
At this clock the 64-bit path cannot supply 3.63 MB per token
fast enough. Extend the data path to selectable 64/128/256-bit
words and 8/16/32 GEMV lanes, preserving 64 KiB, all numerical
formats and byte addresses. The 256-bit final cached decode is
582,303 stalled and 358,347 continuous cycles; actual trained
token/cache outputs match the complete 64-bit generation.
That is 94.1% fewer cycles than the first cached baseline
(17.02x equal-clock throughput with a wider memory interface),
and cuts the conditional full-core 100 tok/s clock threshold
from 74.76 to 35.83 MHz. The new ASIC flow explicitly targets
27.5 ns, and actual timing and GDS remain pending.

### Full-core SKY130 milestone reached

The final 36.0 mm² [routed engineering implementation](https://github.com/hulohot/tiny-npu/actions/runs/51859721192)
contains all 256 MACs and 32 SRAM macros (64 KiB), with actual GDS,
zero router DRC markers across 16 overlapping regions, and positive
setup (+1.1354 ns) and hold (+0.0621 ns) WNS at 27.5 ns (zero endpoint
violations and TNS). The typical extracted Fmax is 38.87 MHz,
projecting **108.5 tok/s** with continuous eligible DDR beats,
or 101.5 tok/s at 27.5 ns. The stalled case projects 66.8 tok/s
at Fmax. This is the same bit-exact trained-model workload with
94.1% fewer stalled cycles/token. The 5% smaller 34.2 mm² die
also passes timing, projecting 101.7 tok/s, with one residual
router spacing marker. See [ASIC](ASIC.md) for exact artifacts,
physical experiments, and distinctions from foundry signoff.

Remaining work: 122 antenna-violating nets on the roomy layout,
foundry DRC/LVS, multicorner and power/IR/EM signoff, actual external
DDR controller/board validation at ≥363 MB/s read payload plus
overhead, and hardware measurement. The project has demonstrated
a viable engineering layout and a conditional throughput target,
not manufactured silicon.
