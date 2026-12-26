# Qwen2 scaling roadmap: full-width RMSNorm substrate

This milestone does not run a Qwen2 checkpoint. The official Qwen2-0.5B
configuration has hidden size 896, 14 query heads of width 64, two shared
KV heads, FFN width 4864, and 24 transformer layers. The previously tested
Llama compiler remains limited to hidden width 64.

## Wide signed Q4 RMSNorm

The existing LAYERNORM opcode 0x06 with flags 4 selects RMSNorm. Widths
1..64 still use the original buffered normalization core; widths 65..1024
select a new SRAM-backed Q4 RMS path. It streams the row in two passes:
first accumulate signed squares, then compute a 34-bit restoring square
root and reread each activation and gamma for rounded division. There is
no row-sized register buffer. The second pass writes one element at a
time; exact in-place or disjoint out-of-place buffers are supported. Shifted
overlap, gamma overwrite, out-of-range addresses, width >1024 and mixed
precision wide modes are rejected with no writes. Epsilon remains 2^-16
in real units, and gamma is Q4.

The wide bound matters: N=1024 and every code -128 gives sum_sq=2^24,
N*sum_sq=2^34, and a scaled radicand above 2^66. The actual engine
uses 25-bit square sum, 35-bit product, 68-bit radicand, 34-bit root and
42-bit signed numerator. This is separately verified against a host
128-bit integer reference with binary-search sqrt and quotient/remainder
ties-to-even rounding.

The existing integrated NPU LayerNorm regression now additionally checks
two 896-wide rows (including a sparse saturating row), a maximum 1024-wide
all-minus-128 in-place row, a zero 65-wide row, unchanged gamma/input and
all guard bytes, unsupported launches and overlap rejection. No
unsupported large-model throughput or physical timing claim is made.

## Remaining substrate work

- Integrate the position-zero one-block primitive into the full model
  compiler, including nonzero RoPE and resident GQA cache.
- Extend compiler allocation, positional rotation, grouped cache and
  microcode paging to accommodate larger layer shapes, and validate with
  synthetic and real checkpoint references.
- Characterize target-specific memory bandwidth and physical PPA; the
  current 108.5 tok/s projection is for TinyStories, not Qwen2.


## Standalone output-tiled projection

`python.tools.compile_projection` is a bounded one-row Q4 projection
primitive, not a full checkpoint compiler. It retains an input and output
vector in SRAM and allocates one reusable output-major weight tile. DDR
loads are aligned to the selected physical word width. Actual RTL uses
transposed GEMM over the complete K dimension per output tile, requantizing
only once after all K accumulation; no host partial sums or intermediate
activations are injected. Optional RMS normalization uses hardware opcode
0x06/flag4, and optional Q4 output bias is a numerical saturating vector add.

Exact Qwen-sized Q (896×896) and K (128×896) projection dimensions and a
4864-element FFN-contraction input are tested against independent integer
matrix products, bias, normalization, final scratch contents, DMA byte
order and SRAM/DDR guards. Non-dividing output tiles exercise tail writes.
The standard and wider memory-path CTest regressions are:
```sh
ctest --test-dir sim/verilator/build -R NPU_Tiled_Projection --output-on-failure
```

To compile a separate primitive, pass a JSON spec with `input_codes`,
`weights` flattened [output,input], `outputs`, `weight_scale` (positive
multiplier / power-of-two shift), optional `tile_rows`, `rms_gamma`,
`bias_codes`, `memory_word_bytes` and `ucode_base`:
```sh
python -m python.tools.compile_projection spec.json packed_projection
```
The raw program, SRAM image, DDR image and manifest are produced; a
verification harness can supply independent checks. These do not establish
full Qwen model inference or physical throughput.

Measured functional fixture cycles (Verilator 5.032, deterministic
stalled-AXI model, same numerical inputs for both memory interfaces):

| Projection fixture | Peak allocated SRAM (bytes), 64-bit path | 64-bit cycles | 256-bit cycles |
|---|---:|---:|---:|
| Q, 896×896 with RMSNorm and bias | 32,608 | 699,606 | 418,951 |
| K, 128×896 with RMSNorm and bias | 18,528 | 140,202 | 99,543 |
| 17 outputs × 4864 contraction | 34,368 | 110,690 | 80,047 |

All output values, guards and DMA byte sequences are exact against the
independent reference. These are isolated synthetic projection cycles,
not a complete Qwen2 token latency or hardware frequency.


## Position-zero one-block numerical program

`python.tools.compile_qwen_block` compiles one full one-token decoder
block at exactly the Qwen2-0.5B hidden/FFN/head dimensions. It retains
a persistent residual, one 29,184-byte weight tile slot, reusable norm
and projection buffers, two FFN vectors and compact K/V. All projection
GEMMs cover complete K dimensions before requantization. The 14 query
heads share two KV heads. Position-zero RoPE is the mathematical identity;
each QK dot, single-token causal softmax and probability-times-V context
GEMM nevertheless executes in RTL. Context overwrites each corresponding
dead query slice, not a host copy. Actual hardware does RMSNorm, optional
Q/K/V saturating bias, attention output projection, first residual, second
RMSNorm, gate and up projections, in-place SiLU and Q4 gating, down
projection and final residual.

The compiler uses fixed Q4 activations with optional per-matrix scales,
RMS epsilon 2^-16 and signed saturating bias. It requires
`input_codes` and `block` containing `g1,g2,wq,wk,wv,wo,w1,w_up,w2`
(gate is w1; down is w2), optional `weight_scales` and `bq,bk,bv`.
Matrix weights are flattened output-major [output,input], matching
HuggingFace linear weights. Default microcode base 0xB200, weight tile32
(output projections) or tile6 (FFN contraction). The synthetic program
fits in 44,288 SRAM workspace bytes and 1,113 raw instructions (17,808
microcode bytes), with 18 independently checked DDR intermediate audits.
The test checks all 12 retained SRAM regions and guards; the reference
uses independent integer population normalization, matrix products,
explicit grouped head mapping, mathematical softmax for a single visible
token, Q4 SiLU/multiply and residuals. No data-dependent intermediate is
loaded onto the chip.

```sh
python -m python.tools.compile_qwen_block spec.json packed_block
ctest --test-dir sim/verilator/build -R NPU_Qwen_Block --output-on-failure
```

The packed runner exports `actual_output.bin` atomically only after all
numerical, DMA, audit, guard and profiling checks pass, and removes a
previous output before a new run. This permits a future staged launch
to consume actual residual bytes, not an independently computed host
activation. A failed run leaves no generic output.

This establishes one decoder block at absolute position zero. The separate
[real-weight experiment](QWEN_REAL_WEIGHTS.md) also verifies the first block
of official Qwen2-0.5B. It does not support nonzero positions, multiple layers,
full vocabulary/token generation, or make any physical performance claim.

The synthetic full block passed Verilator 5.032 on the configurable
256-bit memory path with the deterministic stalled-AXI model: **9,268,995
cycles**, 546 GEMM launches, 14 softmax launches, two wide RMSNorm launches,
14,913,280 DDR read bytes and 28,060 write bytes (including all audits).
All 18 intermediate snapshots, 12 retained tensors, guards and actual
residual bytes matched the independent reference. A separate rerun with
an intentionally incorrect output check failed and removed the previous
generic output. These are full one-block simulated cycles, not complete
Qwen2 token latency or measured silicon throughput.

## Staged large-vocabulary output and exact global greedy reduction

The Qwen2-0.5B vocabulary has 151,936 tokens; it cannot be represented by
a 16-bit global token base. A complete 151,936×896 weight table also cannot
fit one SRAM or microcode image. The new `compile_vocabulary_chunk`
primitive therefore emits bounded launches, each streaming output-major
weight tiles and covering the entire input dimension of each dot product.
Optional final RMSNorm uses the numerical hardware. Each launch returns
either all signed INT32 raw logits or one winner tuple.

Extended raw selection uses GEMM flag bit7 together with raw SELECT
(bit3, without requantization/accumulation). In this mode M encodes the
global token-base high 16 bits, IMM the low 16 bits; the controller
normalizes physical M to 1. Existing flags3/4/5 retain select/first/last
semantics. On SELECT_LAST the hardware writes an eight-byte little-endian
record: uint32 global token, then signed INT32 winning raw dot product.
Legacy selection (flag7 clear) still writes exactly four token bytes.
The comparator uses signed score, explicit valid state, and lowest global
token index for equal scores. SRAM hazards account for the eight-byte
result and simulation profiling decodes the logical M and score writes.

```sh
python -m python.tools.compile_vocabulary_chunk spec.json packed_chunk
ctest --test-dir sim/verilator/build -R NPU_Vocabulary_Chunks --output-on-failure
```

For a real large LM head, quantize all vocabulary weights with a single
shared weight scale, then slice output-row chunks without changing that
scale. The Python API accepts pre-quantized signed INT8 bytes to avoid
materializing a full vocabulary as Python integers. Each chunk's verified
`actual_output.bin` is the only source for the global host reduction:
`reduce_chunk_winners([(start,count,bytes), ...])` or
`reduce_raw_chunks([(start,count,bytes), ...])`. The host performs only
exact signed score comparisons (lowest token ID ties); it does not
calculate any data-dependent dot product for the returned token.
This is a staged host reduction, not an all-vocabulary on-chip reduction
or a complete model inference claim.

The Verilator 5.032 regression passed for all 151,936 synthetic vocabulary
rows (hidden width 8), checking every actual raw signed logit and each
actual extended greedy tuple. All scores were negative; tokens 70,000
and 151,935 tied at score -8, and both independent raw/greedy reductions
returned token 70,000. A separate 896-wide RMS-normalized chunk crossed
token 131,072, exercised large-K tiled GEMM and a tie over internal tile
boundaries, and matched raw/greedy results. Legacy GEMM regression also
passed. No trained full-vocabulary or full-Qwen claim follows from this
synthetic boundary test.

## 77.65% fewer cycles per Qwen-shaped decoder block

The bounded wide-K GEMV path processes one row of activations in chunks
of eight SRAM words and reuses each chunk across up to 32 output rows.
One signed INT32 partial sum per row persists across chunks. Only the
last K chunk performs requantization or signed greedy comparison; the
same full-K sum semantics and tie rule apply as in tiled GEMM. No
K-dependent activation register array is required. The additional
32-entry partial-sum register bank and selection logic are a physical
area/timing tradeoff; mapping and timing are not established here.

The path is used for aligned transposed single-input-row GEMV, K above
64 and up to the configured limit, N at most 32, and requantized or
selection output without accumulation. K must be a multiple of eight
bytes; address-range and output/operand word-disjoint checks protect
in-place hazards. Other commands fall back to the existing tiled path.
The original K<=64 streamed GEMV remains unchanged. Set the RTL
parameter `CHUNKED_GEMV_MAX_K=64` (or CMake
`-DNPU_CHUNKED_GEMV_MAX_K=64`) to disable the new path.

Same fixtures, Verilator 5.032, deterministic stalled AXI:

| Exact numerical workload | 64-bit before | 64-bit after | 256-bit before | 256-bit after |
|---|---:|---:|---:|---:|
| Q projection 896→896 | 699,606 | 431,498 | 418,951 | 124,447 |
| K projection 896→128 | 140,202 | 77,202 | 99,543 | 32,483 |
| Down contraction 4864→17 | 110,690 | 47,094 | 80,047 | 12,027 |
| Full position-zero synthetic decoder block | — | — | 9,268,995 | 2,071,595 |

The same full-block byte fixture passed all 18 DDR audits and 12
retained tensor checks. GEMM cycles fell from 7,740,172 to 543,400;
DDR traffic is unchanged (14,913,280 read bytes, 28,060 write bytes).
These are simulation cycle counts, not a routed Fmax or token rate.

Independent projection and selection tests run on 64-, 128-, and
256-bit memory paths. They exercise 896/4864-wide contractions, a short
last K chunk (904), unaligned K fallback (897), N=33 fallback, signed
saturation/cancellation, and negative tied winners across global
token ID 131072. At this milestone raw signed logits were independently checked on the
tiled path, against which the chunked greedy result was compared.

```sh
ctest --test-dir sim/verilator/build -R NPU_Chunked_GEMV --output-on-failure
```

## Higher-precision projection: INT8 MAC reuse with full-K INT64 output

The first higher-precision substrate avoids a new 16×16 multiplier array.
For each prequantized integer in the representable range [-32768,32639],
the compiler encodes two signed INT8 planes:

- high = floor((value + 128)/256)
- low = value − 256 × high

Both are exactly representable signed bytes. The original numerical
RTL GEMM produces four signed INT32 dot products (HH, HL, LH, LL),
each spanning the complete K dimension (up to 4864). The vector engine
opcode 0x0C then reads the four planes from SRAM and combines them
on-chip using a signed 48-bit accumulator:
`HH × 65536 + (HL + LH) × 256 + LL`. All four full-width intermediates
fit INT32 at these K sizes, and the result fits signed 48 bits.
It writes sign-extended little-endian INT64, or with flag0 set, performs
one final uint8 multiply/shift with the existing round-half-up rule and
signed INT16 saturation. N specifies output rows, K the plane stride
in bytes, and IMM packs scale in the high byte and shift in the low
byte. The four ordered partial planes and output must occupy disjoint
valid SRAM intervals. The compiler enforces workspace limits.

The host splits the input representation and rearranges the weight
layout; no partial dot-product calculation or result arithmetic is
performed on the host. Outputs above 32639 cannot be re-encoded by
this balanced decomposition without an explicit rescaling policy; the
compiler rejects such inputs instead of silently changing them.
This is a standalone projection primitive, not yet integrated
high-precision RMSNorm, attention, SiLU, residual or complete Qwen2.

Verilator 5.032, 256-bit stalled AXI, independent INT64 dot and
four-plane checks including signed extremes, >INT32 results, saturation, half-rounding ties
and short output tiles:

| Projection fixture | Raw INT64 cycles | Requantized INT16 cycles |
|---|---:|---:|
| K896, N9, tile4 | 52,199 | 51,815 |
| K4864, N7, tile3 | 270,231 | 269,671 |

These baseline partial GEMMs used the original tiled raw-output engine;
the later raw-output streaming milestone below accelerates these exact
fixtures without changing the precision contract. No area or Fmax measurement is available for the new
combine logic.

```sh
ctest --test-dir sim/verilator/build -R NPU_Precision_Projection --output-on-failure
```

## Signed INT16 two-pass RMSNorm

Opcode 0x0D selects a separate SRAM-backed RMSNorm datapath without
changing the existing LayerNorm or Q4 RMSNorm opcode. Each input and
gamma element is a little-endian signed INT16. M is the row count,
N is hidden width 1..1024, and gamma is shared over all rows. The flags
byte, K low byte, and IMM low byte are signed binary points
(input, gamma, output respectively), each in [-16,16]. The IMM high byte
selects epsilon exponent E in [16,24], i.e. epsilon=2^-E. Default E=20
approximates Qwen2's 1e-6 with the explicitly defined 2^-20 value, not
a claim of exact floating-point equivalence.

Let S=sum(x_i²) over N signed input codes, and F_x, F_g, F_y denote
the three binary points. The first pass accumulates S and computes the
following exact integer denominator:

```
D = isqrt((N*S << 64) + (N*N << (64+2*F_x-E)))
```

The second pass rereads x_i and gamma_i and calculates the signed ratio

```
y_i = saturate_int16(round_nearest_even(x_i*gamma_i*N*2^(32+F_y-F_g) / D))
```

The floor integer square root, nearest-even ties and signed saturation
are part of the hardware contract. Bounds guarantee nonnegative shifts,
nonzero D, a 41-bit sum and 116-bit radicand. The restoring square root
runs 58 fixed steps and restoring division runs 108 fixed steps per
element. Its quotient saturates rather than wraps. There is no
row-sized register cache and no host data-dependent activation math.
This is a conservative numerical implementation, not optimized physical
timing or area. Identical source/destination addresses are safe;
otherwise source/destination intervals must be disjoint. Gamma cannot
overlap writes. Odd byte addresses are supported.

Independent exact integer reference matched all retained tensors, output
bytes, SRAM guards and DMA checks with both 64- and 256-bit stalled-AXI runners.
896×2 rows, full signed random data, fracs (6,14,12), took 225,443
cycles (220,538 layernorm cycles); the 1024-element in-place odd-address
extrema case, fracs (-16,-16,16), took 129,347 cycles. Additional tests
cover 897 hidden width, zero three-row in-place, and true signed
nearest-even half ties (-0.5→0, -1.5→-2, +0.5→0, +1.5→2).

```sh
ctest --test-dir sim/verilator/build -R NPU_Precision_RMSNorm --output-on-failure
```

This establishes an isolated higher-precision normalization primitive.
It is not yet integrated with projection, residual additions, attention
or SwiGLU in a complete high-precision model.

## Higher-precision residual and fused SwiGLU vector primitives

The separate signed INT16 vector path exposes four opcodes:
ADD16 (0x0E), MUL16 (0x0F), SILU16 (0x10), fused SWIGLU16 (0x11).
N counts INT16 elements, flags encodes the signed input A binary point,
K.low encodes the signed input B binary point, and IMM.low encodes the
signed output binary point. All fractions are in [-16,16]. Input A
and B are little-endian signed INT16, and B is ignored for unary SiLU.
All final output codes round nearest-even and saturate to signed INT16.
An exact destination alias with either input is valid; shifted
overlaps are rejected. Odd byte addresses are supported.

ADD16 first aligns the two mantissas exactly to a common binary point
16 and sums in a bounded signed 64-bit register; MUL16 uses the exact
signed full product. Both scale only once at output. SILU16 and SWIGLU16
use a deterministic integer sigmoid approximation:

1. Round absolute real gate magnitude to unsigned Q8, nearest-even.
2. For |x|<16, linearly interpolate 257 Q16 sigmoid samples at steps
   of 1/16, rounding the interpolated result nearest-even. For |x|>=16
   use sigmoid magnitude 1.0. Negative gate uses 1−sigmoid(|x|).
3. Multiply gate code and (for SWIGLU16) up code by this unsigned
   Q16 sigmoid value. Requantize only the final result, with no
   intermediate SiLU saturation in the fused case.

The ROM samples are generated offline from a high-precision sigmoid
and have integer values in [0,65536]. No floating-point operation is
performed at runtime. The PWL path is bit-exact against its own
independent rational/integer reference, not exact floating-point SiLU.
Exhaustive software checks over signed INT16 inputs at frac8, frac12
and frac16 found maximum absolute sigmoid errors of 5.79e-5, 5.02e-4
and 5.02e-4, respectively, against floating-point sigmoid. No
technology-mapped area, Fmax or power measurement is available.

Verilator 5.032, 256-bit stalled AXI, independently exact full-tensor
and guard/DMA fixtures:

| Numerical workload | Total cycles |
|---|---:|
| 896 residual add, odd-address in place | 10,167 |
| 4864 multiply, odd-address in place | 52,207 |
| 896 SiLU, odd-address in place | 13,443 |
| 4864 fused SwiGLU, odd-address in place | 71,667 |

The independent reference also covers cancellation at maximum
scale alignment, positive/negative half-rounding ties, saturation
with extreme binary points and SiLU tails. The packed compiler is
`python.tools.compile_precision_vector.compile_precision_vector`.

```sh
ctest --test-dir sim/verilator/build -R NPU_Precision_Vector --output-on-failure
```

These are individual high-precision primitives, not yet an integrated
Qwen2 layer or complete high-precision generation result. The balanced
projection decomposition still restricts positive input codes above
32639; a future integrated compiler must choose representable scales
explicitly.

## 94.0% fewer cycles for 4864-wide higher-precision projection

Raw INT32 GEMV now uses the bounded eight-word/32-row chunked engine
for aligned transposed, non-accumulating, one-input-row commands with
64<K<=CHUNKED_GEMV_MAX_K, N<=32 and K divisible by eight. This raw
path holds the exact full-K signed sum in the same row bank on the final
chunk, then registers one complete row and drains four little-endian
bytes only after all K chunks and reads have completed. No intermediate
requantization. Full 4*N output byte spans are checked for address range
and word-level disjointness from both operands. Overlapping or unaligned
commands retain the existing tiled path. Original K<=64, quantized and
greedy commands are unchanged.

Same stage8 four-plane precision projection fixtures, exact independently
verified HH/HL/LH/LL partial tensors and final results, Verilator 5.032
stalled AXI:

| Workload | 64-bit baseline | 64-bit streamed | 256-bit baseline | 256-bit streamed |
|---|---:|---:|---:|---:|
| K896→N9 raw64 | 59,694 | 14,598 | 52,199 | 4,847 |
| K896→N9 INT16 | 59,546 | 14,466 | 51,815 | 4,447 |
| K4864→N7 raw64 | 303,866 | 61,830 | 270,231 | 16,647 |
| K4864→N7 INT16 | 303,782 | 61,786 | 269,671 | 16,079 |

The 256-bit 4864→N7 INT16 fixture reduced GEMM cycles from 261,632
to 8,056 (96.9%). The total cycle reduction is 94.0%; this is not a
routed timing or measured chip throughput result. DDR bytes are unchanged
and the remaining DMA dominates this fixture. The register bank does not
grow with K. This milestone adds only a registered row and four-byte
write state to the bounded chunked storage.

Independent raw INT32 regressions passed at 64- and 256-bit widths,
covering 896/4864, a short 904 K tail, output tile tails, signed
positive/negative/zero dots, K897 and N33 tiled fallbacks, physical word
alias fallback, and deliberate four-byte output-span overlap with the
first activation bytes in a single tiled output tile. The latter two
fixtures verify the new eligibility guards, not a general promise of
overlapping GEMM semantics. Profiling checks exact raw row captures and
four write cycles per row.

```sh
ctest --test-dir sim/verilator/build -R NPU_Raw_GEMV --output-on-failure
```

## Full-precision global greedy vocabulary chunks

Opcode 0x12 consumes the same four signed INT32 partial planes as
COMBINE. It compares the exact complete signed48 sum, sign-extended
to INT64, rather than any requantized activation. The global uint32
token is M.high16 (all bits of M) concatenated with IMM.low16
(all bits of IMM), plus the local output row index. Flag4 starts
a new selection by invalidating the previous best; flag5 exports
the winner after the last row. The best score and token persist
across intermediate tiles in the same launch. Explicit validity and
signed comparison ensure all-negative scores are valid; ties select
the lowest global token. The final output is exactly 12 little-endian
bytes: uint32 token followed by signed INT64 score (`<Iq`).

`python.tools.compile_precision_vocabulary_chunk.compile_precision_vocabulary_chunk`
takes input_codes, flat output-major weight_codes (globally scaled
balanced signed integers), outputs, token_base, tile_rows, memory_word_bytes
and ucode_base. The manifest contains the same retained input high/low,
partial, weight scratch and output tensors as precision projection,
plus token_base and the uint32_token_int64_score_le encoding.
Chunk size must fit SRAM and microcode; the entire vocabulary need
not fit in one launch. All chunks must use the same quantization
scale. `reduce_precision_chunk_winners` compares only verified actual
12-byte records, validates contiguous token ranges and valid signed48
scores, and uses identical lowest-ID tie behavior. No host dot
products or intermediate requantization are required.

Independent signed INT64 reference tests passed on 64- and 256-bit memory paths using K896 and K4864, a negative
score magnitude exceeding INT32 with equal winners across tiles and
chunks above token 131072, and a positive score exceeding INT32 near
the uint32 maximum. All retained partial and output bytes matched,
including the independently checked raw INT64 projection. The negative tie
returned token 131072 with score -479142608896; the uint32 boundary
tie returned token 4294967294 with score 5222680231936. The new
selection neither truncates scores to INT32 nor compares saturated
INT16 codes. Existing raw64 and INT16 paths remain unchanged.
The simulator also checks precisely 12 winner-write edges per final
combine-select instruction, and none on intermediate tiles.

```sh
ctest --test-dir sim/verilator/build -R NPU_Precision_Vocabulary --output-on-failure
```

This is a bounded output-selection primitive, not a full trained
checkpoint generation result or a physical timing measurement.
