# RTL throughput baseline and profiling

The packed simulation prints `PROFILE` records after each successful
numerical regression. These counters are collected in the simulator, not in
synthesized RTL. Count only the rising edges in the program execution loop,
excluding reset and AXI-Lite setup. Engine busy includes its completion state;
fetch covers the instruction read request through its valid response. All
remaining edges (including dispatch/start latency) are controller overhead.
Ordinary serial programs have zero overlap. The opt-in prefetch path
allows GEMM plus DMA LOAD or GEMM plus a pending fetch, but never three
active domains. The simulator checks that total busy + fetch + control
equals measured cycles plus the counted overlap cycles; it rejects any
unexpected overlapped domain. Launch counts are reconciled against raw
opcodes, fetch requests against instruction count, and DMA byte totals
against expected reads and writes.

AXI counts are actual handshakes. Waits count cycles where an address/data
valid is held without ready, or a read/write response is awaited without valid.
The memory model supplies deterministic stalls; the data below is not a
prediction of physical DDR latency or achieved clock frequency.

## Reproduce

Build and run the nine existing synthetic packed fixtures:

```sh
make rebuild
(cd sim/verilator/build && ./test_npu_packed)
```

For the external toy checkpoint (`sshleifer/tiny-gpt2`, hidden size 2,
two layers, vocabulary 50,257), obtain its pinned Flax msgpack and run:

```sh
mkdir -p /tmp/npu-checkpoint
curl -fsSL https://huggingface.co/sshleifer/tiny-gpt2/resolve/5f91d94/flax_model.msgpack -o /tmp/npu-checkpoint/flax_model.msgpack
echo '3cd4987249615ca870f2c18e657a62f0962aecad0eac790dd89362227310fd30  /tmp/npu-checkpoint/flax_model.msgpack' | sha256sum -c
python3 -m python.tools.pack_tiny_gpt2_checkpoint /tmp/npu-checkpoint/flax_model.msgpack /tmp/npu-profile-fixture --tokens 15496 995 0 --residual-frac 11 --logits
(cd sim/verilator/build && ./test_npu_packed /tmp/npu-profile-fixture)
```

No checkpoint or model-generated tensor files are stored in the repository.

## Baseline on RTL at 09f7420 (Verilator 5.032)

| Fixture | Total cycles | GEMM | DMA loads + stores | Fetch + control |
|---|---:|---:|---:|---:|
| Single block | 11,768 | 8,872 | 1,189 | 1,024 |
| Two blocks | 24,768 | 17,654 | 2,792 | 2,848 |
| Multihead | 19,520 | 11,108 | 4,310 | 2,506 |
| Tiny shape | 29,956 | 21,976 | 1,508 | 4,900 |
| Synthetic vocabulary head | 36,136 | 25,397 | 3,805 | 5,318 |
| Real toy checkpoint, full vocabulary | 6,818,288 | 3,647,791 | 3,163,107 | 5,774 |

Full-vocabulary result: all 50,257 raw logits and 98 intermediate tensors
matched the independent quantized golden, argmax 16046.

| Category | Cycles |
|---|---:|
| GEMM (53.5%) | 3,647,791 |
| DMA load | 604,572 |
| DMA store | 2,558,535 |
| Softmax | 172 |
| LayerNorm | 564 |
| GELU | 148 |
| Vector | 732 |
| Instruction fetch | 5,168 |
| Remaining control | 606 |
| **Total** | **6,818,288** |

DMA transferred 100,744 input bytes and 201,028 output bytes using one
AXI transaction per byte. GEMM state histogram (IDs correspond to the enum in
`gemm_engine.sv`):

| State | Cycles |
|---|---:|
| TILE_INIT | 3,162 |
| B_REQ / B_CAPTURE | 809,472 each |
| B_ROW | 50,592 |
| A_REQ / A_CAPTURE | 809,472 each |
| ARRAY_START | 3,162 |
| ARRAY_FEED | 101,184 |
| ARRAY_COLLECT | 50,592 |
| STORE_RESULT | 201,184 |
| DONE_STATE | 27 |

The four operand-request/capture states alone account for 3,237,888 cycles
(47.5% of total). Most of those slots represent zero padding for the tiny
hidden dimension. First optimize partial-tile loading while preserving
zero padding, full tile behavior and golden results. Next address single-byte
DMA, especially vocabulary output. Re-profile after every change; these
fixture-dependent percentages should not be generalized to full-size models.

## Partial-tile operand traversal optimization

B row staging is cleared after each weight-row load, so only valid N columns
need SRAM reads. Padded K rows are written to the array as all-zero rows,
without request/capture cycles. A tile banks are cleared in parallel when the
last weight row is loaded, then only valid M rows and K columns are requested
and captured. Full-size tile traversal and the array compute schedule are
unchanged. The independent GEMM test verifies request/capture counts from
matrix dimensions across irregular tiles, transpose and accumulation.

| Fixture | Baseline | Optimized | Reduction |
|---|---:|---:|---:|
| Directed signed multi-tile GEMM test | 47,463 | 25,567 | 46.1% |
| Single synthetic block | 11,768 | 4,188 | 64.4% |
| Two synthetic blocks | 24,768 | 9,340 | 62.3% |
| Multihead | 19,520 | 10,684 | 45.3% |
| Tiny shape | 29,956 | 10,000 | 66.6% |
| Synthetic vocabulary head | 36,136 | 13,260 | 63.3% |
| Real toy checkpoint, full vocabulary | 6,818,288 | 3,794,508 | 44.3% |

The real checkpoint's GEMM time falls from 3,647,791 to 624,051 cycles
(82.9% reduction); B request/capture now each consume 100,634 cycles, and A
request/capture each consume 6,440. This matches exact real operand counts.
All 50,257 logits are byte-identical to baseline, all 98 tensor checks pass,
and the same result and cycle count pass through the sv2v-converted source.
All nine converted synthetic fixtures pass as well.

The next bottleneck is DMA: 3,163,067 cycles (83.4% of total), predominantly
the 201,028 output bytes at 2,558,535 cycles. Optimize aligned wide AXI beats
while retaining byte granularity at unaligned boundaries; re-profile before
taking on further GEMM changes. The synthesis smoke check preserves 64 KiB
synchronous SRAM and reports no structural problems; coarse operator count
increases from 5,230 to 5,832 (11.5%) due to bulk zeroing logic. This is not
a mapped area or timing result.

## Aligned 64-bit DMA beats

The DMA now issues one aligned full-width single beat when at least eight
bytes remain and uses exact byte beats for unaligned heads and short tails.
A 64-bit buffer serializes those bytes through the existing SRAM port.
The AXI model checks size, alignment, strobes, stable channel payloads and
per-byte addresses; directed tests cover all eight offsets, mixed lengths,
4KiB/64KiB crossings, zero lengths and response faults after successful beats.

| Fixture | Partial-tile GEMM baseline | Wide DMA |
|---|---:|---:|
| Single synthetic block | 4,188 | 3,732 |
| Two synthetic blocks | 9,340 | 8,116 |
| Multihead | 10,684 | 8,108 |
| Tiny shape | 10,000 | 9,608 |
| Synthetic vocabulary head | 13,260 | 11,468 |
| Real toy checkpoint, full vocabulary | 3,794,508 | 1,487,600 |

The real workload takes **60.8% fewer cycles** than the partial-tile
baseline, or **78.2% fewer** than the original 6,818,288-cycle baseline
(4.58x throughput at equal clock frequency, excluding host overhead).
All 50,257 logits remain byte-identical to the original numerical baseline;
98 intermediate tensors and all nine synthetic fixtures pass in both
original and sv2v-converted RTL.

| Category | Prior cycles | Wide DMA cycles |
|---|---:|---:|
| GEMM | 624,051 | 624,051 |
| DMA load | 604,532 | 152,088 |
| DMA store | 2,558,535 | 704,071 |
| All remaining | 7,390 | 7,390 |
| **Total** | **3,794,508** | **1,487,600** |

Same DDR bytes (100,744 read, 201,028 written); address/response transactions
drop from 100,744 to 12,768 reads and 201,028 to 25,174 writes. DMA now
accounts for 57.6% of cycles (store 47.3%); GEMM accounts for 42.0%.
Target-independent synthesis smoke preserves synchronous 64 KiB SRAM,
with no structural problems and coarse operators 5,832 -> 5,861 (+0.5%).
These are not physical area, power or timing results. Next consider
pipelining the synchronous byte SRAM reads on stores and operand loads,
then AXI multi-beat bursts if profiled traffic justifies the added complexity.

## Pipeline DMA store SRAM reads

The initial synchronous SRAM read primes the beat buffer. On each capture
edge, the DMA issues the next read concurrently, except on the final byte;
an eight-byte beat now needs nine edges instead of sixteen to gather data.
The AXI protocol, single-beat transfer sizes and byte ordering are unchanged.
The DMA regression monitors the actual SRAM read enable and address, checks
the exact read address sequence, and requires consecutive reads within every
full beat for all eight DDR offsets and mixed lengths.

| Fixture | Wide DMA | Pipelined gather |
|---|---:|---:|
| Single synthetic block | 3,732 | 3,728 |
| Two synthetic blocks | 8,116 | 8,116 |
| Multihead | 8,108 | 8,096 |
| Tiny shape | 9,608 | 9,608 |
| Synthetic vocabulary head | 11,468 | 11,348 |
| Real toy checkpoint, full vocabulary | 1,487,600 | 1,286,644 |

The real workload drops another 13.5% (81.1% fewer than original,
5.30x throughput at equal clock). GEMM stays at 624,051 cycles; DMA store
decreases from 704,071 to 503,107, with DMA load 152,096 (eight cycles
different due to the deterministic DDR stall phase). DDR transaction
and byte totals unchanged. All 50,257 logits remain bit-identical and all
98 intermediate tensors pass; original and converted RTL agree on cycles.
The nine synthetic converted fixtures pass. Coarse operators increase
5,861 -> 5,867 with synchronous SRAM retained and no structural issues.
GEMM now accounts for 48.5% of total cycles; next profile and pipeline
operand reads before choosing more complex AXI burst or dataflow changes.

## Pipeline GEMM operand SRAM reads within each row

Prime the synchronous SRAM read on the first element in a tile row, then
capture the previous byte while requesting the next column. Each valid
row of L elements takes L+1 request/capture edges instead of 2L. B
uses the stored K stride when transposed; A uses contiguous byte addresses.
Row clearing, K tile accumulation, padding, and compute scheduling are
unchanged. The directed regression independently generates expected tile
address order, examines the actual read enable/address, counts captures,
and verifies consecutive within-row read edges with no extra padding reads.

| Fixture | Prior | Pipelined operands |
|---|---:|---:|
| Directed signed multi-tile GEMM | 25,567 | 20,237 |
| Single synthetic block | 3,728 | 3,496 |
| Two synthetic blocks | 8,116 | 7,744 |
| Multihead | 8,096 | 7,520 |
| Tiny shape | 9,608 | 9,496 |
| Synthetic vocabulary head | 11,348 | 11,160 |
| Real toy checkpoint, full vocabulary | 1,286,644 | 1,189,168 |

The full-vocabulary workload drops another 7.6%, or 82.6% fewer cycles
than the original 6,818,288-cycle baseline (5.73x throughput at equal
clock, excluding host overhead). GEMM cycles drop 624,051 -> 526,515,
DMA load/store are 152,148 / 503,115 respectively, and DMA byte and
transaction totals remain identical. Original and sv2v-converted RTL
agree on all 50,257 logits, 98 tensors, and cycle count. The nine existing
synthetic fixtures also pass. Synthesis smoke preserves synchronous SRAM
and reports 5,867 -> 5,875 coarse operators; this is not a PPA result.

### Larger synthetic transformer shapes

To avoid optimizing solely for the unusually narrow toy checkpoint, use
the independent packed fixture generator for one synthetic transformer
block at wider supported dimensions, with no vocabulary projection:

```sh
python3 - <<'PY'
from pathlib import Path
from python.tests.generate_packed_fixture import make_spec, generate
for m,d,f,h in [(1,16,64,1),(16,16,64,1),(8,32,128,2),(16,64,64,1),(16,64,128,1)]:
    spec = make_spec(m,d,f,1,h)
    spec["ucode_base"] = 0xE000
    generate(Path("/tmp/npu-shape-sweep") / f"t{m}_d{d}_f{f}_h{h}", spec)
PY
(cd sim/verilator/build; for f in /tmp/npu-shape-sweep/*; do ./test_npu_packed "$f" || exit; done)
```

| Tokens / hidden / FFN / heads | Prior cycles | Pipelined cycles | GEMM cycles after | DMA cycles after |
|---|---:|---:|---:|---:|
| 1 / 16 / 64 / 1 | 14,556 | 11,476 | 4,626 | 5,323 |
| 16 / 16 / 64 / 1 | 34,248 | 27,528 | 11,361 | 6,300 |
| 8 / 32 / 128 / 2 | 90,612 | 72,516 | 26,660 | 23,864 |
| 16 / 64 / 64 / 1 | 183,220 | 133,288 | 70,797 | 41,872 |
| 16 / 64 / 128 / 1 | 234,460 | 169,180 | 91,313 | 54,176 |

All five cases match independent numerical checks on prior and updated
converted RTL, and updated original RTL produces the same cycle profiles.
The 16-token, hidden-64, FFN-128 case gains 27.8% total cycle reduction;
GEMM remains 54.0% of cycles, while DMA is 32.0%. These dimensions fit
the current SRAM budget; hidden-64/FFN-256 at 16 tokens exceeds the
compiler's workspace at this instruction base. This is not full GPT-2
benchmarking. Wider/banked SRAM and changes to dataflow or multi-beat AXI
transactions should be evaluated against these representative workloads,
not just the full-vocabulary toy case.

## Aligned AXI read bursts

Aligned DMA loads now coalesce up to sixteen 64-bit INCR beats into one
address transaction, capped at the next 4KiB boundary and exact remaining
byte count. Unaligned heads/tails remain byte transactions and stores
remain single-beat. The 64-bit buffer stalls R while its bytes commit to
SRAM. On a non-OKAY response or unexpected RLAST, the invalid beat and
remaining response beats are discarded; the controller reports fault only
after the observed RLAST (unless it already arrived). Earlier successful
beats remain committed. A slave that never returns a last marker cannot
make progress; there is no protocol timeout.

The regression checks exact AR transactions and accepted R beats against
an independent burst schedule, including all offsets and lengths spanning
more than sixteen beats and 4KiB boundaries. It injects a middle-beat
response error, early/late RLAST, ensures no invalid SRAM writes, and
checks correct fault clearance/relaunch. Packed profiling reconciles
accepted R beats against ARLEN and RLAST against AR handshakes.

| Fixture | Prior | Read bursts |
|---|---:|---:|
| Single synthetic block | 3,496 | 3,496 |
| Two synthetic blocks | 7,744 | 7,744 |
| Multihead | 7,520 | 7,368 |
| Tiny shape | 9,496 | 9,496 |
| Synthetic vocabulary head | 11,160 | 11,160 |
| Real toy checkpoint, full vocabulary | 1,189,168 | 1,167,212 |

The full-vocabulary fixture reads the same 100,744 bytes in 12,768 R beats
but AR handshakes fall from 12,768 to 998. DMA load cycles decrease
152,148 -> 130,198 (-14.4%), while total cycles decrease 1.8%.
All 50,257 logits remain bit-identical and 98 intermediate tensors pass,
including via sv2v conversion. Throughput is now 5.84x the
original baseline at equal clock (host overhead excluded).

| Tokens / hidden / FFN / heads | Prior cycles | Read burst cycles |
|---|---:|---:|
| 1 / 16 / 64 / 1 | 11,476 | 10,796 |
| 16 / 16 / 64 / 1 | 27,528 | 26,772 |
| 8 / 32 / 128 / 2 | 72,516 | 69,276 |
| 16 / 64 / 64 / 1 | 133,288 | 127,656 |
| 16 / 64 / 128 / 1 | 169,180 | 161,732 |

All five larger synthetic fixtures retain independent numerical agreement.
For the largest case DMA load drops from 51,524 to 44,096 cycles (-14.4%),
with a 4.4% end-to-end reduction. Coarse synthesis operators increase
5,875 -> 5,900, with synchronous SRAM retained and no structural errors.
The SRAM byte port still limits sustained bandwidth: read bursts remove
address overhead, not the eight edges needed to commit each aligned beat.
Write bursts may reduce output transaction overhead, especially for the
toy model's full vocabulary; wider SRAM/dataflow is a more substantial
architectural choice for larger transformer blocks.

## Aligned AXI write bursts

Stores now use the same bounded burst plan as loads: up to sixteen aligned
64-bit beats, exact length, no 4KiB crossing. The first gathered SRAM
beat establishes AW; subsequent beats reuse that transaction and WLAST
is asserted only on the final beat. One B response is consumed before
advancing to a new burst. An errored response may have committed the
entire burst externally; subsequent bursts and microcode are aborted.
Byte tails and synchronous SRAM gathering remain unchanged.

The regression checks independently generated AW/AR burst schedules and
W/R beat sequences for all offsets and lengths beyond sixteen beats,
4KiB boundaries, exact strobes, backpressure, SRAM access ordering,
whole-burst write errors, and status clearance/relaunch. Packed profiling
reconciles W counts with AWLEN, WLAST with AW, and B with AW.

| Fixture | Prior | Write bursts |
|---|---:|---:|
| Single synthetic block | 3,496 | 3,496 |
| Two synthetic blocks | 7,744 | 7,744 |
| Multihead | 7,368 | 7,360 |
| Tiny shape | 9,496 | 9,496 |
| Synthetic vocabulary head | 11,160 | 11,096 |
| Real toy checkpoint, full vocabulary | 1,167,212 | 1,024,584 |

Full-vocabulary bytes and data beat counts are unchanged: 100,744 read,
201,028 written; 12,768 R beats, 25,174 W beats. Write address/response
handshakes drop from 25,174 to 1,629. DMA store cycles decrease
503,109 -> 360,481 (-28.3%); overall cycles decrease 12.2% from the prior
milestone and 85.0% from the original 6,818,288 cycles (6.65x throughput at
equal clock, excluding host overhead). All 50,257 logits are bit-identical,
98 tensor checks pass, and original/converted RTL profiles match.
Nine synthetic and five wider synthetic transformer fixtures pass;
coarse synthesis operators increase 5,900 -> 5,904 with synchronous SRAM
retained and no structural errors.

| Tokens / hidden / FFN / heads | Prior cycles | Write burst cycles |
|---|---:|---:|
| 1 / 16 / 64 / 1 | 10,796 | 10,796 |
| 16 / 16 / 64 / 1 | 26,772 | 26,596 |
| 8 / 32 / 128 / 2 | 69,276 | 69,108 |
| 16 / 64 / 64 / 1 | 127,656 | 126,940 |
| 16 / 64 / 128 / 1 | 161,732 | 161,032 |

### Next architecture decision

The wider 16-token, hidden-64, FFN-128 synthetic block now spends
91,313 of 161,032 cycles (56.7%) in GEMM. Of that GEMM time, 73,984
cycles (81.0%) are operand request/capture states, compared with 6,528
array feed/collect cycles. The dense matrix multiplications perform
557,056 useful multiply-accumulate operations; the observed GEMM rate
is about 6.1 useful MACs/cycle across loading, compute and writeback,
not the 256-MAC/cycle nominal array width. This suggests the next big
throughput gain requires wider/banked SRAM and operand dataflow rather
than further address-channel tuning. That change should consider the
selected hardware target, SRAM macros/BRAM resources and banking conflicts.
A different useful inference milestone would be on-chip greedy argmax
instead of transferring all raw logits (while keeping optional full-logit
readback for debug). The toy checkpoint has hidden size 2 and therefore
does not establish full-sized GPT-2 performance or a measured clock rate.

## On-chip greedy token selection (optional output mode)

The final raw GEMM can reduce signed INT32 scores as it emits each
completed cell, carrying the best score and token ID across vocabulary
tiles. No intermediate logit SRAM writes or DDR output transfers are
needed; the final tile writes only the winning uint32 ID. Full-logit
mode is unchanged, including all 50,257 bit-exact logits.

Pinned tiny-GPT2 checkpoint, prompt IDs [15496, 995, 0], Q11 residual,
Verilator 5.032, same DDR model and equal assumed clock:

| Output mode | Cycles | GEMM cycles | DDR write bytes | Selected ID |
|---|---:|---:|---:|---:|
| Full logits | 1,024,584 | 526,515 | 201,028 | 16046 |
| On-chip selection | 513,180 | 375,748 | 4 | 16046 |

1.997x lower cycle count for greedy selection, with 50,257x fewer
output bytes. This is not a comparison of identical output payloads:
use full logits for inspection or sampling. Both modes read 100,744
DDR bytes and agree with the independent signed quantized golden.
The target-independent synthesis smoke retains synchronous 64 KiB SRAM
and reports 5,952 coarse cells versus 5,904 before this feature, not
mapped area. The full-logit SHA-256 is unchanged
(`45115ba06d340838a7fdfabe5cc188bea0afeb0c2bc252845f3ca56410168767`).
Original and sv2v converted RTL agree on the score bytes, token and
cycle profiles. This retains host prefix recomputation, not KV caching.

Additional independent synthetic greedy-output checks (257-token
vocabulary):

| Context | Hidden | FFN | Layers | Heads | Cycles |
|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 64 | 2 | 1 | 85,164 |
| 8 | 32 | 128 | 1 | 2 | 93,052 |
| 8 | 32 | 128 | 2 | 2 | 161,136 |
| 16 | 64 | 128 | 1 | 1 | 211,752 |

The vocabulary matrices use deterministic synthetic weights, not a
trained larger model. Next scaling work must reuse per-layer SRAM
workspace and stream weights rather than retaining every intermediate.

## Layer workspace reuse

The compiler's optional `reuse_workspace` mode overlays disjoint
lifetimes in one scratch arena and writes each final residual ADD
directly into the persistent state buffer. No RTL change or extra
production instruction is required. A debug-only `audit_layers` mode
writes each layer residual to a guarded DDR snapshot.

For 8-token, hidden-64, FFN-128, single-head synthetic stacks with
varying bias presence, disjoint retained allocation rejects layer 2 at
the 0xE000 program base. Reuse keeps the same exclusive peak address
48,305 (47.17 KiB including low reserved space) at both 8 and 12 layers.
The scratch arena itself occupies 47,521 bytes; the rest is low reserve
and persistent residual. With independent FP64-derived fixed-point
goldens, results are:

| Layers | Audit | Instructions | Cycles | DDR read bytes | DDR write bytes |
|---:|---|---:|---:|---:|---:|
| 8 | yes | 283 | 1,085,932 | 287,232 | 4,608 |
| 12 | yes | 423 | 1,628,056 | 430,592 | 6,656 |
| 12 | no | 411 | 1,617,032 | 430,592 | 512 |

The audited cases compare all layer residuals to independent goldens;
the production case compares the final live tensors and result. The
8-layer audited case is part of normal CI. These are synthetic,
not trained larger checkpoints. Real 50,257-vocabulary toy checkpoint
with workspace reuse emits the same selected token in 513,180 cycles
and 4 DDR bytes. With audit enabled it also emits all logits
bit-identically (unchanged SHA-256) plus two six-byte residual snapshots,
in 1,024,740 cycles. Original retained mode is unchanged, including
the output of all 13 existing packed fixtures.

## Shared matrix and per-head scratch

Optional `compact_workspace` with layer reuse overlays the six
projection matrices in one 16,384-byte slot for hidden 64 / FFN 256.
Per-head gather, score, probability and context scratch are also
reused after the corresponding scatter. No added instructions or
production DMA payload. Affine and bias storage is separate.

The 2-token synthetic GPT-2-shaped 8-layer, hidden-64, FFN-256,
16-head (width 4) test with 257 vocabulary rows and explicit small
weight scales verifies eight independent layer snapshots and hardware
token selection. The preceding layer-only allocator rejects the first
layer at the 0x8000 program base; compact mode has peak exclusive
workspace address 22,049 bytes, 1,692 instructions (27,072 bytes)
and 1,311,732 cycles including debug snapshots. Selected token 14
matches the independent golden. The small two-layer multihead hidden
output test reduces peak address from 1,881 to 1,353 bytes.
The pinned 50,257-row toy checkpoint keeps the same 513,180-cycle
hardware token and exact full-logit SHA-256, including two audited
layer snapshots. No RTL or synthesis netlist changes.

For 50,257 synthetic vocabulary rows, the same 8-layer two-token
shape compiles into:
- Greedy mode: 512-row tiles, base 0x8600, peak 33,429 bytes,
  1,884 instructions (30,144 bytes), with room below SRAM0 end.
- Full logits: 384-row tiles, base 0x7d00, peak 26,769 bytes,
  2,078 instructions (33,248 bytes), with room below SRAM0 end.

The full-vocabulary **greedy** variant was additionally executed locally
in actual RTL: 9,900,972 cycles, 3,621,184 DDR read bytes, 1,028
DDR write bytes (eight 128-byte debug residuals plus one 4-byte token),
all eight independent snapshots and selected token 14 correct.
The full-logit variant above is compile-only at this larger shape.
These are synthetic-weight results, not yet trained-model validation.
Three or more tokens with this 16-head, 8-layer shape require further
instruction capacity work in addition to workspace compaction.

## Pretrained TinyStories GPT-2 (research-only)

The pinned [calum/tinystories-gpt2-3M checkpoint](https://huggingface.co/calum/tinystories-gpt2-3M)
revision `83fd442d0a11fc48b5260867454af209f80465c1` (8 layers, hidden
64, FFN 256, 16 attention heads, 50,257 vocabulary rows) was packed with
the real model weights and actual token IDs [7454, 2402] ("Once upon").
The local research-use importer verifies hashes, uses a weights-only
CPU PyTorch load, and uses the existing compact Q4 fixed-point path.
No checkpoint or generated weights are committed or required for CI.

On actual Verilator 5.032 RTL, all eight independent layer residual
snapshots and final live tensors match the quantized numerical reference.
Greedy token 257 (" a") matches both the independent quantized and FP64
model argmax. The output is an approximate numerical model, not FP32
equivalence: the FP64 and quantized top-five indices are
[257, 2402, 281, 612, 867] and [257, 2402, 612, 281, 262],
respectively; logit MAE 5.519, maximum absolute logit error 7.496, and
final layer residual MAE 0.09578. No parameter/input codes clipped and
no residual outputs saturated on this particular prefix.

| Metric | Measured |
|---|---:|
| Executed instructions | 1,884 |
| Peak data workspace address (exclusive) | 33,429 bytes |
| Instruction image | 30,144 bytes |
| RTL cycles | 9,900,972 |
| GEMM cycles | 5,104,574 |
| DMA load cycles | 4,648,237 |
| DDR bytes read | 3,621,184 |
| DDR bytes written | 1,028 (8 debug snapshots + 4-byte token) |

This is a two-token-context next-token result on a trained model, not
long-context generation or a production-quality benchmark. Larger
full-logit mode is available for packing but has not been validated in
RTL at this shape. The tiny test checkpoint retains its
previous 513,180-cycle greedy result and all 50,257 raw logits
bit-identical. The main bottlenecks for the larger checkpoint are GEMM
and DDR load, not token-output transfer. Further context extension
requires instruction-capacity work.

## Batched attention-head gather/scatter (COPY2D)

Opcode 0x0B copies a byte rectangle with independent source and
destination row strides. In optional `strided_heads` compiler mode,
four strided instructions replace four contiguous copies per token
per head. A direct registered SRAM byte read/write takes two cycles
per byte plus command completion; older vector commands are unchanged.
No weights or tensor layout change.

An audited synthetic 8-token, 64-hidden, FFN256, 16-head, 8-layer
stack with 257 vocabulary rows now runs in 1,764,212 cycles, 1,180
instructions, peak data address 36,129 bytes, and hardware token 23.
The eight layer snapshots match the independent golden; original and
sv2v-converted RTL profiles match. At 8 tokens the old compiler would
emit 4,764 instructions (76,224 bytes, exceeding even all SRAM).
With the full 50,257 vocabulary, the compiler now fits both:
greedy 1,372 instructions / 21,952 bytes at 0xA800 with 512-row
tiles; full-logit 1,566 instructions / 25,056 bytes at 0x9C00 with
384-row tiles. Those longer full-vocabulary cases are compile-only
until actual trained-model generation testing. As an additional
actual trained-model check, the existing two-token audited program
was lowered from its exact contiguous COPY pairs to COPY2D
without changing DDR bytes or any golden tensor. All eight audited
residuals and token 257 still match the previous run; 1,884 instructions
become 1,372 and cycles fall from 9,900,972 to 9,874,860.

Target-independent synthesis retains synchronous 64 KiB SRAM, no
latches or blackboxes; 5,993 coarse cells versus 5,952 before this
operation. These are not technology-mapped gate counts or frequency.

## Trained autoregressive generation with batched copies

The pretrained research-use TinyStories checkpoint now uses the optional
COPY2D attention layout by default and accepts up to eight input tokens
(with a legacy two-token mode). At every step the host recompiles the
full current context, runs actual RTL, checks all eight layer snapshots
and final hardware token, and uses **only the actual four output bytes**
to extend the next context. No host reference is used as a selector.

An actual three-step RTL run from prompt "Once upon" (IDs 7454, 2402)
produced "Once upon a time," without forcing any token:

| Prefix length | Hardware token | FP64 argmax | Cycles | Logit MAE |
|---:|---:|---:|---:|---:|
| 2 | 257 | 257 | 9,874,860 | 5.5190 |
| 3 | 640 | 640 | 9,950,980 | 4.2838 |
| 4 | 11 | 11 | 10,028,104 | 4.7818 |

All 24 layer snapshots matched the independent fixed-point golden on
the actual RTL-selected prefixes. FP64 argmax agrees at all three
steps, not necessarily on arbitrary prompts. Approximately 10M simulated
cycles per generated token at this model size; no physical frequency
measurement, cache, or optimized incremental decode.

At the eight-token context limit, the separate actual-model prompt
"Once upon a time, there was a" (IDs
[7454, 2402, 257, 640, 11, 612, 373, 257]) produced token 1310
(" little") in 10,353,452 cycles. All eight layer residuals matched
the fixed-point goldens; independent FP64 chose the same token
(logit MAE 1.652). The full program occupies 1,372 instructions
(21,952 bytes), peak data workspace address 36,129 bytes, and
3,649,216 DDR read bytes / 4,100 DDR write bytes with audit enabled.
This validates the current eight-token cap, not longer contexts.

## Trained cached decoding: masked SRAM word writes

Use the same pretrained TinyStories GPT-2 research-only checkpoint and
cached decode fixtures from the verified 16-token generation path. The
weights, program bytes, guards, prior RTL-produced cache and golden
checks are identical. Measurements are simulated cycles, not wall time
or a post-layout clock rate.

| Context | Metric | Byte SRAM write baseline | Masked SRAM word write |
|---:|---|---:|---:|
| 9 | Total cycles | 9,866,152 | 7,137,068 |
| 9 | DMA load cycles | 4,653,284 | 1,924,167 |
| 9 | GEMM cycles | 5,081,918 | 5,081,918 |
| 15 | Total cycles | 9,908,916 | 7,174,976 |
| 15 | DMA load cycles | 4,661,145 | 1,927,270 |
| 15 | GEMM cycles | 5,090,366 | 5,090,366 |

Both contexts retain identical AXI payload and transaction counts and
the exact 4-byte RTL token and full K/V cache bytes (8 layer snapshots
and 16 cache tensors checked per launch). The 9-token case also matches
the sv2v-converted RTL profile exactly. This is about 1.38x higher
equal-clock decode throughput, reducing load cycles by about 59%.
The late decode's vocabulary matrix alone reads 3,216,448 weight bytes
of the 3,630,848 total DDR bytes. The original late decode spent about
51% of execution in GEMM, 47% in DMA load. A/B request/capture states
alone consumed 4,095,576 cycles (80% of GEMM); those are the next target.

SRAM0 is now 8,192 x 64 bits with byte enables. Aligned beats write one
word; independently unaligned SRAM addresses write two masked words.
Legacy byte reads and writes retain their synchronous latency, and
the AXI read response validation/drain behavior is unchanged. Synthesis
smoke retains the 64 KiB memory with two synchronous reads and one
masked write port. This is not a physical SRAM macro mapping.

## Trained cached decoding: word-wide GEMM operands

The same context-9 and context-15 trained fixtures run without any
program, DDR image, quantization or tensor-layout changes. Both A and
B gather contiguous chunks of up to eight valid bytes from a synchronous
SRAM word. For stored transposed B, load columns directly into the
array's existing column banks. Partial M/N/K tiles and unaligned row
starts retain exact signed numerical semantics.

| Context | Metric | Original byte SRAM | Masked DMA writes | Word-wide GEMM |
|---:|---|---:|---:|---:|
| 9 | Total cycles | 9,866,152 | 7,137,068 | 3,772,988 |
| 9 | GEMM cycles | 5,081,918 | 5,081,918 | 1,718,394 |
| 15 | Total cycles | 9,908,916 | 7,174,976 | 3,806,260 |
| 15 | GEMM cycles | 5,090,366 | 5,090,366 | 1,722,234 |

The two changes together yield about 2.60x equal-clock trained decode
throughput (61.6% fewer cycles for context 15). GEMM cycles decrease
66.2%; A/B request and capture cycles decrease from 4,095,576 to
727,444 for that context. Each launch retains the exact selected token,
8 layer snapshots, 16 K/V tensors, guards and AXI payload counts.
Small changes in DMA wait cycles arise from the changed timing of the
same deterministic bus stall pattern.

The target-independent synthesis smoke collects the same 64 KiB
synchronous 2R/1W word memory and reports 7,299 reachable coarse cells
versus 6,039 before the GEMM change (additional operand selection and
array column-load logic). This is not a mapped area or clock rate.
After the change, context-15 execution spends roughly half its cycles
in DDR loads and 45% in GEMM. Further overlap, bandwidth and arithmetic
utilization improvements should be evaluated against the same fixtures.

## Trained cached decoding: double-buffered vocabulary prefetch

The greedy head uses two disjoint 256-row weight buffers (16 KiB each)
in SRAM0, keeping the original 64 KiB capacity. The compiler issues the
next flagged DDR LOAD after the current flagged GEMM; the controller checks
nonwrapping word-granularity operand, destination, and code ranges and
overlaps only the safe pair. GEMM reads use port B; its result writes have
priority on port A, and DMA holds its buffered beat until granted. The
following operation joins both engines. Other workloads remain serial.

For a like-for-like experiment, use the same trained TinyStories GPT-2
checkpoint and actual previous RTL-generated K/V cache as above, identical
DDR image, 256-row tile partition and independent golden checks. Toggle
only prefetch and its associated SRAM buffer allocation/schedule.

| Input context | Serial 256-row cycles | Prefetch 256-row cycles | GEMM+DMA overlap cycles |
|---:|---:|---:|---:|
| 9 | 3,785,912 | 2,287,812 | 1,490,465 |
| 15 | 3,819,188 | 2,321,076 | 1,490,465 |

Both runs have 1,616 instructions, the same GEMM cycles per context and
the same AXI payload/transaction counts as their same-tile serial
comparison. Both token and full cache bytes match exactly, as do all
eight layer snapshots per decode. The profiler also observes 12,740
overlapped GEMM/fetch cycles in each and zero unexpected overlap cycles.
Compared to the prior production 512-row serialized tile at context 15
(3,806,260 cycles), prefetch is about 1.64x faster at equal clock; compared
to the original byte-wide baseline (9,908,916), the combined speedup is
4.27x. The eight-token prefill also verifies at 2,613,788 cycles, with
1,490,459 GEMM/DMA overlap cycles and exact prior-cache and token bytes.
The converted sv2v RTL matches the original context-9 profile exactly.

For the trained driver, use `--kv-cache --prefetch-vocab`. It verifies
nonzero measured GEMM/DMA overlap and independent tensor/token checks
before feeding actual results back into the next launch. The prefill
peak workspace is 36,129 bytes; incremental vocabulary scratch peaks at
33,381 bytes; the relocated program begins at 0x9800 and fits in SRAM.
The target-independent synthesis smoke reports 7,402 coarse cells vs
7,299 before prefetch, collected 8192×64 2R/1W synchronous masked SRAM,
and no latch or blackbox cells. No mapped Fmax or physical area claim.

The trained driver was also exercised end to end from the two-token
prompt "Once upon": actual RTL selected tokens 257 and 640 (" a", " time")
with 2,288,080 prefill and 2,254,380 incremental cycles, each with about
1.49 million GEMM/DMA-overlap cycles. The second launch uses the first
launch's actual exported cache and token.

## Trained cached decoding: elastic DDR LOADs and aligned payloads

A single registered load beat buffer now accepts the next valid R beat
on the previous beat's final SRAM commit edge, updates next-beat address
counters at R acceptance, and flushes the final word before completion.
The next bounded AR may launch after the previous RLAST while the old
beat is still pending. Bad response/last beats are not buffered, and
all earlier accepted writes remain committed. An independently unaligned
SRAM beat consumes two masked writes; GEMM write contention holds the
entire beat until grant. STORE remains on the existing byte-gather path.

The compiler optionally pads before each LOAD payload to match DDR and
SRAM address lanes, including each independently addressed vocabulary
tile. No pad byte is transferred. Default trained prefetch mode enables
alignment, while `--no-align-ddr` reproduces the old layout.

Same trained model, positions, previous RTL cache and 256-row prefetch
tile partition, with the same deterministic AXI response/stall model:

| Input context | Prior DMA, unaligned | Prior DMA, aligned | Stream DMA, unaligned | Stream DMA, aligned |
|---:|---:|---:|---:|---:|
| 9 | 2,287,812 | 2,022,308 | 2,012,796 | **2,009,380** |
| 15 | 2,321,076 | 2,055,120 | 2,045,292 | **2,041,916** |

All variants preserve each logical load payload byte-for-byte (only
addresses/padding differ), the token, eight audited layer outputs,
sixteen K/V tensors and guards. The 15-position variant keeps
1,616 instructions, 1,722,332 GEMM cycles, 3,630,848 requested DDR
read bytes and 15,876 write bytes. Aligning adds only 148 bytes to the
DDR image, reducing AR transactions from 31,117 to 28,648 and accepted
R beats from 456,012 to 453,856. Streaming and alignment together reduce
DMA load cycles from 1,931,897 to 1,363,535 (29.4%). Their benefits
overlap: they cannot both be added independently because GEMM becomes
the dominant cost and the memory model limits R response frequency.
The aligned streaming path overlaps GEMM/DMA for 1,201,298 cycles with
12,740 GEMM/fetch overlap cycles and zero unexpected concurrent domains.
R wait counters can rise because READY is asserted more often while
awaiting the same deterministic source; these are not accepted beats
or lost work.

The combined trained decode progression is now
9,908,916 → 2,041,916 cycles/token (**79.4% fewer cycles, 4.85x equal-clock
throughput**). The most recent step alone reduces cycles by 12.0%
relative to double buffering. Eight-position prefill is 2,332,920 cycles
with exact prior layer/cache/token checks. The full-speed directed slave
test proves one accepted aligned R beat per edge within a burst, or two
SRAM commit edges per unaligned wide beat, and correct final flush and
error/drain. This peak-stream test does not replace the measured
trained workload's deterministically stalled AXI model.

Target-independent synthesis smoke retains 8192×64 synchronous 2R/1W
masked SRAM (64 KiB) and 7,424 reachable coarse cells compared with
7,402 before the change. No mapped clock frequency, area, or power claim.

The actual trained entry point with default aligned prefetch also generates
"Once upon a time" from "Once upon", with the same hardware token IDs
257 and 640 and identical exported cache bytes as the earlier prefetch
run. Its two launches take 2,010,640 and 1,976,748 cycles.
The separately sv2v-converted RTL produces the identical context-9
aligned cycle profile, token and cache bytes.

## Streaming GEMV and 100 tokens/s goal

The same aligned 15-position cached-decode workload as the preceding
milestone returns token 257 and matches all eight layer audits and sixteen
cache tensors byte-for-byte. The new RTL has eight parallel signed product
lanes, registered dot delta, and lowest-ID tie-breaking for eligible
aligned transposed raw token-selection commands only. The original tiled
array handles all other commands. Word-wide instruction fetch and explicit
read-port yielding preserve microcode/DDR overlap.

| Profile | #80 default stalled AXI | New default stalled AXI | New continuous eligible R beats |
|---|---:|---:|---:|
| Total cycles | 2,041,916 | 1,696,780 | 901,672 |
| GEMM active cycles | 1,722,332 | 615,644 | 615,644 |
| Fetch cycles | 61,020 | 10,872 | 10,872 |
| DMA LOAD active cycles | 1,363,535 | 1,364,447 | 568,263 |
| GEMM / DMA overlap cycles | 1,201,298 | 400,925 | 399,781 |
| DDR read bytes | 3,630,848 | 3,630,848 | 3,630,848 |

The first two columns are directly comparable: 16.9% additional cycle
reduction, 82.9% fewer cycles than the original cached decode at the same
clock and stall pattern. The third is an expressly different memory
model, not an architectural speedup against the stalled columns.
TINY_NPU_STREAM_READS=1 opts into continuous eligible R beats on the
packed simulator; leave it unset for the unchanged original deterministic
AXI backpressure. AR/AW/W/B behavior remains deterministic.

At the 4×4 compute tile's 75.1467 MHz extracted typical-corner Fmax,
the new stalled and continuous-read cases would project 44.3 and
83.3 tokens/s *if the full accelerator achieved that frequency*.
100 tok/s needs 751,467 cycles/token or fewer at that clock, or 90.1672
MHz with the observed 901,672-cycle continuous-read sensitivity. The
full accelerator's routed clock, actual DDR controller, and silicon
performance are unverified; no measured chip-speed claim is made.

The 9-position context reproduces the #80 default baseline of 2,009,380
cycles. The revised stalled and separately labeled continuous-read runs
take 1,664,184 and 870,508 cycles with identical actual tokens and cache
bytes. All 23 local CTest cases and targeted FSM checks passed, including
the negative tied one-word GEMV across a partial vocabulary tile, the
winning partial tail under DDR overlap, and all seven unaligned
instruction byte lanes. Target-independent synthesis lowering preserved
the 64 KiB synchronous SRAM and reported 7,770 coarse cells with no
blackboxes or latches. This is not area, timing or technology mapping.

## Full-length aligned AXI4 reads

Longer read bursts reduce address-channel overhead in the high-bandwidth
case; they do not remove the deliberate three-cycle read service interval
of the default regression memory model. Writes remain bounded to 16 beats
and aligned reads to 256 beats, with the same 4 KiB boundary, exact
remaining byte count, single outstanding transaction, held response,
and malformed RLAST/error drain semantics.

| Context | #84 stalled | New stalled | #84 continuous-read | New continuous-read |
|---|---:|---:|---:|---:|
| 9 | 1,664,184 | 1,664,128 | 870,508 | 764,724 |
| 15 | 1,696,780 | 1,696,704 | 901,672 | 795,720 |

The 15-position aligned run still reads 3,630,848 bytes and 453,856
accepted data beats, with read address transactions reduced from 28,648
to 2,111. All golden checks, actual token and actual K/V contents match.
The 11.8% additional peak-memory cycle reduction is a same-memory-model
comparison; the default stalled cycles are virtually unchanged.
New 795,720-cycle sensitivity corresponds to 94.4 projected tokens/s
only if the full core achieves 75.1467 MHz and the high-memory service
rate of this model; 100 would require 79.572 MHz at this cycle count.
The actual full-chip Fmax, external memory controller, and silicon
throughput are still unverified. Directed DMA tests exercise ARLEN=255,
4 KiB and 64 KiB crossings, unaligned heads/tails, and mid-long-burst
fault draining with committed-byte and guard checks.


## Streamed quantized single-token projections

The fast GEMV path now handles eligible non-accumulating requantized
single-row projections with aligned weights and K=8..64 in multiples
of eight. The compact compiler opt-in physically transposes the
weight payload, never the independent logical reference or scales.
A registered quantized result commits one output byte at a time, and
the final output write drains before completion. Larger K, multiple
rows, unaligned and accumulating cases retain the original path.

| Context | Prior stalled | New stalled | Prior continuous-read | New continuous-read |
|---|---:|---:|---:|---:|
| 9 | 1,664,128 | 1,574,140 | 764,724 | 674,944 |
| 15 | 1,696,704 | 1,606,712 | 795,720 | 705,784 |

Forty eligible trained projection matrices use the new layout.
Context 15 still executes 1,616 instructions and reads 3,630,848 bytes
in 453,856 accepted data beats across 2,111 read-address requests.
Both contexts return the exact original token and actual K/V bytes,
with every independent layer and cache check matching. The default
stalled-memory result is 83.8% fewer cycles than the initial cached
baseline (9,908,916). Continuous-read sensitivity improves 11.3%
relative to the prior implementation under the same continuous model.

**Conditional 100 tokens/s threshold crossed:** 705,784 cycles/token
would project 106.5 tokens/s at the 4×4 tile's 75.1467 MHz extracted
typical-corner frequency. The full core needs at least 70.5784 MHz
and sufficient sustained DDR service (at least 363 MB/s read payload
for 100 tokens/s, before overhead). The default stalled benchmark
projects 46.8 tokens/s at that reference clock. The full physical
accelerator, DDR controller and measured silicon throughput are
not established by this cycle benchmark.


## Pipelined normalization for physical timing

This is a targeted clock-frequency repair, not an equal-clock cycle
speedup. In the first full placed chip, the row-counter-to-output
normalization paths exceeded the 40 ns feasibility constraint.
The exact divider pipeline, staged LayerNorm numerator and banked
softmax exponential ROM are described with isolated mapped timing in
[ASIC.md](ASIC.md).

| Same 15-position trained cached decode | Prior #86 | Timing repair |
|---|---:|---:|
| Default deterministic AXI stalls | 1,606,712 | 1,614,232 |
| Continuous eligible read beats | 705,784 | 713,248 |

The prior RTL was rebuilt and replayed on exactly the new fixture,
reproducing both baseline counts. Both implementations returned token
257 and byte-identical exported K/V caches; each passed all eight
layer and sixteen cache audits. The new RTL separately ran the
eight-step generation from prompt IDs [7454,2402,257,640,11,612,373,257],
selecting 1310,2576,3706,32189,13,1375,550,257 with all 64 layer and
128 cache audits passing. Only a final host tokenizer text-rendering
call failed with the installed tokenizers API; all RTL launches and
hardware output bytes were verified.

On the original stalled model, 1,614,232 cycles is 83.7% fewer than
the initial 9,908,916 baseline, 6.14x equal-clock throughput.
The continuous-read sensitivity is 1.06% slower in cycles than #86
because of added row pipeline latency. It would project 105.4 tok/s
at the small tile's 75.1467 MHz estimated Fmax, and requires full-core
71.3248 MHz and sustained DDR payload at least 363 MB/s for 100 tok/s.
No full-core physical rate is established by this benchmark.

## Registered COPY2D and SRAM bank mux timing experiment

Full-core placement of the preceding #88 normalization repair reports
25.17 MHz versus 10.58 MHz (2.38×). The new critical path traverses
physical SRAM bank read, direct COPY2D, and another bank's write input
in half a cycle; see [ASIC.md](ASIC.md). Register the COPY2D read byte
before its write, replicate byte data on the masked write bus and use
registered one-hot bank decode with bank-local byte selection on port A.
These preserve byte addressing and SRAM capacity.

| Same 15-position trained cached decode | Prior #88 | SRAM timing repair |
|---|---:|---:|
| Default deterministic AXI stalls | 1,614,232 | 1,630,512 |
| Continuous eligible read beats | 713,248 | 729,628 |

Both candidate runs selected token 257. A fresh build of exact #88
reproduced 1,614,232 and 713,248 cycles with the identical fixture.
The exported token and full K/V bytes compare exactly across all
four replays. All eight layer and sixteen cache
audits passed in each run. The complete eight-step actual trained
generation again yielded IDs [1310,2576,3706,32189,13,1375,550,257],
with 64 independent layer and 128 independent cache audits matching
the fixed-point reference. The same prompt produces “Once upon a time,
there was a little girl named Mia. She had a”. DDR payload remains
3,630,848 read bytes and 15,876 write bytes per final token.

The added capture cycle costs 1.01% under standard stalls and 2.30%
under continuous reads compared with #88. The stalled count remains
83.5% lower (6.08× equal-clock throughput) than the initial cached
baseline. The new conditional threshold is 72.9628 MHz and at least
363 MB/s sustained DDR read payload; at the separate small tile's
75.1467 MHz reference it projects 103.0 tok/s. Neither that tile's
clock nor the continuous-read scenario establishes full-core measured
throughput. A new physical timing evaluation is pending.

## Fully pipelined streamed GEMV dot products

The #89 physical placement report estimates 26.34 MHz at its
actual feasibility floorplan. The top path is now the half-cycle
read from an SRAM Port B output through the 8-lane multiply/add
tree to its delta register. See [ASIC.md](ASIC.md). The new
GEMV datapath pipelines operand capture, signed products, pair
sums, delta, completed row sum and output compare/quantization.
Row-end and token tags accompany each valid word through bubbles
and the explicit drain. The word streaming initiation interval
remains one, including for seventeen consecutive one-word input
rows tested with independent rounded output and dependent-copy
checks. Exact profiled word and drain lengths are tested.

| Same 15-position trained cached decode | #89 | GEMV pipeline |
|---|---:|---:|
| Default deterministic AXI stalls | 1,630,512 | 1,630,752 |
| Continuous eligible read beats | 729,628 | 729,892 |

The exact prior revision was freshly rebuilt and replayed against
the same final-token fixture in both modes. All four token/cache
files match byte for byte, with eight layer and sixteen K/V cache
audits passed per run; the entire actual eight-step generation
also preserved all 64 layer and 128 K/V audits and the eight
tokens [1310,2576,3706,32189,13,1375,550,257]. DDR traffic and
instruction count remain unchanged. The extra pipeline drain
costs 240 (0.015%) and 264 (0.036%) cycles, respectively; the
new stalled result remains 83.5% fewer cycles than the original cached baseline at
equal clock (6.08× throughput). Conditional 100 tok/s needs
72.9892 MHz and sustained 363 MB/s read payload plus overhead;
75.1467 MHz small-tile reference would project 103.0 tok/s. This
is not a measured full-core clock or hardware throughput.

## Vector operand and microcode-word capture

#90 CTS estimates 29.29 MHz with no setup or hold violations at
the 40 ns feasibility clock. Two remaining half-cycle macro-read
paths feed vector arithmetic and microcode bit assembly directly.
See [ASIC.md](ASIC.md). The registered capture states separate
those arithmetic and mux paths; linear COPY uses the registered
byte-copy route and preserves the original per-byte forward order.

| Same 15-position trained cached decode | #90 | Capture repair |
|---|---:|---:|
| Default deterministic AXI stalls | 1,630,752 | 1,639,046 |
| Continuous eligible read beats | 729,892 | 738,762 |

Fresh builds of #90 and the candidate replay the same final-token
fixture, reproducing all four counts. All four actual token and
full K/V cache byte dumps match, each with eight layer and sixteen
cache audits passing. The full actual eight-step generation
again produces the same eight token IDs and all 64 layer/128
cache audits. AXI payload remains unchanged at 3,630,848 read and
15,876 write bytes. There are 24 passing regression tests, including
forward-overlap COPY, in-place vector addition, 4 KiB bank crossing
and all seven unaligned instruction start lanes.

The extra capture cycles cost 0.51% stalled and 1.22% continuous
relative to #90, leaving 83.5% fewer stalled cycles (6.05× equal
clock) than the original cached baseline. The conditional throughput
threshold is now 73.8762 MHz and sustained DDR payload at least
363 MB/s; 75.1467 MHz small-tile clock would project 101.7 tok/s,
not measured full-ASIC throughput.

## Staged tiled GEMM writeback and roomy floorplan

The #91 compact timing report identifies a long full-cycle path
from tiled row selection through requantization to a physical
SRAM input. #90 global routing completed with residual congestion;
see [ASIC.md](ASIC.md). Separate the tiled result address, selected
sum, signed scaled multiply, and formatted output into registered
stages. Capture address and sum on the same edge for commands that
do not read previous C. Preserve sequential output and accumulation
semantics; the fast GEMV datapath is unchanged. A new wider-channel
physical experiment enables CTS and incremental timing repair.

| Same trained workload | #91 | Staged tiled writeback |
|---|---:|---:|
| Context-15 cached decode, deterministic AXI stalls | 1,639,046 | 1,647,986 |
| Context-15 cached decode, continuous eligible read beats | 738,762 | 747,590 |
| 8-position prefill, deterministic AXI stalls | 2,090,094 | 2,237,554 |

Fresh builds of the exact prior and new revisions replay the same
fixtures. The four final-token outputs and full K/V byte dumps
match exactly; the prefill token and cache also match. All eight
new RTL replay steps preserve the same tokens and cache bytes
as the freshly completed actual autoregression, with all 64 layer
and 128 K/V goldens audited independently. All 24 RTL tests pass,
including 3,850 ordered tiled output writes, irregular transposition,
accumulation and quantization, and 17 consecutive streaming rows.
Final-token payload remains 3,630,848 read and 15,876 write bytes.

The new stages cost 0.55% stalled and 1.19% continuous cycles for
context-15 decode, and 7.06% prefill cycles. The stalled decode
remains 83.4% below original cached baseline (6.01× equal-clock
throughput). To project 100 tok/s requires 74.7590 MHz of full-core
clock and adequate 363 MB/s sustained DDR payload. The separate
75.1467 MHz small-tile reference projects 100.5 tok/s; full-core
physical timing remains much lower and not measured hardware.

## Configurable 128/256-bit memory and streaming GEMV

The previous 64-bit #92 global-route estimate is 39.9689 MHz. At
that clock the 3,630,848-byte read payload alone requires at least
453,856 64-bit beats per token: even perfect compute cannot reach
100 tok/s. Widen the AXI and SRAM datapath together, keeping the
64 KiB capacity and byte-addressed program format. Two/four/eight
32-bit macros in parallel form 64/128/256-bit words, with
16/8/4 depth banks respectively. All 32 physical memories remain.
Aligned GEMV uses 8/16/32 signed lanes; other 8-byte-aligned
GEMV commands retain an exact 8-byte subword path. Unaligned and
tiled GEMM commands retain checked byte order. Microcode fetch uses
the accepted physical word, and both DMA overlap checks and
streaming projection eligibility exclude physical-word hazards.
The compiler can align allocations and DDR payloads to the selected
width, with padding outside DMA intervals.

Same trained context-15 fixture, compiled with 32-byte alignment,
exact original #92 baseline and parameterized candidates:

| Physical word width | Default deterministic AXI stalls | Continuous eligible read beats | Accepted read beats |
|---|---:|---:|---:|
| 64-bit (#92) | 1,647,986 | 747,634 | 453,856 |
| 128-bit | 930,223 | 479,563 | 226,928 |
| 256-bit | 582,303 | 358,347 | 113,464 |

All output token and K/V byte dumps match the same trained
reference. Read payload is 3,630,848 bytes and write payload 15,876
bytes in every run; all eight layer and sixteen cache checks pass.
The actual eight-step 256-bit generation from prompt IDs
[7454,2402,257,640,11,612,373,257] produces the identical eight IDs
[1310,2576,3706,32189,13,1375,550,257] and exact cache bytes as
the full 64-bit generation. All 64 layer/128 K/V audits pass in
both. Prefill drops from 2,237,554 to 1,166,027 cycles.

The 256-bit result is **94.1% fewer stalled cycles/token** than
the original 9,908,916-cycle cached baseline (17.02x at equal
clock), and 64.7% fewer than the prior 64-bit #92 design. The
continuous-read result is 52.1% fewer cycles than #92 on this
identical fixture. Wider beats change delivered bytes per cycle;
these are **not** comparisons at a fixed external memory bandwidth.
At 358,347 cycles/token, the target requires full-core Fmax at least
35.8347 MHz and sustained 363 MB/s of read payload plus overhead.
The independent #92 64-bit physical estimate would project
111.5 tok/s if achieved by this wider design. Its actual physical
timing is still pending. See [ASIC.md](ASIC.md).

Reproduce numerical tests using default CMake configuration
(`NPU_Packed_Wide` uses 32-byte words), or configure a separate
build with `-DNPU_WIDE_BYTES=16`. For a trained run, use
`python -m python.tools.rtl_tinystories_generate` with the pinned
checkpoint, `test_npu_packed_wide`, `--kv-cache --prefetch-vocab
--align-ddr --memory-word-bytes 32`, the same prompt and eight
steps. Replay the final fixture using `TINY_NPU_STREAM_READS=1`
for the continuous-read sensitivity; compare actual cache and
token bytes. No model files are tracked.


## Consolidated trained cached-decode history

The following table preserves the preceding same-workload headline series from the root README. Counts use the deterministic per-beat AXI stall model; widening the interface changes bytes delivered per beat.

| Trained decode optimization | Cycles/token |
|---|---:|
| Initial K/V-cached RTL generation | 9,908,916 |
| 64-bit masked SRAM writes | 7,174,976 |
| Word-wide GEMM and transposed column loads | 3,806,260 |
| Double-buffered DDR/GEMM overlap | 2,321,076 |
| Pipelined DDR load beats + aligned weights | 2,041,916 |
| Streaming vocabulary GEMV + word-wide microcode fetch | 1,696,780 |
| Full-length AXI4 read bursts | 1,696,704 |
| Streamed quantized single-token projections | 1,606,712 |
| Pipelined normalization for physical timing | 1,614,232 |
| Registered COPY2D and physical SRAM mux repair | 1,630,512 |
| Fully pipelined streamed GEMV | 1,630,752 |
| Registered vector operands and instruction assembly | 1,639,046 |
| Staged tiled GEMM output writeback (64-bit) | 1,647,986 |
| Configurable 128-bit memory + 16-lane GEMV | 930,223 |
| Configurable 256-bit memory + 32-lane GEMV | **582,303** |

At the final verified physical candidate, typical extracted STA reports 38.87 MHz with zero setup and hold violations at 27.5 ns and zero router DRC markers across 16 regions. The 358,347 continuous-read cycle count projects 108.5 tok/s at Fmax (101.5 at 27.5 ns), assuming sustained memory service. The stalled case projects 66.8 tok/s at Fmax. See [ASIC.md](ASIC.md) for the exact artifacts, residual antenna violations and signoff limitations. These are not hardware measurements.
