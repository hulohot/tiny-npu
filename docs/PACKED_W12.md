# Lossless signed-W12 weight transport

Opt-in `packed_w12=True` on the existing precision projection and
vocabulary-chunk compilers retains the same four signed INT8 MAC
operations, full-width combination, numerical rounding and selection.
The existing default remains the ordinary two byte planes, unchanged
at the instruction and payload level. W12 validates every supplied
weight code is in [-2048,2047]; it does not quantize or clip weights.

For each logical signed W12 code w, DDR transports low byte w[7:0]
(as a signed INT8 bit pattern) and the raw signed high nibble w[11:8].
Two consecutive high nibbles occupy one byte (first weight low nibble).
The hardware reconstructs the balanced high plane as
`sign_extend(high_nibble) + (low_byte[7] ? 1 : 0)`, preserving the
entire W12 range, including high +8 for positive codes 1920..2047.
The original balanced decomposition w=256*high+low remains exact.

0x14 UNPACK12 operates backward in the high scratch slot, so the
packed bytes can be expanded in place without overwriting an unread
nibble. N counts weights; dst=src0 identifies the high plane and
src1 identifies the disjoint low plane. Both expanded spans must fit
SRAM. The compiler uses two disjoint scratch slots; packed_w12 and
prefetch are currently mutually exclusive. The actual DDR weight
payload is N+ceil(N/2) bytes per tile instead of 2N. Even-sized tiles
save exactly 25% of weight traffic; odd tiles round up a half byte.
The input activation remains ordinary balanced INT16.

The optimized vector unpack uses both existing SRAM read ports to
read the packed high half-word and the low word, captures parallel
signed-byte reconstruction, then writes one whole masked SRAM word
on port A. It takes three cycles per full word; trailing or unaligned
elements use the original byte-wise backward unpack. No additional
SRAM bank or K-sized register cache. The physical SKY130 wrapper
exposes the existing port-A word while retaining its local byte
selection; both word-width behavioral macro tests pass. Physical
extracted timing and power are not established for this modified design.

## Representative synthetic transport measurements

Same exact signed outputs, retained input, both expanded weight
scratch planes and partials, guards and actual AXI reads/writes.
Verilator 5.032, stalled AXI. The first byte-serial unpack is a
correctness baseline, not the proposed optimized implementation.

| Workload / bus | Ordinary cycles | Packed cycles | Ordinary read bytes | Packed read bytes |
|---|---:|---:|---:|---:|
| K896 × N1024 winner, 256b | 366,703 | 410,483 | 1,836,800 | 1,378,048 |
| K896 × N1024 winner, 64b | 1,271,162 | 1,443,966 | 1,836,800 | 1,378,048 |
| K4864 × N7 raw64, 256b | 16,647 | 18,271 | 77,824 | 60,800 |
| K4864 × N7 raw64, 64b | 61,830 | 68,270 | 77,824 | 60,800 |
| K897 × N7 raw64, 256b | 52,363 | 52,711 | 14,352 | 11,214 |
| K897 × N7 raw64, 64b | 58,642 | 59,882 | 14,352 | 11,214 |

The large vocabulary case saves 458,752 actual DDR bytes (24.98%
of total traffic, including unchanged activation loads) at 11.94%
higher simulated cycles on the 256-bit bus. The byte-only packed
proof took 3,076,979 cycles for the same fixture; the word-wide
path reduces that packing implementation's cycles by 86.66%.
This is a bandwidth/cycle tradeoff, not a speedup over ordinary
unpacked transport. In particular existing overlapped prefetch
may remain faster. Future inline DMA/compute decoding may move
unpacking out of the serialized vector schedule.

```sh
ctest --test-dir sim/verilator/build -R NPU_Packed_W12 --output-on-failure
python -m python.tools.benchmark_packed_w12 CHECKPOINT PACKED_WIDE_SIMULATOR OUTPUT_DIRECTORY
```

The actual checkpoint benchmark is isolated: it uses FP-prepared
diagnostic activations, one real tied-vocabulary chunk and one
real down-projection slice from the pinned checkpoint. It is not
end-to-end generation or a new accuracy claim.

## Official pinned Qwen2-0.5B transport results (256-bit)

Real BF16 checkpoint verified by SHA-256, calibrated W12 weights.
The tied-vocabulary scale was computed over all 151,936 rows, then
the selected 1,024-row slice was evaluated. The actual selected
record was token 33436, signed score 34877973 in all three modes.
The down projection is the first 192 outputs of layer 0, using
the shared full-matrix W12 scale. Exact quantized output bytes and
retained partials agreed with independent integer reference in
every run and all three modes.

| Workload | Serial cycles | Prefetched cycles | Packed cycles | Serial/prefetch reads | Packed reads |
|---|---:|---:|---:|---:|---:|
| Tied vocab K896 × 1024, tile32 | 356,723 | 290,935 | 400,107 | 1,836,800 | 1,378,048 |
| Down K4864 × 192, tile5 | 355,511 | 273,855 | 399,751 | 1,877,504 | 1,410,560 |

The real vocabulary saves 458,752 bytes, down projection 466,944
bytes. The packed mode is 12.16%/12.44% slower than serial and
37.53%/45.98% slower than existing prefetch, respectively.
See `benchmarks/results/qwen_packed_w12_transport.json` for exact
checkpoint, simulator and output hashes and overlap measurements.
The optimized mode is useful when DDR bandwidth/energy is limiting;
no energy measurement or physical timing is claimed.

## Optional real-prompt runtime path

The host compiler exposes `--packed-w12` for Qwen2 model-weight projections
and the vocabulary head. Only signed 12-bit model weight matrices are packed;
live integer K/V scores and values remain full precision. The validated
two-slot SRAM layouts reserve enough microcode (896-wide tile 32 at 0xef00,
4864-wide tile 5 at 0xe800); packing and prefetch are mutually exclusive.
The previous serial and prefetched modes remain unchanged.

A real layer-zero diagnostic using the first two tokens of the known Sky
prompt retained actual K/V from position zero and executed the two-visible-key
attention at position one. All actual residuals and cache hashes matched the
committed independent integer oracle and prior actual serial/prefetch records.

| Causal position | Serial cycles | Prefetch cycles | Packed W12 cycles | Old AXI reads | Packed AXI reads |
|---|---:|---:|---:|---:|---:|
| 0 | 6,096,528 | 5,039,524 | 6,866,956 | 29,956,096 | 22,501,376 |
| 1 | 6,247,754 | 5,190,750 | 7,018,182 | 29,977,456 | 22,522,736 |

Each layer packs 31 model projection launches; all K/V arithmetic and the
46,336 / 54,384 write bytes are unchanged. A partial real 1,024-row vocabulary
selection from the actual position-one residual also matched both signed
winner records (token 33295, score 6,721,156), normalization SHA and output
exactly. Including final normalization, serial 469,746 cycles/1,840,384
read bytes versus packed 513,130 cycles/1,381,632 bytes. This diagnostic is
not full-model generation.

[Actual runtime layer and partial vocabulary evidence](../benchmarks/results/qwen_packed_w12_runtime_layer.json)

```sh
python -m python.tools.verify_qwen_packed_runtime_layer qwen2-local sim/verilator/build/test_npu_packed_wide benchmarks/results/qwen_calibration_v1.json benchmarks/results/qwen_general_sky_integer.json packed-layer
python -m python.tools.qwen_general generate qwen2-local benchmarks/results/qwen_calibration_v1.json packed-run --prompt 'The sky is' --new-tokens 2 --simulator sim/verilator/build/test_npu_packed_wide --packed-w12
```

The opt-in [full packed replay workflow](../.github/workflows/qwen-general-packed-w12.yml)
compares all 96 layer/cache hashes and both actual full-vocabulary winners
against the frozen integer oracle. The full held-out run is now verified.

## Shared-core synthesis compatibility

The first hosted physical job passed the 64-, 128- and 256-bit SRAM macro
behavioral checks, then failed in the pinned Yosys 0.52 Verilog frontend
with a signed-wire assertion. The same assertion reproduced on the exact
pre-packing main source with sv2v 0.0.13. The minimal fix declares the
relevant softmax/vector fraction input ports signed and passes them directly
rather than using the whole-wire signed cast at the submodule connection.
The numerical legacy and precision softmax/vector tests and packed-wide
regression (six tests) pass on the fix. Coarse target-independent synthesis
and physical macro-substituted hierarchy checks pass, retaining 32 SRAM
macro cells. A full mapped layout and timing result is a separate gate.


## Full-checkpoint packed W12 validation

**24.9% fewer AXI read bytes, bit-exact Qwen2 inference.** The same pinned
0.5B checkpoint, frozen calibration, three-token prompt and two greedy outputs
were replayed in actual 256-bit stalled-AXI RTL. All 96 layer residual/K/V
pairs match the earlier serial and prefetched runs (including hashes, binary
points and predecessor hashes), with identical full-vocabulary winners and
signed scores across 151,936 candidates. The generated tokens are 279 and
3930 (" the limit"); FP64 ranks remain 2 and 1. This is a lossless transport
change, not an improvement in FP64 model accuracy.

| Position | Serial cycles | Prefetch cycles | Packed cycles | Serial/prefetch read bytes | Packed read bytes |
|---:|---:|---:|---:|---:|---:|
| 0 | 146,128,211 | 120,760,115 | 164,618,483 | 718,878,208 | 539,964,928 |
| 1 | 149,757,635 | 124,389,539 | 168,247,907 | 719,390,848 | 540,477,568 |
| 2 | 202,896,425 | 167,767,697 | 227,823,797 | 992,018,112 | 745,037,504 |
| 3 | 202,969,001 | 167,840,273 | 227,896,373 | 992,105,472 | 745,124,864 |
| Total | 701,751,272 | 580,757,624 | 788,586,560 | 3,422,392,640 | 2,570,604,864 |

Writes remain 4,902,712 bytes across the four positions. Cached decode
(position 3) reads 24.89% fewer bytes and takes 12.28% more cycles than
serial (+35.78% vs prefetch). Both vocabulary selections read 204,472,576
bytes instead of 272,539,904; signed scores remain 9,957,938 and 11,162,456.
Packed mode stays opt-in; inline unpack with overlap is the next optimization.

Evidence: [machine-readable full replay](../benchmarks/results/qwen_packed_w12_full.json),
[hosted job](https://github.com/hulohot/tiny-npu/actions/runs/52578423245/job/162688648476)
on source 46cec70427e7dbb08f9b203661602dabfc70aafa,
tree ed09e02f476b9a3dc1719e3b31fd95b3c3307100. The workflow artifact and
simulator digests are recorded in the JSON. The exact final PR head was
[replayed independently](https://github.com/hulohot/tiny-npu/actions/runs/52641438313/job/162903973241):
all 100 records (96 layers and four position totals), both vocabulary
winners/scores, bytes and cycles matched, with the identical simulator digest.
All 48 regression tests also passed on that head.

## Expanded core physical feasibility

The same source passed all 48 numerical regression tests and real SRAM macro
checks, mapped synthesis, placement, CTS and global routing in
[SKY130 run 52578423028](https://github.com/hulohot/tiny-npu/actions/runs/52578423028).
At global route, OpenROAD reported 13.881 mm² design area, 40% utilization,
and +0.605 ns estimated clock slack at a 27.5 ns constraint. The historical
7.2 × 5.0 mm die had 838,018 scanned instances during detailed routing.
The detailed router reduced the initial 608,166 violations to 20,304 after
the 11th complete optimization iteration; 18,960 remained at 90% of iteration
12 when the hosted job was cancelled at its time limit. That run did not produce a completed routed database or GDS.

The `expanded` experiment (8.4 × 6.2 mm, placement density 0.38,
wider macro channels) completed detailed routing, GDS export and extracted
SPEF/STA in [run 52641438359](https://github.com/hulohot/tiny-npu/actions/runs/52641438359/job/162903972832).
The `compact` and `roomy` profiles remain reproducible. The larger die
is a routability tradeoff, not a density improvement.

| Metric | Expanded feasibility run |
|---|---:|
| Die area | 52.08 mm² |
| OpenROAD design area / utilization | 14.184 mm² / 28% |
| Detailed router markers | 421,856 → 0 |
| Extracted STA constraint | 27.5 ns |
| Setup WNS / TNS / violations | −0.4975 ns / −16.2598 ns / 50 |
| Hold WNS / TNS / violations | +0.2299 ns / 0 ns / 0 |

The actual routed GDS has matching LEF/GDS cell definitions. The last
global-route antenna repair iteration reported 25 violations, not a
final antenna check; post-detailed-route antenna repair was disabled.
Foundry DRC/LVS, timing closure, multicorner STA and power/IR remain open.
No silicon frequency or new tokens/s projection is claimed.

Source commit `e72302e608ddea7fceed2fbf4bf7129a619979cc`,
tree `b77be28de142ed54aaeb788c6105dab1204f1ef5`.
The artifact archive SHA-256 checksums are:

| Artifact (hosted, retention limited) | SHA-256 |
|---|---|
| [Routed checkpoint](https://github.com/hulohot/tiny-npu/actions/runs/52641438359/artifacts/18206486336) | `5951dfb7cb65876625d90aabd28d7bee7de444fd0beefa75367e46a28522b5bb` |
| [GDS](https://github.com/hulohot/tiny-npu/actions/runs/52641438359/artifacts/18206771390) | `7974558b995fc94fb77f51008192caf78e384815855c7b22901790b5eaefe025` |
| [Native render](https://github.com/hulohot/tiny-npu/actions/runs/52641438359/artifacts/18207410217) | `dd3a6a04ea179329cde46c3e3cf8d8a2e75f472730eff400408e05bdeed7c9a1` |
| [Extracted SPEF/STA](https://github.com/hulohot/tiny-npu/actions/runs/52641438359/artifacts/18207110895) | `cd012b1d97f2ec69348400385d591d094794c071dba16c82f80fc5e1b441819d` |
