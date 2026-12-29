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
area, frequency and power are not measured for this modified design.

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
