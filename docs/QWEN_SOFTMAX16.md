# Signed INT16 attention softmax

Opcode 0x13 is a separate numerical softmax path, preserving opcode
0x05. Each row has N=1..64 signed little-endian INT16 logits. M counts
rows, flags is signed input fractional width [-16,16], K is the
first visible prefix length (0 means all N), IMM bit0 grows the
visible prefix by one for each succeeding row, capped at N. Other
columns are masked and produce zero. For single-query cached decode,
use independent rows with all supplied keys visible (K=0, IMM=0).

The output encodes nonnegative signed INT16 Q14 probabilities,
including exactly 16384 for a single visible key. The numerical
contract is:

- Subtract each visible logit from the signed row maximum without
  truncation. Convert nonnegative difference to Q8 using nearest-even.
- For delta <16, interpolate an offline-generated Q24 exponential
  table of 257 samples at i/16, with nearest-even rounding. At
  delta >=16, use zero. The maximum always contributes 2^24.
- Divide each term times 16384 by the sum of visible terms; round to
  nearest even. Masked positions are zero. Independent rounding may
  cause small deviations from the exact 16384 sum.

There is no runtime floating point. The hardware uses two SRAM scan
passes, a bounded 64-entry exponent bank, and a 40-step restoring
unsigned divider. In-place and odd-address operations are supported;
shifted source/destination overlaps are not. This is an isolated
attention primitive; nonzero-position full-model inference and
physical area, timing and power are not established by it.

Compiler and reference:
`python.tools.compile_precision_softmax.compile_precision_softmax`
and `reference_softmax16`. Tests use an independent Fraction/Decimal
reference, signed extrema, all-negative logits, tied rows, one and
64 visible keys, fixed and increasing prefixes, and SRAM guard/DMA
checks on actual packed simulations.

```sh
ctest --test-dir sim/verilator/build -R NPU_Precision_Softmax --output-on-failure
```

Verilator 5.032, both 64- and 256-bit memory paths: all seven packed
fixtures passed bit-exactly. At 256-bit width, length1 used 127 total
cycles (58 softmax), 64 equal logits 4,151 total (3,586 softmax),
two independent 64-key rows 7,899 total (7,170 softmax), and four
causal prefill rows of width4 used 1,151 total cycles (580 softmax).
These are simulation cycles, not physical performance.
