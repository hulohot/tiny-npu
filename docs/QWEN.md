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

- Stream large matrix weights in output tiles, retaining wide activations
  and applying requantization only after complete K accumulation.
- Extend compiler allocation, positional rotation, grouped cache and
  microcode paging to accommodate larger layer shapes, and validate with
  synthetic and real checkpoint references.
- Characterize target-specific memory bandwidth and physical PPA; the
  current 108.5 tok/s projection is for TinyStories, not Qwen2.
