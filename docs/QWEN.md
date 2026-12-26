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

- Integrate standalone streamed projections into the full model compiler.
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
