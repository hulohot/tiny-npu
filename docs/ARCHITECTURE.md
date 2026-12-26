# Tiny NPU Architecture Specification

## 1. Overview

Tiny NPU is a minimal neural processing unit project aimed at transformer-style inference experiments.

### 1.0 Implementation Status (Truth Pass)

This document mixes **current implementation** and **target architecture**:

- **Implemented and tested now**: MAC/systolic/integration simulation paths covered by current Verilator tests.
- **Partially implemented / scaffolding**: several engines and control paths where behavior exists but is not fully feature-complete.
- **Roadmap / target design**: full ISA/engine capability and production-like NPU behavior described in later sections.

Treat this as an architecture target with incremental implementation, not a claim that every section is fully realized in current RTL.


### 1.1 Design Principles

1. **Testability First**: Every module must have a standalone testbench
2. **Modularity**: Independent engines communicate via well-defined interfaces
3. **Determinism**: Bit-exact results vs reference Python implementation
4. **Simplicity**: Optimize for understanding, not peak performance

### 1.2 Target Model Specifications

| Parameter | Value |
|-----------|-------|
| Hidden dimension | 64 |
| Attention heads | 4 |
| Head dimension | 16 |
| FFN dimension | 256 (4x hidden) |
| Layers | 4 |
| Max sequence length | 16 |
| Vocabulary size | 256 |
| Quantization | INT8 per-tensor symmetric |

---

## 2. Top-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Tiny NPU Top                                │
├─────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │              AXI4-Lite Control Interface                     │   │
│  │   • Configuration registers                                  │   │
│  │   • Start/reset/status                                       │   │
│  └───────────────────────┬─────────────────────────────────────┘   │
│                          │                                          │
│  ┌───────────────────────▼─────────────────────────────────────┐   │
│  │              Microcode Controller                            │   │
│  │   • Instruction fetch from SRAM                              │   │
│  │   • Decode and dispatch to engines                           │   │
│  │   • Scoreboard tracking                                      │   │
│  │   • Barrier synchronization                                  │   │
│  └──────┬──────┬──────┬──────┬──────┬──────┬──────────────────┘   │
│         │      │      │      │      │      │                        │
│  ┌──────▼──┐ ┌─▼────┐ ┌▼─────┐ ┌▼──────┐ ┌▼─────┐ ┌▼──────────┐   │
│  │  DMA    │ │ GEMM │ │SOFT  │ │ LAYER │ │ GELU │ │   VEC     │   │
│  │ Engine  │ │Engine│ │MAX   │ │ NORM  │ │Engine│ │  Engine   │   │
│  │ (DDR↔   │ │16×16 │ │Engine│ │Engine │ │      │ │(Add/Mul/  │   │
│  │  SRAM)  │ │syst. │ │      │ │      │ │      │ │ Copy/     │   │
│  │         │ │array)│ │      │ │      │ │      │ │ Clamp)    │   │
│  └────┬────┘ └──┬───┘ └──┬───┘ └───┬───┘ └──┬───┘ └─────┬─────┘   │
│       │         │        │         │        │           │          │
│  ┌────┴─────────┴────────┴─────────┴────────┴───────────┴─────┐   │
│  │                      Crossbar Switch                        │   │
│  │              (Arbitrated access to SRAM)                    │   │
│  └───────────────────────────┬─────────────────────────────────┘   │
│                              │                                      │
│  ┌───────────────────────────▼─────────────────────────────────┐   │
│  │                      On-Chip SRAM                           │   │
│  │  ┌─────────────────────┐  ┌─────────────────────┐          │   │
│  │  │    SRAM0 (64KB)     │  │   SRAM1 (8KB)       │          │   │
│  │  │  • Weights          │  │  • LayerNorm beta   │          │   │
│  │  │  • Activations      │  │  • Residuals        │          │   │
│  │  │  • Microcode        │  │  • Scratch          │          │   │
│  │  │  • KV-cache         │  │                     │          │   │
│  │  └─────────────────────┘  └─────────────────────┘          │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │              AXI4 DDR Interface                              │   │
│  │   • Burst reads/writes for weight loading                    │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 3. Instruction Set Architecture (ISA)

### 3.1 Instruction Format

Fixed 128-bit instruction width for simple decode logic:

```
 127 112 111 96 95   80 79   64
 +-------+-------+--------+--------+
 |  imm  |   K   |   N    |   M    |
 |16 bits|16 bits|16 bits |16 bits |
 +-------+-------+--------+--------+

 63   48 47   32 31   16 15   8 7  0
 +--------+--------+--------+-------+------+
 |  src1  |  src0  |  dst   | flags |opcode|
 |16 bits |16 bits |16 bits | 8 bits|8 bits|
 +--------+--------+--------+-------+------+
```

### 3.2 Opcodes

The following table describes the target ISA. The current engine implementations use the controller/testbench mappings documented in Sections 5.1–5.6. The transformer program and hardware readiness remain incomplete.

| Code | Mnemonic | Engine | Description | Fields Used |
|------|----------|--------|-------------|-------------|
| 0x00 | NOP | - | No operation | - |
| 0x01 | DMA_LOAD | DMA | DDR → SRAM | dst=SRAM, src0=DDR, M=bytes |
| 0x02 | DMA_STORE | DMA | SRAM → DDR | src0=SRAM, M=bytes |
| 0x03 | GEMM | GEMM | Matrix multiply | dst, src0, src1, M, N, K, imm=scale/shift |
| 0x04 | VEC | Vector | Generic vector operation | flags=operation, dst, src0, src1, N |
| 0x05 | SOFTMAX | Softmax | Q4 row logits → probabilities | dst, src0, M=rows, N=cols, flags[0]=causal |
| 0x06 | LAYERNORM | LayerNorm | Q4 affine row normalization | dst, src0, src1=gamma, imm=beta, M=rows, N=dim |
| 0x07 | GELU | GELU | Signed INT8 Q4 activation | dst, src0, N=count |
| 0x08 | VEC_ADD | Vector | Element-wise add | dst, src0, src1, M, N |
| 0x09 | VEC_MUL | Vector | Element-wise mul | dst, src0, src1, M, N |
| 0x0A | VEC_COPY | Vector | Contiguous byte copy | dst, src0, N=elements |
| 0x0B | VEC_COPY2D | Vector | Strided row copy | dst, src0, M=rows, N=bytes/row, K=src_stride, imm=dst_stride |
| 0x0C | VEC_COMBINE | Vector | Balanced-byte partial sums to INT64/INT16 | dst, src0=HH plane, N=rows, K=plane stride bytes, imm=scale/shift, flag0=INT16 |
| 0x0D | RMS16 | LayerNorm | Signed INT16 two-pass RMSNorm | dst, src0=input, src1=gamma, M=rows, N=width, flags=input frac, K.low=gamma frac, imm.high=epsilon exponent, imm.low=output frac |
| 0x0E | ADD16 | Vector | Scaled signed residual add | dst, src0=A, src1=B, N=count, flags=fracA, K.low=fracB, imm.low=fracY |
| 0x0F | MUL16 | Vector | Scaled signed multiply | same as ADD16 |
| 0x10 | SILU16 | Vector | Scaled signed SiLU, integer sigmoid | same as ADD16, src1 and fracB ignored |
| 0x11 | SWIGLU16 | Vector | Fused signed SiLU(A)*B | same as ADD16 |
| 0x12 | COMBINE_SELECT | Vector | Signed full-precision global argmax | dst, src0=HH plane, M=token high16, N=rows, K=plane stride bytes, imm=token low16, flags4/5=first/last |
| 0xFE | BARRIER | - | Wait all engines | - |
| 0xFF | END | - | End of program | - |

### 3.3 GEMM Flags

| Bit | Name | Description |
|-----|------|-------------|
| 0 | TRANSPOSE_B | Transpose weight matrix |
| 1 | REQUANT | Apply requantization (imm = scale\|shift) |
| 2 | ACCUMULATE | Accumulate with existing output |
| 3 | SELECT_TOKEN | Reduce raw single-row INT32 scores instead of storing logits |
| 4 | SELECT_FIRST | Reset reduction validity at the first vocabulary tile |
| 5 | SELECT_LAST | Write the winning unsigned 32-bit token ID to dst |
| 6 | ALLOW_PREFETCH | Allow fetch of the immediate next instruction during this GEMM, subject to code-range safety |

Token selection uses GEMM with M=1, N>0, bits 1 and 2 clear, and imm
equal to the vocabulary tile's starting token index (0..65535).
The reduction persists across DMA/GEMM instructions, including an optional
independent prefetch of the next vocabulary tile. First
and last may both be set for a single tile. Selection compares signed
INT32 accumulated scores and breaks ties by smallest global token ID;
no probability normalization is required for greedy argmax. Only the
last tile writes four little-endian bytes to SRAM; software can DMA
those four bytes out. Start every new reduction with SELECT_FIRST.
The packed compiler limits greedy vocabulary size to 65536 and
preserves the legacy full-logit mode. Malformed selection flag/dimension
combinations are outside the ISA contract.


---

## 4. Memory Architecture

### 4.1 SRAM0 Memory Map (64KB)

```
Address     Size    Name            Description
────────────────────────────────────────────────────────────
0x0000      12KB    QKV_WEIGHTS     Query/Key/Value weights (3 × 4KB)
0x3000      4KB     OUT_PROJ        Output projection weights
0x4000      16KB    FFN_UP          FFN up-projection weights
0x8000      16KB    FFN_DOWN        FFN down-projection weights
0xC000      1KB     INPUT           Input activations [seq_len, hidden]
0xC400      1KB     LN1_OUT         Post-LayerNorm activations
0xC800      256B    Q_HEAD          Per-head query buffer (reused)
0xC900      256B    K_HEAD          Per-head key buffer (reused)
0xCA00      256B    V_HEAD          Per-head value buffer (reused)
0xCB00      256B    SCORES          Attention scores Q×K^T
0xCC00      256B    PROBS           Softmax output (reused)
0xCD00      256B    CONTEXT         Attention context (reused)
0xCE00      1KB     ATTENTION       Concatenated attention output
0xD200      1KB     PROJ_OUT        Output projection result
0xD600      1KB     RESIDUAL1       First residual (X + attention)
0xDA00      1KB     LN2_OUT         Post-FFN LayerNorm
0xDE00      4KB     FFN_INTER       FFN intermediate activations
0xEE00      1KB     FFN_OUT         FFN output
0xF200      1KB     OUTPUT          Block output
0xF600      2.5KB   UCODE           Microcode storage (~100 instr)
```

### 4.2 SRAM1 Memory Map (8KB)

```
Address     Size    Name            Description
────────────────────────────────────────────────────────────
0x0000      64B     LN1_BETA        LayerNorm 1 beta/gamma
0x0040      64B     LN2_BETA        LayerNorm 2 beta/gamma
0x0100      1KB     RESIDUAL        Residual connection buffer
0x0500      6KB     KV_CACHE        Key/value cache for generation
```

---

## 5. Engine Specifications

### 5.1 GEMM Engine (Systolic Array)

**Architecture target**: 16×16 weight-stationary systolic array

The current functional core implements the skewed-stream interface and
column-ordered outputs using 256 local MAC accumulators and column-banked
weights. It selects the active weight within each column rather than
a route-through-neighbor PE implementation; the diagram below illustrates
the intended systolic architecture, not a verified physical topology.

```
         Activations flow DOWN (one row per cycle)
              │      │      │      │
              ▼      ▼      ▼      ▼
           ┌────┐ ┌────┐ ┌────┐ ┌────┐
    ──▶    │MAC │▶│MAC │▶│MAC │▶│MAC │──▶ Output
           │ 0,0│ │ 0,1│ │ 0,2│ │ 0,F│
           └────┘ └────┘ └────┘ └────┘
              │      │      │      │
           ┌────┐ ┌────┐ ┌────┐ ┌────┐
    ──▶    │MAC │▶│MAC │▶│MAC │▶│MAC │──▶ Output
           │ 1,0│ │ 1,1│ │ 1,2│ │ 1,F│
           └────┘ └────┘ └────┘ └────┘
              │      │      │      │
              :      :      :      :
           ┌────┐ ┌────┐ ┌────┐ ┌────┐
    ──▶    │MAC │▶│MAC │▶│MAC │▶│MAC │──▶ Output
           │ F,0│ │ F,1│ │ F,2│ │ F,F│
           └────┘ └────┘ └────┘ └────┘
```

**Operation**:
1. Load weights into array (stationary)
2. Stream activations through (one per cycle per row)
3. Partial sums propagate right
4. Results accumulate in output registers

**Tiling**: For [M,K] × [K,N] where K > 16:
- Break into 16×16 tiles
- Accumulate partial sums across K dimension

**Requantization**:
```
output = clamp(round((accumulator * scale) >> shift), -128, 127)
```

**Implemented numerical RTL subset:** signed INT8 row-major A[M,K] and
B[K,N] (or stored as B[N,K] when TRANSPOSE_B is set), addressing SRAM0
using the decoded src0/src1/dst. The controller loads one zero-padded
16×16 weight and activation tile through synchronous 64-bit word reads,
consuming only the valid lanes within each logical row and tile. For
transposed B, contiguous physical K rows are loaded as array weight
columns, avoiding strided byte accesses and software-side transpose. It streams
skewed activations into the existing functional weight-stationary array,
captures each result column, and accumulates INT32 partials across K
tiles. M and N are tiled too, including non-multiple edge dimensions.
The array now uses a conventional rising-edge clock rather than the
previous dual-edge simulation workaround.

- REQUANT=0: write signed INT32 results as four little-endian bytes per
  element. REQUANT=1: write saturated INT8 after unsigned 8-bit scale,
  arithmetic right shift and round-half-up (add 2^(shift−1) before shift).
- ACCUMULATE adds existing C in its selected output format to the
  INT32 accumulator before optional requantization. Shift >=63 rounds
  to zero. M=0/N=0 writes nothing; K=0 produces zero or accumulated C.
- All operands/results must be in valid nonwrapping SRAM0 ranges;
  destructive overlap of C with A/B is not supported.
- This is a numerical baseline using the existing weight-stationary array,
  not a physically optimized MAC-to-MAC systolic mesh. Tile loads consume
  up to eight valid bytes per registered word; output stores and prior-C
  accumulation reads remain byte-serial. Physical timing is unverified.

The NPU_GEMM regression compares actual SRAM bytes to an independent
golden matrix multiply, including signed extrema, 17×19×18 tiling,
transposed weights, raw/requantized output, accumulation, zero dimensions,
unaligned operands, exact word-chunk request order/count and guard bytes.

### 5.2 Softmax Engine

**Implemented**: opcode 0x05 operates on a contiguous M×N SRAM0
matrix, 1–16 rows/columns. SRC0 and DST are byte addresses. Flags[0]
enables causal masking (column > row). Zero or unsupported dimensions
issue no SRAM accesses. Exact input/output alias is supported; otherwise
use disjoint, nonwrapping ranges.

Input is signed INT8 Q4 (logit = code / 16); upstream GEMM
requantization must include the desired attention scale. Each row is
buffered and the maximum is taken over unmasked columns only. The
widened unsigned difference max−logit is 0–255, indexing a constant
ROM round(2^24 × exp(−difference/16)). Masked terms contribute zero.
After summation, output codes are round-to-nearest-even(127 × exp/sum)
in [0,127]; masked outputs are exactly zero. Independent rounding
means row codes need not sum exactly to 127. Downstream attention GEMM
consumes these as positive signed INT8 codes; software must account
for the 1/127 scale (e.g. approximate by 1/128 for a shift-only path).
The division is a functional arithmetic baseline, not timing-optimized.
Python golden defaults to Q4; frac_bits=0 is legacy unit-scale input.

Tests independently check actual SRAM outputs for 16×16 and
rectangular rows, causal/unmasked, signed extrema, uniform logits,
zero/unsupported dimensions, in-place and guards, including a real
GEMM → softmax → GEMM sequence.

### 5.3 LayerNorm Engine

Two-pass algorithm:

**Pass 1: Compute Mean + Variance**
- Sum(x) → mean
- Sum((x - mean)²) → variance

**Pass 2: Normalize + Scale**
- x_norm = (x - mean) × rsqrt(var + ε)
- y = x_norm × gamma + beta

**Implemented:** opcode 0x06 operates on M contiguous rows with hidden
dimension N (1–64), source/destination byte addresses SRC0/DST, and
per-column gamma and beta arrays at SRAM0 addresses SRC1 and IMM.
All four tensors are signed INT8 with four fractional bits (code/16).
Gamma and beta are shared across rows (gamma=16 encodes unity).
Population variance uses exact accumulated integer sums; epsilon is
2^-16 in real units. The hardware computes a floor-Q16 square root
of N·sum(code²)−sum(code)²+N²/256 using a 32-cycle restoring integer
algorithm. Affine output codes use nearest-even rounding of the
fixed-point ratio and INT8 saturation. The finite root precision can
affect last-bit rounding near a quantization boundary.

The adapter reads from SRAM0 A/B, stores one row, then drains its
results before the next row. Identical SRC0/DST is supported; otherwise
use disjoint, nonwrapping ranges, including gamma/beta. M=0, N=0, and
unsupported N>64 issue no SRAM accesses. Tests cover multiple rows,
signed extrema, constant rows (output beta), sub-code variance,
saturation, 64/1/0 dimensions, in-place, and guard bytes. This is a
functional arithmetic baseline; division and timing are not optimized.

### 5.4 GELU Engine

Approximate GELU via 256-entry LUT:
```
GELU(x) ≈ 0.5 × x × (1 + tanh(√(2/π) × (x + 0.044715 × x³)))
```

**Implemented:** opcode 0x07 uses byte addresses SRC0 and DST in SRAM0
and N as the contiguous element count (0–65535). Input and output codes
are signed INT8 with four fractional bits (value = code / 16, range
[-8, 7.9375]). The constant ROM maps each code to
round-to-nearest-even(16 × GELU(code / 16)), saturated to INT8.
For example, input codes -16, +8 and +16 yield -3, +6 and +13.
GEMM requantization must produce this same scale before GELU; weights
and GEMM scaling remain software responsibility. The legacy unit-scale
reference can be requested with `gelu_golden(x, frac_bits=0)`, but RTL
uses four fractional bits. This is a functional fixed-point baseline,
not model-calibrated GPT-2 quantization.

The SRAM adapter serializes reads and writes and completes only after
the last write. Zero count is a no-op. Identical source/destination is
supported; otherwise use non-overlapping, nonwrapping ranges. Tests
check all 256 codes, length 4096, repeated starts and an actual
GEMM → GELU → AXI DMA store sequence without manual barriers.

### 5.5 Vector Engine

The optional COPY2D opcode performs a direct registered-byte SRAM read
followed by a write, advancing both row bases by independently specified
16-bit byte strides. M or N zero produces no traffic; legacy COPY and
ALU operations are unchanged. The compiler emits only disjoint valid
SRAM ranges, and COPY2D is not a memmove (overlapping source/destination
and out-of-range rectangles are outside the ISA contract). Rows may be
gathered from one wider tensor or scattered into it. Optional
`strided_heads=true` emits four COPY2D instructions per attention head
instead of four per token per head, preserving identical tensor layout
and payloads.


Element-wise operations:
- VEC_ADD: Saturating addition (for residuals)
- VEC_MUL: Fixed-point multiplication
- VEC_COPY: Contiguous copy
- VEC_COPY2D: 2D strided copy (for attention head scatter/gather)
- VEC_CLAMP: Clamp to range

**Implemented and tested top-level subset:** contiguous INT8 vectors in SRAM0,
using the actual controller encodings (`npu_utils.h`):

| Opcode | Operation | Fields |
|---|---|---|
| 0x08 | VEC_ADD | dst, src0, src1, N=elements |
| 0x09 | VEC_MUL | dst, src0, src1, N=elements |
| 0x0A | VEC_COPY | dst, src0, N=elements |
| 0x0B | VEC_COPY2D | dst, src0, M=rows, N=bytes/row, K=source stride, imm=destination stride |
| 0x0C | VEC_COMBINE | dst, src0=HH plane, N=rows, K=plane stride bytes, imm=scale/shift, flag0=INT16 |

ADD saturates to [-128, 127]; MUL rounds as `(a*b + 64) >>> 7` and saturates.
The adapter samples both synchronous read ports, feeds the vector ALU,
then commits a byte to SRAM0. N=0 performs no writes. N is 16-bit; programs
must supply valid byte ranges in SRAM0 without wrapping or destructive
partial overlap (exact in-place addressing is permitted for legacy vector operations).
COPY2D uses disjoint rectangles as described above; remaining target vector
opcodes are not implemented by this adapter.

The controller serializes dispatch by default, except an explicit GEMM
ALLOW_PREFETCH (flag bit 6) followed immediately by DMA_LOAD with
PREFETCH (flag bit 0). The controller permits the load to overlap only
the lone active GEMM, after checking nonwrapping byte ranges within
SRAM0 and disjoint **aligned word** intervals for its destination,
GEMM A/B/C, and the latched microcode range. GEMM C must also be
disjoint from microcode before any early instruction fetch. Unsafe or
unflagged loads wait for serial dispatch. The next operation waits
for both engines; DMA STORE and every other compute engine stay serial.

Port B gives GEMM read requests priority; instruction fetch holds its
READ state until granted, and then captures the synchronous result.
Port A gives GEMM writes priority over DMA LOAD commits; DMA retains
its buffered beat, address, and mask until the write is accepted.
The program stops issuing on DMA fault and drains both outstanding
engines before done. Already-launched GEMM work may complete; no rollback.
The compiler uses two disjoint vocabulary slots and only sets the paired
flags for valid greedy tile pairs. Optional `align_ddr` packing pads before
each load payload so the source and destination share the same low three
address bits; padding is never read. Vocabulary tiles are independently
aligned even when their lengths are irregular, with addresses recorded in
the manifest. Tensor codes, dimensions and arithmetic are unchanged. There is no general out-of-order
scheduler or arbitrary multi-engine overlap.

### 5.6 DMA Engine

**Implemented and tested:** byte-addressed transfers between external AXI4
memory and SRAM0. One INCR transaction at a time. Aligned reads and writes
use up to sixteen 64-bit beats, capped at the 4KiB address boundary and exact
remaining length. Each store burst issues AW once, gathers and sends
its W beats in order, and waits for B after WLAST.
Aligned interior spans of at least eight bytes use a full 64-bit beat
(`AxSIZE=3`, all eight write strobes); unaligned heads and short tails use
exact narrow byte beats (`AxSIZE=0`, lane address[2:0], one strobe). A 64-bit
elastic single-beat buffer commits an aligned SRAM word in one cycle,
or splits an unaligned SRAM beat across two byte-masked words. Narrow
beats update one lane only. RREADY is asserted when the buffer is empty
or its previous beat's final SRAM write commits on that edge; address
counters advance on accepted valid R beats. The next AR may launch
after the prior RLAST handshake while its last SRAM write is pending.
The DMA finishes only after the final buffered word commits.
An ideal continuous R source and uncontended aligned SRAM can accept
one 64-bit beat on every data edge within a burst. Independently
unaligned SRAM addresses require two commits; GEMM write conflicts
hold data, mask and address until grant. SRAM0 retains 64 KiB in 8,192 × 64-bit words, two synchronous
read ports and one byte-enabled write port. The byte address space and
legacy engine read latency are unchanged. Simulation initialization uses
8,192 little-endian 64-bit hex words (low byte at the lowest address);
SRAM1 still uses byte hex values. On stores, after the initial read,
the next byte read is issued while capturing
the previous byte; no speculative read follows the final byte.
Address, size, strobes and captured data stay stable under backpressure.

Microcode fields (32-bit absolute DDR address, 16-bit SRAM address):
| Opcode | Direction | SRAM address | DDR address | Count |
|---|---|---|---|---|
| 0x01 | LOAD | dst | {imm, src0} | M bytes |
| 0x02 | STORE | src0 | {imm, dst} | M bytes |

DMA_LOAD flag bit 0 requests the bounded prefetch window described above;
other LOADs and all STOREs are blocking. Zero-length commands issue no
memory traffic. Valid address ranges must
not wrap or overwrite live microcode. A non-OKAY AXI response or unexpected
RLAST aborts the command and program. The DMA discards the invalid read beat
and drains any remaining response through observed RLAST before signaling
completion. RREADY guarantees the immediately preceding accepted beat
has committed by the invalid handshake, including a split second word;
previously successful beats remain committed. The slave must
eventually provide RLAST (no protocol timeout is implemented). The control
STATUS register (0x04) exposes sticky DMA fault at bit 2, done at bit 1,
busy at bit 0. Starting a new program clears fault. Bytes already committed
before an error are not rolled back; a failed read beat does not write SRAM.
An errored write response covers its entire burst, which may already have
been committed by the slave. No following burst is started after B error.

The top-level DMA regression uses a byte-addressed AXI memory model with
deterministic channel backpressure. It checks unaligned LOAD → vector COPY →
STORE, all eight DDR byte offsets, lengths around 8-byte boundaries, exact
wide/narrow transactions and per-byte addresses, 16-beat and 4KiB/64KiB
crossings, zero count, guard bytes, middle-beat response error draining,
early/late RLAST, WLAST on the final beat, whole-burst write response errors
and read/write fault relaunch.

---

## 6. Control Flow

### Control register AXI-Lite interface

The control port accepts one outstanding write and one outstanding read.
AW and W may arrive independently in either order; byte strobes preserve
unwritten lanes. BVALID/BRESP and RVALID/RDATA/RRESP are held until the
corresponding READY handshake. Reads snapshot the register at AR acceptance,
including volatile STATUS bits. The existing 16-word register decode and
offsets are unchanged.

CTRL (0x00) bit 0 is rising-edge launch; software clears it before starting a
subsequent program. UCODE_BASE (0x08) and UCODE_LEN (0x0C) are set before
launch. While busy, nonzero-strobe writes to configuration and attempts to
set CTRL bit 0 return SLVERR without modification; clearing CTRL is allowed.
STATUS (0x04) is read-only (writes have no effect), and zero-strobe writes
are no-ops. STATUS busy/done reflect the existing controller state (done is
a completion pulse); DMA fault is sticky until the next accepted launch.
This is a bounded single-outstanding implementation, not a protocol
certification or a change to the DMA master interface.

### 6.1 Microcode Controller

Three-stage pipeline:
1. **Fetch**: Read 128-bit instruction from SRAM
2. **Decode**: Extract opcode, addresses, dimensions
3. **Dispatch**: Send to the target engine after all engines are idle (current conservative implementation)

**Scoreboard**: Track which engines are busy
- 6 slots (one per engine)
- Stall dispatch until all engines and scoreboard entries are idle
- Barrier instruction waits for all slots clear

### 6.2 Target Execution Example: Single Attention Head (not yet implemented end to end)

```asm
; Load Q, K, V weights for this head via DMA (done before)
; Input activations in SRAM0 @ 0xC000

; LayerNorm
LAYERNORM dst=0xC400 src0=0xC000 src1=gamma_addr imm=beta_addr M=16 N=64
BARRIER

; Q projection: LN_out[16,64] × Wq[64,16] → Q[16,16]
GEMM dst=0xC800 src0=0xC400 src1=SRAM0:Wq M=16 N=16 K=64 imm=0x0701
BARRIER

; K projection
GEMM dst=0xC900 src0=0xC400 src1=SRAM0:Wk M=16 N=16 K=64 imm=0x0701
BARRIER

; V projection
GEMM dst=0xCA00 src0=0xC400 src1=SRAM0:Wv M=16 N=16 K=64 imm=0x0701
BARRIER

; Attention scores: Q[16,16] × K^T[16,16] → S[16,16]
GEMM dst=0xCB00 src0=0xC800 src1=0xC900 M=16 N=16 K=16 flags=TRANSPOSE_B imm=0x0701
BARRIER

; Softmax with causal mask
SOFTMAX dst=0xCC00 src0=0xCB00 M=16 N=16 flags=CAUSAL
BARRIER

; Context: P[16,16] × V[16,16] → Context[16,16]
GEMM dst=0xCD00 src0=0xCC00 src1=0xCA00 M=16 N=16 K=16 imm=0x0701
BARRIER

; Scatter context into concatenated attention buffer
VEC_COPY dst=0xCE00 src0=0xCD00 M=16 K=16 imm=64  ; stride=64 for concat
```

---

## 7. Test Strategy

### 7.1 Testing Philosophy

Every module must be testable standalone with:
1. **Unit tests**: Individual engine correctness
2. **Integration tests**: Multi-engine pipelines
3. **Golden reference**: Python/C++ reference for bit-exact comparison
4. **Regression tests**: CI runs on every commit

### 7.2 Test Pyramid

```
                    ┌─────────────────┐
                    │  End-to-End     │  Run GPT-2 inference
                    │  Demo Tests     │  Compare tokens vs PyTorch
                    │  (1 test)       │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │  Integration    │  Full transformer block
                    │  Tests          │  Attention + FFN + residuals
                    │  (5 tests)      │
                    └────────┬────────┘
                             │
         ┌───────────────────┼───────────────────┐
         │                   │                   │
┌────────▼────────┐ ┌────────▼────────┐ ┌────────▼────────┐
│  Engine Tests   │ │  Engine Tests   │ │  Engine Tests   │
│  (GEMM)         │ │  (Softmax)      │ │  (LayerNorm)    │
│  Matrix mult    │ │  Exp/sum/norm   │ │  Mean/var/norm  │
└─────────────────┘ └─────────────────┘ └─────────────────┘
         │                   │                   │
┌────────▼────────┐ ┌────────▼────────┐ ┌────────▼────────┐
│  Unit Tests     │ │  Unit Tests     │ │  Unit Tests     │
│  (MAC array)    │ │  (LUTs)         │ │  (rsqrt)        │
│  Single PE      │ │  Table lookup   │ │  Fixed-point    │
└─────────────────┘ └─────────────────┘ └─────────────────┘
```

### 7.3 Test Coverage Requirements

| Module | Test Type | Coverage Criteria |
|--------|-----------|-------------------|
| MAC unit | Unit | All input combinations, overflow, saturation |
| Systolic array | Unit | 16×16 matmul, tiling, boundary conditions |
| GEMM engine | Engine | Various matrix shapes, requantization, tiling |
| Softmax engine | Engine | Numerical stability, causal mask, INT8 range |
| LayerNorm | Engine | Mean/variance accuracy, rsqrt LUT accuracy |
| Vector engine | Engine | All operations, strided copy, saturation |
| DMA engine | Engine | Burst transfers, alignment, completion |
| Controller | Integration | Instruction fetch, scoreboard, barrier |
| Attention | Integration | Full head compute, bit-exact vs reference |
| Transformer block | Integration | Layer-by-layer verification |
| Full NPU | E2E | Token generation matches PyTorch |

### 7.4 Golden Reference

Python reference implementation:
```python
def gemm_golden(A, B, scale=1.0, shift=0):
    """Reference INT8 GEMM with INT32 accumulation."""
    A_i32 = A.astype(np.int32)
    B_i32 = B.astype(np.int32)
    C = A_i32 @ B_i32  # INT32 accumulation
    C = (C * scale) >> shift  # Requantization
    return np.clip(C, -128, 127).astype(np.int8)

def softmax_golden(x, causal=False):
    """Reference fixed-point softmax."""
    x = x.astype(np.float32)  # Use FP32 for reference
    if causal:
        mask = np.triu(np.ones_like(x), k=1) * -1e9
        x = x + mask
    x_max = np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x - x_max)
    return (exp_x / np.sum(exp_x, axis=-1, keepdims=True))
```

### 7.5 CI/CD Testing

GitHub Actions workflow:
1. **Build**: Compile all simulation targets
2. **Unit Tests**: Run individual engine tests
3. **Integration Tests**: Run multi-engine tests
4. **Golden Comparison**: Verify bit-exact vs Python reference
5. **Lint**: Verible linting for style

---

### Numerical transformer-block regression

The separate NPU_Transformer CTest executes a synthetic pre-norm,
single-head causal block with M=4 tokens, hidden/head width D=4,
and FFN width F=8. Projection biases are zero; both LayerNorm affine
parameter sets are nontrivial. All input/weight bytes are loaded via
AXI DMA (including stalls), with intermediate SRAM initialized to
sentinels. No host-written intermediate activations are supplied.

The program executes LN1 → Q/K/V GEMM → scaled QKᵀ → causal softmax
→ attention×V → output GEMM → residual ADD → LN2 → FFN expansion
→ GELU → FFN contraction → residual ADD → AXI DMA store, without
manual barriers. Q4×Q4 GEMM uses multiplier 1, shift 4; scaled
attention logits use shift 5 for 1/√4. Probability×V uses 129/2^14
as an approximation to 1/127. The standalone golden calculations use
documented rounding/saturation and are independent of the DUT.
All tensors, guard bytes, DMA transaction addresses and final
external bytes are checked. Two launches differ only in the final token;
the first three output rows must be exactly equal and the last must differ.

This validates one complete synthetic fixed-point block, not a real
GPT-2 checkpoint, tokenizer/embeddings, multi-head or multi-layer
execution, autoregressive generation, or hardware timing.

### Python-generated executable block images

`python.tools.compile_block` packs pre-quantized signed Q4 tensors into
a contiguous DDR image, allocates non-overlapping SRAM0 tensors with
guard bytes, and emits little-endian 16-byte instructions at the
reserved base 0xF600. `layout.json` records SRAM/DDR addresses, tensor
shapes/scales, program count and output address. The compiler serializes
one or more dependent blocks, including optional projection
biases expanded across token rows through vector ADD; it rejects
unsupported dimensions, signed-code ranges, SRAM overflow and program
overflow. Head widths 1/4/16/64 permit exact shift for 1/sqrt(head_width); hidden width ≤64. The optional heads parameter must divide hidden. Full Q/K/V projections execute first; multi-head execution gathers per-token contiguous head slices with vector COPY, computes independent causal attention for each head, and scatters head contexts into the contiguous concatenation before output projection.
The optional per-matrix `weight_scales` specification encodes a positive
uint8 multiplier and shift 0–62; when input/output activations both
use Q4, GEMM requantization is precisely the weight scale. This lets
matrix weights use finer INT8 code scales while preserving Q4 activation
semantics, including default Q4 weight scaling. The legacy demo pack is
still not an executable program image.

The optional mixed-precision compiler profile is backwards compatible:
`residual_frac=4` (default) emits identical ISA and data; Q10/Q11
residual/input selects LayerNorm flags[1:0]=1/2, respectively.
LayerNorm still outputs Q4 and uses Q4 gamma/beta; the epsilon term
in the Q32 radicand is shifted by 2F+16 for input fractional bits F.
GELU flags[0]=1 selects a constant Q10 LUT; default is Q4. For the
mixed profile, Q/K/V, attention context and FFN expansion/GELU use Q10,
softmax logits Q4 and probability code/127, projection/FFN contraction
return to residual scale (Q10 or Q11). Projection bias codes must
match their destination format. GEMM's multiplier/shift is adjusted
for input/output fractional bits, and unsupported settings are rejected.
The hardware data width remains 8 bits.

The optional local pinned tiny-gpt2 checkpoint experiment compiles actual
two-layer, two-head weights and token/position embeddings. It compares
all packed tensor outputs against the independent quantized reference
and reports float-vs-quantized hidden errors. The fixed Q4 activation
granularity can eliminate tiny residual updates entirely; mixed precision
retains model updates on the tested sequences. Exact RTL match does not
establish general model quality or token fidelity.
See README for the local reproduction procedure (checkpoint data is
not redistributable by this workflow and not part of CI).

The NPU_Packed test generates fixtures at build time with the real
compiler and an independent NumPy golden. The C++ RTL driver reads
raw bytes without reconstructing instructions; input/parameters load
from DDR over AXI, and results/guards/transactions are checked for a
four-token one-block case and a three-token two-block case with
nonzero projection biases and rectangular FFN width. Multi-head fixtures
cover hidden width 8 with two width-4 heads, and two blocks with hidden
width 2 and two width-1 heads. All head slices and concatenations are
checked; this demonstrates reusable compiled multi-head/multi-layer
execution, not yet exported trained weights.

### Tiled vocabulary projection

Optional `lm_head` includes final Q4 LayerNorm of the last input token
and raw INT32 transposed GEMM, using one uniform INT8 weight scale across
all vocabulary rows. Weight tiles are stored as [vocabulary, hidden]
external bytes; each iteration DMA loads a tile, multiplies it by the
normalized last-token row, and DMA stores the raw little-endian result.
The guarded weight/logit SRAM buffers are reused and the final short
tile leaves the untouched scratch suffix intact. Manifest records
full DDR output size and logit scale (weight scale / 16);
`output_sram` is the reused tile scratch, not a full-vocabulary array.

The head fixture independently checks every logit and deterministic
first-index argmax, including a partial tile. The local pinned tiny-gpt2
run uses 8,192-row tiles across 50,257 tokens, fits into the same 16-byte
instruction image, and reports agreement with the floating reference
on the tested input. Neither the model file nor derived packed weights
are required by, or committed for, normal CI.

### Reusable layer workspace

Optional `reuse_workspace=true` in the packed compiler keeps one
persistent residual buffer plus a single reusable scratch arena. Each
layer's final residual ADD writes directly into the persistent buffer
after its previous contents have been consumed; both ADD operands are
in disjoint scratch tensors. The next layer starts allocating at the
same scratch base. Final LayerNorm and vocabulary tiles reuse that
arena as well. No additional DMA or COPY instructions are needed in
production mode. Each layer's weights are still loaded from DDR;
weights and intermediates within a single layer must fit.

The manifest records `scratch_base`, exclusive `workspace_peak_end`,
`state_sram`, tensor `scope`, `retained`, and whether individual
guards remain invariant. Historical addresses can overlap across
scopes and are not valid final SRAM readbacks. The last residual and
outer scratch guards remain invariant; internal scratch guards may
have been payload addresses in another scope. The runner checks final
live tensors, outer and persistent guards, and exact DDR transaction
order. Optional `audit_layers=true` emits one guarded DDR snapshot
per layer (independent golden comparison), useful for debugging without
retaining all scratch. This adds DMA traffic only in audit mode.
Default disjoint allocation and full-tensor inspection remain unchanged.

Optional `compact_workspace=true` (requires reuse_workspace) further
shares one matrix scratch slot of max(hidden², hidden×FFN) bytes across
the six projections. The compiler emits a matrix DMA load immediately
before the corresponding GEMM; serialized dispatch guarantees its last
use precedes the next matrix load. LayerNorm gamma/beta and projection
biases do not share this slot. All heads reuse their gather, score,
probability and context scratch after each scatter into the persistent
concatenated context. No instruction or DDR payload changes are needed.
Manifests mark these historical tensor instances as `temporary` and
non-retained. Independent snapshots and final live tensors are checked;
outer guards, not expired temporary payloads, remain invariant.

The instruction stream still resides in SRAM and must fit its reserved
region, so deeper/multihead models also face instruction capacity.
This mode does not yet split a matrix that is too large for one layer,
extend hidden width beyond 64 or context beyond 16, or implement a KV cache.

### Host-driven autoregressive execution

The host greedy driver invokes the checkpoint compiler then the actual
RTL simulator for each context. The simulator checks and exports its
raw signed INT32 scores; the host selects the smallest index among
maxima using the actual bytes, not host reference outputs, and feeds
that token ID into the next context. Per-step float comparisons are
conditioned on the RTL prefix. Full-context recomputation is the current
baseline; there is no KV cache. In optional hardware mode, the GEMM
writeback path performs the signed argmax across vocabulary tiles, so only
the selected token ID is returned through DMA. The host reads that ID
rather than computing argmax from the full result. The independent
quantized reference still evaluates every vocabulary score to check the
selected index. The full-logit mode remains available for numerical
debugging.

The default instruction base 0xF600 remains unchanged. An aligned
lower base, e.g. 0xE000, is available for larger generated programs;
the packer and raw-image driver enforce disjoint SRAM ranges and
program capacity. Generation stops at EOS or the 16-token context
limit. Host feedback, ties, signed values and invalid bases are covered
by offline unit tests and relocated raw-image execution by Verilator.

### Instruction fetch through the SRAM byte interface

The controller normally issues a 128-bit instruction request only when
all engines are idle and the scoreboard (including the just-issued
start pulse) is clear. ALLOW_PREFETCH permits one early request during
the lone GEMM when its output cannot modify microcode. SRAM0 port B
reads sixteen bytes through the synchronous byte interface, pausing for
GEMM reads as needed, and captures each accepted byte on the next cycle.
A valid pulse releases decode; no hierarchical memory-array reference
or asynchronous wide memory read is used. The
base is latched at program start. The byte assembly uses two cycles
per byte when uncontended; DMA completion always precedes later
fetch, and code-writing GEMM never permits an early fetch, so a
DMA-written future instruction is visible. END, length
bounds, response faults and variable memory response timing have
directed regressions.

The shared byte-addressed SRAM implementation and explicit controller fetch
interface pass isolated Yosys front-end, process lowering and check
with zero reported problems. Full top-level Yosys built-in SystemVerilog
front-end stops at the existing unpacked constant GELU ROM syntax;
that is a parser limitation. The [synthesis smoke flow](SYNTHESIS_SMOKE.md)
uses a pinned sv2v frontend and Yosys to lower the full default hierarchy
while preserving SRAM0 as a collected synchronous memory. AXI-Lite control
handshakes are now implemented and tested (see Control register AXI-Lite
interface above). Technology mapping, physical SRAM macro selection,
area/power evaluation and timing closure remain open.

## 8. Verification Plan

### 8.1 Verification Levels

| Level | Description | Method |
|-------|-------------|--------|
| L0 | Module unit tests | Verilator + C++ testbench |
| L1 | Engine integration | Verilator + Python golden |
| L2 | Full chip simulation | Verilator + GPT-2 weights |
| L3 | FPGA prototyping | AWS F1 or local FPGA |

### 8.2 Success Criteria

1. **Bit-exact**: NPU output matches golden reference (max error = 0)
2. **Performance**: Reasonable cycle counts for each operation
3. **Resource**: Fits in target FPGA (if prototyping)
4. **Power**: Not a primary concern for this educational design

---

## 9. Development Roadmap

### Phase 1: Foundation (Week 1-2)
- [ ] MAC unit + basic testbench
- [ ] Systolic array (16×16) + testbench
- [ ] GEMM engine + testbench with golden comparison

### Phase 2: Nonlinear Engines (Week 3)
- [x] Softmax engine + testbench
- [x] LayerNorm engine + testbench
- [x] GELU engine + testbench
- [ ] Vector engine + testbench

### Phase 3: Memory & Control (Week 4)
- [ ] SRAM models
- [ ] DMA engine + testbench
- [ ] Microcode controller + testbench

### Phase 4: Integration (Week 5-6)
- [ ] Full NPU top-level
- [ ] Single attention head integration test
- [x] Full synthetic single-head transformer block test

### Phase 5: Application (Week 7-8)
- [ ] Weight export from HuggingFace
- [ ] Quantization pipeline
- [ ] End-to-end GPT-2 inference demo

---

## 10. References

- Systolic Arrays: Kung & Leiserson, 1979
- Transformer Architecture: "Attention Is All You Need", Vaswani et al., 2017
- INT8 Quantization: "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", Jacob et al., 2018
- GPT-2: "Language Models are Unsupervised Multitask Learners", Radford et al., 2019

---

*Document Version: 1.0*
*Last Updated: 2026-02-12*
