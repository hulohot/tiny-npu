# Target-independent synthesis smoke

The smoke flow lowers the actual default `npu_top` (16×16 array, 64 KiB main
SRAM) through a SystemVerilog frontend and Yosys. It deliberately stops at
coarse RTL cells and collected memories rather than synthesizing into any
particular library or FPGA fabric.

## Tools

Tested on Linux x86-64 with **sv2v v0.0.13**, **Yosys 0.52** (Debian
0.52-2), Bash and Python 3. The script rejects other frontend versions so
a reproducible result is not silently confused with one from another tool.
No proprietary PDK, model files, or simulator-generated data are required.

Upstream release and package:
- [sv2v v0.0.13](https://github.com/zachjs/sv2v/releases/tag/v0.0.13)
- [Yosys Debian 0.52-2](https://deb.debian.org/debian/pool/main/y/yosys/yosys_0.52-2_amd64.deb)

For repeatable setup on a compatible Debian Linux x86-64 distribution,
the tested downloads have the following SHA-256 digests:

```text
552799a1d76cd177b9b4cc63a3e77823a3d2a6eb4ec006569288abeff28e1ff8  sv2v-Linux.zip
c950e58a1f554546a91602e5124eb05019a92040e57b0aaa43cf33b032ee9c40  yosys_0.52-2_amd64.deb
```

Install the pinned tools separately and place the executables on PATH.
Alternatively give their paths explicitly:

```sh
SV2V=/path/to/sv2v YOSYS=/path/to/yosys make synth-smoke
# Optional custom output directory (new run subdirectory):
bash scripts/check_synthesis_smoke.sh /path/to/artifacts
```

The check records versions, sorted RTL source list, converted Verilog,
Yosys log, coarse netlist JSON, and a summary in a new
`build/synth-smoke/run.*` subdirectory. It creates fresh zero-only SRAM
initializers for the behavioral SRAMs. This does not imply that a physical
SRAM can be initialized at power-up. The full check may take several
minutes, especially while lowering the array's nested loops.

## Checks and limits

1. Convert original SystemVerilog, including the GELU constant array, via
   sv2v into Verilog accepted by the pinned Yosys frontend.
2. Elaborate the actual hierarchy with `hierarchy -check -top npu_top`.
3. Lower procedural logic and collect memories (`proc; opt; memory_dff;
   memory_share; memory_collect; opt_clean`), then run `check -assert` for hardware
   structure issues such as conflicting drivers or undriven nets.
4. Inspect the reachable coarse-cell hierarchy for blackboxes, latch
   cells, unresolved user modules and unlowered processes; require SRAM0
   to remain an 8,192 × 64-bit memory with two synchronous read ports
   and one synchronous byte-enabled write port (64 KiB unchanged).
   The same-address lane writes are combined by memory_share.
   Report other reachable memory instances without forcing unused SRAM1
   to remain.

The flow never calls `memory_map`, `synth`, ABC, or a technology-specific
mapping pass. This is **not** a gate-level netlist, a proof of equivalence,
or an area/timing/power result. Choosing a real SRAM macro or FPGA BRAM,
constraining clocks, addressing throughput/critical-path limitations,
and technology mapping remain separate milestones. Keep the existing
numeric Verilator tests as independent functional checks.

## Initial baseline (default configuration)

On the pinned tool versions, the full design passed hierarchy, memory
collection and `check -assert` with zero reported structural problems and
no reachable latch or blackbox cells. The main SRAM retained its full
64 KiB and two synchronous reads plus one synchronous write. The unused
8 KiB auxiliary bank was optimized out of the reachable hierarchy.

The tool reported 92,619 coarse cells, of which 77,018 were in the array
and 14,107 in the GEMM wrapper (excluding child instances). These counts
include RTL-level operators such as equality comparators, multiplexers,
multipliers and registers; they are **not** standard-cell gate counts.
Dynamic array indexing is a conspicuous next optimization opportunity.
The generated Verilog also passed the nine packed numerical fixtures and
a local real-checkpoint 50,257-logit regression through Verilator; only
the pre-existing simulation SRAM visibility annotation was restored in
the generated simulation copy. This sanity-checks the frontend on these
programs, not all possible RTL behaviors or equivalence to mapped gates.

## Static column-bank weight selection

Keeping the array interface and compute/output timeline unchanged, the
weight matrix now uses packed column banks with static row writes and
local narrow selectors. Each output accumulator is statically generated;
its result mux is confined to its output row. The pinned full-design
smoke reports:

| Coarse RTL cells | Initial | Column-bank selection |
|---|---:|---:|
| Array | 77,018 | 1,997 |
| Array equality operators | 69,122 | 18 |
| Array multipliers (current) | — | 256 |
| GEMM wrapper (excluding array) | 14,107 | 14,107 |
| Full reachable top | 92,619 | 17,598 |

This eliminates the broad flattened-array decode expansion (97.4% fewer
coarse array cells, 81.0% fewer coarse top cells). A packed variable
selection is represented as a coarse shift/mux operator, so these are
**not** proportional reductions in physical gates, area, or power.
No latches, blackboxes, or structural errors; 64 KiB SRAM still retained.
The same independent cycle-level golden regression passes both the old
and new array at sizes 16 and 3: signed random activations/weights, modular
partial sums, bubbles, simultaneous weight load and compute, re-launch,
mid-compute reset, and output order.

## Static GEMM tile row banks

The wrapper now also uses static packed row banks for padded activation
tiles and a fixed local partial-sum register per output element. The
activation feed selects a column within a row; result storage selects a
column within each row and then a row. This preserves the existing FSM,
SRAM byte addresses, clear/overwrite-before-use behavior and signed
modulo accumulation across K tiles.

| Coarse RTL cells | After array banking | After wrapper banking |
|---|---:|---:|
| Array | 1,997 | 1,997 |
| GEMM wrapper (excluding array) | 14,107 | 1,739 |
| Full reachable top | 17,598 | 5,230 |

The pinned smoke still reports zero structural problems and preserves
the synchronous 64 KiB SRAM. The wrapper has 87.7% fewer coarse cells;
the full reachable top now has 94.4% fewer coarse cells than the initial
92,619 baseline. These are coarse operators, **not** proportional
physical area or gate reductions. The expanded golden GEMM program
includes 33×35×17 irregular M/K/N tiles, full-range signed INT8 inputs,
INT32 wraparound with existing C, and K=0 with both raw and requantized
accumulation. The before/after program passed all numerical checks with the same
47,463 top-level execution cycles.
