# Tiny NPU: first physical SKY130 implementation

The first OpenROAD silicon-layout milestone is a real routed **4×4
compute tile**, not a diagram of an imagined ASIC. It uses the existing
parameterized systolic-array RTL with 16 signed INT8 MACs and 32-bit
accumulators. Separately, the full 16×16 core is mapped with real
dual-port SRAM macros; physical implementation of that wider design
remains an ongoing feasibility run.

![Actual routed 4×4 compute tile, selected metal layers](images/tiny-npu-tile4-layout.jpg)

## Verified first layout: 16 MACs, 75.1 MHz typical-corner extracted Fmax

| Quantity | Measured result |
|---|---:|
| Process and library | SKY130 HD, typical 25°C, 1.8 V |
| GDS geometry extent | 531.245 × 531.245 µm |
| Die area | 0.282221 mm² |
| Mapped standard-cell count before physical optimization | 14,492 |
| Post-route active standard-cell instance area | 0.123346 mm² |
| Clock constraint | 40 ns (25 MHz) |
| Extracted STA Fmax | 75.1467 MHz |
| Setup / hold violating endpoints | 0 / 0 |
| Final OpenROAD detailed-router violations | 0 |
| Final router antenna net / pin violations | 0 / 0 |

OpenRCX extracted the routed interconnect and the OpenROAD final report
provided the timing/area metrics. KLayout read the merged GDS with a
single non-empty top, 102 cell definitions and 39 layers, and the stream
merge reported matching GDS/OAS geometry for every used LEF cell. These
are open-tool feasibility results, not measured silicon or foundry
signoff DRC/LVS. The block has no pad ring, host interface or SRAM macro.
The portable script's synthesis-only variant reproduced the original
mapped Verilog byte for byte (SHA-256
`f98b995e58f2eff5824bbba740dc3e226b7dd3a8fba0d71331b9d6b1ff7ebd29`).

## Full macro-backed NPU

The full default 256-MAC accelerator requires 64 KiB of main SRAM,
with independent read port B and a read-or-masked-write port A. Public
OpenRAM 2 KiB macros supply 512 × 32 bits per 1RW1R instance with four
byte write enables. Two 32-bit macros in parallel make each 64-bit word;
16 depth banks give exactly 8192 words (64 KiB).

The dedicated feasibility wrapper preserves the existing one-cycle
consumer interface: bank/byte selectors capture accepted addresses and
a holding register retains the last valid word when the macro invalidates
its raw read outputs. The physical SRAM does not support simultaneous
same-word read/write on opposite ports; the serial arbiter and disjoint
word overlap contract must be preserved. It is uninitialized on silicon.
The actual public OpenRAM behavioral models passed 2,052 sampled/held
byte and full-word checks across all 32 macro instances, including 512
back-to-back transactions and masked/concurrent disjoint accesses.
This is not yet an end-to-end macro-backed trained-model verification.

Full gate synthesis retained exactly 32 real SRAM macro instances and
passed Yosys structural checks:

| Quantity | Value |
|---|---:|
| One macro outline | 683.100 × 416.540 µm |
| Raw summed SRAM macro footprints | 9.105231 mm² |
| Sum of mapped macro and standard-cell area | 11.852116 mm² |
| Initial spacious feasibility die target | 6,400 × 4,100 µm (26.24 mm²) |

All 32 SRAM macros have been placed by OpenROAD at their actual
physical coordinates. This image is a **macro placement preview** only;
it does not substitute for the final full-core routed stream.

![Full-core actual SRAM macro placement preview](images/tiny-npu-memory-floorplan.jpg)

The summed cell area is **not** a final die-size claim. Routing channels,
power distribution, placement utilization and I/O count matter. The
initial spacious target is not a demonstrated shuttle-compatible design.
The full configuration deliberately skips aggressive pre-placement
wire-load timing repair, CTS timing repair and post-global-route
incremental timing repair to obtain a first physical baseline. Final
extracted setup/hold results must be evaluated before claiming closure.

## Reproduce

Use Linux, Python 3 with KLayout 0.30.14, sv2v v0.0.13, Yosys 0.52 and
matching ABC, and the official OpenROAD release
`26Q4-4762-g07f88e8e60`. The exact original tool source and model views
are pinned by the following public repositories:

- [OpenROAD release](https://github.com/The-OpenROAD-Project/OpenROAD/releases/tag/26Q4-4762-g07f88e8e60)
- [OpenROAD Flow Scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts)
  at commit `6db6cc307fd04ad079d3a15853842e99ec4704bf`. A sparse install
  must include `flow/platforms/sky130hd`, `sky130hs` (HD uses an RCX
  rules symlink into HS), common platform files, and flow scripts/util.
- [VLSIDA SKY130 SRAM macros](https://github.com/VLSIDA/sky130_sram_macros)
  at commit `965df150c754fe2b3f93a0bd1f9883eb114279b2`. GDS/LEF/Liberty
  and behavioral views are fetched from upstream, not vendored here.

From the repository root (paths without spaces):

```bash
export ORFS_ROOT=/path/to/OpenROAD-flow-scripts
export OPENROAD=/path/to/openroad
export YOSYS=/path/to/yosys
export SV2V=/path/to/sv2v
# Full path to the public macro checkout for the full core.
export OPENRAM_ROOT=/path/to/sky130_sram_macros

# Standalone real macro model regression:
bash scripts/asic/test_bank.sh

# Reproduce first tile synthesis or complete physical run:
ASIC_SYNTH_ONLY=1 bash scripts/asic/run_sky130.sh tile4
bash scripts/asic/run_sky130.sh tile4

# Full core experimental physical run (not yet established as closed):
bash scripts/asic/run_sky130.sh full
```

Each invocation creates a fresh run directory with provenance, RTL
hashes, synthesis, ORFS results, stream and render. The image is native
KLayout actual GDS geometry. All intermediate route/timing/merge outputs
are kept for inspection. Do not infer a valid GDS or timing result if
the corresponding output/check fails.

## What's still needed before actual fabrication

A chip must boot from an uninitialized SRAM. Current RTL simulation
preloads the program image; a host-writable microcode and SRAM loading
mechanism is still needed. The full AXI ports are an internal system
interface, not a pad-ring pinout or DDR PHY. Select a compatible
fabrication harness only after the full design's area/route fit is
established; add the physical memory/host interface, pad ring,
macro-backed inference tests, timing closure across relevant corners,
signoff DRC/LVS and power/IR/EM analysis. No fabrication order or
shuttle submission has been made.

### Durable physical-design CI

The opt-in `SKY130 full ASIC feasibility` workflow is intended to run
on the project's own ASIC-change PRs, or by manual dispatch. It uses
a Debian 13 container and pinned public OpenROAD, sv2v, ORFS, SRAM
views and KLayout sources. Each completed phase preserves its logs
and checkpoint in a GitHub Actions artifact; a runner failure is not
a routed GDS. The full feasibility build disables timing-driven
global-placement repair while retaining routability-driven placement.
This obtains an initial physical baseline, not timing closure.

## Normalization timing repair experiment

The [full optimized #86 core placement report](https://github.com/hulohot/tiny-npu/actions/runs/51696568408) has zero
placement violations, but its placement-estimated typical-corner
worst setup slack is -54.52 ns at the 40 ns feasibility clock
(estimated Fmax 10.58 MHz). Reproducing timing from the actual
`3_place.odb`, SDC, pinned library and routing RC configuration
identified a path from LayerNorm's row counter to its output register
(94.36 ns arrival) and another from Softmax's row counter to its
output register (~83.55 ns arrival). These are not MAC paths.

The normalization repair splits exact bounded restoring division
into seven quotient-decision register stages, with explicit valid
and metadata tag propagation. LayerNorm's affine numerator is
registered between multiplication, addition and magnitude stages.
Softmax computes each exponent once using a four-stage row scan
(delta, banked ROM, bank select, sum/store), then streams the
retained exponent into the ratio pipeline. It keeps the original
integer ROM contents, rounding, saturation, mask and output order.
This adds row-processing latency; it is a clock-frequency repair,
not a claim of fewer cycles per token.

Standalone typical-corner SKY130HD gate-only STA using identical
Yosys/sv2v/OpenROAD versions, library, synthesis options and a
14.168 ns constraint gives:

| Standalone default engine | Before data arrival | After data arrival | Before / after mapped cell area |
|---|---:|---:|---:|
| LayerNorm | 86.46 ns | 12.16 ns | 105,975 / 137,312 µm² |
| Softmax | 132.92 ns | 7.09 ns | 71,029 / 66,755 µm² |

The after-change isolated slack is +1.77 ns and +6.97 ns,
respectively. These are unplaced gate-only results (no extracted
wire delay or CTS), not evidence of full-core timing closure.
The full design will expose other critical paths and routing
constraints. Re-map and measure the complete core and same model
workload before extrapolating a token rate.


On the exact trained 15-position cached decode, the normalizers' extra
row latency costs 7,520 cycles under the original stalled model
(0.47%): 1,606,712 → 1,614,232. Under the separately modeled
continuous-read case it costs 7,464 cycles (1.06%): 705,784 →
713,248. Replaying the unchanged program, weight, and cache fixture on
the prior #86 RTL reproduced both baseline counts. All eight layer
audits and sixteen K/V audits passed on each replay; exported token
and K/V bytes compare exactly. The eight-step candidate generation
also matched the fixed-point golden at all 64 layer and 128 cache
snapshots. This requires a full-core clock of at least 71.3248 MHz
at the same continuous memory service for conditional 100 tok/s.
