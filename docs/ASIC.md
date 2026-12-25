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

### Full-core placement result and remaining SRAM timing

The exact [normalization candidate placement](https://github.com/hulohot/tiny-npu/actions/runs/51705867347)
(`e7dead471cac2cc5ef0abbb16eec6915aaf92554`) reached 25.17 MHz
estimated typical-corner Fmax, 2.38x the previous 10.58 MHz.
At the 40 ns feasibility clock, setup WNS improved from -54.52 ns
to -1.83 ns (TNS -63.08 ns; 79 setup violations), with zero hold
and placement violations. Both use the 6.4 x 4.1 mm die and 32
real SRAM macros; placed cell area is 12.909 mm². At 713,248
continuous-read cycles this estimates 35.3 tokens/s, not measured
hardware throughput.

Reproduced placement STA identifies a macro bank 3 read output
to bank 12 write input via COPY2D, with a 20 ns falling-to-rising
half-cycle budget and 21.73 ns data-path arrival relative to launch.
The path traverses the macro output bank/byte mux, direct copy
datapath, and destination write steering. The next experiment adds
a captured byte before COPY2D writes (one additional cycle per
byte), uses byte strobes with replicated write data, and selects
Port A's byte locally per physical bank before a parallel
one-hot reduction. Port B retains the full word and registered
one-hot bank selection. No memory capacity, macro clock polarity,
consumer read latency, or external memory protocol change.
All 24 RTL regressions pass, including cross-bank/byte-lane COPY2D
coverage; 2,052 real OpenRAM behavioral macro checks also pass.
The trained final context-15 token costs 1,630,512 default stalled
cycles and 729,628 continuous-read cycles, with all independent
numerical audits and exact token/cache outputs verified. The clock
needed for conditional 100 tokens/s is now 72.9628 MHz with at
least 363 MB/s sustained DDR read payload. New physical improvement
requires measurement; no timing-closure claim.

### SRAM feedback repair placement and pipelined GEMV

The exact SRAM repair placement [physical run](https://github.com/hulohot/tiny-npu/actions/runs/51712461722)
(`76bf8553bfbb941aa775ef907281c88eeefba8b2`) reports a 26.3443 MHz
estimated typical-corner Fmax, up from 25.1731 MHz. At the 40 ns
constraint WNS improved from -1.83346 to -0.111754 ns, TNS from
-63.0821 to -0.12151 ns, and setup violations from 79 to 2; there
are still zero hold or placement violations. The same die/macro
capacity has 12.7001 mm² placed instance area. Estimated wirelength
falls from 20.8909 to 18.1603 m (-13.1%). At 729,628 continuous-read
cycles the conditional placed estimate is 36.1 tok/s, not silicon
or full-route throughput.

Reproduced placement STA using its actual ODB and constraints
identifies macro bank 3 half 1 Port B dout1[17] through the global
word mux, the eight-lane streamed GEMV products/reduction and
`gemm.fast_delta_pipe[17]`. It arrives at 39.92 ns on a 20 ns
falling-edge launch; the second violation is the neighboring delta
bit. The old macro-to-macro feedback path is no longer critical.

The next timing experiment captures both SRAM weight and selected
activation words before the signed products, registers all eight
products, four pair sums, and final signed delta, then captures
the completed row sum before requantization/argmax. Valid, row-end
and full token tags advance together through the computation.
The input still accepts one word per cycle, including adjacent
single-word rows; the engine drains all accepted words and final
writes before reporting done. No new physical clock claim until
the complete design is placed/routed again.

Because the previous physical runs spend hours in the combined
route phase, the workflow now explicitly invokes the pinned ORFS
`cts`, `grt`, and `route` targets in sequence, preserving separate
CTS and global-route logs and ODB/SDC plus route guides before the
long detailed route. This does not change physical constraints or
claim routing completion; it allows recovery from a later timeout.

The final same-fixture baseline #89/new GEMV pipeline comparison
reproduced 1,630,512 → 1,630,752 stalled cycles and 729,628 →
729,892 continuous cycles, with exact token/cache bytes and all
independent numerical audits passing. All 24 RTL regressions
pass, including the new 17-row full-rate stream directed test.
Conditional 100 tok/s requires 72.9892 MHz at the stated DDR service.

### GEMV timing result; vector and instruction capture

The exact [GEMV pipeline placement and CTS](https://github.com/hulohot/tiny-npu/actions/runs/51720062360)
(`4ba253ba5c2700f7b92c247f3fc813bf636aa73d`) is the first
full-core revision with zero setup and hold violations at the
40 ns feasibility constraint. Estimated Fmax is 29.3187 MHz
at placement (WNS +2.794 ns, zero TNS and placement violations)
and 29.2901 MHz after CTS (WNS +3.027 ns setup, +0.193 ns hold,
zero TNS, estimated clock skew 0.599 ns). Same 26.24 mm² die
and 32 SRAM macros; CTS placed instance area 12.852 mm².
The prior 729,892 continuous cycles project 40.1 tok/s at
the CTS estimate. Global/detail route and extracted signoff
are not complete. Max slew/capacitance still have violations.

Reproduced timing from the actual placed and CTS checkpoints:
the dominant half-cycle path now runs from bank 15, half 1,
Port B dout1[30] through the shared read word and byte muxes
and vector arithmetic to `vec.alu.data_out[3]`. It reaches
36.92 ns with an ideal 20 ns launch, and +3.03 ns slack after
CTS. Nearby paths from macro outputs to assembled microcode
bits traverse the instruction alignment/assembly network;
the tiled GEMM column-counter to SRAM input is also among
the longest full-cycle paths.

The next experiment captures both vector operands before
arithmetic, routes linear COPY through the existing registered
byte-copy path (keeping forward-overlap ordering and avoiding
an extra ALU cycle), and captures each accepted 64-bit instruction
word before alignment/assembly. The latter adds one state per
fetched SRAM word while preserving the grant and unaligned
assembly semantics. Full physical timing and measured cycle
cost are required before assigning a new projection.

All 24 final RTL tests pass. The same trained final-token fixture
replays at 1,639,046 stalled and 738,762 continuous cycles,
versus 1,630,752 and 729,892 in the freshly rebuilt exact #90
baseline. All four byte dumps and independent numerical audits
match. The required continuous-case full-core clock for 100 tok/s
is now 73.8762 MHz at the same DDR service. New physical timing
results are pending.

### Global route evidence and roomy floorplan/tiled writeback experiment

The exact [#90 global route checkpoint](https://github.com/hulohot/tiny-npu/actions/runs/51720062360)
completed with 402,929 routed nets (402,985 reported net metric),
30.8709 m estimated wire and 2,018,934 estimated vias. The actual
CUGR report has residual congestion: initial overflow 3,182;
after antenna repair, aggregate wire overflow 2,542.48 and via
overflow 478.66 (resource-demand units), with 112 antenna-violating
nets and 169 pins still reported. Setup WNS -8.55082 ns and hold
WNS -0.624197 ns at 40 ns (1,119 setup and 125 hold violations);
global-route Fmax estimate 21.1087 MHz, not extracted final
timing. Detailed routing is still running. This is real routing
evidence but not a DRC-clean GDS or timing closure.

The subsequent exact [#91 placement/CTS](https://github.com/hulohot/tiny-npu/actions/runs/51723529039)
(`1834f3b0a4c6c28c629bf23a4cec79d6b3b1a717`) has zero
setup/hold violations at 40 ns; placement estimate 27.7461 MHz
(WNS +3.959 ns), CTS estimate 27.6244 MHz (setup WNS +3.800 ns,
hold WNS +0.327 ns). This is slightly slower than the preceding
29.29 MHz CTS estimate despite removing the targeted paths.
Reproduced placement STA now identifies the full-cycle
`gemm.row_idx[0]` through the tiled accumulator-result selection,
requantization and SRAM write-data steering to macro bank 15
half 0 `din0[19]`, arrival 35.94 ns; the previous half-cycle
vector path is no longer in the sixteen worst endpoints.

The new experiment registers tiled result address and selected
accumulator sum, scaled multiply and final formatted data before
writeback. It preserves sequential result/previous-value ordering,
four-byte little-endian raw results and exact quantization; the
fast GEMV stream is unchanged. This intentionally adds tiled
writeback pipeline latency instead of asserting false timing paths.

For the congestion/timing problem, the default full-core
`ASIC_FULL_FLOORPLAN=roomy` is a 7.2 x 5.0 mm (36 mm²) die,
with 880 µm horizontal macro pitch (previous 760), 700 µm within-pair
vertical row spacing (previous 500), 30 µm macro halos, and
0.42 placement density (previous 0.50). All 32 identical macros
retain their logical addresses and R0 orientations. CTS timing repair
and incremental global-route design/timing repair are enabled,
with 25% TNS repair target instead of 5%. The compact setting
`ASIC_FULL_FLOORPLAN=compact` retains the old floorplan and repair
settings for comparisons. This increases die area by 37.2% to
provide routing resources; it may change wire distance and timing,
so any improvement from the combined RTL/floorplan experiment
must be measured rather than attributed to one change alone.
The macro placement coordinates, global connections and congestion
reports are now preserved in CI artifacts.

The final staged RTL passes a fresh build of all 24 CTests,
including 3,850 exact ordered output bytes and unchanged full-rate
streaming GEMV. Actual pinned trained-model replay at context 15
is 1,647,986 stalled and 747,590 continuous cycles; exact prior
#91 is 1,639,046 and 738,762 on the identical fixture. All four
actual token/cache files compare byte-identically. The 8-position
prefill also compares exactly at 2,237,554 versus 2,090,094 cycles.
A full-context eight-step replay validates all 64 layer/128 cache
audits. The new floorplan's actual physical result follows.

### Roomy #92 global-route result

Exact [#92 run](https://github.com/hulohot/tiny-npu/actions/runs/51727609034)
head `7e52d1f8d774ac29d34afc3ce9d73cafd1fd3989`, all
32 SRAM macros, 36 mm² die. Placement estimates 40.7580 MHz;
CTS estimates 40.7865 MHz; global-route timing estimates
39.9689 MHz. Setup/hold WNS after GRT are +6.29356 ns and
+0.0184031 ns at the 40 ns constraint, with zero setup, hold
and placement violations. The combined staged RTL and floorplan
experiment reduces prior #91 wire overflow from 4,737.92 to
4.26 (99.91% reduction), and via overflow from 606.67 to 183.28
(resource-demand units). It still reports 32 antenna-violating
nets and 35 pins, so this is not final routing or signoff.
GRT placed area 13.1262 mm² and estimated routed length ~30.1 m.
Measured detailed routing and GDS are pending. The actual
placement/CTS top path remains from SRAM bank 12 Port B output
through the global SRAM word mux to LayerNorm gamma capture
(and nearby GEMM/vec operands). The earlier tiled writeback
path is no longer the worst.

### Wider bandwidth physical target

The 64-bit bus cannot support the required read payload at this
clock. The configurable 256-bit candidate groups the same
32 x 2 KiB macros into four depth banks, each with eight parallel
32-bit slices, keeping byte addressing. The byte-lane mux, mask,
DMA bursts, GEMV lanes, instruction assembly and disjoint-word
scheduling derive from `WORD_BYTES`. Widths 64/128/256 have
the same capacity and behavioral macro tests. The open ASIC
workflow selects `ASIC_WORD_BYTES=32` (while the default
standalone RTL/flow remains 8 bytes), and a 27.5 ns clock target
(`ASIC_CLOCK_NS=27.5`, default 40 ns). The flow validates all
three real-macro bank configurations and records selected word
width and constraint in provenance. The wider AXI interface
requires a compatible system-side controller and more core
signal pins; no package or shuttle fit is asserted.

The same context-15 trained fixture takes 358,347 continuous-read
cycles at 256 bits, needing at least 35.8347 MHz (27.906 ns)
and 363 MB/s read payload for the conditional 100 tok/s target.
At the preceding 64-bit 39.9689 MHz global-route estimate, this
would project 111.5 tok/s; it is not the actual clock of the
wider design. At 27.5 ns the target projection is 101.5 tok/s,
subject to measured route timing and memory service. Separate
wide-core synthesis and full physical implementation must
establish area, congestion, timing and genuine GDS. No
fabricated silicon, signoff DRC/LVS or measured throughput is claimed.

### Full-core routed GDS and extracted timing: 108.5 tok/s projection

The [#93 wide-core synthesis and global route](https://github.com/hulohot/tiny-npu/actions/runs/51735365662)
and [#94 checkpoint-only detailed route](https://github.com/hulohot/tiny-npu/actions/runs/51783279328)
use the same 256-bit RTL, 256 MACs and 32 SRAM macros, with 64 KiB total SRAM.
The exact pre-antenna routed ODB is artifact 17858699739, SHA256
`de16525d7cc5a3e24762bb20130f7f27ed4d6583e96aaff8f92b09ca6c235b53`
(for the ODB, not the containing ZIP). Detailed routing recorded 26.118 m
of wire and 3,246,850 vias, with two residual router violations (one met2
short, one met5 spacing marker) and 1,074 antenna-violating nets / 1,569 pins.

The [#95 finalization job](https://github.com/hulohot/tiny-npu/actions/runs/51820314499)
exports the actual 7.2 x 5.0 mm GDS (artifact 17862296265; native top
`npu_top`), using matching LEF/GDS cells for all instances. The extracted
SPEF includes actual routed RC; independent STA uses the same signal-cell
ODB, without physical-only fillers. Typical-corner minimum period is
25.72 ns (38.89 MHz). At 27.5 ns: setup WNS +1.7837 ns, hold WNS
+0.0277 ns, both TNS zero and neither setup nor hold violations.
At 358,347 continuous-read cycles/token this projects 108.5 tok/s at
Fmax, or 101.5 tok/s at 27.5 ns. The 582,303 deterministic stalled-read
cycles/token project 66.8 tok/s at Fmax. Required read payload is
3,630,848 bytes/token, i.e. at least 363 MB/s for 100 tok/s, plus
protocol overhead. No external controller performance or silicon has
been measured. Router DRC, antenna repair, foundry DRC/LVS and
power/IR verification remain outstanding; the GDS is an engineering preview.

### Controlled die-height reduction

The [#96 height-only experiment](https://github.com/hulohot/tiny-npu/actions/runs/51823867975)
restores identical mapped synthesis and SDC from #93, with unchanged
clock, macro orientation and horizontal pitch, halo and placer target.
Only the die height and the upper pair of macro rows shift down by
250 µm. The two results below are GRT-stage metrics, not final STA.

| Metric | 7.2 x 5.0 mm (#93) | 7.2 x 4.75 mm (#96) |
|---|---:|---:|
| Die area (mm²) | 36.0 | 34.2 |
| Instance area (mm²) | 13.269 | 13.239 |
| SRAM macro area (mm²) | 9.105 | 9.105 |
| Estimated Fmax (MHz) | 41.7112 | 39.1293 |
| Setup WNS (ns) | +3.0431 | +1.9437 |
| Hold WNS (ns) | -0.1932 | -0.0200 |
| Hold violation count | 17 | 4 |
| CUGR wire overflow (resource units) | 6.78 | 20.11 |
| CUGR via overflow (resource units) | 151.36 | 220.49 |
| Antenna-violating nets after GRT | 9 | 9 |

The smaller die has 40.14% reported core instance utilization at GRT,
with all 32 SRAM macros and zero placement violations. The larger
baseline is about 38% core utilization. These are physical instance
area fractions, not metal density or the configured 0.42 placement
density. The smaller variant has higher routing overflow and lower
estimated Fmax, but both estimates exceed the required 35.8347 MHz.
Detailed routing, actual GDS, extracted timing and rule checks will
determine whether the reduced area is viable. The baseline remains
unchanged and its antenna cleanup runs separately.

### First incremental antenna repair

The [#96 one-pass antenna repair](https://github.com/hulohot/tiny-npu/actions/runs/51823867975)
restores the exact #94 routed ODB, repairs one pass, and reroutes with the
same 27.5 ns constraint. The new actual ODB (artifact 17867083287)
has SHA256 `f50e19c5154385312804900c6ee86759d5161cb3dbb437a0d5052e591137a9ed`.
The met2 short is gone; the remaining TritonRoute marker is met5 spacing
between VSS and SRAM write-data bit 89. Antenna nets decline from
1,074 to 272 (74.7% fewer); antenna pins from 1,569 to 378.
The new GDS is artifact 17867520579. Extracted STA (artifact 17867675994)
reports typical-corner Fmax 38.91 MHz (25.70 ns minimum period),
setup WNS +1.2120 ns, hold WNS +0.0696 ns and zero TNS/violations at
27.5 ns. This still projects 108.6 tok/s at continuous DDR reads.
It is not signoff: one routing spacing marker and 272 antenna nets
remain, and no foundry DRC/LVS or IR signoff has been performed. A
second checkpointed repair pass will preserve these measured results.

### Second incremental antenna repair

The [#98 second checkpointed pass](https://github.com/hulohot/tiny-npu/actions/runs/51834649386)
reduces antenna violations further to 139 nets / 196 pins, an 87.1% net
reduction from the initial routed checkpoint. The previous met5 spacing
marker is eliminated, but a new met2 short between nets `_343212_`
and `net12425` remains at (2784.08, 128.28)–(2784.22, 128.42) µm.
The router still reports one violation; this is not a clean design.
The new routed ODB (artifact 17870297385) has SHA256
`1f222f6e854cea1506634f20a38b6019b476bb695ee5439d7c3f29a2c6781c35`.
GDS artifact 17871370218 and actual extracted STA artifact 17870961778
are preserved. Typical-corner Fmax is 38.65 MHz (25.87 ns), setup slack
+1.4625 ns and hold slack +0.0728 ns with zero TNS/violations at 27.5 ns.
This projects 107.9 tok/s with the same 358,347 continuous-read cycles
and external memory assumption. The preceding, short-free first-pass
checkpoint is retained; the third pass restores the exact second-pass
checkpoint to evaluate further closure without changing RTL or constraints.

### Routed 5% smaller die still projects over 100 tok/s

The exact [#97 full detailed-route and extracted STA run](https://github.com/hulohot/tiny-npu/actions/runs/51831076948)
produces a complete 7.2 × 4.75 mm (34.2 mm²) GDS with all 32 SRAM
macros, retaining the same netlist and original 27.5 ns clock constraint.
The GRT core instance utilization was 40.14% (vs ~38% on the roomy die).
Actual detailed-route wire length is 26.509 m, with 3,283,451 vias.
The single residual router marker is met5 spacing between net
`_186135_` and VDD at (4227.06, 3398.08)–(4228.66, 3398.86) µm;
1,132 antenna nets / 1,674 pins remain. Routed artifact 17871947935
contains the ODB SHA256 `7db87cabc484c23153cb9a1a79de2107ca81ec04be272cb2dc0fada31e61ccd7`.
GDS artifact 17872595914 and extracted STA artifact 17872945087 preserve
the real implementation. Typical extracted Fmax is **36.59 MHz** (27.33 ns),
with setup WNS +0.1698 ns, hold WNS +0.0549 ns and zero TNS or endpoint
violations at 27.5 ns. This projects **102.1 tok/s** with the same 358,347
continuous-read cycles and DDR service, but only ~0.58 ns period headroom
relative to the 100 tok/s threshold. The 36 mm² roomy design remains
the fallback (108+ tok/s before further rule repair). The smaller layout
needs antenna/spacing repair and fresh extracted timing; no foundry
signoff or silicon measurement is claimed. Further die shrink should
wait until these timing and routing margins are understood.

### Third roomy antenna pass: zero router markers, setup ECO required

The [#99 third pass](https://github.com/hulohot/tiny-npu/actions/runs/51845179417)
is the first full die with zero TritonRoute DRC markers, retaining 119
antenna-violating nets / 159 pins (88.9% fewer nets than the initial
checkpoint). The routed ODB (artifact 17874511478) SHA256 is
`3690eb507692bb176c87776e20a08d703b01f618a0c5fdfbe5c5baebf15904b7`.
The GDS (artifact 17873862390) SHA256 is
`3bd0a8aa40c9553c29bcfaff9f7229f814a62eb7e9b7108a8fc3a02703db83b5`.
However actual extracted STA (artifact 17875035268) reports 63 setup
violations, WNS −2.0332 ns, TNS −19.3073 ns; hold passes with +0.0588 ns.
The tool's reported 38.87 MHz minimum-period summary is misleading here:
the actual failing path launches on a falling SRAM edge and captures on
the next rising edge, so this is not a 100 tok/s timing-closed candidate.

Independent STA using the exact routed ODB and extracted SPEF reproduces
these violations. The common path traverses `_361064_` (nand3_1) driving
net `_329116_` with approximately 0.49 pF extracted load and 4.68 ns
output slew. A single logical-equivalent nand3_4 substitution using the
same, unchanged routed parasitics gives estimated +1.1196 ns setup WNS,
+0.0588 ns hold WNS, zero violations and zero setup TNS. Additional
upsizing is unnecessary in this estimate. The next experiment changes
only that one drive strength, verifies all target-cell pins remain
connected to the same nets, legalizes and incrementally updates routing,
then performs explicit detailed routing and fresh actual extraction.
The pre-ECO estimate is not a final timing or DRC result.

### Actual timing recovery and compact antenna repair

Two exact routed experiments retain the 27.5 ns clock, 256-bit memory,
32 SRAM macros, and 358,347 continuous-read cycles/token:

| Routed checkpoint | Roomy #101 setup ECO | Compact #100 antenna pass |
|---|---:|---:|
| Die area (mm²) | 36.0 | 34.2 |
| Typical STA Fmax (MHz) | 38.87 | 36.46 |
| Setup WNS (ns) | +1.1354 | +0.0714 |
| Hold WNS (ns) | +0.0621 | +0.1120 |
| Setup / hold TNS and violations | 0 / 0 | 0 / 0 |
| Projected continuous-read tok/s at Fmax | 108.5 | 101.7 |
| TritonRoute markers (spacing, no short) | 1 | 1 |
| Antenna-violating nets / pins | 122 / 168 | 343 / 515 |

The [roomy setup ECO](https://github.com/hulohot/tiny-npu/actions/runs/51853230748)
fixes all 63 setup violations after actual rerouting and independent RCX.
The new routed ODB (artifact 17876851992) SHA256 is
`3acdcf17afe751498de0495185a408517977c39c723e3a2a27b6e2248daa74eb`;
GDS (17876683637) SHA256 is
`351999a2a4930ee36f89f8ec31c97056afb4f0d7184833cfee8cd6d483eea718`;
actual timing artifact 17876033891. The 122 remaining antenna nets
represent 88.6% fewer than the initial 1,074. A new met5 spacing
marker between VSS and net3418 remains at (2915.14,147.68)–(2916.74,149.14) µm.

The [compact antenna pass](https://github.com/hulohot/tiny-npu/actions/runs/51848654197)
reduces antenna nets from 1,132 to 343 (69.7%) while retaining positive
setup/hold slack. It has one new met5 VSS/write-data spacing marker.
Routed, GDS and extracted timing artifacts are 17875930906, 17875073997
and 17875279837. The independent physical stages are experiments; no
foundry DRC/LVS, IR or multicorner signoff has been performed.

### Targeted single-net spacing ECO

The exact #101 marker occurs where a vertical met5 escape segment ends
1.46 µm above a VSS stripe. Moving the M4M5 via directly to the horizontal
met5 trunk creates a macro-obstruction short; raising it 0.20 µm creates
a met4 spacing violation. Instead, move only that via up 0.09 µm,
extend its met4 segment correspondingly, and shorten the met5 EOL
extension to 0.71 µm. The exact source net has two terminals and 30
decoded paths; the guard confirms precisely three path edits and 27
unchanged, unchanged terminal connectivity, and full-route completeness.
Using the pinned router's independent DRC check in the local 16×14 µm
region, the exact original marker is reproduced, and the patched ODB
has zero local markers. This is not yet a full-die or timing result.
The next run checks antenna, exports a GDS, and independently extracts
fresh timing. It also checks the full patched ODB without rerouting in
16 overlapping tiles (20 µm overlap at each seam), because the local
9.7 GiB computer could not complete the single whole-die DRC query.
All individual DRC reports are preserved; overlapping nonzero markers
may be duplicated, and an incomplete scan is not a DRC pass.

### Full-die engineering milestone: 108.5 tok/s and zero router DRC

The [completed #102 spacing ECO](https://github.com/hulohot/tiny-npu/actions/runs/51859721192)
uses exact commit `136e46b1c523938c2d5353538d6fe893c4020101`,
tree `486b310e13aa5ac1c31c52e3df062e9d38f05354`.
All sixteen tile boxes cover the full 7.2 × 5.0 mm die with 20 µm
overlap at each seam; all sixteen individual reports and the aggregate
are exactly empty. The local marker check is also empty.
The single-net physical patch did not change RTL, logical connectivity,
clock or floorplan. An independent check of the patched ODB found 122
antenna-violating nets / 168 pins, unchanged from #101.

| Final metric | Verified result |
|---|---:|
| Area | 36.0 mm² |
| Typical minimum STA period / Fmax | 25.72 ns / 38.87 MHz |
| Setup WNS at 27.5 ns | +1.1354 ns |
| Hold WNS at 27.5 ns | +0.0621 ns |
| Setup / hold TNS and endpoint violations | 0 / 0 |
| Independent router DRC markers | 0 (16/16 regions) |
| Antenna nets / pins | 122 / 168 |
| Stalled / continuous-read simulated cycles/token | 582,303 / 358,347 |
| Projected continuous-read tokens/s at 27.5 ns | 101.5 |
| Projected continuous-read tokens/s at typical Fmax | 108.5 |

The exact standard CI merge test passed 25/25 tests, lint and stable
regression. Actual routed ODB, GDS, timing and DRC archives were downloaded
and checked against their artifact digests and exact head. The sixteen
tile coordinates and zero-byte individual reports were independently
verified. The GDS merge confirms matching LEF/GDS cells.

| Workflow artifact | ID | SHA256 (archive) |
|---|---:|---|
| Routed checkpoint | 17877711288 | `7624457e82aecb5adfd437a43fb737eb1d9d2776238e18807da70e2d2a989e43` |
| Actual GDS | 17877671472 | `53506c4d4b3a5b636ab08804e9229e165114f4830be9c540dcad8ab83958d0b6` |
| Extracted STA / SPEF | 17877193891 | `232bd9643089f18639dc803e226e0b3414ee9bab102bc98315d40ccb30787a85` |
| Complete tiled DRC | 17878450521 | `77bc3b55a7e67b6ac8d9051b8371ca838d1f516e530f474ac1b2e8011be6619d` |

Routed ODB SHA256 `b5bfe03a218d04fa00e6431eab7654742beca901c93e7a5b8803194e29d48d02`.
Actual GDS SHA256 `d394b4aaa4c9b003b3ee0d74832d91bcc847760d27d1351da2d40875506fc2ce`.
Artifacts have 14-day GitHub retention; the GDS/report bundle is also
saved outside CI for the owner. The pinned baseline flow can be rebuilt;
the checkpoint-specific ECO experiments require their exact source
archives.

**Limitations:** these independent OpenROAD router checks are not a
foundry DRC/LVS signoff. Antenna repair, multi-corner timing, power/IR/EM,
pad/IO and actual DDR integration and sustained bandwidth remain
outstanding. The throughput is a conditional projection from bit-exact
RTL cycle measurements and typical extracted STA, not silicon data.
No fabrication commitment is made. The 34.2 mm² compact variant
(40.14% core instance utilization, one remaining router marker, 343
antenna nets) also meets the conditional 100 tok/s target at 27.5 ns.
