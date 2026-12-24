# FPGA mapping baseline (representative ECP5)

## Scope

The open-source flow maps the complete default 16×16 Tiny NPU datapath,
64 KiB main SRAM, and control logic to a representative Lattice
LFE5U-85F, CABGA381, speed grade 8. It does not assume possession of a
particular FPGA board, license, proprietary PDK, or DDR controller.
The flow reports FPGA mapped resource counts and, only when the device
fits and routes, internal-clock timing. This is not measured silicon
power/performance or ASIC PPA signoff.

The AXI interface is internal to a deployed system; exposing every
AXI wire as a physical package pin would be unrealistic. The generated
`npu_fpga_probe` top has separate shift and update registers for all
179 nonclock/reset core inputs and a captured shift register for all
211 outputs. Seven external proxy IOs preserve controllability and
observability of the core instead of tying its interfaces to constants.
The extra probe FFs are included in the reported implementation.
This is **not** a working DDR/AXI bridge or board bitstream. It exists
only to route the full core and an actual clock network on a concrete
device. Package pins are unconstrained; no external IO timing closure
or physical board configuration is implied.

The normal Yosys coarse lowering contains the actual 256 signed array
multipliers. The device has fewer hard multipliers than a fully
DSP-mapped 16×16 implementation requires. The hybrid flow selects a
deterministic 128 of the array multipliers (numeric flattened cell IDs)
for ECP5 hard DSP mapping and maps the remainder and non-array
arithmetic to logic. It does not reduce array size, prune weights, or
change numerical results. SRAM0 must infer embedded block RAM; the result
checker rejects missing/insufficient EBR capacity and device overflow.

## Arithmetic mapping

LayerNorm and softmax only need an 8-bit final result. The shared
`bounded_round_div` determines saturation before seven restoring
subtractions, with a final exact nearest-even rounding decision.
It replaces expensive full-width quotient/remainder operators without
adding states or cycles. LayerNorm accumulator and affine widths are
bounded by the supported signed INT8 values and row length.

## Measured result: the full design exceeds this device

With the exact bounded activation arithmetic from the prior milestone,
Yosys 0.52 classic ABC mapping completed with no structural errors. It
preserved the full 16×16 array and the 64 KiB memory:

| Mapped primitive | Count |
|---|---:|
| Logic LUT4 | 98,022 |
| Carry CCU2C | 11,413 |
| TRELLIS_FF | 25,701 |
| DP16KD block RAM | 64 |
| MULT18X18D DSP | 128 |
| L6MUX21 | 1,136 |
| PFUMX | 7,079 |

nextpnr counted 120,848 logic + carry LUT4s against 83,640 available
(144% of capacity). This is **not a fitting FPGA implementation**; no
routed Fmax is claimed. An earlier classic mapping before the exact
bounded quotient refactor had >107k logic LUTs and 23,897 CCU2C cells
(pre-final LUT cell conversion), so the refined arithmetic materially
reduces carry demand but still does not fit this representative device.
A wider FPGA or smaller/architecturally improved array is needed. For
the current full core, an SRAM-macro-backed ASIC feasibility run is
a separate physical design target.

## Reproduce

Tool versions used by the flow:
- sv2v v0.0.13
- Yosys 0.52 and matching ABC
- nextpnr-ecp5 0.7 (including ECP5 chip database)
- Python 3

Install the pinned command-line tools on a suitable Linux environment
or provide paths to already-installed binaries. Then from the repo:

```bash
FPGA_MAP_ONLY=1 make fpga-ecp5
# Default make fpga-ecp5 attempts physical routing only if capacity permits.
# or explicitly:
SV2V=sv2v YOSYS=yosys NEXTPNR=nextpnr-ecp5 \
  DSP_BUDGET=128 FPGA_FREQ=50 FPGA_SEED=1 FPGA_THREADS=8 FPGA_MAP_ONLY=1 \
  bash scripts/fpga_map_ecp5.sh
```

The flow creates a fresh `build/fpga-ecp5/run.*` directory. It records
tool versions, source-file hashes and Git head, the scan probe port map,
selected multiplier list, synthesis logs, mapped netlist, route log,
routed netlist, JSON timing/utilization report and text summary.
The mapping-only mode returns the verified primitive summary.
The default flow checks capacity before attempting route.
The route target is 50 MHz (20 ns). A target miss is permitted only
to obtain and report an actual routed timing result; the summary
explicitly labels it **MISSED**. Tool errors/packing failures are not
ignored, and no force switch or unconstrained board bitstream is produced.

The checked-in Yosys preparation is the pinned `synth_ecp5` coarse
sequence before DSP mapping. The map stage reloads the parameterized ECP5
cell library when restoring RTLIL, selects the bounded DSP set, then
continues standard ECP5 RAM/gate/LUT mapping. The SRAM is initialized to
zeros, and all external model programming ports remain live. No trained
checkpoint or private weights are part of the FPGA artifacts.

Run the fast host-side script checks independently:

```bash
python3 -m unittest discover -s scripts/fpga -p 'test_*.py'
```

Numerical regressions remain the independent Verilator RTL tests. The
open ECP5 library's hard RAM/DSP primitives are blackboxed for simulation,
so the routed resource/timing baseline is not a gate-level numeric
equivalence test. Board bring-up and real power measurement need a
separate host interface, DDR PHY/controller, pinout and constraints.

## Tool provenance

The local baseline used Debian 13 packages for Yosys + ABC and nextpnr
0.7, plus the pinned sv2v release. Package SHA-256 values (for matching
these exact binaries, not a requirement to install system-wide):

| Package | SHA-256 |
|---|---|
| [yosys_0.52-2_amd64.deb](https://deb.debian.org/debian/pool/main/y/yosys/yosys_0.52-2_amd64.deb) | `c950e58a1f554546a91602e5124eb05019a92040e57b0aaa43cf33b032ee9c40` |
| [yosys-abc_0.52-2_amd64.deb](https://deb.debian.org/debian/pool/main/y/yosys/yosys-abc_0.52-2_amd64.deb) | `f54c92c5ce88959f6aedc71c7b01eaf2b39d6c8c3e5f02784b6ce24736dc50e4` |
| [nextpnr-ecp5_0.7-1+b2_amd64.deb](https://deb.debian.org/debian/pool/main/n/nextpnr/nextpnr-ecp5_0.7-1+b2_amd64.deb) | `1e111164f2d9dbc9d8abc72bfd862333e86aeb6749e24d916df7967585a60697` |
| [nextpnr-ecp5-chipdb_0.7-1+b2_amd64.deb](https://deb.debian.org/debian/pool/main/n/nextpnr/nextpnr-ecp5-chipdb_0.7-1+b2_amd64.deb) | `a8a32f1c1afd8d06d5a48050d230086db757fd2c74b693910e1f813411173d37` |
| [sv2v v0.0.13 Linux zip](https://github.com/zachjs/sv2v/releases/download/v0.0.13/sv2v-Linux.zip) | `552799a1d76cd177b9b4cc63a3e77823a3d2a6eb4ec006569288abeff28e1ff8` |

Normal package installation places the nextpnr database at
`/usr/share/nextpnr`. For an unprivileged extraction of the two
nextpnr packages, a local wrapper may present that read-only database
inside a private mount namespace (no writes to the host system).
The local run used Bubblewrap with a temporary `/usr/share` mount and
the package database bound at its compiled path; ordinary installations
need no wrapper.
