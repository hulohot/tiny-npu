#!/usr/bin/env bash
# Reproducible core-level ASIC feasibility, not a fabrication harness.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
mode="${1:-tile4}"
[[ "$mode" == tile4 || "$mode" == full ]] || { echo "Usage: $0 {tile4|full} [output]" >&2; exit 1; }
: "${ORFS_ROOT:?Set ORFS_ROOT to pinned OpenROAD-flow-scripts clone}"
ORFS_ROOT="$(realpath "$ORFS_ROOT")"
flow="$ORFS_ROOT/flow"
SV2V="$(realpath "$(command -v "${SV2V:-sv2v}")")"
YOSYS="$(realpath "$(command -v "${YOSYS:-yosys}")")"
OPENROAD="$(realpath "$(command -v "${OPENROAD:-openroad}")")"
threads="${ASIC_THREADS:-4}"
synth_only="${ASIC_SYNTH_ONLY:-0}"
dir="${2:-$ROOT/build/asic-$mode}"
mkdir -p "$dir"
out="$(mktemp -d "$(realpath "$dir")/run.XXXXXX")"
echo "ASIC artifacts: $out"
lib="$flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
test -s "$lib"
test -s "$flow/platforms/sky130hd/rcx_patterns.rules"
{
  git -C "$ROOT" rev-parse HEAD
  git -C "$ORFS_ROOT" rev-parse HEAD
  "$SV2V" --version
  "$YOSYS" -V
  "$OPENROAD" -version
  python3 -c 'import klayout.db; print("KLayout",klayout.db.__version__)'
} > "$out/provenance.txt"
cd "$out"
if [[ "$mode" == tile4 ]]; then
    top=systolic_array
    rtl_name=tile.v
    nick=tiny_npu_tile4
    sha256sum "$ROOT/rtl/gemm/systolic_array.sv" > rtl_sha256.txt
    "$SV2V" "$ROOT/rtl/gemm/systolic_array.sv" > "$rtl_name"
    readmacro=""
    parameter="chparam -set ARRAY_SIZE 4 systolic_array"
    coarse_opts=""
    macro_check=""
    lib_stats=""
    physical_config=$'export CORE_UTILIZATION = 40\nexport PLACE_DENSITY = 0.55'
    cat > constraint.sdc <<'SDC'
create_clock -name clk -period 40 [get_ports clk]
set_input_delay -clock clk 4 [get_ports {rst_n load_weights load_columns start_compute clear_acc weight_in* weight_row* activation_in* activation_valid partial_sum_in*}]
set_output_delay -clock clk 4 [all_outputs]
set_false_path -from [get_ports rst_n]
SDC
else
    top=npu_top
    rtl_name=npu_asic.v
    nick=tiny_npu_full
    : "${OPENRAM_ROOT:?Set OPENRAM_ROOT to pinned sky130_sram_macros clone}"
    OPENRAM_ROOT="$(realpath "$OPENRAM_ROOT")"
    macro=sky130_sram_2kbyte_1rw1r_32x512_8
    macro_path="$OPENRAM_ROOT/$macro"
    maclib="$macro_path/${macro}_TT_1p8V_25C.lib"
    git -C "$OPENRAM_ROOT" rev-parse HEAD >> provenance.txt
    sha256sum "$macro_path/"{*.lef,*.lib,*.gds,*.v} >> provenance.txt
    # Only substitute the physical SRAM bank. The standard RTL remains
    # behavioral and retains its normal use in Verilator and FPGA runs.
    python3 - "$ROOT/rtl/memory/sram_top.sv" "$HERE/sram_word_bank_sky130.sv" <<'PY'
from pathlib import Path
import sys
src=Path(sys.argv[1]).read_text()
start='module sram_word_bank #('
if src.count(start)!=1: raise SystemExit('Expected one main SRAM bank')
a=src.index(start);b=src.index('endmodule',a)+len('endmodule')
Path('sram_top_macro.sv').write_text(src[:a]+Path(sys.argv[2]).read_text()+src[b:])
Path('sram1_init.hex').write_text('00\n'*8192)
PY
    mapfile -t sources < <(find "$ROOT/rtl" -type f -name '*.sv' | grep -v '/memory/sram_top.sv$' | LC_ALL=C sort)
    sha256sum "${sources[@]}" sram_top_macro.sv > rtl_sha256.txt
    "$SV2V" "${sources[@]}" sram_top_macro.sv > "$rtl_name"
    readmacro="read_liberty -lib $maclib"
    word_bytes="${ASIC_WORD_BYTES:-8}"
    case "$word_bytes" in 8|16|32) ;; *) echo "ASIC_WORD_BYTES must be 8, 16 or 32" >&2; exit 2;; esac
    parameter="chparam -set WORD_BYTES $word_bytes npu_top"
    printf 'word_bytes=%s\n' "$word_bytes" >> provenance.txt
    coarse_opts="-noshare"
    macro_check="select -assert-count 32 t:$macro"
    lib_stats="-liberty $maclib"
    cat > constraint.sdc <<'SDC'
create_clock -name clk -period 40 [get_ports clk]
foreach p [all_inputs] {
    if {[get_full_name $p] ne "clk"} {set_input_delay -clock clk 4 $p}
}
set_output_delay -clock clk 4 [all_outputs]
set_false_path -from [get_ports rst_n]
SDC
    clock_ns="${ASIC_CLOCK_NS:-40}"
    if ! [[ "$clock_ns" =~ ^[0-9]+([.][0-9]+)?$ ]] || ! awk -v n="$clock_ns" 'BEGIN {exit !(n>0)}'; then
        echo "ASIC_CLOCK_NS must be a positive clock period in ns" >&2; exit 2
    fi
    sed -i "s/-period 40 /-period $clock_ns /" constraint.sdc
    printf 'clock_ns=%s\n' "$clock_ns" >> provenance.txt
    cat > global_connect.tcl <<TCL
source "$flow/platforms/sky130hd/global_connect.tcl"
add_global_connection -net VDD -inst_pattern {.*} -pin_pattern {^vccd1\$} -power
add_global_connection -net VSS -inst_pattern {.*} -pin_pattern {^vssd1\$} -ground
TCL
    # Preserve the original compact feasibility floorplan for exact
    # comparisons, and make the new roomy routing experiment explicit.
    full_floorplan="${ASIC_FULL_FLOORPLAN:-roomy}"
    case "$full_floorplan" in
        compact)
            full_die="6400 4100"; full_core="6350 4050"
            full_density=0.50; full_halo=20; full_repair=1; full_tns=5 ;;
        roomy)
            full_die="7200 5000"; full_core="7150 4950"
            full_density=0.42; full_halo=30; full_repair=0; full_tns=25 ;;
        expanded)
            # Experimental floorplan for the expanded precision/vector core.
            # Preserve compact/roomy as reproducible historical configurations.
            full_die="8400 6200"; full_core="8350 6150"
            full_density=0.38; full_halo=45; full_repair=0; full_tns=25 ;;
        *) echo "Unknown ASIC_FULL_FLOORPLAN: $full_floorplan" >&2; exit 2 ;;
    esac
    printf 'set npu_layout %s\n' "$full_floorplan" > macro_place.tcl
    cat "$HERE/macro_place.tcl" >> macro_place.tcl
    printf 'full_floorplan=%s\n' "$full_floorplan" >> provenance.txt
    physical_config="export ADDITIONAL_LEFS = $macro_path/$macro.lef
export ADDITIONAL_LIBS = $maclib
export ADDITIONAL_GDS = $macro_path/$macro.gds
export DIE_AREA = 0 0 $full_die
export CORE_AREA = 50 50 $full_core
export MACRO_PLACEMENT_TCL = $out/macro_place.tcl
export GLOBAL_CONNECT_TCL = $out/global_connect.tcl
export PLACE_DENSITY = $full_density
export MACRO_ROWS_HALO_X = $full_halo
export MACRO_ROWS_HALO_Y = $full_halo
export SKIP_FLOORPLAN_REPAIR_TIMING = 1
export SKIP_CTS_REPAIR_TIMING = $full_repair
export SKIP_INCREMENTAL_REPAIR = $full_repair
export TNS_END_PERCENT = $full_tns
export GPL_TIMING_DRIVEN = 0"
fi
cat > synth.ys <<YS
read_liberty -lib $lib
$readmacro
read_verilog $rtl_name
$parameter
hierarchy -check -top $top
synth -top $top -flatten -noabc $coarse_opts
$macro_check
dfflibmap -liberty $lib
abc -liberty $lib
hilomap -singleton -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO
clean
check -assert
$macro_check
stat -liberty $lib $lib_stats
write_verilog -noattr -noexpr -nohex mapped.v
YS
"$YOSYS" -Q -T -s synth.ys > synth.log 2>&1
cat > config.mk <<MK
export DESIGN_NICKNAME = $nick
export DESIGN_NAME = $top
export PLATFORM = sky130hd
export SYNTH_NETLIST_FILES = $out/mapped.v
export SDC_FILE = $out/constraint.sdc
$physical_config
export LEC_CHECK = 0
export NUM_CORES = $threads
MK
if [[ "$synth_only" == 1 ]]; then
    echo "Synthesis-only result in $out; no physical timing claims."
    exit 0
fi
cd "$flow"
make DESIGN_CONFIG="$out/config.mk" WORK_HOME="$out/output" OPENROAD_EXE="$OPENROAD" YOSYS_EXE="$YOSYS" finish > "$out/flow.log" 2>&1
result="$out/output/results/sky130hd/$nick/base"
logs="$out/output/logs/sky130hd/$nick/base"
test -s "$result/6_final.gds"
test -s "$logs/6_report.json"
grep -F 'All LEF cells have matching GDS/OAS cells' "$logs/6_1_merge.log"
QT_QPA_PLATFORM=offscreen python3 "$HERE/render_gds.py" "$result/6_final.gds" \
    "$flow/platforms/sky130hd/sky130hd.lyp" "$out/layout.png"
echo "Final GDS: $result/6_final.gds"
echo "Final metrics: $logs/6_report.json"
