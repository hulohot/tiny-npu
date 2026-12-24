#!/usr/bin/env bash
# Representative full-width NPU FPGA resource/timing probe, not a board build.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SV2V="$(realpath "$(command -v "${SV2V:-sv2v}")")"
YOSYS="$(realpath "$(command -v "${YOSYS:-yosys}")")"
NEXTPNR="$(realpath "$(command -v "${NEXTPNR:-nextpnr-ecp5}")")"
DSP_BUDGET="${DSP_BUDGET:-128}"
FPGA_FREQ="${FPGA_FREQ:-50}"
FPGA_SEED="${FPGA_SEED:-1}"
FPGA_THREADS="${FPGA_THREADS:-8}"
FPGA_MAP_ONLY="${FPGA_MAP_ONLY:-0}"
[[ "$FPGA_MAP_ONLY" == 0 || "$FPGA_MAP_ONLY" == 1 ]] || { echo "FPGA_MAP_ONLY must be 0 or 1" >&2; exit 1; }
out="${1:-$ROOT/build/fpga-ecp5}"
mkdir -p "$out"
out="$(mktemp -d "$(realpath "$out")/run.XXXXXX")"
printf 'FPGA probe artifacts: %s\n' "$out"
{
    "$SV2V" --version
    "$YOSYS" -V
    "$NEXTPNR" --version
    printf 'Device: LFE5U-85F CABGA381 speed 8\nDSP budget: %s\nTarget MHz: %s\nSeed: %s\nThreads: %s\n' "$DSP_BUDGET" "$FPGA_FREQ" "$FPGA_SEED" "$FPGA_THREADS"
} > "$out/tool_versions.txt" 2>&1
cat "$out/tool_versions.txt"
grep -Fxq 'sv2v v0.0.13' "$out/tool_versions.txt" || { echo "Expected sv2v v0.0.13" >&2; exit 1; }
grep -q '^Yosys 0.52 ' "$out/tool_versions.txt" || { echo "Expected Yosys 0.52" >&2; exit 1; }
grep -q 'Version 0.7' "$out/tool_versions.txt" || { echo "Expected nextpnr-ecp5 0.7" >&2; exit 1; }
cd "$ROOT"
mapfile -t sources < <(find rtl -type f -name '*.sv' | LC_ALL=C sort)
printf '%s\n' "${sources[@]}" > "$out/sources.txt"
sha256sum "${sources[@]}" > "$out/rtl_sha256.txt"
git rev-parse HEAD > "$out/git_head.txt" 2>/dev/null || echo "unknown" > "$out/git_head.txt"
"$SV2V" "${sources[@]}" > "$out/npu.v"
python3 "$ROOT/scripts/fpga/generate_probe.py" rtl/npu_top.sv "$out"
cd "$out"
# Synthesize the same writable SRAM structure with zero initialization.
# No trained weights, DDR PHY, external controller or board constraints.
python3 - <<'PY'
from pathlib import Path
Path("sram0_init.hex").write_text("0000000000000000\n"*8192)
Path("sram1_init.hex").write_text("00\n"*8192)
PY
"$YOSYS" -Q -T -s "$ROOT/scripts/fpga/prepare_ecp5.ys" > prepare.log 2>&1 || { tail -40 prepare.log; exit 1; }
python3 "$ROOT/scripts/fpga/select_dsp.py" muls.txt dsp_selected.txt --budget "$DSP_BUDGET"
cat > map.ys <<EOF
read_rtlil hybrid_premap.il
read_verilog -lib -overwrite -specify +/ecp5/cells_sim.v +/ecp5/cells_bb.v
select -assert-count $DSP_BUDGET -read dsp_selected.txt
select -read dsp_selected.txt
EOF
if [[ "$DSP_BUDGET" != 0 ]]; then
    cat >> map.ys <<'EOF'
techmap -map +/mul2dsp.v -map +/ecp5/dsp_map.v -D DSP_A_MAXWIDTH=18 -D DSP_B_MAXWIDTH=18 -D DSP_A_MINWIDTH=2 -D DSP_B_MINWIDTH=2 -D DSP_NAME=$__MUL18X18
EOF
fi
cat >> map.ys <<'EOF'
select -clear
chtype -set $mul t:$__soft_mul
alumacc
opt
memory -nomap
opt_clean
synth_ecp5 -top npu_fpga_probe -noabc9 -run map_ram:check
hierarchy -check
check -noinit
blackbox =A:whitebox
write_json mapped.json
check -assert
stat
EOF
"$YOSYS" -Q -T -s map.ys > map.log 2>&1 || { tail -40 map.log; exit 1; }
# A meaningful mapped-resource result exists even if a target cannot fit.
if [[ "$FPGA_MAP_ONLY" == 1 ]]; then
    python3 "$ROOT/scripts/fpga/summarize.py" mapped.json --budget "$DSP_BUDGET" | tee mapped_summary.txt
    echo "Mapping-only baseline; no physical timing claimed."
    exit 0
fi
python3 "$ROOT/scripts/fpga/summarize.py" mapped.json --budget "$DSP_BUDGET" --require-fit | tee mapped_summary.txt
# Reserve real device IO and route its clock, but use virtual/unconstrained
# package pins on purpose. Never claim board usability. Permit a target
# miss solely to record the actual routed frequency; no --force.
"$NEXTPNR" --85k --package CABGA381 --speed 8 --freq "$FPGA_FREQ" --seed "$FPGA_SEED" \
    --threads "$FPGA_THREADS" --router router2 --lpf-allow-unconstrained --timing-allow-fail \
    --json mapped.json --write routed.json --report routed_report.json > route.log 2>&1 || { tail -60 route.log; exit 1; }
python3 "$ROOT/scripts/fpga/summarize.py" mapped.json routed_report.json --budget "$DSP_BUDGET" | tee routed_summary.txt
