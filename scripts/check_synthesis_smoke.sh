#!/usr/bin/env bash
# Target-independent RTL lowering only; do not map SRAM into flip-flops.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SV2V="${SV2V:-sv2v}"
YOSYS="${YOSYS:-yosys}"
# Resolve executables before changing to the isolated output directory.
SV2V="$(command -v "$SV2V")"
YOSYS="$(command -v "$YOSYS")"
SV2V="$(realpath "$SV2V")"
YOSYS="$(realpath "$YOSYS")"
sv2v_version="$("$SV2V" --version)"
yosys_version="$("$YOSYS" -V)"
[[ "$sv2v_version" == 'sv2v v0.0.13' ]] || {
    echo "Expected sv2v v0.0.13; found $sv2v_version" >&2; exit 1;
}
[[ "$yosys_version" == 'Yosys 0.52 '* ]] || {
    echo "Expected Yosys 0.52; found $yosys_version" >&2; exit 1;
}
out="${1:-$ROOT/build/synth-smoke}"
mkdir -p "$out"
out="$(mktemp -d "$(realpath "$out")/run.XXXXXX")"
printf 'Smoke artifacts: %s\n' "$out"
printf '%s\n%s\n' "$sv2v_version" "$yosys_version" > "$out/tool_versions.txt"

# Explicit deterministic ordering of the repository RTL source files.
cd "$ROOT"
mapfile -t sources < <(find rtl -type f -name '*.sv' | LC_ALL=C sort)
printf '%s\n' "${sources[@]}" > "$out/sources.txt"
"$SV2V" "${sources[@]}" > "$out/npu.v"
cd "$out"
# The behavioral SRAM initializers expect these relative names. Generate
# zero-filled smoke images, never load or publish model/test weights.
python3 - <<'PY'
from pathlib import Path
Path("sram0_init.hex").write_text("0000000000000000\n" * 8192)
Path("sram1_init.hex").write_text("00\n" * 8192)
PY
# Stop at coarse RTL cells and collected memories: no flatten/memory_map,
# technology library, clock constraints, timing, area, or physical signoff.
if ! "$YOSYS" -Q -T -p 'read_verilog npu.v; hierarchy -check -top npu_top; proc; opt; memory_dff; memory_share; memory_collect; opt_clean; check -assert; stat; write_json npu.json' > yosys.log 2>&1; then
    tail -40 yosys.log >&2
    exit 1
fi
python3 "$ROOT/scripts/check_synthesis_netlist.py" npu.json | tee summary.txt
echo "PASS: target-independent synthesis smoke (not technology mapping)"
