#!/usr/bin/env bash
# Exercise the real public OpenRAM behavioral models using timed Verilator.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${OPENRAM_ROOT:?Set OPENRAM_ROOT to the pinned sky130_sram_macros clone}"
VERILATOR="$(command -v "${VERILATOR:-verilator}")"
MACRO=sky130_sram_2kbyte_1rw1r_32x512_8
model="$(realpath "$OPENRAM_ROOT/$MACRO/$MACRO.v")"
out="${1:-$HERE/../../build/asic-bank-test}"
mkdir -p "$out"
out="$(realpath "$out")"
"$VERILATOR" --binary --timing --top-module bank_tb -GWORD_BYTES="${ASIC_WORD_BYTES:-8}" -Wno-fatal -j "${ASIC_THREADS:-4}" \
  --Mdir "$out" "$HERE/bank_tb.sv" "$HERE/sram_word_bank_sky130.sv" "$model" > "$out/build.log" 2>&1
"$out/Vbank_tb" > "$out/test.log" 2>&1
grep '^PASS:' "$out/test.log"
