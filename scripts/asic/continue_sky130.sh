#!/usr/bin/env bash
# Resume the synthesis-only run in the same absolute directory. Keep stage
# evidence available even if a subsequent stage fails.
set -euo pipefail
: "${ORFS_ROOT:?Source the generated tool env.sh first}"
: "${OPENROAD:?Set OPENROAD}"
: "${YOSYS:?Set YOSYS}"
: "${1:?Pass a synthesis-only run directory}"
stage="${2:-finish}"
case "$stage" in floorplan|place|cts|grt|route|finish) ;; *) echo "Unknown stage $stage" >&2; exit 2;; esac
out="$(realpath "$1")"
test -s "$out/mapped.v"
test -s "$out/config.mk"
yosys="$(command -v "$YOSYS")"
cd "$ORFS_ROOT/flow"
make DESIGN_CONFIG="$out/config.mk" WORK_HOME="$out/output" \
  OPENROAD_EXE="$OPENROAD" YOSYS_EXE="$yosys" "$stage" 2>&1 | tee "$out/$stage.log"
