#!/usr/bin/env python3
"""Adapt the pinned DRT stage for exactly one explicit repair and reroute.

OpenROAD cannot auto-reroute on a newly reopened routed database until a
detailed_route has configured its in-process service. Use the pinned API's
-skip_detailed_route, preserve the dirty checkpoint, then explicitly reroute.
"""
import argparse
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--orfs", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    script = a.orfs / "flow/scripts/detail_route.tcl"
    src = script.read_text()
    old_input = "load_stage_input 5_1_grt.odb"
    old_call = "  log_cmd detailed_route {*}$all_args"
    if src.count(old_input) != 1 or src.count(old_call) != 1:
        raise ValueError("Unexpected pinned DRT script")
    dst = a.run / "output/results/sky130hd/tiny_npu_full/base"
    for ext in ("odb", "sdc"):
        old = dst / f"5_2_route.{ext}"
        saved = dst / f"5_2_route_input.{ext}"
        if saved.exists() or not old.is_file():
            raise ValueError("Expected a fresh routed checkpoint")
        shutil.move(old, saved)
    script.with_name("detail_route.source.tcl").write_text(src)
    injection = """  # Preserve SKY130 routing layer limits from the source platform.
  set_routing_layers -signal met1-met5 -clock met3-met5
  log_cmd repair_antennas -iterations 1 -skip_detailed_route
  # Persist modified net guides before potentially long reroute.
  write_sdc -no_timestamp $::env(RESULTS_DIR)/5_2_antenna_dirty.sdc
  write_db $::env(RESULTS_DIR)/5_2_antenna_dirty.odb
  log_cmd detailed_route {*}$all_args"""
    script.write_text(src.replace(old_input, "load_stage_input 5_2_route_input.odb").replace(old_call, injection))


if __name__ == "__main__":
    main()
