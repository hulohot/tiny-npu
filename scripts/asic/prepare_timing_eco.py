#!/usr/bin/env python3
"""Preserve the passed-router checkpoint and adapt pinned detail route to ECO input."""
import argparse
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--orfs", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    dst = a.run / "output/results/sky130hd/tiny_npu_full/base"
    for ext in ("odb", "sdc"):
        old = dst / f"5_2_route.{ext}"
        saved = dst / f"5_2_route_input.{ext}"
        if saved.exists() or not old.is_file():
            raise ValueError("Expected fresh routed baseline")
        old.rename(saved)
    script = a.orfs / "flow/scripts/detail_route.tcl"
    src = script.read_text()
    old = "load_stage_input 5_1_grt.odb"
    if src.count(old) != 1:
        raise ValueError("Unexpected pinned DRT input")
    script.with_name("detail_route.source.tcl").write_text(src)
    script.write_text(src.replace(old, "load_stage_input 5_2_eco_dirty.odb"))

if __name__ == "__main__":
    main()
