#!/usr/bin/env python3
"""Prepare a height-only 5% die-area experiment from exact synthesis bytes."""
import argparse
import json
from pathlib import Path
import re

from restore_checkpoint import digest, one, unpack


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "root", "orfs", "openram"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--sha", required=True)
    p.add_argument("--source-head", required=True)
    p.add_argument("--source-tree", required=True)
    p.add_argument("--mapped-sha", required=True)
    p.add_argument("--sdc-sha", required=True)
    a = p.parse_args()
    root = a.root.resolve()
    build = root / "asic-build"
    if build.exists():
        raise ValueError("Refusing to overwrite a build")
    unpack(a.archive, a.sha, root)
    run = one(build, "run.*")
    provenance = (run / "provenance.txt").read_text().splitlines()
    if provenance[0] != a.source_head or (run / "git-tree.txt").read_text().strip() != a.source_tree:
        raise ValueError("Synthesis source mismatch")
    if digest(run / "mapped.v") != a.mapped_sha:
        raise ValueError("Mapped netlist mismatch")
    if digest(run / "constraint.sdc") != a.sdc_sha:
        raise ValueError("Constraint mismatch")
    for item in ("word_bytes=32", "clock_ns=27.5", "full_floorplan=roomy"):
        if item not in provenance:
            raise ValueError(f"Wrong source: {item}")
    config = run / "config.mk"
    original = config.read_text()
    old_run = re.search(r"^export SYNTH_NETLIST_FILES = (.+)/mapped\.v$", original, re.M).group(1)
    old_macro = re.search(r"^export ADDITIONAL_LEFS = (.+)/[^/]+\.lef$", original, re.M).group(1)
    macro = a.openram.resolve() / Path(old_macro).name
    for row in provenance:
        if re.match(r"^[0-9a-f]{64}  ", row):
            expected, src = row.split("  ", 1)
            if digest(macro / Path(src).name) != expected:
                raise ValueError(f"Macro asset mismatch: {src}")
    relocated = original.replace(old_run, str(run)).replace(old_macro, str(macro))
    # Only shrink height; preserve width, orientations, X pitch, row-pair
    # channels, outer margins, halo, placer density and timing settings.
    edits = {
        "export DIE_AREA = 0 0 7200 5000": "export DIE_AREA = 0 0 7200 4750",
        "export CORE_AREA = 50 50 7150 4950": "export CORE_AREA = 50 50 7150 4700",
    }
    for old, new in edits.items():
        if relocated.count(old) != 1:
            raise ValueError(f"Unexpected source floorplan: {old}")
        relocated = relocated.replace(old, new)
    (run / "config.synth-source.mk").write_text(original)
    config.write_text(relocated)
    place = run / "macro_place.tcl"
    src = place.read_text()
    old = "roomy {set ys {150 850 3650 4350}; set x0 150; set pitch 880}"
    new = "roomy {set ys {150 850 3400 4100}; set x0 150; set pitch 880}"
    if src.count(old) != 1:
        raise ValueError("Unexpected source SRAM grid")
    (run / "macro_place.source.tcl").write_text(src)
    place.write_text(src.replace(old, new))
    connect = run / "global_connect.tcl"
    old_connect = connect.read_text()
    old_orfs = re.search(r'^source "(.+)/flow/platforms/sky130hd/global_connect\.tcl"$', old_connect, re.M).group(1)
    (run / "global_connect.source.tcl").write_text(old_connect)
    connect.write_text(old_connect.replace(old_orfs, str(a.orfs.resolve())))
    if digest(run / "mapped.v") != a.mapped_sha or digest(run / "constraint.sdc") != a.sdc_sha:
        raise ValueError("Immutable synthesis inputs changed")
    (run / "height-experiment.json").write_text(json.dumps({
        "source_head": a.source_head, "source_tree": a.source_tree,
        "archive_sha256": a.sha, "mapped_sha256": a.mapped_sha,
        "sdc_sha256": a.sdc_sha,
        "source_die_um": [7200, 5000], "experiment_die_um": [7200, 4750],
        "source_y_rows_um": [150, 850, 3650, 4350],
        "experiment_y_rows_um": [150, 850, 3400, 4100],
        "x_pitch_um": 880, "macro_halo_um": 30,
        "place_density": 0.42, "clock_ns": 27.5,
    }, indent=2) + "\n")
    print(run)


if __name__ == "__main__":
    main()
