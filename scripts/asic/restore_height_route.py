#!/usr/bin/env python3
"""Resume detailed routing from the immutable 4.75 mm height experiment."""
import argparse
import json
from pathlib import Path
import re

from restore_checkpoint import digest, one, unpack


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "root", "orfs", "openram"):
        p.add_argument(f"--{name}", type=Path, required=True)
    for name in ("sha", "source-head", "source-tree", "odb-sha", "sdc-sha", "guide-sha"):
        p.add_argument(f"--{name}", required=True)
    a = p.parse_args()
    build = a.root.resolve() / "asic-build"
    if build.exists():
        raise ValueError("Refusing to overwrite a build")
    build.mkdir()
    unpack(a.archive, a.sha, build)
    run = one(build, "run.*")
    if (run / "closure-head.txt").read_text().splitlines() != [a.source_head, a.source_tree]:
        raise ValueError("Height experiment commit/tree mismatch")
    h = json.loads((run / "height-experiment.json").read_text())
    expected = {
        "source_head": "b784f9d9a64a5783efccc743714b556661a7f849",
        "source_tree": "98b1a055469845801400d5f03112d99410551028",
        "archive_sha256": "690b4de33cf801b7b622665a23edbd85d09158d0451cba7e5418ec928b611e22",
        "mapped_sha256": "6b0868fff71a02229cc4b802aeeb9be85e087949662628b0cdc4a9c52fad1387",
        "sdc_sha256": "b1b06aab2bd973992dbabaa0d21015301cb91a8d3d81a7b4715a69b1e02ce3a0",
        "source_die_um": [7200, 5000], "experiment_die_um": [7200, 4750],
        "source_y_rows_um": [150, 850, 3650, 4350],
        "experiment_y_rows_um": [150, 850, 3400, 4100],
        "x_pitch_um": 880, "macro_halo_um": 30, "place_density": 0.42,
        "clock_ns": 27.5,
    }
    if h != expected:
        raise ValueError("Unexpected height experiment")
    provenance = (run / "provenance.txt").read_text().splitlines()
    if provenance[0] != h["source_head"] or (run / "git-tree.txt").read_text().strip() != h["source_tree"]:
        raise ValueError("Synthesis source mismatch")
    if provenance[1] != "6db6cc307fd04ad079d3a15853842e99ec4704bf":
        raise ValueError("ORFS revision mismatch")
    for value in ("word_bytes=32", "clock_ns=27.5", "full_floorplan=roomy"):
        if value not in provenance:
            raise ValueError(f"Expected {value}")
    result = "output/results/sky130hd/tiny_npu_full/base"
    hashes = {"mapped.v": h["mapped_sha256"], "constraint.sdc": h["sdc_sha256"],
              f"{result}/5_1_grt.odb": a.odb_sha,
              f"{result}/5_1_grt.sdc": a.sdc_sha,
              f"{result}/route.guide": a.guide_sha}
    def verify():
        for rel, sha in hashes.items():
            if digest(run / rel) != sha:
                raise ValueError(f"Immutable checkpoint mismatch: {rel}")
    verify()
    config = run / "config.mk"
    original = config.read_text()
    for value in ("export DIE_AREA = 0 0 7200 4750",
                  "export CORE_AREA = 50 50 7150 4700",
                  "export PLACE_DENSITY = 0.42",
                  "export MACRO_ROWS_HALO_X = 30",
                  "export MACRO_ROWS_HALO_Y = 30"):
        if value not in original.splitlines():
            raise ValueError(f"Unexpected height configuration: {value}")
    if "roomy {set ys {150 850 3400 4100}; set x0 150; set pitch 880}" not in (run / "macro_place.tcl").read_text():
        raise ValueError("Unexpected height macro placement")
    old_run = re.search(r"^export SYNTH_NETLIST_FILES = (.+)/mapped\.v$", original, re.M).group(1)
    old_macro = re.search(r"^export ADDITIONAL_LEFS = (.+)/[^/]+\.lef$", original, re.M).group(1)
    macro = a.openram.resolve() / Path(old_macro).name
    checked_macros = 0
    for row in provenance:
        if re.match(r"^[0-9a-f]{64}  ", row):
            sha, src = row.split("  ", 1)
            if digest(macro / Path(src).name) != sha:
                raise ValueError(f"Macro asset mismatch: {src}")
            checked_macros += 1
    if checked_macros != 4:
        raise ValueError("Incomplete macro provenance")
    (run / "config.height-source.mk").write_text(original)
    config.write_text(original.replace(old_run, str(run)).replace(old_macro, str(macro)))
    connect = run / "global_connect.tcl"
    old_connect = connect.read_text()
    old_orfs = re.search(r'^source "(.+)/flow/platforms/sky130hd/global_connect\.tcl"$', old_connect, re.M).group(1)
    (run / "global_connect.height-source.tcl").write_text(old_connect)
    connect.write_text(old_connect.replace(old_orfs, str(a.orfs.resolve())))
    verify()
    record = {"height_source_head": a.source_head, "height_source_tree": a.source_tree,
              "grt_zip_sha256": a.sha, "checkpoint_sha256": hashes,
              "synthesis_source_head": h["source_head"], "synthesis_source_tree": h["source_tree"]}
    (run / "height-route-source.json").write_text(json.dumps(record, indent=2) + "\n")
    print(run)


if __name__ == "__main__":
    main()
