#!/usr/bin/env python3
"""Restore an audited, already-detailed-routed source ODB for finalization."""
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
    p.add_argument("--odb-sha", required=True)
    p.add_argument("--head-record", choices=("recovery-head.txt", "closure-head.txt", "antenna-pass-head.txt", "height-route-head.txt"), default="recovery-head.txt")
    a = p.parse_args()
    root = a.root.resolve()
    build = root / "asic-build"
    if build.exists():
        raise ValueError("Refusing to overwrite a build")
    build.mkdir()
    unpack(a.archive, a.sha, build)
    run = one(build, "run.*")
    old_head, old_tree = (run / a.head_record).read_text().splitlines()
    if (old_head, old_tree) != (a.source_head, a.source_tree):
        raise ValueError("Routed source commit/tree mismatch")
    provenance = (run / "provenance.txt").read_text().splitlines()
    origin_file = run / "restored-checkpoint.json"
    if a.head_record == "height-route-head.txt":
        height = json.loads((run / "height-experiment.json").read_text())
        height_source = json.loads((run / "height-route-source.json").read_text())
        if (height["experiment_die_um"] != [7200, 4750]
                or height["experiment_y_rows_um"] != [150, 850, 3400, 4100]
                or height["clock_ns"] != 27.5
                or (height["source_head"], height["source_tree"])
                != (height_source["synthesis_source_head"], height_source["synthesis_source_tree"])):
            raise ValueError("Invalid height provenance")
        origin = {"source_head": height["source_head"], "source_tree": height["source_tree"],
                  "synthesis_zip_sha256": height["archive_sha256"],
                  "grt_zip_sha256": height_source["grt_zip_sha256"],
                  "checkpoint_sha256": height_source["checkpoint_sha256"],
                  "physical_variant": "height4750"}
        origin_file.write_text(json.dumps(origin, indent=2) + "\n")
    else:
        origin = json.loads(origin_file.read_text())
    if provenance[0] != origin["source_head"] or (run / "git-tree.txt").read_text().strip() != origin["source_tree"]:
        raise ValueError("Synthesis provenance mismatch")
    for value in ("word_bytes=32", "clock_ns=27.5", "full_floorplan=roomy"):
        if value not in provenance:
            raise ValueError(f"Expected {value}")
    results = run / "output/results/sky130hd/tiny_npu_full/base"
    odb = results / "5_2_route.odb"
    if digest(odb) != a.odb_sha:
        raise ValueError("Routed ODB mismatch")
    for rel, expected in [
        ("mapped.v", origin["checkpoint_sha256"]["mapped.v"]),
        ("constraint.sdc", origin["checkpoint_sha256"]["constraint.sdc"]),
        ("output/results/sky130hd/tiny_npu_full/base/5_2_route.sdc",
         origin["checkpoint_sha256"]["output/results/sky130hd/tiny_npu_full/base/5_1_grt.sdc"]),
    ]:
        if digest(run / rel) != expected:
            raise ValueError(f"Immutable {rel} mismatch")
    # Retain previous pass provenance and separate its reports and transient
    # dirty checkpoint from the new run's output names.
    if a.head_record != "recovery-head.txt":
        prior = run / "prior-antenna-evidence"
        if prior.exists():
            earlier = run / "earlier-antenna-evidence"
            if earlier.exists():
                raise ValueError("Ambiguous earlier antenna evidence")
            prior.rename(earlier)
        prior.mkdir()
        for path in (run / "routed-source.json", run / a.head_record,
                     *sorted(run.glob("antenna*.log"))):
            if path.exists():
                path.rename(prior / path.name)
        for suffix in ("odb", "sdc"):
            path = results / f"5_2_antenna_dirty.{suffix}"
            if path.exists():
                path.rename(prior / path.name)
        for directory, glob in ((run / "output/logs/sky130hd/tiny_npu_full/base", "5_2_*"),
                                (run / "output/reports/sky130hd/tiny_npu_full/base", "5_route_drc*"),
                                (run / "output/reports/sky130hd/tiny_npu_full/base", "drt_antennas.log")):
            for path in directory.glob(glob):
                path.rename(prior / path.name)
    config = run / "config.mk"
    original = config.read_text()
    if origin.get("physical_variant") == "height4750":
        if ("export DIE_AREA = 0 0 7200 4750" not in original.splitlines()
                or "export CORE_AREA = 50 50 7150 4700" not in original.splitlines()
                or "roomy {set ys {150 850 3400 4100}; set x0 150; set pitch 880}" not in (run / "macro_place.tcl").read_text()):
            raise ValueError("Height configuration was changed")
    old_run = re.search(r"^export SYNTH_NETLIST_FILES = (.+)/mapped\.v$", original, re.M).group(1)
    old_macro = re.search(r"^export ADDITIONAL_LEFS = (.+)/[^/]+\.lef$", original, re.M).group(1)
    macro = a.openram.resolve() / Path(old_macro).name
    for row in provenance:
        if re.match(r"^[0-9a-f]{64}  ", row):
            expected, src = row.split("  ", 1)
            if digest(macro / Path(src).name) != expected:
                raise ValueError(f"Macro asset mismatch: {src}")
    (run / "config.route-source.mk").write_text(original)
    config.write_text(original.replace(old_run, str(run)).replace(old_macro, str(macro)))
    connect = run / "global_connect.tcl"
    old_connect = connect.read_text()
    old_orfs = re.search(r'^source "(.+)/flow/platforms/sky130hd/global_connect\.tcl"$', old_connect, re.M).group(1)
    (run / "global_connect.route-source.tcl").write_text(old_connect)
    connect.write_text(old_connect.replace(old_orfs, str(a.orfs.resolve())))
    (run / "routed-source.json").write_text(json.dumps({
        "route_source_head": old_head, "route_source_tree": old_tree,
        "archive_sha256": a.sha, "routed_odb_sha256": a.odb_sha,
        "synthesis_source_head": origin["source_head"],
        "synthesis_source_tree": origin["source_tree"],
    }, indent=2) + "\n")
    print(run)


if __name__ == "__main__":
    main()
