#!/usr/bin/env python3
"""Restore an immutable synthesis + global-route checkpoint without resynthesis."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(path, expected, root):
    if digest(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    with zipfile.ZipFile(path) as z:
        for item in z.infolist():
            p = PurePosixPath(item.filename)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"Unsafe ZIP member: {item.filename}")
        z.extractall(root)


def one(root, glob):
    paths = sorted(root.glob(glob))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one {glob}, found {len(paths)}")
    return paths[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("synth", "grt", "root", "orfs", "openram"):
        p.add_argument(f"--{key}", type=Path, required=True)
    for key in ("synth-sha", "grt-sha", "source-head", "source-tree"):
        p.add_argument(f"--{key}", required=True)
    a = p.parse_args()
    root = a.root.resolve()
    build = root / "asic-build"
    if build.exists():
        raise ValueError("Refusing to overwrite an existing ASIC build")
    unpack(a.synth, a.synth_sha, root)
    run = one(build, "run.*")
    # GHA's artifact root is different for the two sets:
    # synthesis contains asic-build/run.*, GRT contains run.*.
    unpack(a.grt, a.grt_sha, build)
    if one(build, "run.*") != run:
        raise ValueError("Checkpoint directory mismatch")
    provenance = (run / "provenance.txt").read_text().splitlines()
    if provenance[0] != a.source_head:
        raise ValueError("Source commit mismatch")
    if (run / "git-tree.txt").read_text().strip() != a.source_tree:
        raise ValueError("Source tree mismatch")
    for value in ("word_bytes=32", "clock_ns=27.5", "full_floorplan=roomy"):
        if value not in provenance:
            raise ValueError(f"Expected {value}")
    if provenance[1] != "6db6cc307fd04ad079d3a15853842e99ec4704bf":
        raise ValueError("ORFS revision mismatch")
    results = run / "output/results/sky130hd/tiny_npu_full/base"
    immutable = [run / "mapped.v", run / "constraint.sdc",
                 results / "5_1_grt.odb", results / "5_1_grt.sdc",
                 results / "route.guide"]
    if not all(f.is_file() and f.stat().st_size for f in immutable):
        raise ValueError("Incomplete checkpoint")
    if not re.search(r"create_clock[^\n]*-period\s+27\.5\b", immutable[1].read_text()):
        raise ValueError("Source clock constraint mismatch")
    hashes = {str(f.relative_to(run)): digest(f) for f in immutable}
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
    (run / "config.source.mk").write_text(original)
    config.write_text(relocated)
    connect = run / "global_connect.tcl"
    original_connect = connect.read_text()
    old_orfs = re.search(r'^source "(.+)/flow/platforms/sky130hd/global_connect\.tcl"$', original_connect, re.M).group(1)
    (run / "global_connect.source.tcl").write_text(original_connect)
    connect.write_text(original_connect.replace(old_orfs, str(a.orfs.resolve())))
    if any(digest(f) != hashes[str(f.relative_to(run))] for f in immutable):
        raise ValueError("Immutable checkpoint changed during restoration")
    record = {"source_head": a.source_head, "source_tree": a.source_tree,
              "synthesis_zip_sha256": a.synth_sha, "grt_zip_sha256": a.grt_sha,
              "checkpoint_sha256": hashes}
    (run / "restored-checkpoint.json").write_text(json.dumps(record, indent=2) + "\n")
    print(run)


if __name__ == "__main__":
    main()
