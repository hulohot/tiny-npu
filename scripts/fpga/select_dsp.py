#!/usr/bin/env python3
"""Select a bounded number of the 256 array multipliers for ECP5 DSPs."""
import argparse
from pathlib import Path
import re


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("multipliers",type=Path)
    p.add_argument("selected",type=Path)
    p.add_argument("--budget",type=int,default=128)
    args=p.parse_args()
    if not 0<=args.budget<=156:
        raise ValueError("ECP5-85F supports at most 156 MULT18X18D sites")
    # Flattened Yosys names are kept in the exact selection-list format.
    # Restrict hard mapping to the actual array multipliers; arithmetic
    # and address calculations outside the array remain soft logic.
    candidates=[line for line in args.multipliers.read_text().splitlines()
                if re.search(r"gemm\.?\\?array\.?.*\$mul",line)]
    if len(candidates)!=256:
        raise ValueError(f"Expected 256 full-array multipliers, found {len(candidates)}")
    # Use original numeric cell ID for deterministic selection.
    candidates.sort(key=lambda x:int(x.rsplit("$",1)[1]))
    args.selected.write_text("".join(x+"\n" for x in candidates[:args.budget]))
    print(f"Selected {args.budget} of {len(candidates)} array multipliers for hard DSP mapping")


if __name__=="__main__":
    main()
