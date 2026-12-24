#!/usr/bin/env python3
"""Verify mapped resources and summarize routed timing for the FPGA proxy."""
import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mapped",type=Path)
    p.add_argument("report",type=Path,nargs="?")
    p.add_argument("--budget",type=int,default=128)
    p.add_argument("--require-fit",action="store_true",help="Reject pre-pack LUT demand above the 85F capacity")
    a=p.parse_args()
    m=json.loads(a.mapped.read_text())["modules"]["npu_fpga_probe"]
    cells=m["cells"]
    counts=Counter(c["type"] for c in cells.values())
    brams={name:c for name,c in cells.items() if c["type"] in ("DP16KD","PDPW16KD")
           and "sram0" in name}
    if not brams:
        raise SystemExit("FAIL: SRAM0 did not map to ECP5 embedded block RAM")
    # Capacity sanity check: each primitive contains 18,432 bits.
    if len(brams)*18432 < 65536*8:
        raise SystemExit("FAIL: insufficient mapped SRAM0 block RAM capacity")
    if counts["MULT18X18D"]!=a.budget:
        raise SystemExit(f"FAIL: expected {a.budget} DSP cells, got {counts['MULT18X18D']}")
    # Catch a failed BRAM inference spilling a full 512-kbit SRAM into FFs.
    if counts["TRELLIS_FF"] >= 65536*8:
        raise SystemExit("FAIL: mapped FF count suggests an unintended SRAM expansion")
    print("Mapped cell types:")
    for typ,n in sorted(counts.items()):
        print(f"  {typ}: {n}")
    print(f"SRAM0 mapped EBRs: {len(brams)} (physical capacity {len(brams)*18432} bits)")
    # ECP5 nextpnr counts two carry LUTs per CCU2C alongside logic LUT4s.
    # This is a pre-pack lower bound, not placed/routed utilization.
    lut_demand=counts["LUT4"]+2*counts["CCU2C"]
    print(f"Pre-pack logic + carry LUT demand: {lut_demand}/83640")
    if a.require_fit and lut_demand>83640:
        raise SystemExit("FAIL: LUT demand exceeds ECP5-85F capacity; no timing result")
    if a.report is None:
        return
    report=json.loads(a.report.read_text())
    util=report.get("utilization",{})
    fmax=report.get("fmax",{})
    if not util or not fmax:
        raise SystemExit("FAIL: route report lacks utilization or Fmax")
    for name,entry in sorted(util.items()):
        if entry["used"] > entry["available"]:
            raise SystemExit(f"FAIL: device resource overflow: {name}")
    print("Placed/routed device utilization:")
    for name,entry in sorted(util.items()):
        if entry["used"]:
            print(f"  {name}: {entry['used']}/{entry['available']}")
    print("Internal clock timing:")
    for clock,entry in sorted(fmax.items()):
        achieved=entry["achieved"]
        constraint=entry["constraint"]
        print(f"  {clock}: {achieved:.2f} MHz (target {constraint:.2f} MHz; "
              f"{'MET' if achieved>=constraint else 'MISSED'})")
    print("PASS: physical proxy routed; no board pinout, DDR PHY or power measurement.")


if __name__=="__main__":
    main()
