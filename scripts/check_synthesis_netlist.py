"""Check reachable modules, latch-free lowering, and main SRAM preservation."""
import json
import sys
from collections import Counter
from pathlib import Path


def require(condition, message):
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def number(value):
    return int(value, 2) if isinstance(value, str) else int(value)


def main(path):
    modules = json.loads(Path(path).read_text())["modules"]
    require("npu_top" in modules, "npu_top missing")
    cells = Counter()
    memories = {}
    memory_clocks = {}
    by_instance = Counter()

    def walk(module, instance, ancestors):
        require(module not in ancestors, f"recursive hierarchy: {instance}")
        info = modules[module]
        for attr in ("blackbox", "whitebox"):
            require(not number(info.get("attributes", {}).get(attr, 0)),
                    f"{attr}: {instance}")
        require(not info.get("processes"), f"unlowered processes: {instance}")
        require(not info.get("memories"), f"uncollected memories: {instance}")
        for name, cell in info.get("cells", {}).items():
            kind = cell["type"]
            qualified = f"{instance}.{name}"
            if kind in modules:
                walk(kind, qualified, {*ancestors, module})
            else:
                require(kind.startswith("$") and not kind.startswith("$paramod"),
                        f"unresolved cell {qualified}: {kind}")
                require("latch" not in kind.lower(), f"latch {qualified}: {kind}")
                cells[kind] += 1
                by_instance[instance] += 1
                if kind == "$mem_v2":
                    params = cell["parameters"]
                    memories[qualified] = tuple(number(params[k]) for k in
                                                 ("SIZE", "WIDTH", "RD_PORTS", "WR_PORTS"))
                    memory_clocks[qualified] = tuple(number(params[k]) for k in
                                                       ("RD_CLK_ENABLE", "WR_CLK_ENABLE"))

    walk("npu_top", "npu_top", set())
    require(bool(cells), "no reachable RTL cells")
    sram = "npu_top.sram.sram0.mem"
    require(sram in memories, "main SRAM no longer a collected memory")
    require(memories[sram] == (65536, 8, 2, 1),
            f"unexpected SRAM0 depth/width/read/write ports: {memories[sram]}")
    require(memory_clocks[sram] == (3, 1), "not all SRAM0 ports are synchronous")
    print(f"Reachable coarse cells: {sum(cells.values())}; no blackboxes or latch cells")
    for name, (depth, width, reads, writes) in sorted(memories.items()):
        print(f"{name}: {depth} x {width} bits, {reads} read/{writes} write ports")
    print("SRAM0 preserved: 64 KiB (not mapped to flops), all ports synchronous")
    for instance, count in by_instance.most_common(3):
        print(f"Coarse cells in {instance}: {count}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: check_synthesis_netlist.py <yosys-json>")
    main(sys.argv[1])
