#!/usr/bin/env python3
"""Render actual stream geometry, not an illustrative or generated floorplan."""
import argparse
import gc
from pathlib import Path
import klayout.db as db
import klayout.lay as lay

p=argparse.ArgumentParser()
p.add_argument("gds",type=Path)
p.add_argument("lyp",type=Path)
p.add_argument("png",type=Path)
p.add_argument("--width",type=int,default=1800)
p.add_argument("--height",type=int,default=1400)
args=p.parse_args()
layout=db.Layout()
layout.read(str(args.gds))
tops=layout.top_cells()
if len(tops)!=1 or tops[0].is_empty():
    raise SystemExit("Expected one nonempty top cell in the GDS")
top=tops[0]
bbox=top.dbbox()
print(f"Top: {top.name}; GDS geometry {bbox.width():.3f} x {bbox.height():.3f} um; {layout.cells()} cells; {layout.layers()} layers.")
# Do not retain two full-chip GDS databases while rendering.
del bbox, top, tops, layout
gc.collect()
view=lay.LayoutView()
view.load_layout(str(args.gds),False)
view.load_layer_props(str(args.lyp))
view.max_hier()
view.zoom_fit()
view.save_image(str(args.png),args.width,args.height)
if not args.png.is_file() or args.png.stat().st_size<1024:
    raise SystemExit("Layout image is missing or implausibly small")
print(f"Saved {args.png}")
