# -*- coding: utf-8 -*-
"""
tools/flag_layers.py -- which cocatalyst layers collapsed? (added
2026-12-03, seminar feedback). Reads files only (any environment with ASE).

  python tools\\flag_layers.py --substrates NaTaO3 SrTiO3
  python tools\\flag_layers.py --substrates SrTiO3 --step 02b

For every loaded surface (02a manifest) the layer integrity of
module/layers.py (same bond criterion as tools/check_layers.py and the 03b
reaction check):
  n_crossings  layered Cr-modified layers: atoms crossing the mean height
               of the neighbouring part (order_kept: the strict max/min
               test, informative)
  n_oo_bonds   bonded O-O pairs with a layer O
  n_detached   layer O/H/C/N groups bonded to nothing else (H2O, H2O2, ...)
  collapsed    any crossing, or any O-O bond, or any detached group
of the structure given by --step: "used" (default; the surface 03a / 03b
use: 02c loaded_md if adopted, else 02b loaded), "02b" or "02c".

Output: printed table and structure/<substrate>/layer_flags.csv (step
"used" only); the collapsed surfaces are the input of
tools/restrain_surfaces.py --flagged.
"""

import argparse
import os
import sys

from ase.io import read

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "module"))
import layers  # noqa: E402
from common import (STRUCTURE_DIR, read_csv, read_json,  # noqa: E402
                    sidecar_path, step_dir, write_csv)

FIELDS = ["substrate", "surface", "cocatalyst", "structure", "restrained",
          "order_kept", "n_crossings", "n_oo_bonds", "n_detached",
          "detached", "collapsed"]


def flags_path(substrate):
    return os.path.join(STRUCTURE_DIR, substrate, "layer_flags.csv")


def substrate_flags(substrate, step="used"):
    init_dir = step_dir(substrate, "loaded_initial")
    mpath = os.path.join(init_dir, "manifest.csv")
    if not os.path.isfile(mpath):
        print(f"[skip] {substrate}: {mpath} not found")
        return []
    rows = []
    for m in read_csv(mpath):
        name = m["name"]
        if m["cocatalyst"] == "None":
            continue
        if step == "used":
            d = layers.used_surface_dir(substrate, name)
        else:
            d = os.path.join(step_dir(substrate, "loaded" if step == "02b"
                                      else "loaded_md"), name)
        fin = os.path.join(d, "final.traj")
        if not os.path.isfile(fin):
            continue
        sc = read_json(sidecar_path(init_dir, name))
        f = layers.integrity(read(fin), sc)
        rows.append({"substrate": substrate, "surface": name,
                     "cocatalyst": m["cocatalyst"],
                     "structure": os.path.relpath(fin, STRUCTURE_DIR)
                     .replace(os.sep, "/"),
                     "restrained": layers.is_restrained(substrate, name),
                     "order_kept": f["order_kept"],
                     "n_crossings": f["n_crossings"],
                     "n_oo_bonds": f["n_oo_bonds"],
                     "n_detached": f["n_detached"],
                     "detached": " ".join(f["detached"]),
                     "collapsed": f["collapsed"]})
    return rows


def main():
    p = argparse.ArgumentParser(description="Flag collapsed cocatalyst "
                                            "layers")
    p.add_argument("--substrates", nargs="+", required=True)
    p.add_argument("--step", choices=["used", "02b", "02c"], default="used")
    args = p.parse_args()
    for sub in args.substrates:
        rows = substrate_flags(sub, args.step)
        if not rows:
            continue
        print(f"\n=== {sub} ({args.step})")
        print(f"  {'cocatalyst':14s} {'cross':>5s} {'O-O':>4s} {'det':>4s}  "
              f"collapsed  restrained")
        for r in rows:
            cross = "-" if r["n_crossings"] is None else str(r["n_crossings"])
            print(f"  {r['cocatalyst']:14s} {cross:>5s} {r['n_oo_bonds']:4d} "
                  f"{r['n_detached']:4d}  {str(r['collapsed']):9s}  "
                  f"{r['restrained']}"
                  + (f"   ({r['detached']})" if r["detached"] else ""))
        bad = [r["cocatalyst"] for r in rows if r["collapsed"]]
        print(f"  collapsed: {len(bad)} / {len(rows)}"
              + (f": {', '.join(bad)}" if bad else ""))
        if args.step == "used":
            write_csv(flags_path(sub), rows, FIELDS)
            print(f"  -> {flags_path(sub)}")


if __name__ == "__main__":
    main()
