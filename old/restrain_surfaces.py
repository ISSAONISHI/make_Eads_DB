# -*- coding: utf-8 -*-
# つぶれた助触媒の層を、層の拘束（layer restraint）を付けて計算し直すために、結果のフォルダを退避して対象の表面を登録する道具
# 旧構成（module/, config/, 番号付きの旧スクリプト）向けのまま保管している。現在の eads/ では、import を直さないと動かない
"""
tools/restrain_surfaces.py -- recompute collapsed cocatalyst layers with
the layer restraint (added 2026-12-03, seminar feedback: stronger leash,
physical validity of the layer first). Reads / moves files only (any
environment with ASE); the recomputation is done afterwards by the normal
steps.

  python tools\\restrain_surfaces.py --substrate SrTiO3 --flagged --dry-run
  python tools\\restrain_surfaces.py --substrate SrTiO3 --flagged
  python tools\\restrain_surfaces.py --substrate SrTiO3 --surfaces FeOOH Cr2O3
  python tools\\restrain_surfaces.py --substrate SrTiO3 --restore FeOOH

What it does for every selected surface (--flagged: the collapsed ones of
module/layers.py integrity() on the surface 03a uses; --surfaces:
cocatalyst names or full surface names):
  1. moves its results to the *_unrestrained folders, kept for comparison:
       structure/<substrate>/loaded/<name>       -> loaded_unrestrained/
       structure/<substrate>/loaded_md/<name>    -> loaded_md_unrestrained/
       structure/<substrate>/ads_initial/<name>  -> ads_initial_unrestrained/
       structure/<substrate>/ads/<name>          -> ads_unrestrained/
  2. adds it to structure/<substrate>/layer_restraint.json (surfaces and the
     restraint settings), read by 02b.
Then (uma_env):
  python run_all.py --substrates <substrate>
recomputes the moved surfaces from the 02a structure with the restraint
(02b, 02c, 03a --changed-only, 03b --stale-only, the loops) and rebuilds
the database; the other surfaces are skipped as finished. Surfaces already
computed with the restraint are left alone.

--restore <surfaces>: the reverse: moves the current (restrained) folders
to *_restrained/, the *_unrestrained folders back, and removes the
surfaces from layer_restraint.json.

Settings (module/layers.py defaults): --bond-tol 0.20 (cation-O / O-H
bond windows d0 +- 20 %), --oo-min 2.2 A, --oo-cutoff 5.0 A, --gap 0.5 A
(part order), --k 20 eV/A^2. One setting per substrate: changing it for a
substrate that already has restrained surfaces needs --force.
"""

import argparse
import os
import shutil
import sys

from ase.io import read

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "module"))
import layers  # noqa: E402
from common import (STEP_DIRS, read_csv, read_json,  # noqa: E402
                    sidecar_path, step_dir, substrate_dir)

MOVED_STEPS = ("loaded", "loaded_md", "ads_initial", "ads")


def backup_dir(substrate, step, kind="unrestrained"):
    return os.path.join(substrate_dir(substrate),
                        f"{STEP_DIRS[step]}_{kind}")


def surface_names(substrate):
    mpath = os.path.join(step_dir(substrate, "loaded_initial"),
                         "manifest.csv")
    if not os.path.isfile(mpath):
        sys.exit(f"{mpath} not found (run 02a)")
    return {r["cocatalyst"]: r["name"] for r in read_csv(mpath)}


def resolve(substrate, wanted):
    names = surface_names(substrate)
    out = []
    for w in wanted:
        if w in names:
            out.append(names[w])
        elif w in names.values():
            out.append(w)
        else:
            sys.exit(f"unknown surface {w!r} of {substrate}; cocatalysts: "
                     f"{sorted(names)}")
    return out


def flagged(substrate):
    init_dir = step_dir(substrate, "loaded_initial")
    out = []
    for coc, name in surface_names(substrate).items():
        if coc == "None":
            continue
        fin = os.path.join(layers.used_surface_dir(substrate, name),
                           "final.traj")
        if not os.path.isfile(fin):
            continue
        f = layers.integrity(read(fin),
                             read_json(sidecar_path(init_dir, name)))
        if f["collapsed"]:
            out.append(name)
            print(f"  [collapsed] {name}: crossings {f['n_crossings']}, "
                  f"O-O bonds {f['n_oo_bonds']}, detached {f['n_detached']}"
                  + (f" ({' '.join(f['detached'])})" if f["detached"] else ""))
    return out


def main():
    p = argparse.ArgumentParser(description="Recompute collapsed layers "
                                            "with the layer restraint")
    p.add_argument("--substrate", required=True)
    sel = p.add_mutually_exclusive_group(required=True)
    sel.add_argument("--flagged", action="store_true",
                     help="the collapsed surfaces (tools/flag_layers.py)")
    sel.add_argument("--surfaces", nargs="+")
    sel.add_argument("--restore", nargs="+", metavar="SURFACE")
    p.add_argument("--bond-tol", type=float, default=layers.DEFAULT_BOND_TOL)
    p.add_argument("--oo-min", type=float, default=layers.DEFAULT_OO_MIN_ANG)
    p.add_argument("--oo-cutoff", type=float,
                   default=layers.DEFAULT_OO_CUTOFF_ANG)
    p.add_argument("--gap", type=float, default=layers.DEFAULT_ORDER_GAP_ANG)
    p.add_argument("--k", type=float, default=layers.DEFAULT_K)
    p.add_argument("--dry-run", action="store_true",
                   help="only list what would be moved")
    p.add_argument("--force", action="store_true",
                   help="allow changing the settings of the substrate")
    args = p.parse_args()
    sub = args.substrate
    marker = layers.read_marker(sub) or {"substrate": sub, "surfaces": [],
                                         "settings": None}

    if args.restore:
        names = resolve(sub, args.restore)
        for name in names:
            for step in MOVED_STEPS:
                src = os.path.join(backup_dir(sub, step), name)
                dst = os.path.join(step_dir(sub, step), name)
                keep = os.path.join(backup_dir(sub, step, "restrained"), name)
                if not os.path.isdir(src):
                    continue
                if os.path.exists(dst):
                    if os.path.exists(keep):
                        sys.exit(f"{keep} exists; remove or rename it first")
                    print(f"  {os.path.relpath(dst, substrate_dir(sub))} -> "
                          f"{os.path.relpath(keep, substrate_dir(sub))}")
                    if not args.dry_run:
                        os.makedirs(os.path.dirname(keep), exist_ok=True)
                        shutil.move(dst, keep)
                print(f"  {os.path.relpath(src, substrate_dir(sub))} -> "
                      f"{os.path.relpath(dst, substrate_dir(sub))}")
                if not args.dry_run:
                    shutil.move(src, dst)
            if name in marker["surfaces"] and not args.dry_run:
                marker["surfaces"].remove(name)
        if not args.dry_run:
            layers.write_marker(sub, marker)
        return

    settings = {"tol": args.bond_tol, "oo_min": args.oo_min,
                "oo_cutoff": args.oo_cutoff, "gap": args.gap, "k": args.k}
    if marker.get("settings") and marker["settings"] != settings and \
            marker["surfaces"] and not args.force:
        sys.exit(f"{layers.marker_path(sub)} has other settings "
                 f"{marker['settings']}; use --force to change them (the "
                 f"surfaces already restrained keep theirs)")
    names = flagged(sub) if args.flagged else resolve(sub, args.surfaces)
    todo = []
    for name in names:
        if layers.is_restrained(sub, name):
            print(f"  [skip] {name}: already computed with the layer "
                  f"restraint")
            continue
        for step in MOVED_STEPS:
            dst = os.path.join(backup_dir(sub, step), name)
            if os.path.exists(dst):
                sys.exit(f"{dst} exists (a previous backup); remove or "
                         f"rename it first")
        todo.append(name)
    if not todo:
        print("nothing to do")
        return
    print(f"{'[dry run] ' if args.dry_run else ''}{sub}: {len(todo)} "
          f"surface(s) to recompute with the layer restraint {settings}")
    for name in todo:
        for step in MOVED_STEPS:
            src = os.path.join(step_dir(sub, step), name)
            if not os.path.isdir(src):
                continue
            dst = os.path.join(backup_dir(sub, step), name)
            print(f"  {os.path.relpath(src, substrate_dir(sub))} -> "
                  f"{os.path.relpath(dst, substrate_dir(sub))}")
            if not args.dry_run:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(src, dst)
    if args.dry_run:
        return
    marker["settings"] = settings
    marker["surfaces"] = sorted(set(marker["surfaces"]) | set(todo))
    layers.write_marker(sub, marker)
    print(f"-> {layers.marker_path(sub)}\nNext (uma_env): python run_all.py "
          f"--substrates {sub}")


if __name__ == "__main__":
    main()
