# -*- coding: utf-8 -*-
# 緩和（旧 02b または 01b）で大きく動いた原子と、孤立した原子を表面ごとに表示する道具
# 旧構成（module/）向けのまま保管している。現在の eads/ では、import を直さないと動かない
"""
tools/check_moves.py -- which atoms moved most during 02b (or 01b)?
(previous tools/check_moves.py, new folder layout)

  python tools\\check_moves.py --substrate NaTaO3            (02b)
  python tools\\check_moves.py --substrate NaTaO3 --step 01b
  python tools\\check_moves.py --substrate NaTaO3 --top 5

For every relaxed structure: the --top free atoms with the largest |dz|
(element, index, layer or substrate, signed dz, final z relative to the
topmost substrate atom), atoms whose nearest neighbour is farther than
--isolated A after the relaxation, and the status. Reads files only (any
environment with ASE).
"""

import argparse
import os
import sys

import numpy as np
from ase.io import read

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "module"))
from common import read_csv, read_json, sidecar_path, step_dir  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--substrate", required=True)
    p.add_argument("--step", choices=["02b", "01b"], default="02b")
    p.add_argument("--top", type=int, default=3,
                   help="atoms with the largest |dz| per structure")
    p.add_argument("--isolated", type=float, default=3.0,
                   help="flag atoms with no neighbour within this distance")
    args = p.parse_args()
    init_dir, out_dir = ((step_dir(args.substrate, "loaded_initial"),
                          step_dir(args.substrate, "loaded"))
                         if args.step == "02b" else
                         (step_dir(args.substrate, "slab_initial"),
                          step_dir(args.substrate, "slab")))
    for row in read_csv(os.path.join(init_dir, "manifest.csv")):
        name = row["name"]
        fin_path = os.path.join(out_dir, name, "final.traj")
        if not os.path.isfile(fin_path):
            continue
        sc = read_json(sidecar_path(init_dir, name))
        a0 = read(os.path.join(init_dir, f"{name}.traj"))
        a1 = read(fin_path)
        status = read_json(os.path.join(out_dir, name, "status.json"))
        layer = set(sc.get("layer_indices", []))
        n_sub = sc.get("n_slab", len(a1))
        free = np.ones(len(a1), dtype=bool)
        free[sc["fixed_indices"]] = False
        dz = a1.positions[:, 2] - a0.positions[:, 2]
        z_top = a1.positions[:n_sub, 2].max()
        order = [i for i in np.argsort(-np.abs(dz)) if free[i]][:args.top]
        sym = a1.get_chemical_symbols()
        moves = ", ".join(
            f"{sym[i]}{i}({'layer' if i in layer else 'sub'}) "
            f"dz={dz[i]:+.2f} z-ztop={a1.positions[i, 2] - z_top:+.2f}"
            for i in order)
        d = a1.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        iso = [f"{sym[i]}{i}({d[i].min():.2f})"
               for i in range(len(a1)) if d[i].min() > args.isolated]
        print(f"{name:32s} {status.get('status', '?'):11s} {moves}"
              + (f" | isolated: {' '.join(iso)}" if iso else ""))


if __name__ == "__main__":
    main()
