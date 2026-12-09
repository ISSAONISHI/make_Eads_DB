# -*- coding: utf-8 -*-
"""
tools/check_layers.py -- what happened to the cocatalyst layer in 02b (or
02c)? Heights and bonds of the layer atoms, initial (02a) vs final.

  python tools\\check_layers.py --substrate NaTaO3
  python tools\\check_layers.py --substrate NaTaO3 --cocatalysts NiO RuO2
  python tools\\check_layers.py --substrate NaTaO3 --step 02c

For every structure (reads files only; any environment with ASE):
  - heights above the topmost substrate atom of each layer element (for
    the Cr-modified layers, of each part: lower / middle / upper), mean and
    range, in the 02a structure and in the final one; for the layered
    parts, whether their order along z is kept (max of a part below min
    of the next);
  - layer O: number of bonds to layer cations and to substrate cations
    (bond: distance below 1.2 x the sum of the covalent radii, as the 03b
    reaction check), and how many O lie below the mean layer-cation
    height;
  - layer cations: coordination by O (layer + substrate) initial / final,
    and how many are bonded to a substrate O, all together and per element
    (added 2026-12-01);
  - detached fragments (added 2026-12-01): groups of layer atoms connected
    by bonds that hold no cation and no substrate atom (e.g. H2O, OH, H2,
    O2 formed in the layer), with their formula, height and the shortest
    distance to any atom outside the group;
  - layer O bonded to no cation (added 2026-12-01): height and every atom
    it is bonded to (e.g. H of an OH / H2O, or another O: an O-O bond).
"""

import argparse
import os
import sys
from collections import Counter

import numpy as np
from ase.data import covalent_radii
from ase.io import read

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "module"))
from common import read_csv, read_json, sidecar_path, step_dir  # noqa: E402

BOND_SCALE = 1.2


def bond_matrix(atoms):
    d = atoms.get_all_distances(mic=True)
    r = covalent_radii[atoms.numbers]
    b = d < BOND_SCALE * (r[:, None] + r[None, :])
    np.fill_diagonal(b, False)
    return b


def parts_of(sc):
    ns = sc["n_slab"]
    layer = sc.get("layer") or {}
    if "n_lower" in layer:
        out, i0 = {}, ns
        for k in ("lower", "middle", "upper"):
            n = layer.get(f"n_{k}")
            if n:
                out[k] = list(range(i0, i0 + n))
                i0 += n
        return out
    return {"layer": sc["layer_indices"]}


def heights(atoms, sc, parts):
    ns = sc["n_slab"]
    sym = atoms.get_chemical_symbols()
    zt = atoms.positions[:ns, 2].max()
    txt = []
    for k, idx in parts.items():
        for e in sorted({sym[i] for i in idx}):
            z = np.array([atoms.positions[i, 2] - zt for i in idx
                          if sym[i] == e])
            txt.append(f"{k}:{e}{len(z)} {z.mean():+.2f} "
                       f"[{z.min():+.2f},{z.max():+.2f}]")
    return " | ".join(txt)


def order_kept(atoms, parts):
    keys = [k for k in ("lower", "middle", "upper") if k in parts]
    if len(keys) < 2:
        return None
    z = atoms.positions[:, 2]
    return all(z[parts[a]].max() < z[parts[b]].min()
               for a, b in zip(keys, keys[1:]))


def cation_o_cn(atoms, bonds, cations):
    sym = atoms.get_chemical_symbols()
    return Counter(int(sum(1 for j in np.where(bonds[i])[0]
                           if sym[j] == "O")) for i in cations)


def detached_fragments(atoms, bonds, ns, layer):
    """Connected groups (bond graph) of layer atoms that contain no cation
    and are not bonded to a cation or a substrate atom."""
    sym = atoms.get_chemical_symbols()
    light = {"O", "H", "C", "N"}
    cand = [i for i in layer if sym[i] in light]
    cand_set = set(cand)
    seen, frags = set(), []
    for i in cand:
        if i in seen:
            continue
        group, stack, attached = [], [i], False
        seen.add(i)
        while stack:
            k = stack.pop()
            group.append(k)
            for j in np.where(bonds[k])[0]:
                j = int(j)
                if j in cand_set:
                    if j not in seen:
                        seen.add(j)
                        stack.append(j)
                else:
                    attached = True
        if not attached:
            frags.append(sorted(group))
    if not frags:
        return []
    d = atoms.get_all_distances(mic=True)
    zt = atoms.positions[:ns, 2].max()
    out = []
    for g in frags:
        rest = [k for k in range(len(atoms)) if k not in g]
        dmin = float(d[np.ix_(g, rest)].min())
        far = rest[int(np.argmin(d[np.ix_(g, rest)].min(axis=0)))]
        formula = "".join(f"{e}{n if n > 1 else ''}" for e, n in
                          sorted(Counter(sym[k] for k in g).items()))
        z = atoms.positions[g, 2] - zt
        out.append(f"{formula} (atoms {g}) height {z.mean():+.2f}, "
                   f"nearest outside atom {sym[far]}{far} at {dmin:.2f} A")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--substrate", required=True)
    p.add_argument("--step", choices=["02b", "02c"], default="02b")
    p.add_argument("--cocatalysts", nargs="+", default=None)
    args = p.parse_args()
    init_dir = step_dir(args.substrate, "loaded_initial")
    out_dir = step_dir(args.substrate,
                       "loaded" if args.step == "02b" else "loaded_md")
    for row in read_csv(os.path.join(init_dir, "manifest.csv")):
        name = row["name"]
        if args.cocatalysts and row["cocatalyst"] not in args.cocatalysts:
            continue
        fin = os.path.join(out_dir, name, "final.traj")
        if not os.path.isfile(fin) or row["cocatalyst"] == "None":
            continue
        sc = read_json(sidecar_path(init_dir, name))
        a0 = read(os.path.join(init_dir, f"{name}.traj"))
        a1 = read(fin)
        ns = sc["n_slab"]
        sym = a1.get_chemical_symbols()
        layer = sc["layer_indices"]
        parts = parts_of(sc)
        print(f"\n=== {name} ({a1[ns:].get_chemical_formula()})")
        print(f"  02a  : {heights(a0, sc, parts)}")
        print(f"  final: {heights(a1, sc, parts)}")
        kept = order_kept(a1, parts)
        if kept is not None:
            print(f"  order of the parts along z kept: {kept}")
        b0, b1 = bond_matrix(a0), bond_matrix(a1)
        cat = [i for i in layer if sym[i] not in ("O", "H")]
        sub_cat = [i for i in range(ns) if sym[i] not in ("O", "H")]
        sub_o = [i for i in range(ns) if sym[i] == "O"]
        o_layer = [i for i in layer if sym[i] == "O"]
        if o_layer:
            zt = a1.positions[:ns, 2].max()
            zc = np.mean(a1.positions[cat, 2]) - zt if cat else np.nan
            below = sum(a1.positions[i, 2] - zt < zc for i in o_layer)
            kinds = Counter((int(b1[i, cat].sum()), int(b1[i, sub_cat].sum()))
                            for i in o_layer)
            print(f"  layer O ({len(o_layer)}): below the mean layer-cation "
                  f"height {below}; (bonds to layer cations, to substrate "
                  f"cations): {dict(sorted(kinds.items()))}")
        if cat:
            print(f"  layer cations ({len(cat)}): O coordination 02a "
                  f"{dict(sorted(cation_o_cn(a0, b0, cat).items()))} -> "
                  f"final {dict(sorted(cation_o_cn(a1, b1, cat).items()))}; "
                  f"bonded to a substrate O: "
                  f"{sum(bool(b1[i, sub_o].any()) for i in cat)}")
            for e in sorted({sym[i] for i in cat}):
                idx = [i for i in cat if sym[i] == e]
                print(f"    {e} ({len(idx)}): O coordination 02a "
                      f"{dict(sorted(cation_o_cn(a0, b0, idx).items()))} -> "
                      f"final "
                      f"{dict(sorted(cation_o_cn(a1, b1, idx).items()))}; "
                      f"bonded to a substrate O: "
                      f"{sum(bool(b1[i, sub_o].any()) for i in idx)}")
        if o_layer:
            d1 = a1.get_all_distances(mic=True)
            zt1 = a1.positions[:ns, 2].max()
            free_o = [i for i in o_layer
                      if not b1[i, cat].any() and not b1[i, sub_cat].any()]
            for i in free_o:
                nb = ", ".join(
                    f"{sym[j]}{j}{'(substrate)' if j < ns else ''} "
                    f"{d1[i, j]:.2f} A" for j in np.where(b1[i])[0])
                print(f"    O{i} bonded to no cation: height "
                      f"{a1.positions[i, 2] - zt1:+.2f}, bonded to "
                      f"{nb or 'nothing'}")
        frags = detached_fragments(a1, b1, ns, layer)
        print(f"  detached fragments (no bond to a cation or the "
              f"substrate): {len(frags)}")
        for f in frags:
            print(f"    {f}")


if __name__ == "__main__":
    main()
