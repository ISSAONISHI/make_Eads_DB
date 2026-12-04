# -*- coding: utf-8 -*-
"""
layers.py -- the cocatalyst layer of a loaded slab (02a sidecar): integrity
checks and the layer restraint (added 2026-12-03 after the seminar
feedback of 2026-12-03: keep the layer structure, physical validity first).

Integrity (integrity(), used by tools/flag_layers.py, 04 and
tools/restrain_surfaces.py; same bond criterion as tools/check_layers.py
and the 03b reaction check: distance below BOND_SCALE (1.2) x the sum of
the covalent radii):
  order_kept   layered Cr-modified layers (lower / middle / upper parts):
               max z of each part below min z of the next (None for a
               single layer); strict, informative only (a metal layer
               resting on the top O of a Cr2O3 layer already fails it)
  n_crossings  layered layers: atoms of a part below the mean height of the
               part underneath, plus atoms of a part above the mean height
               of the part above (None for a single layer); the order test
               used for "collapsed", the same reference as the part-order
               restraint
  n_oo_bonds   bonded O-O pairs with at least one layer O (peroxide-like
               O-O, about 1.3-1.5 A, seen in FeOOH / CoOx)
  n_detached   groups of layer O / H / C / N atoms bonded to no cation and
               no substrate atom (e.g. H2O, H2O2 left on the surface)
  collapsed    n_crossings > 0, or n_oo_bonds > 0, or n_detached > 0

Layer restraint (restraint_spec(), applied by 02b to the surfaces listed in
structure/<substrate>/layer_restraint.json, recorded in the 02b status.json
and from there in 02c / 03b, adsorbates.LayerRestraint):
  bond leash   every layer pair bonded in the 02a structure that is an
               O - non-O pair (cation-O, O-H): distance window
               [d0 (1 - tol), d0 (1 + tol)], tol 0.20
  O-O leash    every pair of layer O closer than 5.0 A and not bonded in the
               02a structure: window [2.2 A, inf) (no O-O bond can form)
  part order   layered Cr-modified layers: every atom of a part stays at
               least `gap` (0.5 A) above the mean height of the part below
               and `gap` below the mean height of the part above
  k 20 eV/A^2 for all (the junction leash / substrate tether value). Like
  every leash, the force acts only outside the window and the energy term
  is excluded from the recorded energies (adsorbates.model_energy).
"""

import os
from collections import Counter

import numpy as np
from ase.data import covalent_radii

from common import STRUCTURE_DIR, read_json, step_dir, write_json

BOND_SCALE = 1.2
LIGHT = {"O", "H", "C", "N"}
PART_ORDER = ("lower", "middle", "upper")

DEFAULT_BOND_TOL = 0.20
DEFAULT_OO_MIN_ANG = 2.2
DEFAULT_OO_CUTOFF_ANG = 5.0
DEFAULT_ORDER_GAP_ANG = 0.5
DEFAULT_K = 20.0
OO_HIGH_ANG = 1.0e3     # "no upper limit" of the O-O window


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------

def bond_matrix(atoms):
    d = atoms.get_all_distances(mic=True)
    r = covalent_radii[atoms.numbers]
    b = d < BOND_SCALE * (r[:, None] + r[None, :])
    np.fill_diagonal(b, False)
    return b


def parts_of(sc):
    """{part: indices} of the layer: lower / middle / upper for the layered
    Cr-modified layers (02a layer n_lower, n_middle, n_upper), else
    {"layer": layer_indices}."""
    ns = sc["n_slab"]
    layer = sc.get("layer") or {}
    if "n_lower" in layer:
        out, i0 = {}, ns
        for k in PART_ORDER:
            n = layer.get(f"n_{k}")
            if n:
                out[k] = list(range(i0, i0 + n))
                i0 += n
        return out
    return {"layer": list(sc["layer_indices"])}


def order_kept(atoms, parts):
    keys = [k for k in PART_ORDER if k in parts]
    if len(keys) < 2:
        return None
    z = atoms.positions[:, 2]
    return bool(all(z[parts[a]].max() < z[parts[b]].min()
                    for a, b in zip(keys, keys[1:])))


def order_crossings(atoms, parts):
    """Atoms crossing the mean height of the neighbouring part (see the
    module docstring); None for a single layer."""
    keys = [k for k in PART_ORDER if k in parts]
    if len(keys) < 2:
        return None
    z = atoms.positions[:, 2]
    n = 0
    for a, b in zip(keys, keys[1:]):
        za, zb = z[parts[a]], z[parts[b]]
        n += int((zb < za.mean()).sum()) + int((za > zb.mean()).sum())
    return n


def detached_groups(atoms, bonds, layer):
    """Connected groups of layer O / H / C / N atoms bonded to no other
    atom (cation, substrate atom)."""
    sym = atoms.get_chemical_symbols()
    cand = [i for i in layer if sym[i] in LIGHT]
    cand_set = set(cand)
    seen, groups = set(), []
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
            groups.append(sorted(group))
    return groups


def oo_bonds(atoms, bonds, layer):
    """Bonded O-O pairs (i < j) with at least one layer O."""
    sym = atoms.get_chemical_symbols()
    layer = set(layer)
    o_all = [i for i in range(len(atoms)) if sym[i] == "O"]
    out = []
    for a, i in enumerate(o_all):
        for j in o_all[a + 1:]:
            if bonds[i, j] and (i in layer or j in layer):
                out.append((i, j))
    return out


def formula(atoms, idx):
    sym = atoms.get_chemical_symbols()
    return "".join(f"{e}{n if n > 1 else ''}"
                   for e, n in sorted(Counter(sym[k] for k in idx).items()))


def integrity(atoms, sc):
    """Integrity of the layer of `atoms` (layout of the 02a sidecar `sc`)."""
    bonds = bond_matrix(atoms)
    layer = list(sc["layer_indices"])
    parts = parts_of(sc)
    kept = order_kept(atoms, parts)
    cross = order_crossings(atoms, parts)
    oo = oo_bonds(atoms, bonds, layer)
    det = detached_groups(atoms, bonds, layer)
    return {"order_kept": kept, "n_crossings": cross,
            "n_oo_bonds": len(oo), "n_detached": len(det),
            "detached": [formula(atoms, g) for g in det],
            "collapsed": bool(cross or oo or det)}


# --------------------------------------------------------------------------
# layer restraint
# --------------------------------------------------------------------------

def restraint_spec(atoms, sc, tol=DEFAULT_BOND_TOL, oo_min=DEFAULT_OO_MIN_ANG,
                   oo_cutoff=DEFAULT_OO_CUTOFF_ANG,
                   gap=DEFAULT_ORDER_GAP_ANG, k=DEFAULT_K):
    """JSON-ready layer restraint of the 02a structure `atoms` (see the
    module docstring); the input of adsorbates.LayerRestraint."""
    sym = atoms.get_chemical_symbols()
    layer = sorted(int(i) for i in sc["layer_indices"])
    bonds = bond_matrix(atoms)
    d = atoms.get_all_distances(mic=True)
    bond_pairs, oo_pairs = [], []
    for a, i in enumerate(layer):
        for j in layer[a + 1:]:
            oi, oj = sym[i] == "O", sym[j] == "O"
            if bonds[i, j] and oi != oj:
                d0 = float(d[i, j])
                bond_pairs.append([i, j, d0 * (1.0 - tol), d0 * (1.0 + tol)])
            elif oi and oj and not bonds[i, j] and d[i, j] < oo_cutoff:
                lo = min(float(oo_min), 0.9 * float(d[i, j]))
                oo_pairs.append([i, j, lo, OO_HIGH_ANG])
    parts = parts_of(sc)
    groups = [parts[p] for p in PART_ORDER if p in parts]
    if len(groups) < 2:
        groups = []
    return {"bond_pairs": bond_pairs, "oo_pairs": oo_pairs,
            "groups": groups, "gap": float(gap), "k": float(k),
            "settings": {"bond_tol": tol, "oo_min_ang": oo_min,
                         "oo_cutoff_ang": oo_cutoff, "order_gap_ang": gap,
                         "k": k, "reference": "02a structure"}}


def used_surface_dir(substrate, name):
    """The surface 03a / 03b use (as 03a surface_dir): 02c loaded_md/<name>
    if its status is converged and adopted, else 02b loaded/<name>."""
    md = os.path.join(step_dir(substrate, "loaded_md"), name)
    st = os.path.join(md, "status.json")
    if os.path.isfile(st):
        s = read_json(st)
        if s.get("status") == "converged" and s.get("adopt", True):
            return md
    return os.path.join(step_dir(substrate, "loaded"), name)


def is_restrained(substrate, name):
    """True if the 02b result of <name> was computed with the layer
    restraint."""
    st = os.path.join(step_dir(substrate, "loaded"), name, "status.json")
    return bool(os.path.isfile(st) and read_json(st).get("layer_restraint"))


# --------------------------------------------------------------------------
# list of restrained surfaces (written by tools/restrain_surfaces.py, read
# by 02b)
# --------------------------------------------------------------------------

def marker_path(substrate):
    return os.path.join(STRUCTURE_DIR, substrate, "layer_restraint.json")


def read_marker(substrate):
    path = marker_path(substrate)
    return read_json(path) if os.path.isfile(path) else None


def write_marker(substrate, data):
    write_json(marker_path(substrate), data)
