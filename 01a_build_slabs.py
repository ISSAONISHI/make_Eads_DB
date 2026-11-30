# -*- coding: utf-8 -*-
"""
01a_build_slabs.py -- cut the undoped slab of each substrate (one facet,
one termination) from the relaxed bulk of 00b. ASE only (seconds).

  python 01a_build_slabs.py --substrates NaTaO3 --bulk-task oc22
  python 01a_build_slabs.py --all

--bulk-task: which 00b bulk (structure/<substrate>/bulk/
<substrate>_bulk_<task>.cif) is used; default config BULK_TASK (oc22,
open question 9 decided).

Construction (config/substrates.py "slab"; the previous 01a generalized)
-----------------------------------------------------------------------
  1. The bulk cell must be orthogonal. normal_axis selects the conventional
     axis along the surface normal ("longest": the longest axis, e.g. the
     ~2 a_pc axis of a Pnma perovskite, whose (001)_pc planes are normal
     to it, as the previous 01a; "shortest"; or 0 / 1 / 2). A cyclic axis
     permutation (a proper rotation) puts it on z; the two other axes, in
     cyclic order, are repeated inplane_repeat times.
     Termination "auto" (config): the top / bottom plane types come from
     01c (slab_initial/termination.json); the substrate is skipped until
     01c has decided.
  2. Atoms are assigned to ideal planes: spacing = period /
     planes_per_period along the normal, anchored on the lowest atom of
     anchor_element; every atom must lie within plane_tol_frac of a plane.
     Each plane's composition must match one of layer_types (element
     ratio).
  3. The lowest block of n_layers planes that starts with the `bottom`
     type (away from the periodic boundary of the repeated cell) is cut;
     its top plane must be the `top` type (the termination) and the slab
     must have the bulk composition (stoichiometric).
  4. The slab is centred along z with vacuum_total_ang of vacuum in total
     (half per side), pbc (True, True, False); the bottom n_fixed_layers
     planes are fixed (FixAtoms). Atoms are sorted by plane (bottom first),
     element, x, y.
  slab mode "miller" (facets whose normal is not a cell axis, e.g. anatase
  (101)): ase.build.surface(bulk, miller) gives the stacking (its in-plane
  cell must be rectangular), repeated inplane_repeat times in plane; the
  atoms are grouped into units along z, a new unit starting wherever two
  consecutive atoms (sorted by height) are more than unit_gap_ang apart;
  each unit's composition must match layer_types, and the lowest interior
  block of n_layers units from `bottom` to `top` is kept (steps 3 and 4
  then as above, "planes" being these units).

Output (structure/<substrate>/slab_initial/)
--------------------------------------------
  <substrate>_f<facet>.traj (input of 01b; pbc, FixAtoms), .cif, .json
  (sidecar: planes, termination, fixed atoms, bulk file and hash, config),
  manifest.csv. An existing slab is not replaced without --overwrite.
"""

import argparse
import hashlib
import math
import os
import sys
from fractions import Fraction

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.formula import Formula
from ase.io import read, write

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import substrates as cfg  # noqa: E402
from common import (read_csv, sidecar_path, step_dir,  # noqa: E402
                    write_csv, write_json)

ANGLE_TOL_DEG = 0.1
MANIFEST_FIELDS = ["name", "substrate", "facet", "termination", "bulk_task",
                   "n_atoms", "formula", "cell_a_ang", "cell_b_ang",
                   "thickness_ang"]


def slab_name(substrate, facet):
    return f"{substrate}_f{facet}"


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def load_bulk(path):
    bulk = read(path)
    angles = bulk.cell.angles()
    if np.max(np.abs(angles - 90.0)) > ANGLE_TOL_DEG:
        raise ValueError(f"bulk cell is not orthogonal: angles={angles}")
    return Atoms(bulk.get_chemical_symbols(),
                 scaled_positions=bulk.get_scaled_positions(),
                 cell=np.diag(bulk.cell.lengths()), pbc=True)


def ratio(counts):
    """Element ratio normalised by the smallest count (exact fractions)."""
    m = min(counts.values())
    return {e: Fraction(n, m) for e, n in counts.items()}


def layer_type(symbols, layer_types):
    counts = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    if not counts:
        return None
    r = ratio(counts)
    for name, comp in layer_types.items():
        if set(comp) == set(r) and ratio(comp) == r:
            return name
    return None


def orient(bulk, normal_axis, inplane_repeat, n_periods):
    """Cyclic axis permutation (proper rotation) putting `normal_axis` on z;
    the in-plane axes (in cyclic order) repeated inplane_repeat, the normal
    n_periods."""
    perm = [(normal_axis + 1) % 3, (normal_axis + 2) % 3, normal_axis]
    lengths = bulk.cell.lengths()[perm]
    frac = bulk.get_scaled_positions()[:, perm]
    oriented = Atoms(bulk.get_chemical_symbols(), scaled_positions=frac,
                     cell=np.diag(lengths), pbc=True)
    reps = (int(inplane_repeat[0]), int(inplane_repeat[1]), int(n_periods))
    return oriented.repeat(reps), perm


def build_slab_miller(bulk, sconf):
    """Slab mode "miller" (see the module docstring). Returns the block of
    units and its unit indices / types, as build_slab before finishing."""
    from ase.build import surface
    n_layers = int(sconf["n_layers"])
    s = surface(bulk, tuple(sconf["miller"]), n_layers + 4, vacuum=10.0)
    cell = np.array(s.cell)
    if abs(cell[0] @ cell[1]) > 1e-6 * np.linalg.norm(cell[0]) * \
            np.linalg.norm(cell[1]) or np.abs(cell[2, :2]).max() > 1e-6:
        raise ValueError(f"surface {sconf['miller']}: cell is not "
                         f"rectangular / c not normal: {cell}")
    s = s.repeat((int(sconf["inplane_repeat"][0]),
                  int(sconf["inplane_repeat"][1]), 1))
    z = s.positions[:, 2]
    order = np.argsort(z, kind="stable")
    unit = np.zeros(len(s), dtype=int)
    u = 0
    for a, b in zip(order[:-1], order[1:]):
        unit[a] = u
        if z[b] - z[a] > float(sconf["unit_gap_ang"]):
            u += 1
    unit[order[-1]] = u
    n_units = u + 1
    symbols = s.get_chemical_symbols()
    types = {}
    for kk in range(n_units):
        members = [symbols[i] for i in range(len(s)) if unit[i] == kk]
        types[kk] = layer_type(members, sconf["layer_types"])
    top, bottom = sconf["top"], sconf["bottom"]
    k0 = next((kk for kk in range(1, n_units - n_layers)
               if all(types[kk + j] is not None for j in range(n_layers))
               and types[kk] == bottom
               and types[kk + n_layers - 1] == top), None)
    if k0 is None:
        raise RuntimeError(f"no block of {n_layers} complete units from "
                           f"{bottom} to {top}; unit types {types}")
    keep = [i for i in range(len(s)) if k0 <= unit[i] < k0 + n_layers]
    slab = s[keep]
    layer_index = [int(unit[i] - k0) for i in keep]
    layer_types = [types[k0 + j] for j in range(n_layers)]
    return slab, layer_index, layer_types, {
        "miller": list(sconf["miller"]),
        "unit_gap_ang": float(sconf["unit_gap_ang"])}


def build_slab(bulk, sconf):
    if sconf.get("mode") == "miller":
        slab, layer_index, layer_types, extra = build_slab_miller(bulk, sconf)
        return finish_slab(bulk, slab, layer_index, layer_types, sconf,
                           extra)
    lengths = bulk.cell.lengths()
    na = sconf["normal_axis"]
    normal = (int(np.argmax(lengths)) if na == "longest" else
              int(np.argmin(lengths)) if na == "shortest" else int(na))
    n_layers = int(sconf["n_layers"])
    ppp = int(sconf["planes_per_period"])
    period = lengths[normal]
    n_periods = math.ceil(n_layers / ppp) + 2
    big, perm = orient(bulk, normal, sconf["inplane_repeat"], n_periods)

    spacing = period / ppp
    n_planes = ppp * n_periods
    z = big.positions[:, 2]
    symbols = big.get_chemical_symbols()
    anchor = sconf["anchor_element"]
    z0 = np.min(z[[i for i, s in enumerate(symbols) if s == anchor]])
    k_raw = (z - z0) / spacing
    k = np.rint(k_raw).astype(int)
    resid = np.abs(k_raw - k)
    if resid.max() > sconf["plane_tol_frac"]:
        raise ValueError(f"an atom is {resid.max():.2f} plane spacings away "
                         f"from the nearest ideal plane; plane assignment "
                         f"is ambiguous")
    k = np.mod(k, n_planes)
    types = {}
    for kk in range(n_planes):
        members = [symbols[i] for i in range(len(big)) if k[i] == kk]
        t = layer_type(members, sconf["layer_types"])
        if t is None:
            raise ValueError(f"plane {kk} has unexpected composition "
                             f"{sorted(members)}")
        types[kk] = t
    top, bottom = sconf["top"], sconf["bottom"]
    k0 = next((kk for kk in range(1, n_planes - n_layers)
               if types[kk] == bottom
               and types[kk + n_layers - 1] == top), None)
    if k0 is None:
        raise RuntimeError(f"no block of {n_layers} planes from {bottom} "
                           f"(bottom) to {top} (top)")
    keep = [i for i in range(len(big)) if k0 <= k[i] < k0 + n_layers]
    slab = big[keep]
    layer_index = [int(k[i] - k0) for i in keep]
    layer_types = [types[k0 + j] for j in range(n_layers)]
    return finish_slab(bulk, slab, layer_index, layer_types, sconf,
                       {"normal_bulk_axis": normal,
                        "axis_permutation": [int(p) for p in perm]})


def finish_slab(bulk, slab, layer_index, layer_types, sconf, extra):
    """Stoichiometry check, sorting, vacuum, FixAtoms (steps 3-4)."""
    n_layers = int(sconf["n_layers"])
    bulk_ratio = ratio(Formula(bulk.get_chemical_formula()).count())
    slab_ratio = ratio(Formula(slab.get_chemical_formula()).count())
    if slab_ratio != bulk_ratio and not sconf.get("allow_nonstoichiometric"):
        raise RuntimeError(f"slab {slab.get_chemical_formula()} is not "
                           f"stoichiometric")

    sym = slab.get_chemical_symbols()
    order = sorted(range(len(slab)),
                   key=lambda i: (layer_index[i], sym[i],
                                  round(slab.positions[i, 0], 3),
                                  round(slab.positions[i, 1], 3)))
    slab = slab[order]
    layer_index = [layer_index[i] for i in order]

    vacuum = float(sconf["vacuum_total_ang"])
    cell = np.array(slab.cell)
    zs = slab.positions[:, 2]
    thickness = float(zs.max() - zs.min())
    cell[2] = [0.0, 0.0, thickness + vacuum]
    slab.set_cell(cell, scale_atoms=False)
    slab.pbc = [True, True, False]
    slab.center(axis=2)
    n_fixed = int(sconf["n_fixed_layers"])
    fixed = [i for i, li in enumerate(layer_index) if li < n_fixed]
    slab.set_constraint(FixAtoms(indices=fixed))
    info = {**extra,
            "inplane_repeat": list(sconf["inplane_repeat"]),
            "n_layers": n_layers, "layer_types": layer_types,
            "layer_index": layer_index, "n_fixed_layers": n_fixed,
            "fixed_indices": fixed, "thickness_ang": thickness,
            "vacuum_total_ang": vacuum,
            "cell_lengths_ang": [float(x) for x in slab.cell.lengths()]}
    return slab, info


def termination_path(substrate):
    """01c decision file."""
    return os.path.join(step_dir(substrate, "slab_initial"),
                        "termination.json")


def resolve_termination(substrate, conf):
    """(slab config, termination, source). termination "auto": top and
    bottom from 01c (structure/<substrate>/slab_initial/termination.json);
    (None, None, None) while 01c has not decided."""
    sconf = dict(conf["slab"])
    if conf["termination"] != "auto":
        return sconf, conf["termination"], conf["termination_source"]
    path = termination_path(substrate)
    if not os.path.isfile(path):
        return None, None, None
    from common import read_json
    d = read_json(path)
    sconf["top"], sconf["bottom"] = d["top"], d["bottom"]
    return sconf, d["top"], (f"01c: UMA surface energies "
                             f"{d['surface_energy_J_m2']} J/m^2")


def main(argv=None):
    p = argparse.ArgumentParser(description="Build substrate slabs")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true")
    target.add_argument("--substrates", nargs="+")
    p.add_argument("--bulk-task", default=cfg.BULK_TASK,
                   help="00b bulk to use (required until config BULK_TASK "
                        "is set)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    if not args.bulk_task:
        sys.exit("--bulk-task is required (open question 9 not decided; "
                 "config BULK_TASK is None)")
    names = cfg.ready_in_order() if args.all else args.substrates
    for name in names:
        conf = cfg.get(name)
        out = step_dir(name, "slab_initial")
        sname = slab_name(name, conf["facet"])
        traj = os.path.join(out, f"{sname}.traj")
        if os.path.isfile(traj) and not args.overwrite:
            print(f"[skip] {sname}: {traj} exists (--overwrite to rebuild; "
                  f"01b may be using it)")
            continue
        bulk_cif = os.path.join(step_dir(name, "bulk"),
                                f"{name}_bulk_{args.bulk_task}.cif")
        if not os.path.isfile(bulk_cif):
            print(f"[skip] {name}: {bulk_cif} not found (run 00b)")
            continue
        bulk = load_bulk(bulk_cif)
        sconf, term, term_src = resolve_termination(name, conf)
        if sconf is None:
            print(f"[skip] {name}: termination 'auto' not decided yet (run "
                  f"01c_compare_terminations.py)")
            continue
        slab, info = build_slab(bulk, sconf)
        os.makedirs(out, exist_ok=True)
        write(traj, slab)
        write(os.path.join(out, f"{sname}.cif"), slab)
        write_json(sidecar_path(out, sname), {
            "name": sname, "substrate": name, "facet": conf["facet"],
            "termination": term, "termination_source": term_src,
            "bulk_task": args.bulk_task,
            "bulk_cif": os.path.abspath(bulk_cif),
            "bulk_sha256": file_sha256(bulk_cif),
            "symbols": slab.get_chemical_symbols(),
            "slab_config": sconf, **info})
        row = {"name": sname, "substrate": name, "facet": conf["facet"],
               "termination": term,
               "bulk_task": args.bulk_task, "n_atoms": len(slab),
               "formula": slab.get_chemical_formula(),
               "cell_a_ang": info["cell_lengths_ang"][0],
               "cell_b_ang": info["cell_lengths_ang"][1],
               "thickness_ang": info["thickness_ang"]}
        mpath = os.path.join(out, "manifest.csv")
        rows = [r for r in (read_csv(mpath) if os.path.isfile(mpath)
                            else []) if r["name"] != sname] + [row]
        write_csv(mpath, rows, MANIFEST_FIELDS)
        print(f"{sname}: {slab.get_chemical_formula()} ({len(slab)} atoms), "
              f"cell {np.round(slab.cell.lengths(), 3).tolist()} A, "
              f"thickness {info['thickness_ang']:.2f} A, planes (bottom->top) "
              f"{info['layer_types']}, {len(info['fixed_indices'])} atoms "
              f"fixed -> {traj}")


if __name__ == "__main__":
    main()
