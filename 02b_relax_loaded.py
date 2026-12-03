# -*- coding: utf-8 -*-
"""
02b_relax_loaded.py -- relax the 02a cocatalyst-loaded slabs (and the bare
substrate, cocatalyst "None") with UMA (MACE fallback route of
module/calculators.py).

Run in uma_env (MACE, if needed, runs in mace_env by itself):
  python 02b_relax_loaded.py --substrates NaTaO3
  python 02b_relax_loaded.py --substrates NaTaO3 --cocatalysts Fe Cu2O

Settings
--------
  UMA uma-s-1p2 / oc22, BFGS (module/relax.py), fmax 0.002 eV/A, at most
  3000 steps; MACE fallback as in calculators.py (the same constraints in
  every stage). Same cell as 02a; pbc (True, True, True) during the
  relaxation (as the slabs of the previous 03b), written back as
  (True, True, False) in final.traj. FixAtoms = the substrate's bottom two
  planes.
  Junction leash (as the previous 02b): BondWindowLeash, window 2.0-3.0 A,
    k = 20 eV/A^2, pairs fixed at the start: for every layer atom of the
    contact plane of the 02a structure (z within 1.0 A of the lowest layer
    atom: the metal atoms, the oxide cations, the bottom O of the rutile
    layers), one pair with its nearest substrate atom.
  Substrate tether (as the previous 02b): ZWindowTether, k = 20 eV/A^2,
    every free substrate atom within +-1.0 A along z of its 02a height.
  The recorded energy excludes the leash and tether energies. The pairs
  and entries are written to status.json ("junction_leash",
  "substrate_tether"); 02c and 03b apply the same ones.
  --no-junction-leash / --junction-window / --no-substrate-tether /
  --substrate-dz as in the previous 02b.
  Layer restraint (added 2026-12-03, seminar feedback: keep the layer
    structure): only for the surfaces listed in
    structure/<substrate>/layer_restraint.json (tools/restrain_surfaces.py,
    which also moves their old results to *_unrestrained folders): the
    module/layers.py restraint built from the 02a structure (bond leash of
    the cation-O / O-H bonds, O-O minimum distance, part order of the
    layered Cr-modified layers), recorded as "layer_restraint" and applied
    by 02c / 03b in the same way. Other surfaces: unchanged.

Output (structure/<substrate>/loaded/<name>/)
---------------------------------------------
  uma/, mace/, uma_after_mace/ (route stages), final.traj (pbc
  (True, True, False), FixAtoms), final.cif, status.json; manifest.csv of
  structure/<substrate>/loaded/ rebuilt after every structure. Skipping,
  resuming, --retry-unconverged / --retry-failed / --redo / --clean-failed
  as in 01b.
"""

import argparse
import os
import shutil
import sys

import numpy as np
from ase.constraints import FixAtoms
from ase.io import read, write

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import substrates as cfg  # noqa: E402
from adsorbates import (BondWindowLeash, LayerRestraint,  # noqa: E402
                        ZWindowTether)
from calculators import (MAX_STEPS, UMA_FMAX, Calculators,  # noqa: E402
                         relax_with_route)
from common import (read_csv, read_json, sidecar_path,  # noqa: E402
                    step_dir, write_csv, write_json)
import layers  # noqa: E402

JUNCTION_WINDOW_ANG = (2.0, 3.0)
JUNCTION_K = 20.0
CONTACT_PLANE_ANG = 1.0
SUBSTRATE_DZ_ANG = 1.0
SUBSTRATE_K = 20.0
VACUUM_MARGIN_WARN_ANG = 4.0    # atoms closer than this to z = 0 or z = L
DZ_WARN_ANG = 2.0               # any free atom moved this far along z

MANIFEST_FIELDS = [
    "name", "substrate", "slab", "cocatalyst", "cocatalyst_type", "n_atoms",
    "status", "relax_route", "route_reason", "initial_fmax_eV_ang", "steps",
    "hessian_resets", "energy_eV", "fmax_eV_ang", "max_dz_ang",
    "max_substrate_dz_ang", "junction_leash_max_strain_ang",
    "substrate_tether_max_strain_ang", "min_vacuum_margin_ang", "warnings",
    "elapsed_s", "failure", "layer_restrained",
    "layer_restraint_max_strain_ang"]


def check_layout(atoms, sidecar):
    if atoms.get_chemical_symbols() != sidecar["symbols"]:
        raise RuntimeError("atom order/symbols differ from the 02a sidecar")
    fixed = sorted(atoms.constraints[0].get_indices().tolist()) \
        if atoms.constraints else []
    if fixed != sorted(sidecar["fixed_indices"]):
        raise RuntimeError("FixAtoms indices differ from the 02a sidecar")
    if list(atoms.pbc) != [True, True, False]:
        raise RuntimeError(f"pbc must be (True, True, False), got {atoms.pbc}")


def junction_pairs(atoms, sidecar, window):
    """(layer atom, nearest substrate atom, low, high) for the contact-plane
    layer atoms of the 02a structure `atoms`."""
    layer = sidecar.get("layer_indices") or []
    if not layer:
        return []
    n_sub = sidecar["n_slab"]
    z = atoms.positions[:, 2]
    z_low = z[layer].min()
    pairs = []
    for i in layer:
        if z[i] - z_low > CONTACT_PLANE_ANG:
            continue
        d = atoms.get_distances(i, list(range(n_sub)), mic=True)
        pairs.append((int(i), int(np.argmin(d)), float(window[0]),
                      float(window[1])))
    return pairs


def substrate_tether_entries(atoms, sidecar, dz):
    """(atom, z in the 02a structure, -dz, +dz) for every free substrate
    atom."""
    fixed = set(sidecar["fixed_indices"])
    z = atoms.positions[:, 2]
    return [(i, float(z[i]), -float(dz), float(dz))
            for i in range(sidecar["n_slab"]) if i not in fixed]


def relax_loaded(substrate, name, calcs, args):
    in_dir = step_dir(substrate, "loaded_initial")
    work = os.path.join(step_dir(substrate, "loaded"), name)
    sidecar = read_json(sidecar_path(in_dir, name))
    atoms = read(os.path.join(in_dir, f"{name}.traj"))
    check_layout(atoms, sidecar)
    pairs = [] if args.no_junction_leash else \
        junction_pairs(atoms, sidecar, args.junction_window)
    leash = BondWindowLeash(pairs, JUNCTION_K) if pairs else None
    entries = [] if args.no_substrate_tether else \
        substrate_tether_entries(atoms, sidecar, args.substrate_dz)
    tether = ZWindowTether(entries, SUBSTRATE_K) if entries else None
    marker = layers.read_marker(substrate) or {}
    layer_spec = None
    if name in (marker.get("surfaces") or []):
        layer_spec = layers.restraint_spec(atoms, sidecar,
                                           **(marker.get("settings") or {}))
    layer_r = LayerRestraint.from_spec(layer_spec) if layer_spec else None
    fix = FixAtoms(indices=sorted(sidecar["fixed_indices"]))
    atoms.set_constraint([fix] + [c for c in (leash, tether, layer_r) if c])
    z_start = atoms.positions[:, 2].copy()
    free = np.ones(len(atoms), dtype=bool)
    free[sidecar["fixed_indices"]] = False
    n_sub = sidecar["n_slab"]
    atoms.pbc = True

    def report(final):
        dz_all = np.abs(final.positions[:, 2] - z_start)
        dz = dz_all[free]
        dz_sub = dz_all[:n_sub][free[:n_sub]]
        z = final.positions[:, 2]
        margin = float(min(z.min(), final.cell[2, 2] - z.max()))
        warnings = []
        if dz.max() > DZ_WARN_ANG:
            warnings.append(f"free atom moved {dz.max():.2f} A along z")
        if margin < VACUUM_MARGIN_WARN_ANG:
            warnings.append(f"atom within {margin:.2f} A of the cell "
                            f"boundary")
        return {"max_dz_ang": float(dz.max()),
                "max_substrate_dz_ang": (float(dz_sub.max()) if dz_sub.size
                                         else 0.0),
                "junction_leash_max_strain_ang": (leash.max_strain(final)
                                                  if leash else None),
                "substrate_tether_max_strain_ang": (tether.max_strain(final)
                                                    if tether else None),
                "layer_restraint_max_strain_ang": (layer_r.max_strain(final)
                                                   if layer_r else None),
                "min_vacuum_margin_ang": margin, "warnings": warnings}

    print(f"\n=== {name} ({len(atoms)} atoms, junction leash pairs "
          f"{len(pairs)}, substrate tether atoms {len(entries)}"
          + (f", layer restraint: {len(layer_spec['bond_pairs'])} bonds, "
             f"{len(layer_spec['oo_pairs'])} O-O pairs, "
             f"{len(layer_spec['groups'])} ordered parts"
             if layer_spec else "") + ")", flush=True)
    st = relax_with_route(
        atoms, work, calcs,
        {"name": name, "substrate": substrate, "slab": sidecar["slab"],
         "cocatalyst": sidecar["cocatalyst"],
         "cocatalyst_type": sidecar.get("cocatalyst_type"),
         "n_atoms": len(atoms), "pbc_relax": [True, True, True],
         "junction_leash": {"pairs": pairs, "k": JUNCTION_K},
         "substrate_tether": {"entries": entries, "k": SUBSTRATE_K},
         "layer_restraint": layer_spec, "layer_restrained": bool(layer_spec)},
        fmax_uma=args.fmax, max_steps=args.max_steps, redo=args.redo,
        retry_unconverged=args.retry_unconverged,
        retry_failed=args.retry_failed, report=report)
    final_path = os.path.join(work, "final.traj")
    if st["status"] in ("converged", "unconverged") and \
            os.path.isfile(final_path):
        final = read(final_path)
        if list(final.pbc) != [True, True, False]:
            final.pbc = [True, True, False]   # as 02a, for 02c / 03a
            write(final_path, final)
            write(os.path.join(work, "final.cif"), final)
    for w in st.get("warnings") or []:
        print(f"  [WARNING] {w}")
    print(f"  -> {st['status']} ({st.get('relax_route')}"
          + (f", {st['route_reason']}" if st.get("route_reason") else "")
          + f"): E={st.get('energy_eV')}, fmax={st.get('fmax_eV_ang')}, "
          f"steps={st.get('steps')}, {st.get('elapsed_s', 0):.0f} s",
          flush=True)
    if st["status"] == "failed":
        print(f"  [FAILED] {st.get('failure')}", flush=True)
    return st


def rebuild_manifest(substrate, names):
    out_dir = step_dir(substrate, "loaded")
    rows = []
    for name in names:
        path = os.path.join(out_dir, name, "status.json")
        if not os.path.isfile(path):
            continue
        s = read_json(path)
        row = {k: s.get(k) for k in MANIFEST_FIELDS}
        row["warnings"] = "; ".join(s.get("warnings") or [])
        rows.append(row)
    write_csv(os.path.join(out_dir, "manifest.csv"), rows, MANIFEST_FIELDS)


def main(argv=None):
    p = argparse.ArgumentParser(description="UMA relaxation of loaded slabs")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true")
    target.add_argument("--substrates", nargs="+")
    p.add_argument("--cocatalysts", nargs="+", default=None,
                   help="only these cocatalysts (default: all in the 02a "
                        "manifest)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fmax", type=float, default=UMA_FMAX)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--no-junction-leash", action="store_true")
    p.add_argument("--junction-window", type=float, nargs=2,
                   default=list(JUNCTION_WINDOW_ANG), metavar=("LOW", "HIGH"))
    p.add_argument("--no-substrate-tether", action="store_true")
    p.add_argument("--substrate-dz", type=float, default=SUBSTRATE_DZ_ANG,
                   help="z window (+-, A) of the substrate tether")
    p.add_argument("--retry-unconverged", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--clean-failed", action="store_true",
                   help="delete the folder of every structure whose status "
                        "is 'failed' or 'unconverged', then compute it again "
                        "from the start")
    p.add_argument("--redo", action="store_true",
                   help="ignore previous status.json (trajectories are "
                        "still resumed; delete the folder for a clean "
                        "restart)")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    calcs = Calculators(device=args.device)
    for sub in (cfg.ready_in_order() if args.all else args.substrates):
        cfg.get(sub)
        mpath = os.path.join(step_dir(sub, "loaded_initial"), "manifest.csv")
        if not os.path.isfile(mpath):
            print(f"[skip] {sub}: {mpath} not found (run 02a)")
            continue
        rows = read_csv(mpath)
        all_names = [r["name"] for r in rows]
        names = [r["name"] for r in rows if args.cocatalysts is None
                 or r["cocatalyst"] in args.cocatalysts]
        out_dir = step_dir(sub, "loaded")
        os.makedirs(out_dir, exist_ok=True)
        if args.clean_failed:
            for name in names:
                st = os.path.join(out_dir, name, "status.json")
                if os.path.isfile(st) and read_json(st).get("status") in \
                        ("failed", "unconverged"):
                    shutil.rmtree(os.path.join(out_dir, name))
                    print(f"[clean] {name}: removed")
        for name in names:
            relax_loaded(sub, name, calcs, args)
            rebuild_manifest(sub, all_names)
        print(f"\nManifest: {os.path.join(out_dir, 'manifest.csv')}")


if __name__ == "__main__":
    main()
