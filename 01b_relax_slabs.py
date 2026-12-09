# -*- coding: utf-8 -*-
"""
01b_relax_slabs.py -- relax the 01a slabs with UMA (MACE fallback route of
module/calculators.py).

Run in uma_env (MACE, if needed, runs in mace_env by itself):
  python 01b_relax_slabs.py --substrates NaTaO3
  python 01b_relax_slabs.py --all

Settings
--------
  UMA uma-s-1p2 / oc22, BFGS (module/relax.py), fmax 0.002 eV/A, at most
  3000 steps; MACE fallback as in calculators.py. FixAtoms (bottom planes)
  as in 01a, no other constraint (as the previous 01b). Same cell as 01a;
  pbc (True, True, True) during the relaxation, as the slabs of the
  previous 03b (the vacuum exceeds the 6 A graph cutoff), written back as
  (True, True, False) in final.traj.

Output (structure/<substrate>/slab/<name>/)
-------------------------------------------
  uma/, mace/, uma_after_mace/ (route stages), final.traj (input of 02a;
  pbc (True, True, False), FixAtoms), final.cif, status.json (status,
  relax_route, route_reason, energy, fmax, warnings);
  structure/<substrate>/slab/manifest.csv is rebuilt after every slab.
  Finished slabs are skipped, interrupted ones resume;
  --retry-unconverged / --retry-failed / --redo / --clean-failed as in the
  previous 01b.
"""

import argparse
import os
import shutil
import sys

import numpy as np
from ase.io import read, write

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import substrates as cfg  # noqa: E402
from calculators import (MAX_STEPS, UMA_FMAX, Calculators,  # noqa: E402
                         relax_with_route)
from common import (read_csv, read_json, sidecar_path,  # noqa: E402
                    step_dir, write_csv, write_json)

VACUUM_MARGIN_WARN_ANG = 4.0    # atoms closer than this to z = 0 or z = L
DZ_WARN_ANG = 2.0               # any free atom moved this far along z
MANIFEST_FIELDS = ["name", "substrate", "n_atoms", "status", "relax_route",
                   "route_reason", "initial_fmax_eV_ang", "steps",
                   "energy_eV", "fmax_eV_ang", "max_dz_ang",
                   "min_vacuum_margin_ang", "warnings", "elapsed_s",
                   "failure"]


def check_layout(atoms, sidecar):
    if atoms.get_chemical_symbols() != sidecar["symbols"]:
        raise RuntimeError("atom order/symbols differ from the 01a sidecar")
    fixed = sorted(atoms.constraints[0].get_indices().tolist()) \
        if atoms.constraints else []
    if fixed != sorted(sidecar["fixed_indices"]):
        raise RuntimeError("FixAtoms indices differ from the 01a sidecar")
    if list(atoms.pbc) != [True, True, False]:
        raise RuntimeError(f"pbc must be (True, True, False), got {atoms.pbc}")


def relax_slab(substrate, name, calcs, args):
    in_dir = step_dir(substrate, "slab_initial")
    work = os.path.join(step_dir(substrate, "slab"), name)
    sidecar = read_json(sidecar_path(in_dir, name))
    atoms = read(os.path.join(in_dir, f"{name}.traj"))
    check_layout(atoms, sidecar)
    z_start = atoms.positions[:, 2].copy()
    free = np.ones(len(atoms), dtype=bool)
    free[sidecar["fixed_indices"]] = False
    atoms.pbc = True

    def report(final):
        dz = np.abs(final.positions[:, 2] - z_start)[free]
        z = final.positions[:, 2]
        margin = float(min(z.min(), final.cell[2, 2] - z.max()))
        warnings = []
        if dz.max() > DZ_WARN_ANG:
            warnings.append(f"free atom moved {dz.max():.2f} A along z")
        if margin < VACUUM_MARGIN_WARN_ANG:
            warnings.append(f"atom within {margin:.2f} A of the cell "
                            f"boundary")
        return {"max_dz_ang": float(dz.max()),
                "min_vacuum_margin_ang": margin, "warnings": warnings}

    print(f"\n=== {name} ({len(atoms)} atoms)", flush=True)
    st = relax_with_route(
        atoms, work, calcs,
        {"name": name, "substrate": substrate, "n_atoms": len(atoms),
         "pbc_relax": [True, True, True]},
        fmax_uma=args.fmax, max_steps=args.max_steps, redo=args.redo,
        retry_unconverged=args.retry_unconverged,
        retry_failed=args.retry_failed, report=report)
    final_path = os.path.join(work, "final.traj")
    if st["status"] in ("converged", "unconverged") and \
            os.path.isfile(final_path):
        final = read(final_path)
        if list(final.pbc) != [True, True, False]:
            final.pbc = [True, True, False]   # as 01a, for 02a
            write(final_path, final)
            write(os.path.join(work, "final.cif"), final)
    for w in st.get("warnings") or []:
        print(f"  [WARNING] {w}")
    print(f"  -> {st['status']} ({st.get('relax_route')}"
          + (f", {st['route_reason']}" if st.get("route_reason") else "")
          + f"): E={st.get('energy_eV')}, fmax={st.get('fmax_eV_ang')}, "
          f"steps={st.get('steps')}", flush=True)
    if st["status"] == "failed":
        print(f"  [FAILED] {st.get('failure')}", flush=True)
    return st


def rebuild_manifest(substrate, names):
    out_dir = step_dir(substrate, "slab")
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
    p = argparse.ArgumentParser(description="UMA relaxation of the slabs")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true")
    target.add_argument("--substrates", nargs="+")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fmax", type=float, default=UMA_FMAX)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--retry-unconverged", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--clean-failed", action="store_true",
                   help="delete the folder of every slab whose status is "
                        "'failed' or 'unconverged', then compute it again "
                        "from the start")
    p.add_argument("--redo", action="store_true",
                   help="ignore previous status.json (trajectories are "
                        "still resumed; delete the folder for a clean "
                        "restart)")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    calcs = Calculators(device=args.device)
    subs = cfg.ready_in_order() if args.all else args.substrates
    for sub in subs:
        cfg.get(sub)
        mpath = os.path.join(step_dir(sub, "slab_initial"), "manifest.csv")
        if not os.path.isfile(mpath):
            print(f"[skip] {sub}: {mpath} not found (run 01a)")
            continue
        names = [r["name"] for r in read_csv(mpath)]
        out_dir = step_dir(sub, "slab")
        os.makedirs(out_dir, exist_ok=True)
        if args.clean_failed:
            for name in names:
                st = os.path.join(out_dir, name, "status.json")
                if os.path.isfile(st) and read_json(st).get("status") in \
                        ("failed", "unconverged"):
                    shutil.rmtree(os.path.join(out_dir, name))
                    print(f"[clean] {name}: removed")
        for name in names:
            relax_slab(sub, name, calcs, args)
            rebuild_manifest(sub, names)
        print(f"\nManifest: {os.path.join(out_dir, 'manifest.csv')}")


if __name__ == "__main__":
    main()
