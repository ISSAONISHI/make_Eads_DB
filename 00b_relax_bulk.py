# -*- coding: utf-8 -*-
"""
00b_relax_bulk.py -- relax the Materials Project bulk of each substrate
(atoms + cell, crystal system kept) with UMA (MACE fallback route of
module/calculators.py).

Run in uma_env (MACE, if needed, runs in mace_env by itself):
  python 00b_relax_bulk.py --substrates NaTaO3
  python 00b_relax_bulk.py --substrates NaTaO3 --tasks oc22 omat

Open question 9 (bulk relaxation task): decided as oc22 (config
BULK_TASK) after the NaTaO3 comparison of oc22 and omat. By default the
bulk is relaxed with BULK_TASK only; --tasks oc22 omat repeats the
comparison (compare_tasks.csv). With BULK_TASK = None every task of
BULK_TASKS_COMPARED is relaxed.

Settings
--------
  start: structure/<substrate>/bulk/<substrate>_mp.cif (00a), rebuilt on
    an exactly diagonal cell with the same fractional coordinates
    (bulk_cell "orthogonal": the three angles must be 90 +- 0.5 degrees).
    bulk_cell "near_orthogonal" (added 2026-12-07, monoclinic BiVO4): the
    Materials Project cell is first replaced by the cell of the same
    volume (integer combinations of its vectors, coefficients -2..2) whose
    angles are closest to 90 degrees, e.g. the C2/c cell of clinobisvanite
    (beta about 135 degrees) by its I2/b-type cell (about 5.2 x 5.1 x
    11.7 A, 90.4 degrees); the angles must then be within config
    bulk_angle_tol_deg (default 1.5) of 90 and are set to exactly 90, so
    the monoclinic angle is not relaxed (the atomic positions keep the
    monoclinic arrangement at the start). The transformation and the
    angles dropped are printed and recorded (start_cell in the json).
  FrechetCellFilter, mask [True, True, True, False, False, False]: the
    three lattice lengths and all atomic positions relax, the cell stays
    orthogonal (zero pressure), as the previous 00.
  pbc (True, True, True). UMA uma-s-1p2 with the given task, BFGS
    (module/relax.py), fmax 0.002 eV/A (atom and cell forces of the
    filter), at most 3000 steps; MACE fallback as in calculators.py.

Output (structure/<substrate>/bulk/)
------------------------------------
  relax_<task>/                  the route folders (uma/, mace/, ...)
  <substrate>_bulk_<task>.cif / .traj / .json   relaxed bulk, energies,
                                 lattice before / after, stress, route
  compare_tasks.csv              lattice of the MP cell and of every task
"""

import argparse
import os
import sys

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.units import GPa

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import substrates as cfg  # noqa: E402
from calculators import (MAX_STEPS, UMA_FMAX, Calculators,  # noqa: E402
                         relax_with_route)
from common import read_json, step_dir, write_csv, write_json  # noqa: E402

ANGLE_TOL_DEG = 0.5
NEAR_ANGLE_TOL_DEG = 1.5    # bulk_cell "near_orthogonal"
ORTHO_MASK = [True, True, True, False, False, False]


def near_orthogonal_cell(cell, tol_deg):
    """Integer matrix M (rows: new cell vectors in units of the old ones,
    |det| = 1, entries -2..2) of the cell of the same volume whose three
    angles are closest to 90 degrees, all within tol_deg; None if there is
    none. Ties: the shortest vectors. The new vectors are ordered by
    length (shortest first) and right-handed."""
    cell = np.array(cell, dtype=float)
    rng = range(-2, 3)
    combos = [(i, j, k) for i in rng for j in rng for k in rng
              if (i, j, k) != (0, 0, 0)]
    # one of v / -v
    combos = [c for c in combos if c > tuple(-x for x in c)]
    vecs = np.array(combos) @ cell
    lens = np.linalg.norm(vecs, axis=1)
    unit = vecs / lens[:, None]
    cos = unit @ unit.T
    lim = np.sin(np.deg2rad(tol_deg))
    ok = np.abs(cos) < lim
    best, best_key = None, None
    n = len(combos)
    for a in range(n):
        for b in range(a + 1, n):
            if not ok[a, b]:
                continue
            for c in range(b + 1, n):
                if not (ok[a, c] and ok[b, c]):
                    continue
                m = np.array([combos[a], combos[b], combos[c]])
                if abs(round(np.linalg.det(m))) != 1:
                    continue
                dev = float(np.rad2deg(np.arcsin(max(
                    abs(cos[a, b]), abs(cos[a, c]), abs(cos[b, c])))))
                key = (round(dev, 3), round(float(lens[[a, b, c]].sum()), 4))
                if best_key is None or key < best_key:
                    best, best_key = m, key
    if best is None:
        return None
    best = best[np.argsort(np.linalg.norm(best @ cell, axis=1),
                           kind="stable")]
    if np.linalg.det(best) < 0:
        best[2] = -best[2]
    return best


def load_start(path, conf):
    """(start structure on an exactly diagonal cell, info). bulk_cell
    "orthogonal": the cell of the file; "near_orthogonal": the cell of the
    same volume closest to orthogonal (near_orthogonal_cell)."""
    atoms = read(path)
    mode = conf["bulk_cell"]
    info = {"bulk_cell": mode,
            "cell_mp_abc_ang": atoms.cell.lengths().tolist(),
            "cell_mp_angles_deg": atoms.cell.angles().tolist()}
    if mode == "orthogonal":
        tol = ANGLE_TOL_DEG
    elif mode == "near_orthogonal":
        tol = float(conf.get("bulk_angle_tol_deg", NEAR_ANGLE_TOL_DEG))
        m = near_orthogonal_cell(atoms.cell, tol)
        if m is None:
            raise SystemExit(f"{path}: no cell of the same volume with "
                             f"angles within {tol} degrees of 90 (cell "
                             f"{atoms.cell.cellpar().round(3).tolist()})")
        new_cell = m @ np.array(atoms.cell)
        frac = atoms.positions @ np.linalg.inv(new_cell)
        atoms = Atoms(atoms.get_chemical_symbols(),
                      scaled_positions=frac % 1.0, cell=new_cell, pbc=True)
        info["cell_transformation"] = m.tolist()
    else:
        raise SystemExit(f"bulk_cell {mode!r} not implemented")
    angles = atoms.cell.angles()
    if np.max(np.abs(angles - 90.0)) > tol:
        raise SystemExit(f"{path}: cell is not orthogonal ({angles})")
    info["angles_set_to_90_deg"] = angles.tolist()
    return Atoms(atoms.get_chemical_symbols(),
                 scaled_positions=atoms.get_scaled_positions(),
                 cell=np.diag(atoms.cell.lengths()), pbc=True), info


def n_formula_units(atoms, formula):
    from ase.formula import Formula
    unit = Formula(formula).count()
    counts = Formula(atoms.get_chemical_formula()).count()
    ratios = {counts.get(e, 0) / n for e, n in unit.items()}
    if len(ratios) != 1 or set(counts) != set(unit):
        raise SystemExit(f"{atoms.get_chemical_formula()} is not {formula}")
    return int(round(ratios.pop()))


def relax_one(name, conf, task, calcs, args):
    bdir = step_dir(name, "bulk")
    mp_cif = os.path.join(bdir, f"{name}_mp.cif")
    mp_meta = os.path.join(bdir, f"{name}_mp.json")
    if not os.path.isfile(mp_cif):
        print(f"[skip] {name}: {mp_cif} not found (run 00a in mace_env)")
        return None
    base = os.path.join(bdir, f"{name}_bulk_{task}")
    want = conf.get("mp_spacegroup")
    have = read_json(mp_meta).get("spacegroup_number") \
        if os.path.isfile(mp_meta) else None
    if want is not None and have is not None and have != want:
        raise SystemExit(f"{mp_cif} is space group {have}, config asks for "
                         f"{want}: run 00a_fetch_bulk.py --substrates "
                         f"{name} in mace_env first (MP_API_KEY needed)")
    atoms, start_info = load_start(mp_cif, conf)
    lengths0 = atoms.cell.lengths().tolist()
    nfu = n_formula_units(atoms, conf["formula"])
    print(f"\n=== {name} ({atoms.get_chemical_formula()}, {nfu} f.u.), "
          f"task {task}: MP lengths {np.round(lengths0, 4).tolist()} A",
          flush=True)
    if "cell_transformation" in start_info:
        print(f"  near-orthogonal cell: MP cell "
              f"{np.round(start_info['cell_mp_abc_ang'], 4).tolist()} A, "
              f"{np.round(start_info['cell_mp_angles_deg'], 3).tolist()} "
              f"deg -> transformation {start_info['cell_transformation']}, "
              f"angles "
              f"{np.round(start_info['angles_set_to_90_deg'], 3).tolist()} "
              f"deg set to 90", flush=True)
    mp = read_json(mp_meta) if os.path.isfile(mp_meta) else {}
    st = relax_with_route(
        atoms, os.path.join(bdir, f"relax_{task}"), calcs,
        {"name": f"{name}/bulk/{task}", "substrate": name,
         "materials_project": {k: v for k, v in mp.items()
                               if k != "candidates"}},
        task=task, fmax_uma=args.fmax, max_steps=args.max_steps,
        cell_mask=ORTHO_MASK, redo=args.redo,
        retry_unconverged=args.retry_unconverged,
        retry_failed=args.retry_failed)
    row = {"substrate": name, "task": task, "status": st["status"],
           "relax_route": st.get("relax_route"),
           "route_reason": st.get("route_reason"),
           "mp_id": mp.get("material_id"),
           "a_mp": lengths0[0], "b_mp": lengths0[1], "c_mp": lengths0[2]}
    if st["status"] == "failed":
        print(f"  [FAILED] {st.get('failure')}")
        return row
    final = read(os.path.join(bdir, f"relax_{task}", "final.traj"))
    final.calc = None
    lengths = final.cell.lengths().tolist()
    vol_pct = 100.0 * (np.prod(lengths) / np.prod(lengths0) - 1.0)
    stress = None
    try:
        probe = final.copy()
        probe.calc = calcs.uma(task)
        import torch
        with torch.no_grad():
            stress = (probe.get_stress() / GPa).tolist()
    except Exception as exc:
        print(f"  [WARNING] stress not evaluated: {exc}")
    write(base + ".cif", final)
    write(base + ".traj", final)
    write_json(base + ".json", {
        "substrate": name, "task": task, "status": st["status"],
        "relax_route": st.get("relax_route"),
        "route_reason": st.get("route_reason"),
        "energy_eV": st.get("energy_eV"),
        "energy_per_fu_eV": (st["energy_eV"] / nfu
                             if st.get("energy_eV") is not None else None),
        "n_formula_units": nfu,
        "lattice_mp_ang": lengths0, "lattice_ang": lengths,
        "cell_angles_deg": final.cell.angles().tolist(),
        "start_cell": start_info,
        "volume_change_vs_mp_pct": vol_pct,
        "stress_voigt_GPa": stress,
        "fmax_eV_ang": st.get("fmax_eV_ang"), "steps": st.get("steps"),
        "materials_project": row["mp_id"],
        "settings": st.get("settings")})
    print(f"  -> {st['status']} ({st.get('relax_route')}): lengths "
          f"{np.round(lengths, 4).tolist()} A, volume {vol_pct:+.2f}% vs MP",
          flush=True)
    row.update({"a": lengths[0], "b": lengths[1], "c": lengths[2],
                "volume_change_vs_mp_pct": vol_pct,
                "energy_per_fu_eV": st["energy_eV"] / nfu})
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description="UMA bulk relaxation")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true")
    target.add_argument("--substrates", nargs="+")
    p.add_argument("--tasks", nargs="+", default=None,
                   help="UMA tasks (default: config BULK_TASK if decided, "
                        "else BULK_TASKS_COMPARED)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fmax", type=float, default=UMA_FMAX)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--retry-unconverged", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--redo", action="store_true")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    tasks = args.tasks or ([cfg.BULK_TASK] if cfg.BULK_TASK
                           else list(cfg.BULK_TASKS_COMPARED))
    calcs = Calculators(device=args.device)
    names = cfg.ready_in_order() if args.all else args.substrates
    for name in names:
        conf = cfg.get(name)
        rows = [r for r in (relax_one(name, conf, t, calcs, args)
                            for t in tasks) if r]
        if not rows:
            continue
        path = os.path.join(step_dir(name, "bulk"), "compare_tasks.csv")
        fields = ["substrate", "task", "status", "relax_route",
                  "route_reason", "mp_id", "a_mp", "b_mp", "c_mp", "a", "b",
                  "c", "volume_change_vs_mp_pct", "energy_per_fu_eV"]
        write_csv(path, rows, fields)
        print(f"\n{name}: comparison -> {path}")
        for r in rows:
            if "a" in r:
                print(f"  {r['task']:5s} a b c = {r['a']:.4f} {r['b']:.4f} "
                      f"{r['c']:.4f} A ({r['volume_change_vs_mp_pct']:+.2f}% "
                      f"volume vs MP {r['mp_id']})")


if __name__ == "__main__":
    main()
