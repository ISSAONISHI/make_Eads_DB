# -*- coding: utf-8 -*-
"""
02c_equilibrate_oxides.py -- bring the oxide surfaces to a deeper UMA
minimum before 03a / 03b (previous 02c; new layout, uma-s-1p2 / oc22, MACE
fallback route for the relaxations).

Run in uma_env (MACE, if needed, runs in mace_env by itself):
  python 02c_equilibrate_oxides.py --substrates NaTaO3
  python 02c_equilibrate_oxides.py --substrates NaTaO3 --cocatalysts CoOx

Why (previous 02c): on the MACE-relaxed CoOx surface almost every
adsorbate made the oxide layer rearrange under UMA, and the surface alone,
relaxed again after the adsorbate was removed, ended 2.3-4.2 eV lower than
the clean surface; the reference surface was a shallow minimum.

Targets: oxide surfaces (common.is_oxide_surface: the bare substrate
"None" and every layer with O: CoOx, MnOx, FeOOH, NiO, Cu2O, Cr2O3, IrOx,
RuO2 and the nine Cr-modified metals) whose 02b status is converged; with
--include-metals also the metal-supported surfaces. "adopt" in
status.json: always True for oxide surfaces; for metal-supported ones True
only if the chosen structure is more than ADOPT_DE_EV (0.1 eV) below the
02b structure relaxed again ("02b" candidate). 03a / 03b use
loaded_md/<name> only when adopt is True.

Procedure (per surface)
-----------------------
  Constraints throughout: FixAtoms (substrate bottom planes) + the 02b
  junction leash + the 02b substrate tether (read from the 02b
  status.json). pbc (True, True, True).
  candidate "02b": the 02b structure relaxed again (UMA route of
    calculators.py, fmax 0.002 eV/A).
  MD (UMA only, inside torch.no_grad): Langevin, 298 K, time step 1 fs,
    friction 0.01 /fs, 5000 steps (5 ps), velocities from a
    Maxwell-Boltzmann distribution at 298 K (seed 0), started from the 02b
    structure.
  candidates "md1000" ... "md5000": the MD snapshots at every 1000 steps,
    each relaxed like "02b" (UMA route with the MACE fallback).
  The converged candidate with the lowest energy (leash / tether terms
  excluded) is the new surface.

Output (structure/<substrate>/loaded_md/<name>/)
------------------------------------------------
  md.traj (every 10 steps), md.log, <candidate>/ (route folders),
  final.traj (pbc (True, True, False)), final.cif, status.json (every
  candidate's energy and route, the chosen one, adopt, the 02b junction
  leash and substrate tether for 03b); manifest.csv.
  --use-03b-stripped (previous 02c): after each surface, the surfaces the
  03b energy test relaxed (ads/<name>/*/*/stripped/) are candidates too;
  the lowest is adopted if it is more than ADOPT_DE_EV below the surface in
  use (then run 03a --changed-only and 03b --stale-only).
  A surface with a status.json is skipped (--redo to recompute it: the MD
  is rerun, finished candidate relaxations of the 02b structure are kept).
  An interrupted MD restarts from step 0; finished relaxations are kept.
"""

import argparse
import os
import shutil
import sys
import time

import numpy as np
from ase import units
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import substrates as cfg  # noqa: E402
from calculators import (MAX_STEPS, UMA_FMAX, Calculators,  # noqa: E402
                         relax_with_route)
from common import (is_oxide_surface, read_csv, read_json,  # noqa: E402
                    sidecar_path, step_dir, write_csv, write_json)
from surface import recorded_constraints  # noqa: E402

DEFAULT_TEMPERATURE_K = 298.0
DEFAULT_TIMESTEP_FS = 1.0
DEFAULT_MD_STEPS = 5000
DEFAULT_SNAPSHOTS = 5
DEFAULT_FRICTION_PER_FS = 0.01
MD_TRAJ_INTERVAL = 10
# metal-supported surfaces (--include-metals): adopted only if more than
# this below the 02b structure relaxed again; oxide surfaces always
ADOPT_DE_EV = 0.1

MANIFEST_FIELDS = ["name", "cocatalyst", "status", "adopt", "chosen",
                   "chosen_relax_route", "energy_eV",
                   "energy_02b_relaxed_eV", "dE_vs_02b_relaxed_eV",
                   "elapsed_s", "failure"]


def constrained(atoms, fixed, surface_cons):
    atoms = atoms.copy()
    atoms.set_constraint([FixAtoms(indices=sorted(fixed))]
                         + [c.copy() for c in surface_cons if c])
    atoms.pbc = True
    return atoms


def run_md(atoms, calc, work, args):
    """Langevin MD (UMA); returns the snapshots {label: Atoms}."""
    import torch
    every = args.md_steps // args.snapshots
    atoms.calc = calc
    rng = np.random.default_rng(args.seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature,
                                 rng=rng)
    md = Langevin(atoms, args.timestep * units.fs,
                  temperature_K=args.temperature,
                  friction=args.friction / units.fs, fixcm=False, rng=rng,
                  logfile=os.path.join(work, "md.log"), loginterval=10)
    traj = Trajectory(os.path.join(work, "md.traj"), "w", atoms)
    md.attach(traj.write, interval=MD_TRAJ_INTERVAL)
    snaps = {}
    with torch.no_grad():
        for k in range(1, args.snapshots + 1):
            md.run(every)
            snap = atoms.copy()
            snap.calc = None
            snaps[f"md{k * every:04d}"] = snap
            print(f"  MD step {k * every}: T = "
                  f"{atoms.get_temperature():.0f} K", flush=True)
    traj.close()
    atoms.calc = None
    return snaps


def equilibrate(substrate, name, calcs, args):
    init_dir = step_dir(substrate, "loaded_initial")
    loaded_dir = os.path.join(step_dir(substrate, "loaded"), name)
    sidecar = read_json(sidecar_path(init_dir, name))
    work = os.path.join(step_dir(substrate, "loaded_md"), name)
    status_path = os.path.join(work, "status.json")
    if os.path.isfile(status_path) and not args.redo:
        s = read_json(status_path)
        print(f"[skip] {name}: status={s.get('status')}", flush=True)
        return s
    os.makedirs(work, exist_ok=True)
    st02b = read_json(os.path.join(loaded_dir, "status.json"))
    surface_cons = recorded_constraints(os.path.join(loaded_dir,
                                                     "status.json"))
    fixed = sidecar["fixed_indices"]
    start = read(os.path.join(loaded_dir, "final.traj"))
    print(f"\n=== {name} ({len(start)} atoms): MD {args.temperature:.0f} K, "
          f"{args.md_steps} x {args.timestep} fs, {args.snapshots} snapshots",
          flush=True)
    t0 = time.time()
    try:
        snaps = run_md(constrained(start, fixed, surface_cons),
                       calcs.uma(), work, args)
        cands = {"02b": start, **snaps}
        results = {}
        for label, atoms in cands.items():
            jl, tt, lr = surface_cons
            atoms = constrained(atoms, fixed, surface_cons)
            st = relax_with_route(
                atoms, os.path.join(work, label), calcs,
                {"name": f"{name}/{label}"}, fmax_uma=args.fmax,
                max_steps=args.max_steps,
                report=lambda a, jl=jl, tt=tt, lr=lr: {
                    "junction_leash_max_strain_ang":
                        jl.max_strain(a) if jl else None,
                    "substrate_tether_max_strain_ang":
                        tt.max_strain(a) if tt else None,
                    "layer_restraint_max_strain_ang":
                        lr.max_strain(a) if lr else None})
            results[label] = {k: st.get(k) for k in
                              ("status", "relax_route", "route_reason",
                               "energy_eV", "fmax_eV_ang", "steps",
                               "junction_leash_max_strain_ang",
                               "substrate_tether_max_strain_ang",
                               "layer_restraint_max_strain_ang")}
            print(f"  {label:7s} {st['status']:11s} "
                  f"({st.get('relax_route')}) E={st.get('energy_eV')}",
                  flush=True)
    except Exception as exc:
        s = {"name": name, "status": "failed",
             "failure": f"{type(exc).__name__}: {exc}",
             "elapsed_s": float(time.time() - t0)}
        write_json(status_path, s)
        print(f"  [FAILED] {s['failure']}", flush=True)
        return s
    ok = {k: v for k, v in results.items() if v["status"] == "converged"}
    if not ok:
        s = {"name": name, "status": "failed",
             "failure": "no candidate converged", "candidates": results,
             "elapsed_s": float(time.time() - t0)}
        write_json(status_path, s)
        print("  [FAILED] no candidate converged", flush=True)
        return s
    chosen = min(ok, key=lambda k: ok[k]["energy_eV"])
    final = read(os.path.join(work, chosen, "final.traj"))
    final.pbc = [True, True, False]   # as 02b, for 03a
    write(os.path.join(work, "final.traj"), final)
    write(os.path.join(work, "final.cif"), final)
    e02b = ok.get("02b", {}).get("energy_eV")
    de = ok[chosen]["energy_eV"] - e02b if e02b is not None else None
    oxide = is_oxide_surface(sidecar, sidecar["symbols"])
    adopt = bool(oxide or (de is not None and de < -ADOPT_DE_EV))
    s = {"name": name, "substrate": substrate,
         "cocatalyst": sidecar["cocatalyst"],
         "status": "converged", "adopt": adopt, "oxide_surface": oxide,
         "chosen": chosen,
         "chosen_relax_route": ok[chosen]["relax_route"],
         "energy_eV": ok[chosen]["energy_eV"],
         "energy_02b_relaxed_eV": e02b, "dE_vs_02b_relaxed_eV": de,
         "candidates": results,
         "settings": {**calcs.settings(),
                      "fmax": args.fmax, "max_steps": args.max_steps,
                      "md": {"thermostat": "Langevin",
                             "temperature_K": args.temperature,
                             "timestep_fs": args.timestep,
                             "steps": args.md_steps,
                             "friction_per_fs": args.friction,
                             "snapshots": args.snapshots,
                             "seed": args.seed}},
         # the 02b constraints (layer restraint: restrained surfaces
         # only), read by 03b
         "junction_leash": st02b.get("junction_leash"),
         "substrate_tether": st02b.get("substrate_tether"),
         "layer_restraint": st02b.get("layer_restraint"),
         "source": f"loaded/{name}/final.traj",
         "elapsed_s": float(time.time() - t0)}
    write_json(status_path, s)
    print(f"  -> {chosen}: E = {s['energy_eV']:.4f} eV"
          + (f" ({de:+.4f} eV vs 02b relaxed)" if de is not None else "")
          + f", {s['elapsed_s']:.0f} s"
          + ("" if adopt else " -> not adopted (03a / 03b keep the 02b "
             "structure)"), flush=True)
    return s


def adopt_03b_stripped(substrate, name, args):
    """--use-03b-stripped (previous 02c): the 03b energy test relaxed the
    surface part of adsorbed structures again (structure/<substrate>/ads/
    <name>/<adsorbate>/<site>/stripped/, clean-surface settings and the
    same constraints). If the lowest of them is more than ADOPT_DE_EV below
    the surface 03a / 03b currently use (adopted 02c structure, else the
    03b clean surface), it becomes the new loaded_md/<name> (adopt True).
    Returns True if the surface changed."""
    import glob
    ads_dir = os.path.join(step_dir(substrate, "ads"), name)
    found = []
    for p in glob.glob(os.path.join(ads_dir, "*", "*", "stripped",
                                    "status.json")):
        st = read_json(p)
        if st.get("status") == "converged" and st.get("energy_eV") is not None:
            found.append((float(st["energy_eV"]), os.path.dirname(p),
                          st.get("relax_route")))
    if not found:
        print(f"  [03b stripped] {name}: no converged stripped surface",
              flush=True)
        return False
    e_new, d_new, route = min(found)
    work = os.path.join(step_dir(substrate, "loaded_md"), name)
    status_path = os.path.join(work, "status.json")
    s = read_json(status_path) if os.path.isfile(status_path) else {}
    if s.get("status") == "converged" and s.get("adopt", True):
        e_ref, ref = float(s["energy_eV"]), f"02c {s.get('chosen')}"
    else:
        clean = os.path.join(ads_dir, "surface", "status.json")
        if not os.path.isfile(clean):
            return False
        e_ref, ref = float(read_json(clean)["energy_eV"]), \
            "03b clean surface"
    label = "03b-stripped:" + "/".join(d_new.split(os.sep)[-3:-1])
    de = e_new - e_ref
    if de >= -ADOPT_DE_EV:
        print(f"  [03b stripped] {name}: lowest {label} {de:+.3f} eV vs "
              f"{ref} -> kept", flush=True)
        return False
    os.makedirs(work, exist_ok=True)
    final = read(os.path.join(d_new, "final.traj"))
    final.pbc = [True, True, False]   # as 02b, for 03a
    write(os.path.join(work, "final.traj"), final)
    write(os.path.join(work, "final.cif"), final)
    st02b = read_json(os.path.join(step_dir(substrate, "loaded"), name,
                                   "status.json"))
    sidecar = read_json(sidecar_path(step_dir(substrate, "loaded_initial"),
                                     name))
    s.setdefault("candidates", {})[label] = {"status": "converged",
                                             "relax_route": route,
                                             "energy_eV": e_new}
    e02b = s.get("energy_02b_relaxed_eV")
    s.update({"name": name, "substrate": substrate,
              "cocatalyst": sidecar["cocatalyst"],
              "status": "converged", "adopt": True, "chosen": label,
              "chosen_relax_route": route, "energy_eV": e_new,
              "dE_vs_02b_relaxed_eV": (e_new - e02b if e02b is not None
                                       else None),
              "replaced": ref, "dE_vs_replaced_eV": de,
              "junction_leash": st02b.get("junction_leash"),
              "substrate_tether": st02b.get("substrate_tether"),
              "layer_restraint": st02b.get("layer_restraint")})
    s.setdefault("source", f"loaded/{name}/final.traj")
    write_json(status_path, s)
    print(f"  [03b stripped] {name}: {label} {de:+.3f} eV vs {ref} -> "
          f"adopted", flush=True)
    return True


def rebuild_manifest(substrate, names):
    out_dir = step_dir(substrate, "loaded_md")
    rows = []
    for name in names:
        path = os.path.join(out_dir, name, "status.json")
        if os.path.isfile(path):
            s = read_json(path)
            rows.append({k: s.get(k) for k in MANIFEST_FIELDS})
    path = os.path.join(out_dir, "manifest.csv")
    write_csv(path, rows, MANIFEST_FIELDS)
    return path


def parse_args(argv):
    p = argparse.ArgumentParser(description="UMA re-equilibration of the "
                                            "oxide surfaces")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true")
    target.add_argument("--substrates", nargs="+")
    p.add_argument("--cocatalysts", nargs="+", default=None,
                   help="only these cocatalysts (default: every target)")
    p.add_argument("--temperature", type=float,
                   default=DEFAULT_TEMPERATURE_K, help="K")
    p.add_argument("--timestep", type=float, default=DEFAULT_TIMESTEP_FS,
                   help="fs")
    p.add_argument("--md-steps", type=int, default=DEFAULT_MD_STEPS)
    p.add_argument("--snapshots", type=int, default=DEFAULT_SNAPSHOTS)
    p.add_argument("--friction", type=float,
                   default=DEFAULT_FRICTION_PER_FS, help="1/fs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--use-03b-stripped", action="store_true",
                   help="after each surface, also take the surfaces the 03b "
                        "energy test relaxed (adsorbate removed) when one is "
                        "more than ADOPT_DE_EV below the surface in use")
    p.add_argument("--include-metals", action="store_true",
                   help="also the metal-supported surfaces; adopted only if "
                        "more than ADOPT_DE_EV (0.1 eV) below the 02b one "
                        "relaxed again")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fmax", type=float, default=UMA_FMAX)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--redo", action="store_true",
                   help="recompute surfaces that have a status.json (the "
                        "MD is rerun; the relaxation of the 02b structure "
                        "is kept)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.md_steps % args.snapshots:
        sys.exit("--md-steps must be a multiple of --snapshots")
    calcs = Calculators(device=args.device)
    for sub in (cfg.ready_in_order() if args.all else args.substrates):
        cfg.get(sub)
        mpath = os.path.join(step_dir(sub, "loaded"), "manifest.csv")
        if not os.path.isfile(mpath):
            print(f"[skip] {sub}: {mpath} not found (run 02b)")
            continue
        init_dir = step_dir(sub, "loaded_initial")
        names = []
        for r in read_csv(mpath):
            name = r["name"]
            if args.cocatalysts and r["cocatalyst"] not in args.cocatalysts:
                continue
            if r["status"] != "converged":
                print(f"[skip] {name}: 02b status {r['status']}")
                continue
            sc = read_json(sidecar_path(init_dir, name))
            if not args.include_metals and \
                    not is_oxide_surface(sc, sc["symbols"]):
                continue
            names.append(name)
        out_dir = step_dir(sub, "loaded_md")
        os.makedirs(out_dir, exist_ok=True)
        print(f"{sub}: {len(names)} surface(s): {', '.join(names)}")
        for name in names:
            if args.redo:
                for f in ("status.json", "md.traj", "md.log"):
                    path = os.path.join(out_dir, name, f)
                    if os.path.isfile(path):
                        os.remove(path)
                for k in range(1, args.snapshots + 1):
                    d = os.path.join(
                        out_dir, name,
                        f"md{k * args.md_steps // args.snapshots:04d}")
                    if os.path.isdir(d):
                        shutil.rmtree(d)
            equilibrate(sub, name, calcs, args)
            if args.use_03b_stripped:
                adopt_03b_stripped(sub, name, args)
            rebuild_manifest(sub, names)
        print(f"\nManifest: {rebuild_manifest(sub, names)}")


if __name__ == "__main__":
    main()
