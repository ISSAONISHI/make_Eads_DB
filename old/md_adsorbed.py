# -*- coding: utf-8 -*-
# 吸着種を載せたままの吸着構造で MD を行い、より安定な吸着構造が見つかるかを調べる道具
# 旧構成（module/, config/, 番号付きの旧スクリプト）向けのまま保管している。現在の eads/ では、import を直さないと動かない
"""
tools/md_adsorbed.py -- MD of adsorption structures with the adsorbate in
place (added 2026-12-03, seminar feedback: what happens with different
adsorbates; does MD find a lower adsorption structure than 03b?). An
experiment next to the pipeline: it does not change the 03b results or the
database.

Run in uma_env (MACE, if needed, runs in mace_env by itself):
  python tools\\md_adsorbed.py --substrate NaTaO3 --surfaces Ir Rh Pt --adsorbates CO
  python tools\\md_adsorbed.py --substrate NaTaO3 --surfaces Ir --adsorbates CO --site bridge009 --md-steps 2000
  python tools\\md_adsorbed.py --substrate NaTaO3 --summary-only

Per surface x adsorbate (cocatalyst names or full surface names; default
site: the 03b most stable site of best_sites.csv, or --site):
  start      the 03b final structure of that site
  constraints exactly as 03b: FixAtoms (substrate bottom planes), the 03a
             adsorbate leash (anchor - site atoms 1.0-2.0 A, intramolecular
             windows), the junction leash, substrate tether and (restrained
             surfaces) layer restraint of the surface 03b used.
             --free-site drops the anchor - site pairs (the adsorbate may
             move to another site; intramolecular windows kept)
  MD         as 02c (02c run_md): Langevin, UMA only, 298 K, 1 fs, friction
             0.01 /fs, --md-steps 2000 (2 ps), --snapshots 4, seed 0
  relaxation the start and every snapshot relaxed again (calculators.py
             route, fmax 0.002 eV/A); E_ads with the 03b clean surface and
             gas references (adsorbates.adsorption_energy); the 03b
             reaction check (bond to a surface O / H, surface atoms moved
             > 1 A) of every relaxed candidate
Output (structure/<substrate>/ads_md/<surface>/<adsorbate>/<site>/):
  md.traj (every 10 steps; tools/make_gif.py --ads-md), md.log,
  <label>/ (route folders), status.json; and
  structure/<substrate>/ads_md/summary.csv (E_ads of 03b, lowest E_ads of
  the MD candidates that did not react, the difference, reactions).
A finished structure (status.json) is skipped unless --redo.
"""

import argparse
import importlib.util
import os
import sys
import time
from argparse import Namespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
from ase.constraints import FixAtoms  # noqa: E402
from ase.io import read  # noqa: E402

from adsorbates import BondWindowLeash, adsorption_energy  # noqa: E402
from calculators import (MAX_STEPS, UMA_FMAX, Calculators,  # noqa: E402
                         relax_with_route)
from common import (GAS_DIR, STRUCTURE_DIR, read_csv,  # noqa: E402
                    read_json, step_dir, write_csv, write_json)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name,
                                                  os.path.join(ROOT, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


md02c = _load("md02c", "02c_equilibrate_oxides.py")
relax03b = _load("relax03b", "03b_relax_adsorption.py")

SUMMARY_FIELDS = ["surface", "adsorbate", "site", "free_site", "md_steps",
                  "e_ads_03b_eV", "best_label", "e_ads_md_best_eV",
                  "dE_md_minus_03b_eV", "n_candidates", "n_reacted",
                  "candidates"]


def out_root(substrate):
    return os.path.join(STRUCTURE_DIR, substrate, "ads_md")


def surface_name(substrate, wanted):
    rows = read_csv(os.path.join(step_dir(substrate, "loaded_initial"),
                                 "manifest.csv"))
    for r in rows:
        if wanted in (r["cocatalyst"], r["name"]):
            return r["name"]
    sys.exit(f"unknown surface {wanted!r} of {substrate}")


def run_one(substrate, surface, ads, site, calcs, args):
    in_sc = os.path.join(step_dir(substrate, "ads_initial"), surface, ads,
                         f"{site}.json")
    site_03b = os.path.join(step_dir(substrate, "ads"), surface, ads, site)
    clean_dir = os.path.join(step_dir(substrate, "ads"), surface, "surface")
    for path in (in_sc, os.path.join(site_03b, "final.traj"),
                 os.path.join(clean_dir, "status.json")):
        if not os.path.isfile(path):
            print(f"[skip] {surface} {ads} {site}: {path} not found (run "
                  f"03a / 03b first)")
            return None
    sc = read_json(in_sc)
    work = os.path.join(out_root(substrate), surface, ads, site)
    status_path = os.path.join(work, "status.json")
    if os.path.isfile(status_path) and not args.redo:
        print(f"[skip] {surface} {ads} {site}: done ({status_path})")
        return read_json(status_path)
    os.makedirs(work, exist_ok=True)
    pairs = sc["leash_pairs"]
    if args.free_site:
        n, a = sc["n_surface"], sc["anchor_index"]
        pairs = [p for p in pairs
                 if not ({int(p[0]), int(p[1])} & {a} and
                         min(int(p[0]), int(p[1])) < n)]
    surface_cons = relax03b.surface_constraints(
        os.path.dirname(os.path.join(STRUCTURE_DIR, sc["surface_source"])),
        Namespace(no_junction_leash=False, no_substrate_tether=False))

    def constrained(atoms):
        atoms = atoms.copy()
        atoms.set_constraint([FixAtoms(indices=sorted(sc["fixed_indices"])),
                              BondWindowLeash(pairs, sc["leash_k"])]
                             + [c.copy() for c in surface_cons if c])
        atoms.pbc = True
        return atoms

    start = read(os.path.join(site_03b, "final.traj"))
    print(f"\n=== {surface} {ads} {site} ({len(start)} atoms): MD "
          f"{args.temperature:.0f} K, {args.md_steps} x {args.timestep} fs"
          + (", free site" if args.free_site else ""), flush=True)
    t0 = time.time()
    snaps = md02c.run_md(constrained(start), calcs.uma(), work, args)
    surf = read_json(os.path.join(clean_dir, "status.json"))
    gas = read_json(os.path.join(GAS_DIR, "gas_references.json"))
    e03 = adsorption_energy(ads, read_json(os.path.join(
        site_03b, "status.json"))["energy_eV"], surf["energy_eV"], gas)
    cands = {}
    for label, atoms in {"03b": start, **snaps}.items():
        st = relax_with_route(constrained(atoms), os.path.join(work, label),
                              calcs, {"name": f"{surface}/{ads}/{site}/"
                                              f"{label}"},
                              fmax_uma=args.fmax, max_steps=args.max_steps)
        row = {"status": st["status"], "relax_route": st.get("relax_route"),
               "energy_eV": st.get("energy_eV")}
        if st["status"] in ("converged", "unconverged"):
            bond, moved = relax03b.reaction_check(
                os.path.join(work, label, "final.traj"),
                os.path.join(clean_dir, "final.traj"), sc)
            row.update({"e_ads_eV": adsorption_energy(
                ads, st["energy_eV"], surf["energy_eV"], gas),
                "reaction": "; ".join(x for x in (bond, moved) if x)})
        cands[label] = row
        print(f"  {label:7s} {st['status']:11s} ({st.get('relax_route')}) "
              f"E_ads={row.get('e_ads_eV')}"
              + (f"  [{row['reaction']}]" if row.get("reaction") else ""),
              flush=True)
    ok = {k: v for k, v in cands.items() if v["status"] == "converged"
          and v.get("e_ads_eV") is not None and not v.get("reaction")}
    best = min(ok, key=lambda k: ok[k]["e_ads_eV"]) if ok else None
    s = {"substrate": substrate, "surface": surface, "adsorbate": ads,
         "site": site, "free_site": args.free_site,
         "md": {"temperature_K": args.temperature,
                "timestep_fs": args.timestep, "steps": args.md_steps,
                "snapshots": args.snapshots, "friction_per_fs": args.friction,
                "seed": args.seed},
         "e_ads_03b_eV": e03, "candidates": cands, "best_label": best,
         "e_ads_md_best_eV": ok[best]["e_ads_eV"] if best else None,
         "dE_md_minus_03b_eV": (ok[best]["e_ads_eV"] - e03) if best
         else None, "settings": calcs.settings(),
         "elapsed_s": float(time.time() - t0)}
    write_json(status_path, s)
    if best:
        print(f"  -> lowest {best}: E_ads {s['e_ads_md_best_eV']:.3f} eV "
              f"({s['dE_md_minus_03b_eV']:+.3f} eV vs 03b), "
              f"{s['elapsed_s']:.0f} s", flush=True)
    return s


def summarize(substrate):
    import glob
    rows = []
    for p in sorted(glob.glob(os.path.join(out_root(substrate), "*", "*",
                                           "*", "status.json"))):
        s = read_json(p)
        c = s.get("candidates") or {}
        rows.append({
            "surface": s["surface"], "adsorbate": s["adsorbate"],
            "site": s["site"], "free_site": s.get("free_site"),
            "md_steps": (s.get("md") or {}).get("steps"),
            "e_ads_03b_eV": s.get("e_ads_03b_eV"),
            "best_label": s.get("best_label"),
            "e_ads_md_best_eV": s.get("e_ads_md_best_eV"),
            "dE_md_minus_03b_eV": s.get("dE_md_minus_03b_eV"),
            "n_candidates": len(c),
            "n_reacted": sum(bool(v.get("reaction")) for v in c.values()),
            "candidates": " ".join(
                f"{k}:{v['e_ads_eV']:.3f}{'*' if v.get('reaction') else ''}"
                for k, v in c.items() if v.get("e_ads_eV") is not None)})
    if rows:
        path = os.path.join(out_root(substrate), "summary.csv")
        write_csv(path, rows, SUMMARY_FIELDS)
        print(f"\nsummary ({len(rows)} structures; * = reacted) -> {path}")
        for r in rows:
            de = r["dE_md_minus_03b_eV"]
            print(f"  {r['surface']:28s} {r['adsorbate']:5s} "
                  f"{r['site']:16s} 03b {r['e_ads_03b_eV']:+.3f}  MD best "
                  + (f"{r['e_ads_md_best_eV']:+.3f} ({de:+.3f})"
                     if de is not None else "-"))


def main():
    p = argparse.ArgumentParser(description="MD of adsorption structures")
    p.add_argument("--substrate", required=True)
    p.add_argument("--surfaces", nargs="+", default=None,
                   help="cocatalyst or surface names")
    p.add_argument("--adsorbates", nargs="+", default=None)
    p.add_argument("--site", default=None,
                   help="this site instead of the 03b most stable one")
    p.add_argument("--free-site", action="store_true",
                   help="drop the anchor - site leash pairs")
    p.add_argument("--temperature", type=float,
                   default=md02c.DEFAULT_TEMPERATURE_K)
    p.add_argument("--timestep", type=float, default=md02c.DEFAULT_TIMESTEP_FS)
    p.add_argument("--md-steps", type=int, default=2000)
    p.add_argument("--snapshots", type=int, default=4)
    p.add_argument("--friction", type=float,
                   default=md02c.DEFAULT_FRICTION_PER_FS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fmax", type=float, default=UMA_FMAX)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--redo", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()
    sub = args.substrate
    if args.summary_only:
        summarize(sub)
        return
    if not args.surfaces or not args.adsorbates:
        sys.exit("give --surfaces and --adsorbates (or --summary-only)")
    if args.md_steps % args.snapshots:
        sys.exit("--md-steps must be a multiple of --snapshots")
    best = {(r["surface"], r["adsorbate"]): r["best_site"]
            for r in read_csv(os.path.join(step_dir(sub, "ads"),
                                           "best_sites.csv"))}
    calcs = Calculators(device=args.device)
    for w in args.surfaces:
        surface = surface_name(sub, w)
        for ads in args.adsorbates:
            site = args.site or best.get((surface, ads))
            if not site:
                print(f"[skip] {surface} {ads}: no most stable site in "
                      f"best_sites.csv")
                continue
            run_one(sub, surface, ads, site, calcs, args)
    summarize(sub)


if __name__ == "__main__":
    main()
