# -*- coding: utf-8 -*-
"""
tools/release_adsorbate.py -- relax adopted adsorption structures again
without (part of) the adsorbate leash (added 2026-12-13; a diagnosis, the
03b results and the DB are not changed).

Question (seminar 2026-12-10): on many metal and Cr-modified surfaces the
O-O distance of adsorbed OOH ends above the upper edge of its 03b window
(1.26-1.54 A, k 20 eV/A2), i.e. the leash holds the structure. Does OOH
separate into O + OH when the leash is taken away?

Run in uma_env (as 03b):
  python tools\\release_adsorbate.py
  python tools\\release_adsorbate.py --substrates NaTaO3 --cocatalysts Fe Pt Au
  python tools\\release_adsorbate.py --substrates SrTiO3 --cocatalysts Ru --adsorbate OOH --release oo
  python tools\\release_adsorbate.py --all --cocatalysts all
  python tools\\release_adsorbate.py --substrates NaTaO3 SrTiO3 --cocatalysts all
  python tools\\release_adsorbate.py --all --cocatalysts all --summary-only

What is computed
  For every surface (<slab>_<cocatalyst>) the most stable site of
  --adsorbate in structure/<substrate>/ads/best_sites.csv. Start: its
  final.traj. Calculator, optimiser, fmax, steps and route: as 03b
  (calculators.relax_with_route). Constraints: FixAtoms (substrate bottom
  planes), the 02b junction leash, the 02b substrate tether and a recorded
  layer restraint, exactly as 03b; the adsorbate leash of the 03a sidecar is
  changed according to --release (default: both variants):
    oo    the anchor - site windows and the other intramolecular windows are
          kept, only the windows between two O atoms of the adsorbate are
          removed
    all   no adsorbate leash at all
  Recorded energies exclude every leash / tether term (as 03b).

Output: structure/<substrate>/ads_release/<surface>/<adsorbate>/<site>/
  <variant>/ (status.json, final.traj, final.cif, stage folders) and
  structure/<substrate>/ads_release/summary.csv, one row per run:
    d_OO_start / d_OO_final   distance between the two O of the adsorbate
    oo_bonded_final           d_OO_final below BOND_SCALE (1.2) x the sum of
                              the covalent radii (1.58 A)
    d_OH_final                shortest H - O(adsorbate) distance
    leash_strain_start        strain of the 03b adsorbate leash in the start
    dE_release_eV             E(final) - E(start as recorded by 03b)
    e_ads_start_eV / e_ads_final_eV   adsorption energy before / after
    e_ads_O_plus_OH_eV        E_ads(O) + E_ads(OH) of the same surface
                              (best sites; separately adsorbed O and OH have
                              the same reference as OOH), for OOH only
    bonds_final               adsorbate atom - surface atom bonds (1.2 x)
    across_vacuum             contact across the vacuum (surface.py)
  The table is printed; finished runs are skipped (--redo recomputes), so
  an interrupted run can simply be started again. A surface whose input
  files are missing is reported and skipped.

  For OOH, db/ooh_release.csv (all substrates found, one row per surface):
    ooh_class   "kept"   O-O bonded after both variants
                "split"  O-O broken after both variants
                "depends" the two variants differ
                (empty if a variant is missing or not converged)
    d_OO_start, leash_strain_start, d_OO_oo, d_OO_all, e_ads_start_eV,
    e_ads_oo_eV, e_ads_all_eV, e_ads_O_plus_OH_eV
"""

import argparse
import os
import sys
import time

import numpy as np
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.io import read

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import substrates as cfg  # noqa: E402
from adsorbates import (ADSORBATE_ORDER, BondWindowLeash,  # noqa: E402
                        adsorption_energy)
from calculators import (MAX_STEPS, UMA_FMAX, Calculators,  # noqa: E402
                         relax_with_route)
from common import (DB_DIR, GAS_DIR, STRUCTURE_DIR, read_csv,  # noqa: E402
                    read_json, step_dir, substrate_dir, write_csv)
from surface import recorded_constraints, z_image_text  # noqa: E402

BOND_SCALE = 1.2
VARIANTS = ("oo", "all")
FIELDS = ["substrate", "surface", "cocatalyst", "adsorbate", "site",
          "variant", "status", "relax_route", "steps", "fmax_eV_ang",
          "d_OO_start", "d_OO_final", "oo_bonded_final", "d_OH_final",
          "leash_strain_start", "leash_strain_kept_final", "dE_release_eV",
          "e_ads_start_eV", "e_ads_final_eV", "e_ads_O_plus_OH_eV",
          "bonds_final", "across_vacuum", "elapsed_s", "failure"]
CLASS_FIELDS = ["substrate", "surface", "cocatalyst", "site", "ooh_class",
                "d_OO_start", "leash_strain_start", "d_OO_oo", "d_OO_all",
                "e_ads_start_eV", "e_ads_oo_eV", "e_ads_all_eV",
                "e_ads_O_plus_OH_eV"]


def release_dir(substrate):
    return os.path.join(substrate_dir(substrate), "ads_release")


def ads_oxygens(atoms, n_surface):
    return [i for i in range(n_surface, len(atoms))
            if atoms.symbols[i] == "O"]


def kept_pairs(sidecar, variant, symbols):
    """Leash pairs of the 03a sidecar that stay in `variant`."""
    n = sidecar["n_surface"]
    if variant == "all":
        return []
    out = []
    for (i, j, lo, hi) in sidecar["leash_pairs"]:
        both_ads = i >= n and j >= n
        if both_ads and symbols[i] == "O" and symbols[j] == "O":
            continue
        out.append((i, j, lo, hi))
    return out


def geometry(atoms, n_surface):
    """(d_OO or None, d_OH or None, bonds text) of the adsorbate."""
    o = ads_oxygens(atoms, n_surface)
    h = [i for i in range(n_surface, len(atoms)) if atoms.symbols[i] == "H"]
    d_oo = float(atoms.get_distance(o[0], o[1], mic=True)) \
        if len(o) == 2 else None
    d_oh = min(float(atoms.get_distance(i, j, mic=True))
               for i in h for j in o) if h and o else None
    sym = atoms.get_chemical_symbols()
    bonds = []
    for i in range(n_surface, len(atoms)):
        d = atoms.get_distances(i, list(range(n_surface)), mic=True)
        lim = BOND_SCALE * (covalent_radii[atoms.numbers[i]]
                            + covalent_radii[atoms.numbers[:n_surface]])
        for j in np.where(d < lim)[0]:
            bonds.append(f"{sym[i]}{i}-{sym[j]}{j} {d[j]:.2f}")
    return d_oo, d_oh, "; ".join(bonds)


def fmt(x, nd=3):
    return "" if x is None else f"{x:.{nd}f}"


def targets(substrate, args):
    """(best rows of the requested surfaces, all best rows)."""
    path = os.path.join(step_dir(substrate, "ads"), "best_sites.csv")
    if not os.path.isfile(path):
        print(f"[skip] {substrate}: {path} not found")
        return [], []
    best = read_csv(path)
    rows = [r for r in best if r["adsorbate"] == args.adsorbate]
    if args.surfaces:
        want = set(args.surfaces)
        rows = [r for r in rows if r["surface"] in want]
        missing = want - {r["surface"] for r in rows}
    elif "all" in args.cocatalysts:
        missing = set()
    else:
        want = set(args.cocatalysts)
        rows = [r for r in rows if r["cocatalyst"] in want]
        missing = want - {r["cocatalyst"] for r in rows}
    if missing:
        print(f"[missing] {substrate}: no best site of {args.adsorbate} "
              f"for {sorted(missing)} in best_sites.csv")
    return rows, best


def run_one(substrate, row, variant, calcs, args):
    surface, site, ads = row["surface"], row["best_site"], args.adsorbate
    sc = read_json(os.path.join(step_dir(substrate, "ads_initial"), surface,
                                ads, f"{site}.json"))
    start_dir = os.path.join(step_dir(substrate, "ads"), surface, ads, site)
    atoms = read(os.path.join(start_dir, "final.traj"))
    if atoms.get_chemical_symbols() != sc["symbols"]:
        raise RuntimeError(f"{start_dir}: symbols differ from the sidecar")
    source = os.path.join(STRUCTURE_DIR, sc["surface_source"])
    surface_cons = recorded_constraints(
        os.path.join(os.path.dirname(source), "status.json"))
    pairs = kept_pairs(sc, variant, sc["symbols"])
    cons = [FixAtoms(indices=sorted(sc["fixed_indices"]))]
    leash = BondWindowLeash(pairs, sc["leash_k"]) if pairs else None
    if leash is not None:
        cons.append(leash)
    cons += [c.copy() for c in surface_cons if c]
    atoms.set_constraint(cons)
    atoms.pbc = True
    work = os.path.join(release_dir(substrate), surface, ads, site, variant)

    def report(final):
        return {"leash_strain_kept_final":
                leash.max_strain(final) if leash is not None else None}
    return relax_with_route(
        atoms, work, calcs,
        {"name": f"{surface}/{ads}/{site}/{variant}", "variant": variant,
         "start": os.path.relpath(os.path.join(start_dir, "final.traj"),
                                  STRUCTURE_DIR),
         "kept_leash_pairs": [list(p) for p in pairs]},
        fmax_uma=args.fmax, max_steps=args.max_steps, redo=args.redo,
        report=report)


def summary_row(substrate, row, best, variant, args):
    surface, site, ads = row["surface"], row["best_site"], args.adsorbate
    work = os.path.join(release_dir(substrate), surface, ads, site, variant)
    st_path = os.path.join(work, "status.json")
    if not os.path.isfile(st_path):
        return None
    st = read_json(st_path)
    sc = read_json(os.path.join(step_dir(substrate, "ads_initial"), surface,
                                ads, f"{site}.json"))
    n = sc["n_surface"]
    start_dir = os.path.join(step_dir(substrate, "ads"), surface, ads, site)
    start = read(os.path.join(start_dir, "final.traj"))
    start_st = read_json(os.path.join(start_dir, "status.json"))
    d0, _, _ = geometry(start, n)
    out = {"substrate": substrate, "surface": surface,
           "cocatalyst": row["cocatalyst"], "adsorbate": ads, "site": site,
           "variant": variant, "status": st.get("status"),
           "relax_route": st.get("relax_route"), "steps": st.get("steps"),
           "fmax_eV_ang": fmt(st.get("fmax_eV_ang"), 5),
           "d_OO_start": fmt(d0),
           "leash_strain_start": fmt(start_st.get("leash_max_strain_ang")),
           "leash_strain_kept_final":
               fmt(st.get("leash_strain_kept_final")),
           "e_ads_start_eV": fmt(float(row["e_ads_eV"])),
           "elapsed_s": fmt(st.get("elapsed_s"), 1),
           "failure": st.get("failure")}
    if ads == "OOH":
        parts = {r["adsorbate"]: float(r["e_ads_eV"]) for r in best
                 if r["surface"] == surface and r["adsorbate"] in ("O", "OH")}
        if len(parts) == 2:
            out["e_ads_O_plus_OH_eV"] = fmt(parts["O"] + parts["OH"])
    final_path = os.path.join(work, "final.traj")
    if st.get("status") in ("converged", "unconverged") and \
            os.path.isfile(final_path) and st.get("energy_eV") is not None:
        final = read(final_path)
        d1, d_oh, bonds = geometry(final, n)
        e_surf = read_json(os.path.join(step_dir(substrate, "ads"), surface,
                                        "surface", "status.json"))["energy_eV"]
        gas = read_json(os.path.join(GAS_DIR, "gas_references.json"))
        out.update({
            "d_OO_final": fmt(d1), "d_OH_final": fmt(d_oh),
            "oo_bonded_final": "" if d1 is None else
                d1 < BOND_SCALE * 2 * covalent_radii[8],
            "dE_release_eV": fmt(float(st["energy_eV"])
                                 - float(start_st["energy_eV"])),
            "e_ads_final_eV": fmt(adsorption_energy(
                ads, float(st["energy_eV"]), float(e_surf), gas)),
            "bonds_final": bonds,
            "across_vacuum": z_image_text(final)})
    return out


def print_table(rows):
    print("\nsurface / variant: O-O start -> final (A), E_ads start -> "
          "final (eV), E_ads(O) + E_ads(OH)")
    for r in rows:
        bonded = {True: "O-O bonded", False: "O-O broken", "": ""}[
            r.get("oo_bonded_final", "")]
        print(f"  {r['surface']:28s} {r['variant']:4s} {r['status']:11s} "
              f"{r.get('d_OO_start', ''):>6s} -> "
              f"{r.get('d_OO_final', ''):>6s}  {bonded:10s}  "
              f"E_ads {r.get('e_ads_start_eV', ''):>7s} -> "
              f"{r.get('e_ads_final_eV', ''):>7s}  "
              f"O+OH {r.get('e_ads_O_plus_OH_eV', ''):>7s}"
              + (f"  [{r['across_vacuum']}]" if r.get("across_vacuum")
                 else ""))


def classify(substrates):
    """db/ooh_release.csv from the summaries of `substrates` (OOH only)."""
    out = []
    for sub in substrates:
        path = os.path.join(release_dir(sub), "summary.csv")
        if not os.path.isfile(path):
            continue
        runs = {}
        for r in read_csv(path):
            if r["adsorbate"] == "OOH":
                runs.setdefault(r["surface"], {})[r["variant"]] = r
        for surface, v in runs.items():
            any_run = next(iter(v.values()))
            row = {"substrate": sub, "surface": surface,
                   "cocatalyst": any_run["cocatalyst"],
                   "site": any_run["site"],
                   "d_OO_start": any_run["d_OO_start"],
                   "leash_strain_start": any_run["leash_strain_start"],
                   "e_ads_start_eV": any_run["e_ads_start_eV"],
                   "e_ads_O_plus_OH_eV": any_run["e_ads_O_plus_OH_eV"],
                   "ooh_class": ""}
            state = []
            for name in VARIANTS:
                r = v.get(name)
                if r is None:
                    continue
                row[f"d_OO_{name}"] = r["d_OO_final"]
                row[f"e_ads_{name}_eV"] = r["e_ads_final_eV"]
                if r["status"] == "converged" and \
                        r["oo_bonded_final"] in ("True", "False"):
                    state.append(r["oo_bonded_final"] == "True")
            if len(state) == len(VARIANTS):
                row["ooh_class"] = "kept" if all(state) else \
                    "split" if not any(state) else "depends"
            out.append(row)
    if not out:
        return
    os.makedirs(DB_DIR, exist_ok=True)
    path = os.path.join(DB_DIR, "ooh_release.csv")
    write_csv(path, out, CLASS_FIELDS)
    count = {}
    for r in out:
        count[r["ooh_class"] or "incomplete"] = \
            count.get(r["ooh_class"] or "incomplete", 0) + 1
    print(f"\nOOH after the release, {len(out)} surfaces: "
          + ", ".join(f"{k} {n}" for k, n in sorted(count.items())))
    print(f"saved {path}")


def main():
    p = argparse.ArgumentParser(
        description="Relax adopted adsorption structures without the "
                    "adsorbate leash (diagnosis)")
    target = p.add_mutually_exclusive_group()
    target.add_argument("--all", action="store_true",
                        help="every ready substrate of config/substrates.py")
    target.add_argument("--substrates", "--substrate", nargs="+",
                        default=["NaTaO3"])
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--cocatalysts", nargs="+", default=["Fe", "Pt", "Au"],
                     help='cocatalyst names, or "all" for every surface '
                          '(the bare surface included)')
    sel.add_argument("--surfaces", nargs="+", default=None,
                     help="surface names (<slab>_<cocatalyst>) instead of "
                          "--cocatalysts")
    p.add_argument("--adsorbate", default="OOH", choices=ADSORBATE_ORDER)
    p.add_argument("--release", nargs="+", default=list(VARIANTS),
                   choices=VARIANTS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fmax", type=float, default=UMA_FMAX)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--redo", action="store_true")
    p.add_argument("--summary-only", action="store_true",
                   help="no relaxations: only rebuild and print the "
                        "summaries")
    args = p.parse_args()
    substrates = cfg.ready_in_order() if args.all else args.substrates
    calcs = None if args.summary_only else Calculators(device=args.device)
    t0 = time.time()
    n_run = 0
    for sub in substrates:
        cfg.get(sub)
        rows, best = targets(sub, args)
        if calcs is not None:
            print(f"=== {sub}: {len(rows)} surface(s) x "
                  f"{len(args.release)} variant(s)", flush=True)
            for row in rows:
                for variant in args.release:
                    try:
                        s = run_one(sub, row, variant, calcs, args)
                    except (FileNotFoundError, RuntimeError) as exc:
                        print(f"  [skip] {row['surface']} {variant}: "
                              f"{type(exc).__name__}: {exc}", flush=True)
                        continue
                    n_run += 1
                    print(f"  {row['surface']:28s} {variant:4s} "
                          f"{s['status']:11s} ({s.get('relax_route')}) "
                          f"steps={s.get('steps')} "
                          f"E={s.get('energy_eV')}", flush=True)
                    if s["status"] == "failed":
                        print(f"    [FAILED] {s.get('failure')}", flush=True)
        if not best:
            continue
        # summary of every run found below ads_release for this adsorbate
        out = []
        for row in [r for r in best if r["adsorbate"] == args.adsorbate]:
            for variant in VARIANTS:
                try:
                    r = summary_row(sub, row, best, variant, args)
                except FileNotFoundError as exc:
                    print(f"  [skip] summary of {row['surface']} {variant}: "
                          f"{exc}", flush=True)
                    continue
                if r is not None:
                    out.append(r)
        if not out:
            print("no finished run below", release_dir(sub))
            continue
        path = os.path.join(release_dir(sub), "summary.csv")
        old = [r for r in read_csv(path)
               if r["adsorbate"] != args.adsorbate] \
            if os.path.isfile(path) else []
        write_csv(path, old + out, FIELDS)
        if len(out) <= 12:
            print_table(out)
        print(f"saved {path} ({len(out)} runs)")
    if calcs is not None:
        dt = time.time() - t0
        print(f"\n{n_run} run(s) visited in {dt / 60:.1f} min")
    if args.adsorbate == "OOH":
        classify(cfg.ready_in_order())


if __name__ == "__main__":
    main()
