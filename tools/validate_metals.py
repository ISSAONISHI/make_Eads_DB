# -*- coding: utf-8 -*-
"""
tools/validate_metals.py -- adsorption energies of CO, O and H on clean
metal surfaces with UMA (tasks oc20 and oc22) against the experimental
benchmark of Wellendorff et al. (added 2026-12-14; a validation, the
pipeline results and the DB are not touched).

Run in uma_env:
  python tools\\validate_metals.py
  python tools\\validate_metals.py --tasks oc20
  python tools\\validate_metals.py --summary-only

Reference
  Wellendorff, Silbaugh, Garcia-Pintos, Norskov, Bligaard, Studt and
  Campbell, Surf. Sci. 640, 36-44 (2015). From the paper (kJ/mol per gas
  molecule, reaction as written):
    exp   Table 4a, column "dE_exp - dZPE": the measured reaction energy
          with the calculated zero-point change taken off, i.e. directly
          comparable to static energies
    PBE, RPBE   Table 3 (calculated, no ZPE)
  Used here: the 18 reactions of CO, O2 and H2 on single-metal surfaces
  (reactions 1-9 and 14-22 of the paper) and H2O on Pt(111) (reaction 38,
  Table 4b). For the four O2 reactions a second comparison follows Table 6
  of the paper, which replaces O2(g) by H2O(g) - H2(g) (the reference of
  the pipeline for *O, and free of the O2 molecule):
    2 H2O + M -> 2 O/M + 2 H2,  exp = dE_exp - dZPE - dE_react of Table 6,
    PBE / RPBE = that value + the error listed there
  (adsorbate label "O/H2O" in the output).

Calculation (as in the paper where it says so: 4 layers, the two bottom
layers fixed in their bulk positions, lattice constant of the method itself)
  bulk     fcc (cubic cell) or hcp, cell lengths relaxed with UMA
  slab     ase.build fcc111 / fcc100 / hcp0001, 4 layers, 10 A vacuum on
           each side; size 2x2 for 1/4 ML of adsorbate, 3x3 for O on Pt(111)
           (1/9 ML; the paper: 1/18 ML of O2)
  sites    every high-symmetry site (ontop, bridge, fcc, hcp / hollow); the
           lowest valid one counts. Valid: CO still bonded (C-O below 1.2 x
           the sum of the covalent radii) and the adsorbate within 3 A of a
           surface atom
  gas      CO, H2, O2, H2O relaxed in a 14 A box without periodicity, with
           the same model and task (as the gas references of 03b)
  energy   CO, H2O:  E(slab + A) - E(slab) - E(A)
           X2 -> 2 X:  2 [E(slab + X) - E(slab)] - E(X2)
           O/H2O:    2 [E(slab + O) - E(slab)] - 2 [E(H2O) - E(H2)]
  H2O counts as attached within 4 A of the surface (physisorbed) and must
  keep both O-H bonds.
  Relaxations: calculators.relax_with_route (UMA, fmax and steps as 03b).
Second reference (added 2026-12-14)
  Araujo et al., Nat. Commun. 13, 6853 (2022), "Adsorption energies on
  transition metal surfaces: towards an accurate and balanced description",
  Supplementary Information:
    Supplementary Table 6, column "Site": the adsorption site of their
          calculation for each reaction (top / fcc / br / hl) -> column
          ref_site; site_match says whether the lowest UMA site is the same
    Supplementary Table 4: lattice constants with PBE+D3 and RPBE -> printed
          beside the UMA lattice constant
  Their adsorption energies are not used: atoms are referenced to the gas
  phase radical there (O, H), not to O2 / H2.
Limits: UMA has no spin, so O2 is not treated as a triplet and Ni / Co are
not spin-polarised; the oc20 / oc22 tasks were trained on slabs with
adsorbates, not on isolated molecules, so the gas energies are the least
certain part (they shift all values of one adsorbate together).

Output: structure/metal_validation/<task>/... (status.json, final.traj) and
structure/metal_validation/summary.csv; the table and the mean errors
against exp, PBE and RPBE are printed for each task.
"""

import argparse
import os
import sys

import numpy as np
from ase import Atoms
from ase.build import add_adsorbate, bulk, fcc100, fcc111, hcp0001
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.io import read

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "module"))
from calculators import (MAX_STEPS, UMA_FMAX, Calculators,  # noqa: E402
                         relax_with_route)
from common import STRUCTURE_DIR, read_json, write_csv  # noqa: E402

OUT_DIR = os.path.join(STRUCTURE_DIR, "metal_validation")
KJ_PER_EV = 96.485
BOND_SCALE = 1.2
ATTACHED_ANG = 3.0
GAS_BOX_ANG = 14.0

# (paper no., metal, facet, adsorbate, slab size, exp - dZPE, PBE, RPBE);
# energies in kJ/mol per gas molecule (Wellendorff et al. 2015, Tables 3, 4a)
REACTIONS = [
    (1, "Ni", "111", "CO", 2, -124, -175, -140),
    (2, "Pt", "111", "CO", 2, -124, -156, -136),
    (3, "Pd", "111", "CO", 2, -144, -175, -153),
    (4, "Pd", "100", "CO", 2, -157, -164, -154),
    (5, "Rh", "111", "CO", 2, -142, -184, -163),
    (6, "Ir", "111", "CO", 2, -164, -189, -169),
    (7, "Cu", "111", "CO", 2, -57, -73, -56),
    (8, "Ru", "0001", "CO", 2, -161, -182, -162),
    (9, "Co", "0001", "CO", 2, -119, -148, -137),
    (14, "Ni", "111", "O", 2, -485, -444, -393),
    (15, "Ni", "100", "O", 2, -530, -465, -444),
    (16, "Pt", "111", "O", 3, -208, -206, -159),
    (17, "Rh", "100", "O", 2, -355, -368, -355),
    (18, "Pt", "111", "H", 2, -72, -79, -66),
    (19, "Ni", "111", "H", 2, -100, -104, -79),
    (20, "Ni", "100", "H", 2, -87, -85, -68),
    (21, "Rh", "111", "H", 2, -72, -112, -84),
    (22, "Pd", "111", "H", 2, -90, -91, -88),
    (38, "Pt", "111", "H2O", 2, -55, -19, -5),
]
# Table 6 of the paper: no. -> (exp, PBE, RPBE) with H2O(g) - H2(g) for O
O_H2O_REFERENCE = {14: (44, 39, 63), 15: (-2, 18, 12), 16: (321, 299, 297),
                   17: (174, 115, 101)}
# Araujo et al. 2022, Supplementary Table 6, column "Site" (paper no. of
# Wellendorff -> site in the names used here); H2O/Pt(111): "surface"
REF_SITE = {1: "fcc", 2: "ontop", 3: "fcc", 4: "bridge", 5: "ontop",
            6: "ontop", 7: "ontop", 8: "ontop", 9: "ontop",
            14: "fcc", 15: "hollow", 16: "fcc", 17: "hollow",
            18: "ontop", 19: "fcc", 20: "hollow", 21: "fcc", 22: "fcc"}
# Araujo et al. 2022, Supplementary Table 4: metal -> (a, c) in A
REF_LATTICE = {
    "PBE+D3": {"Ni": (3.48, None), "Pt": (3.93, None), "Pd": (3.89, None),
               "Rh": (3.79, None), "Ir": (3.84, None), "Cu": (3.57, None),
               "Co": (2.46, 3.98), "Ru": (2.70, 4.24)},
    "RPBE": {"Ni": (3.55, None), "Pt": (3.99, None), "Pd": (3.98, None),
             "Rh": (3.85, None), "Ir": (3.89, None), "Cu": (3.67, None),
             "Co": (2.51, 4.07), "Ru": (2.73, 4.28)},
}
HCP = {"Ru", "Co"}
SITES = {"111": ["ontop", "bridge", "fcc", "hcp"],
         "0001": ["ontop", "bridge", "fcc", "hcp"],
         "100": ["ontop", "bridge", "hollow"]}
HEIGHT = {"CO": {"ontop": 1.85}, "O": {"ontop": 1.8}, "H": {"ontop": 1.55}}
HEIGHT_DEFAULT = {"CO": 1.4, "O": 1.3, "H": 1.0, "H2O": 2.4}
GAS = {"CO": "CO", "O": "O2", "H": "H2", "H2O": "H2O"}
GAS_BOND = {"CO": 1.14, "O2": 1.21, "H2": 0.74}
ATTACHED_MOLECULE_ANG = 4.0
R_OH, HOH_DEG = 0.97, 104.5
FIELDS = ["task", "no", "surface", "adsorbate", "status", "best_site",
          "ref_site", "site_match", "sites_valid", "site_energies_eV", "uma_kJ_mol", "exp_kJ_mol", "PBE_kJ_mol",
          "RPBE_kJ_mol", "uma_minus_exp", "uma_minus_PBE", "uma_minus_RPBE",
          "uma_eV", "lattice_a_ang", "lattice_c_ang", "detail"]


def run(atoms, work, calcs, task, args, name, cell_mask=None):
    return relax_with_route(atoms, work, calcs, {"name": name}, task=task,
                            fmax_uma=args.fmax, max_steps=args.max_steps,
                            cell_mask=cell_mask, redo=args.redo)


def final(work):
    return read(os.path.join(work, "final.traj"))


def gas_energy(name, root, calcs, task, args):
    if name == "H2O":
        half = np.radians(HOH_DEG / 2)
        mol = Atoms("OH2", positions=[
            [0, 0, 0], [R_OH * np.sin(half), 0, R_OH * np.cos(half)],
            [-R_OH * np.sin(half), 0, R_OH * np.cos(half)]])
    else:
        a, b = ("C", "O") if name == "CO" else (name[0], name[0])
        mol = Atoms(a + b, positions=[[0, 0, 0], [0, 0, GAS_BOND[name]]])
    mol.set_cell([GAS_BOX_ANG] * 3)
    mol.center()
    mol.pbc = False
    st = run(mol, os.path.join(root, "gas", name), calcs, task, args,
             f"gas {name}")
    if st["status"] != "converged":
        raise RuntimeError(f"gas {name}: {st['status']} {st.get('failure')}")
    return float(st["energy_eV"])


def lattice(metal, root, calcs, task, args):
    """(a, c or None) of the UMA-relaxed bulk."""
    work = os.path.join(root, "bulk", metal)
    if metal in HCP:
        cell = bulk(metal, "hcp")
    else:
        cell = bulk(metal, "fcc", cubic=True)
    st = run(cell, work, calcs, task, args, f"{metal} bulk",
             cell_mask=[True, True, True, False, False, False])
    if st["status"] != "converged":
        raise RuntimeError(f"{metal} bulk: {st['status']} "
                           f"{st.get('failure')}")
    lengths = final(work).cell.lengths()
    if metal in HCP:
        return float(np.mean(lengths[:2])), float(lengths[2])
    return float(np.mean(lengths)), None


def clean_slab(metal, facet, size, a, c):
    build = {"111": fcc111, "100": fcc100}
    if facet == "0001":
        slab = hcp0001(metal, size=(size, size, 4), a=a, c=c, vacuum=10.0)
    else:
        slab = build[facet](metal, size=(size, size, 4), a=a, vacuum=10.0)
    slab.pbc = True
    slab.set_constraint(FixAtoms(indices=[
        int(i) for i in np.where(slab.get_tags() >= 3)[0]]))
    return slab


def with_adsorbate(slab, ads, site):
    out = slab.copy()
    h = HEIGHT.get(ads, {}).get(site, HEIGHT_DEFAULT[ads])
    if ads == "CO":
        add_adsorbate(out, "C", h, site)
        add_adsorbate(out, "O", h + GAS_BOND["CO"], site)
    elif ads == "H2O":
        # flat molecule: O at the site, the two H in the plane just above
        add_adsorbate(out, "O", h, site)
        o = out.positions[-1].copy()
        half = np.radians(HOH_DEG / 2)
        for sign in (1, -1):
            out += Atoms("H", positions=[o + R_OH * np.array(
                [sign * np.sin(half), np.cos(half), 0.1])])
    else:
        add_adsorbate(out, ads, h, site)
    out.set_constraint(slab.constraints)
    out.pbc = True
    return out


def invalid(atoms, n, ads):
    """'' or the reason the relaxed adsorbate is not the wanted state."""
    d_min = min(float(atoms.get_distances(i, list(range(n)), mic=True).min())
                for i in range(n, len(atoms)))
    if d_min > (ATTACHED_MOLECULE_ANG if ads == "H2O" else ATTACHED_ANG):
        return f"left the surface ({d_min:.2f} A)"
    if ads == "H2O":
        lim = BOND_SCALE * (covalent_radii[8] + covalent_radii[1])
        for h in (n + 1, n + 2):
            d = float(atoms.get_distance(n, h, mic=True))
            if d > lim:
                return f"O-H {d:.2f} A"
    if ads == "CO":
        d = float(atoms.get_distance(n, n + 1, mic=True))
        if d > BOND_SCALE * (covalent_radii[6] + covalent_radii[8]):
            return f"C-O {d:.2f} A"
    return ""


def one_task(task, calcs, args):
    root = os.path.join(OUT_DIR, task)
    rows, extra = [], []
    gas, lat, clean = {}, {}, {}
    for (no, metal, facet, ads, size, exp, pbe, rpbe) in REACTIONS:
        surface = f"{metal}({facet})"
        row = {"task": task, "no": no, "surface": surface, "adsorbate": ads,
               "exp_kJ_mol": exp, "PBE_kJ_mol": pbe, "RPBE_kJ_mol": rpbe,
               "status": "failed", "detail": "",
               "ref_site": REF_SITE.get(no, "")}
        rows.append(row)
        try:
            g = GAS[ads]
            if g not in gas:
                gas[g] = gas_energy(g, root, calcs, task, args)
                print(f"  gas {g}: E = {gas[g]:.4f} eV", flush=True)
            if metal not in lat:
                lat[metal] = lattice(metal, root, calcs, task, args)
            a, c = lat[metal]
            row.update({"lattice_a_ang": f"{a:.4f}",
                        "lattice_c_ang": "" if c is None else f"{c:.4f}"})
            key = (metal, facet, size)
            sdir = os.path.join(root, f"{metal}{facet}_{size}x{size}")
            if key not in clean:
                slab = clean_slab(metal, facet, size, a, c)
                st = run(slab, os.path.join(sdir, "surface"), calcs, task,
                         args, f"{surface} clean")
                if st["status"] != "converged":
                    raise RuntimeError(f"clean slab {st['status']}")
                clean[key] = (final(os.path.join(sdir, "surface")),
                              float(st["energy_eV"]))
            slab, e_slab = clean[key]
            slab.set_constraint(FixAtoms(indices=[
                int(i) for i in np.where(slab.get_tags() >= 3)[0]]))
            n = len(slab)
            found = []
            for site in SITES[facet]:
                work = os.path.join(sdir, ads, site)
                st = run(with_adsorbate(slab, ads, site), work, calcs, task,
                         args, f"{surface} {ads} {site}")
                if st["status"] != "converged":
                    continue
                if invalid(final(work), n, ads):
                    continue
                found.append((float(st["energy_eV"]), site))
            row["sites_valid"] = len(found)
            if not found:
                row["detail"] = "no valid adsorption structure"
                continue
            e_ads, site = min(found)
            # every valid site against the lowest one (eV per adsorbate)
            row["site_energies_eV"] = " ".join(
                f"{s}:{e - e_ads:+.3f}" for e, s in sorted(found))
            if row["ref_site"]:
                row["site_match"] = "yes" if site == row["ref_site"] else "no"
            if ads in ("CO", "H2O"):
                de = e_ads - e_slab - gas[g]
            else:
                de = 2.0 * (e_ads - e_slab) - gas[g]
            kj = de * KJ_PER_EV
            row.update({"status": "ok", "best_site": site,
                        "uma_eV": f"{de:.4f}", "uma_kJ_mol": f"{kj:.1f}",
                        "uma_minus_exp": f"{kj - exp:.1f}",
                        "uma_minus_PBE": f"{kj - pbe:.1f}",
                        "uma_minus_RPBE": f"{kj - rpbe:.1f}"})
            if no in O_H2O_REFERENCE:
                for name in ("H2O", "H2"):
                    if name not in gas:
                        gas[name] = gas_energy(name, root, calcs, task, args)
                        print(f"  gas {name}: E = {gas[name]:.4f} eV",
                              flush=True)
                exp2, pbe2, rpbe2 = O_H2O_REFERENCE[no]
                kj2 = (2.0 * (e_ads - e_slab)
                       - 2.0 * (gas["H2O"] - gas["H2"])) * KJ_PER_EV
                extra.append({**row, "adsorbate": "O/H2O",
                              "exp_kJ_mol": exp2, "PBE_kJ_mol": pbe2,
                              "RPBE_kJ_mol": rpbe2,
                              "uma_eV": f"{kj2 / KJ_PER_EV:.4f}",
                              "uma_kJ_mol": f"{kj2:.1f}",
                              "uma_minus_exp": f"{kj2 - exp2:.1f}",
                              "uma_minus_PBE": f"{kj2 - pbe2:.1f}",
                              "uma_minus_RPBE": f"{kj2 - rpbe2:.1f}"})
        except Exception as exc:
            row["detail"] = f"{type(exc).__name__}: {exc}"
        print(f"  {task} #{no:2d} {surface:9s} {ads:3s} {row['status']:6s} "
              f"UMA {row.get('uma_kJ_mol', ''):>7s}  exp {exp:5d}  "
              f"PBE {pbe:5d}  RPBE {rpbe:5d}  "
              f"[{row.get('best_site', row['detail'])}]", flush=True)
    for r in extra:
        print(f"  {task} #{r['no']:2d} {r['surface']:9s} O/H2O      UMA "
              f"{r['uma_kJ_mol']:>7s}  exp {r['exp_kJ_mol']:5d}  PBE "
              f"{r['PBE_kJ_mol']:5d}  RPBE {r['RPBE_kJ_mol']:5d}", flush=True)
    return rows + extra


def report(rows):
    for task in sorted({r["task"] for r in rows}):
        ok = [r for r in rows if r["task"] == task and r["status"] == "ok"]
        print(f"\n=== {task}: {len(ok)} of "
              f"{sum(r['task'] == task for r in rows)} reactions, errors in "
              f"kJ/mol per gas molecule (eV in brackets)")
        if not ok:
            continue
        for label, sel in [("all", ok)] + [
                (a, [r for r in ok if r["adsorbate"] == a])
                for a in ("CO", "O", "O/H2O", "H", "H2O")]:
            if not sel:
                continue
            line = f"  {label:5s} n={len(sel):2d}"
            for ref in ("exp", "PBE", "RPBE"):
                d = np.array([float(r[f"uma_minus_{ref}"]) for r in sel])
                line += (f"  vs {ref}: mean {d.mean():+6.1f}, MAE "
                         f"{np.abs(d).mean():5.1f} "
                         f"({np.abs(d).mean() / KJ_PER_EV:.2f})")
            print(line)
        refd = [r for r in ok if r.get("site_match")
                and r["adsorbate"] != "O/H2O"]
        if refd:
            diff = [r for r in refd if r["site_match"] == "no"]
            print(f"  lowest site = site of Araujo et al.: "
                  f"{len(refd) - len(diff)} of {len(refd)}")
            for r in diff:
                print(f"    #{r['no']} {r['surface']} {r['adsorbate']}: UMA "
                      f"{r['best_site']}, reference {r['ref_site']}  "
                      f"[{r.get('site_energies_eV', '')}]")
        print("  lattice constant a (c) in A: UMA | PBE+D3 | RPBE "
              "(Araujo et al., Supplementary Table 4)")
        seen = set()
        for r in ok:
            metal = r["surface"].split("(")[0]
            if metal in seen or not r.get("lattice_a_ang"):
                continue
            seen.add(metal)

            def fmt(a, c):
                return f"{float(a):.3f}" + (f" ({float(c):.3f})" if c else "")
            print(f"    {metal:2s} {fmt(r['lattice_a_ang'], r['lattice_c_ang'])}"
                  f" | {fmt(*REF_LATTICE['PBE+D3'][metal])}"
                  f" | {fmt(*REF_LATTICE['RPBE'][metal])}")


def main():
    p = argparse.ArgumentParser(description="UMA oc20 / oc22 against the "
                                "Wellendorff et al. benchmark (metals)")
    p.add_argument("--tasks", nargs="+", default=["oc20", "oc22"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--fmax", type=float, default=UMA_FMAX)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--redo", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()
    path = os.path.join(OUT_DIR, "summary.csv")
    if args.summary_only:
        import csv
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        report(rows)
        return
    calcs = Calculators(device=args.device)
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    if os.path.isfile(path):
        import csv
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f)
                    if r["task"] not in args.tasks]
    for task in args.tasks:
        print(f"\n##### task {task}", flush=True)
        rows += one_task(task, calcs, args)
        write_csv(path, rows, FIELDS)
    report(rows)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
