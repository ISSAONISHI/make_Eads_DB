# -*- coding: utf-8 -*-
"""
03b_relax_adsorption.py -- relaxation of the clean surfaces, the gas
references and every 03a adsorption structure; adsorption energies and the
most stable site per surface x adsorbate. Logic of the previous 03b; new
layout, uma-s-1p2 / oc22 and the MACE fallback route of
module/calculators.py for every relaxation.

Run in uma_env (MACE, if needed, runs in mace_env by itself):
  python 03b_relax_adsorption.py --substrates NaTaO3
  python 03b_relax_adsorption.py --substrates NaTaO3 --surfaces NaTaO3_f001_Ag --adsorbates CO2 CO
  python 03b_relax_adsorption.py --substrates NaTaO3 --summary-only

Settings
--------
  UMA uma-s-1p2 / oc22 (inference_settings "batch", inside torch.no_grad),
  BFGS (module/relax.py), fmax 0.002 eV/A, at most 3000 steps; MACE
  fallback route as in calculators.py (relax_route recorded).
  pbc (True, True, True) for the slabs (the vacuum exceeds the 6 A graph
  cutoff), (False, False, False) for the gas molecules (14 A box).
  Clean surface: the surface 03a used (sidecar surface_source: 02c
  loaded_md/<surface> or 02b loaded/<surface>), FixAtoms (substrate bottom
  planes) + the 02b junction leash + the 02b substrate tether, read from
  the status.json next to it (module/surface.py).
  Adsorbed: the 03a structure, the same three constraints + the adsorbate
  leash of the 03a sidecar (anchor - each site atom 1.0-2.0 A,
  intramolecular windows, k 20). The adsorbate atoms come after the
  surface atoms, so the recorded indices hold.
  Recorded energies exclude every leash / tether energy term.
  Gas references (CO2, H2, H2O) are relaxed once in structure/gas/ and
  shared by all substrates (same model and task).

Adsorption energy (adsorbates.adsorption_energy, CHE references, no ZPE /
entropy / -eU terms):
  E_ads = E(surface + adsorbate) - E(surface) - E_ref(CO2, H2, H2O)
Most stable site: the lowest E_ads among the "converged" candidates of a
surface x adsorbate that did not react.

Reaction check (previous 03b, from the final structures):
  bonded: distance below BOND_SCALE (1.2) x the sum of the covalent radii.
  reacted if
    - an adsorbate atom is bonded to a surface O or H, except the anchor H
      of *H bonded to a surface O, or
    - (added 2026-12-04) an atom is closer than 6 A (the UMA graph cutoff)
      to the periodic image of another atom along z (module/surface.py
      z_image_contact): an atom left through the vacuum and sits at the
      bottom face of the slab (seen for O2 released by oxide layers). It
      is listed with the bonds ("contact across the vacuum: ..."), so the
      structure is never a most stable site and gets no energy test, or
    - a free surface atom other than H moved more than RECONSTRUCTION_ANG
      (1.0 A) from the 03b clean surface AND the energy test did not pass
      (failed or not run): the surface part (adsorbate removed) is relaxed
      again with the clean-surface settings (<site>/stripped/); it fails if
      it ends more than RECON_DE_TOL_EV (0.1 eV) below the clean surface.
      Run only as far as the most stable site needs it.

Output (structure/<substrate>/ads/)
-----------------------------------
  <surface>/surface/, <surface>/<adsorbate>/<site>/ (route folders,
  final.traj, final.cif, status.json); candidates.csv (every computed
  adsorption structure); best_sites.csv (the most stable site per surface x
  adsorbate; input of 04). Gas: structure/gas/<name>/,
  structure/gas/gas_references.json.
  Finished relaxations are skipped, interrupted ones resume;
  --retry-unconverged / --retry-failed / --redo; --only-retry,
  --stale-only, --check-only, --summary-only, --skip-unreachable as in the
  previous 03b.
"""

import argparse
import os
import shutil
import sys

import numpy as np
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.geometry import find_mic
from ase.io import read

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import substrates as cfg  # noqa: E402
from adsorbates import (ADSORBATE_ORDER, ADSORBATE_REACTION,  # noqa: E402
                        GAS_REFERENCES, BondWindowLeash, adsorption_energy,
                        build_gas_reference)
from calculators import (MAX_STEPS, UMA_FMAX, Calculators,  # noqa: E402
                         relax_with_route)
from common import (GAS_DIR, STRUCTURE_DIR, read_csv, read_json,  # noqa: E402
                    step_dir, write_csv, write_json)
from relax import fingerprint  # noqa: E402
from surface import (ACROSS_VACUUM, recorded_constraints,  # noqa: E402
                     z_image_text)

BOND_SCALE = 1.2
RECONSTRUCTION_ANG = 1.0
RECON_DE_TOL_EV = 0.1

CANDIDATE_FIELDS = [
    "name", "substrate", "surface", "slab", "cocatalyst", "adsorbate",
    "reaction", "site", "site_type", "site_set", "site_atoms",
    "multiplicity", "leash_reachable", "status", "relax_route",
    "route_reason", "reacted", "reaction_detail", "recon_check",
    "recon_dE_eV", "steps", "fmax_eV_ang", "e_combined_eV", "e_surface_eV",
    "e_ads_eV", "leash_max_strain_ang", "anchor_site_dist_ang",
    "min_ads_surface_dist_ang", "surface_max_disp_ang",
    "surface_disp_gt_0p5", "site_changed", "final_site_atoms",
    "elapsed_s", "failure",
]
BEST_FIELDS = [
    "substrate", "surface", "slab", "cocatalyst", "adsorbate", "reaction",
    "best_site", "site_type", "site_atoms", "multiplicity",
    "leash_reachable", "relax_route", "route_reason", "surface_relax_route",
    "e_ads_eV", "e_combined_eV", "e_surface_eV", "n_candidates",
    "n_converged", "n_reacted", "recon_check", "recon_dE_eV",
    "leash_max_strain_ang", "anchor_site_dist_ang",
    "surface_max_disp_ang", "surface_disp_gt_0p5", "site_changed",
    "final_site_atoms",
]


def relax(atoms, work, calcs, args, info, leash=None, surface_cons=None):
    """relax_with_route with the strains of the adsorbate leash and of the
    02b junction leash / substrate tether recorded."""
    def report(final):
        out = {}
        if leash is not None:
            out["leash_max_strain_ang"] = leash.max_strain(final)
        if surface_cons is not None:
            junction, tether, layer = surface_cons
            out["junction_leash_max_strain_ang"] = \
                junction.max_strain(final) if junction else None
            out["substrate_tether_max_strain_ang"] = \
                tether.max_strain(final) if tether else None
            if layer is not None:
                out["layer_restraint_max_strain_ang"] = \
                    layer.max_strain(final)
        return out
    return relax_with_route(atoms, work, calcs, info, fmax_uma=args.fmax,
                            max_steps=args.max_steps, redo=args.redo,
                            retry_unconverged=args.retry_unconverged,
                            retry_failed=args.retry_failed, report=report)


def gas_references(calcs, args):
    energies = {}
    for name in GAS_REFERENCES:
        work = os.path.join(GAS_DIR, name)
        s = relax(build_gas_reference(name), work, calcs, args,
                  {"name": name})
        print(f"  gas {name}: {s['status']} ({s.get('relax_route')}), "
              f"E={s.get('energy_eV')}", flush=True)
        if s["status"] != "converged":
            sys.exit(f"gas reference {name} is {s['status']}; see {work}")
        energies[name] = s["energy_eV"]
    write_json(os.path.join(GAS_DIR, "gas_references.json"), energies)
    return energies


def surface_constraints(surface_dir, args):
    return recorded_constraints(os.path.join(surface_dir, "status.json"),
                                args.no_junction_leash,
                                args.no_substrate_tether)


def _finished(status_path):
    if not os.path.isfile(status_path):
        return False
    try:
        return read_json(status_path).get("status") != "running"
    except Exception:
        return False


def stale_surfaces(substrate, surfaces, manifest, args):
    """Surfaces whose 03b clean surface is missing or was computed from
    another structure than the one 03a now uses (the old folder is
    deleted), and surfaces with an unfinished adsorption structure."""
    in_dir = step_dir(substrate, "ads_initial")
    out_dir = step_dir(substrate, "ads")
    out = []
    for surface in surfaces:
        rows = [r for r in manifest if r["surface"] == surface]
        if not rows:
            continue
        sc = read_json(os.path.join(in_dir, surface, rows[0]["adsorbate"],
                                    f"{rows[0]['site']}.json"))
        src_rel = sc["surface_source"]
        fp = fingerprint(os.path.join(STRUCTURE_DIR, src_rel))
        st_path = os.path.join(out_dir, surface, "surface", "status.json")
        if os.path.isfile(st_path):
            st = read_json(st_path)
            if st.get("source") == src_rel and \
                    st.get("source_fingerprint", fp) == fp:
                if all(_finished(os.path.join(out_dir, surface,
                                              r["adsorbate"], r["site"],
                                              "status.json"))
                       for r in rows):
                    continue
                print(f"[unfinished] {surface}: resuming", flush=True)
                out.append(surface)
                continue
            old = os.path.join(out_dir, surface)
            print(f"[stale] {surface}: computed from {st.get('source')}, "
                  f"now {src_rel}; removing {old}", flush=True)
            shutil.rmtree(old)
        out.append(surface)
    return out


def surface_atoms_obj(source, fixed, surface_cons):
    atoms = read(source)
    atoms.set_constraint([FixAtoms(indices=sorted(fixed))]
                         + [c.copy() for c in surface_cons if c])
    atoms.pbc = True
    return atoms


def run_surface(substrate, surface, cands, calcs, args):
    out_dir = step_dir(substrate, "ads")
    first = cands[0]["sidecar"]
    work = os.path.join(out_dir, surface, "surface")
    source = os.path.join(STRUCTURE_DIR, first["surface_source"])
    fp = fingerprint(source)
    old_path = os.path.join(work, "status.json")
    if os.path.isfile(old_path):
        old = read_json(old_path)
        if old.get("source") != first["surface_source"] or \
                old.get("source_fingerprint", fp) != fp:
            sys.exit(f"{work} was computed from another surface "
                     f"({old.get('source')}) than the one 03a now uses "
                     f"({first['surface_source']}); delete "
                     f"{os.path.join(out_dir, surface)} and run again (or "
                     f"use --stale-only)")
    surface_cons = surface_constraints(os.path.dirname(source), args)
    atoms = surface_atoms_obj(source, first["fixed_indices"], surface_cons)
    s = relax(atoms, work, calcs, args,
              {"name": f"{surface}/surface", "surface": surface,
               "source": first["surface_source"],
               "source_fingerprint": fp},
              surface_cons=surface_cons)
    print(f"\n=== {surface}: clean surface {s['status']} "
          f"({s.get('relax_route')}), E={s.get('energy_eV')}", flush=True)
    if s["status"] != "converged":
        print(f"  [skip] adsorption on {surface}: clean surface not "
              f"converged", flush=True)
        return
    for c in cands:
        sc = c["sidecar"]
        if args.skip_unreachable and not sc["leash_reachable"]:
            continue
        work = os.path.join(out_dir, surface, sc["adsorbate"], sc["site"])
        atoms = read(c["traj"])
        if atoms.get_chemical_symbols() != sc["symbols"]:
            raise RuntimeError(f"{c['traj']}: symbols differ from sidecar")
        leash = BondWindowLeash(sc["leash_pairs"], sc["leash_k"])
        atoms.set_constraint([FixAtoms(indices=sorted(sc["fixed_indices"])),
                              leash]
                             + [k.copy() for k in surface_cons if k])
        atoms.pbc = True
        r = relax(atoms, work, calcs, args, {"name": sc["name"]},
                  leash=leash, surface_cons=surface_cons)
        print(f"  {sc['adsorbate']:5s} {sc['site']:16s} {r['status']:11s} "
              f"({r.get('relax_route')}) steps={r.get('steps')} "
              f"E={r.get('energy_eV')}", flush=True)
        if r["status"] == "failed":
            print(f"    [FAILED] {r.get('failure')}", flush=True)


def anchor_geometry(final_traj, sc):
    atoms = read(final_traj)
    a = sc["anchor_index"]
    n = sc["n_surface"]
    d_site = [float(atoms.get_distance(i, a, mic=True))
              for i in sc["site_atoms"]]
    d_min = min(float(atoms.get_distances(i, list(range(n)), mic=True).min())
                for i in range(n, len(atoms)))
    return d_site, d_min


def reaction_check(final_traj, clean_traj, sc):
    """(bond, moved): '' or the reasons (see the module docstring)."""
    atoms = read(final_traj)
    clean = read(clean_traj)
    n = sc["n_surface"]
    sym = atoms.get_chemical_symbols()
    bonds = []
    for i in range(n, len(atoms)):
        d = atoms.get_distances(i, list(range(n)), mic=True)
        for j in np.where(d < BOND_SCALE * (covalent_radii[atoms.numbers[i]]
                                            + covalent_radii[atoms.numbers[
                                                :n]]))[0]:
            if sym[j] not in ("O", "H"):
                continue
            if sc["adsorbate"] == "H" and i == sc["anchor_index"] \
                    and sym[j] == "O":
                continue
            bonds.append(f"{sym[i]}{i}-{sym[j]}{j} {d[j]:.2f} A")
    across = z_image_text(atoms)
    if across:
        bonds.append(f"{ACROSS_VACUUM}: {across}")
    free = np.ones(n, dtype=bool)
    free[sc["fixed_indices"]] = False
    disp, _ = find_mic(atoms.positions[:n] - clean.positions, atoms.cell,
                       atoms.pbc)
    # H is left out: an OH group turning moves its H by about 1 A without
    # a reaction; H taken by the adsorbate is caught by the bond test
    heavy = np.array([x != "H" for x in sym[:n]])
    moved = np.where(free & heavy & (np.linalg.norm(disp, axis=1)
                                     > RECONSTRUCTION_ANG))[0]
    moved_txt = ""
    if len(moved):
        k = moved[np.argmax(np.linalg.norm(disp[moved], axis=1))]
        moved_txt = (f"{len(moved)} surface non-H atom(s) moved > "
                     f"{RECONSTRUCTION_ANG} A (max {sym[k]}{k} "
                     f"{np.linalg.norm(disp[k]):.2f} A)")
    return "; ".join(bonds), moved_txt


def quality_flags(final_traj, clean_traj, sc):
    """Extra columns (they do not change the most-stable-site choice):
    surface_max_disp_ang: largest displacement of a free surface atom from
      the 03b clean surface (all elements, minimum image); surface_disp_gt_0p5:
      above 0.5 A, the unphysical-relaxation displacement threshold of
      CatBench (Moon et al., Cell Rep. Phys. Sci. 6, 102968 (2025), Table
      4), there applied to DFT-relaxed starts.
    final_site_atoms: surface atoms bonded to the anchor in the final
      structure (BOND_SCALE x sum of covalent radii); site_changed: True if
      they do not contain every 03a site atom (the adsorbate left its
      site). CatBench's adsorbate-migration test (20 % bond-length change
      from a DFT-relaxed start) is not used, because the 03a starts are
      placement guesses."""
    atoms = read(final_traj)
    clean = read(clean_traj)
    n = sc["n_surface"]
    free = np.ones(n, dtype=bool)
    free[sc["fixed_indices"]] = False
    disp, _ = find_mic(atoms.positions[:n] - clean.positions, atoms.cell,
                       atoms.pbc)
    dmax = float(np.linalg.norm(disp, axis=1)[free].max())
    a = sc["anchor_index"]
    d = atoms.get_distances(a, list(range(n)), mic=True)
    lim = BOND_SCALE * (covalent_radii[atoms.numbers[a]]
                        + covalent_radii[atoms.numbers[:n]])
    bonded = [int(j) for j in np.where(d < lim)[0]]
    sym = atoms.get_chemical_symbols()
    return {"surface_max_disp_ang": f"{dmax:.3f}",
            "surface_disp_gt_0p5": dmax > 0.5,
            "site_changed": not set(sc["site_atoms"]) <= set(bonded),
            "final_site_atoms": " ".join(f"{sym[j]}@{j}" for j in bonded)}


def stripped_check(site_dir, e_clean):
    """(verdict, dE): 'passed' / 'rejected' / 'not checked' from
    <site_dir>/stripped; dE = E(stripped, relaxed) - E(clean surface)."""
    path = os.path.join(site_dir, "stripped", "status.json")
    if not os.path.isfile(path):
        return "not checked", None
    st = read_json(path)
    if st.get("status") != "converged" or e_clean is None:
        return "not checked", None
    de = float(st["energy_eV"]) - float(e_clean)
    return ("passed" if de >= -RECON_DE_TOL_EV else "rejected"), de


def candidate_rows(substrate, args):
    """Rows of candidates.csv and, per row, the data the energy test of
    check_reconstructions needs."""
    in_dir = step_dir(substrate, "ads_initial")
    out_dir = step_dir(substrate, "ads")
    gas_path = os.path.join(GAS_DIR, "gas_references.json")
    gas = read_json(gas_path) if os.path.isfile(gas_path) else None
    rows, meta = [], []
    for c in read_csv(os.path.join(in_dir, "manifest.csv")):
        surface, ads, site = c["surface"], c["adsorbate"], c["site"]
        site_dir = os.path.join(out_dir, surface, ads, site)
        st_path = os.path.join(site_dir, "status.json")
        surf_path = os.path.join(out_dir, surface, "surface", "status.json")
        if not os.path.isfile(st_path) or not os.path.isfile(surf_path):
            continue
        st = read_json(st_path)
        sc = read_json(os.path.join(in_dir, surface, ads, f"{site}.json"))
        surf = read_json(surf_path)
        row = {k: c.get(k) for k in CANDIDATE_FIELDS if k in c}
        row.update({"substrate": substrate,
                    "reaction": ADSORBATE_REACTION[ads],
                    "status": st["status"],
                    "relax_route": st.get("relax_route"),
                    "route_reason": st.get("route_reason"),
                    "steps": st.get("steps"),
                    "fmax_eV_ang": st.get("fmax_eV_ang"),
                    "e_combined_eV": st.get("energy_eV"),
                    "e_surface_eV": surf.get("energy_eV"),
                    "leash_max_strain_ang": st.get("leash_max_strain_ang"),
                    "elapsed_s": st.get("elapsed_s"),
                    "failure": st.get("failure")})
        bond = moved = ""
        if st["status"] in ("converged", "unconverged"):
            final_traj = os.path.join(site_dir, "final.traj")
            d_site, d_min = anchor_geometry(final_traj, sc)
            bond, moved = reaction_check(
                final_traj, os.path.join(out_dir, surface, "surface",
                                         "final.traj"), sc)
            verdict, de = ("", None)
            if moved:
                verdict, de = stripped_check(site_dir, surf.get("energy_eV"))
            row["recon_check"] = verdict
            row["recon_dE_eV"] = de
            row["reacted"] = bool(bond) or (bool(moved)
                                            and verdict != "passed")
            row["reaction_detail"] = "; ".join(
                x for x in (bond, moved and f"{moved} [energy test: "
                            f"{verdict}" + (f", dE {de:+.3f} eV" if de
                                            is not None else "") + "]")
                if x)
            row["anchor_site_dist_ang"] = " ".join(f"{d:.3f}" for d in d_site)
            row["min_ads_surface_dist_ang"] = f"{d_min:.3f}"
            row.update(quality_flags(
                final_traj, os.path.join(out_dir, surface, "surface",
                                         "final.traj"), sc))
        if gas and st.get("energy_eV") is not None and \
                surf.get("status") == "converged":
            row["e_ads_eV"] = adsorption_energy(ads, st["energy_eV"],
                                                surf["energy_eV"], gas)
        rows.append(row)
        meta.append({"site_dir": site_dir, "sidecar": sc, "bond": bond,
                     "moved": moved})
    return rows, meta


def check_reconstructions(substrate, calcs, args):
    """Energy test of the "moved" candidates, only as far as the most
    stable site needs it (previous 03b): per surface x adsorbate, the
    converged candidates without an adsorbate-O/H bond in order of E_ads;
    the first one without moved atoms, or whose test passes, is the most
    stable site and the search stops there."""
    rows, meta = candidate_rows(substrate, args)
    rargs = argparse.Namespace(**vars(args))
    rargs.fmax = UMA_FMAX
    groups = {}
    for r, m in zip(rows, meta):
        if r["status"] == "converged" and r.get("e_ads_eV") is not None \
                and not m["bond"]:
            groups.setdefault((r["surface"], r["adsorbate"]), []).append(
                (r, m))
    n_run = 0
    cons_cache = {}
    for (surface, ads), cands in sorted(groups.items()):
        for r, m in sorted(cands, key=lambda x: x[0]["e_ads_eV"]):
            if not m["moved"] or r["recon_check"] == "passed":
                break
            if r["recon_check"] == "rejected":
                continue
            sc = m["sidecar"]
            src_dir = os.path.dirname(os.path.join(STRUCTURE_DIR,
                                                   sc["surface_source"]))
            if src_dir not in cons_cache:
                cons_cache[src_dir] = surface_constraints(src_dir, args)
            surface_cons = cons_cache[src_dir]
            part = read(os.path.join(m["site_dir"], "final.traj"))
            part = part[:sc["n_surface"]]
            part.set_constraint([FixAtoms(indices=sorted(
                sc["fixed_indices"]))] + [c.copy() for c in surface_cons
                                          if c])
            part.pbc = True
            relax(part, os.path.join(m["site_dir"], "stripped"), calcs,
                  rargs, {"name": f"{sc['name']}/stripped",
                          "source": f"{sc['name']}/final.traj"},
                  surface_cons=surface_cons)
            n_run += 1
            verdict, de = stripped_check(m["site_dir"], r["e_surface_eV"])
            print(f"  [energy test] {sc['name']}: {verdict}"
                  + (f", dE {de:+.3f} eV" if de is not None else ""),
                  flush=True)
            if verdict == "passed":
                break
    print(f"energy test: {n_run} surface relaxation(s)", flush=True)


def summarize(substrate, args):
    out_dir = step_dir(substrate, "ads")
    rows, _ = candidate_rows(substrate, args)
    write_csv(os.path.join(out_dir, "candidates.csv"), rows,
              CANDIDATE_FIELDS)
    best = []
    groups = {}
    for r in rows:
        groups.setdefault((r["surface"], r["adsorbate"]), []).append(r)
    for (surface, ads), rs in groups.items():
        ok = [r for r in rs if r["status"] == "converged"
              and not r.get("reacted") and r.get("e_ads_eV") is not None]
        if not ok:
            continue
        b = min(ok, key=lambda r: r["e_ads_eV"])
        surf = read_json(os.path.join(out_dir, surface, "surface",
                                      "status.json"))
        best.append({"substrate": substrate, "surface": surface,
                     "slab": b["slab"], "cocatalyst": b["cocatalyst"],
                     "adsorbate": ads, "reaction": b["reaction"],
                     "best_site": b["site"], "site_type": b["site_type"],
                     "site_atoms": b["site_atoms"],
                     "multiplicity": b.get("multiplicity"),
                     "leash_reachable": b.get("leash_reachable"),
                     "relax_route": b.get("relax_route"),
                     "route_reason": b.get("route_reason"),
                     "surface_relax_route": surf.get("relax_route"),
                     "e_ads_eV": b["e_ads_eV"],
                     "e_combined_eV": b["e_combined_eV"],
                     "e_surface_eV": b["e_surface_eV"],
                     "n_candidates": len(rs),
                     "n_converged": sum(r["status"] == "converged"
                                        for r in rs),
                     "n_reacted": sum(bool(r.get("reacted")) for r in rs),
                     "recon_check": b.get("recon_check"),
                     "recon_dE_eV": b.get("recon_dE_eV"),
                     "leash_max_strain_ang": b["leash_max_strain_ang"],
                     "anchor_site_dist_ang": b["anchor_site_dist_ang"],
                     "surface_max_disp_ang": b.get("surface_max_disp_ang"),
                     "surface_disp_gt_0p5": b.get("surface_disp_gt_0p5"),
                     "site_changed": b.get("site_changed"),
                     "final_site_atoms": b.get("final_site_atoms")})
    order = {a: i for i, a in enumerate(ADSORBATE_ORDER)}
    best.sort(key=lambda r: (r["surface"], order[r["adsorbate"]]))
    path = os.path.join(out_dir, "best_sites.csv")
    write_csv(path, best, BEST_FIELDS)
    print(f"\n{substrate}: {len(rows)} candidates -> "
          f"{os.path.join(out_dir, 'candidates.csv')}; {len(best)} of "
          f"{len(groups)} surface x adsorbate -> {path}")


def parse_args(argv):
    p = argparse.ArgumentParser(description="UMA adsorption calculations")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true")
    target.add_argument("--substrates", nargs="+")
    p.add_argument("--surfaces", nargs="+", default=None,
                   help="only these surfaces (default: every surface of the "
                        "03a manifest)")
    p.add_argument("--summary-only", action="store_true",
                   help="only rebuild candidates.csv and best_sites.csv")
    p.add_argument("--adsorbates", nargs="+", default=ADSORBATE_ORDER,
                   choices=ADSORBATE_ORDER)
    p.add_argument("--site-types", nargs="+",
                   default=["top", "bridge", "hollow"],
                   choices=["top", "bridge", "hollow"])
    p.add_argument("--skip-unreachable", action="store_true",
                   help="skip sites whose leash window cannot be met "
                        "(03a leash_reachable = False)")
    p.add_argument("--no-junction-leash", action="store_true")
    p.add_argument("--no-substrate-tether", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fmax", type=float, default=UMA_FMAX)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--retry-unconverged", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--check-only", action="store_true",
                   help="no relaxations of adsorption structures: only the "
                        "energy test of moved candidates and the summary")
    p.add_argument("--stale-only", action="store_true",
                   help="compute only surfaces whose clean surface is "
                        "missing or changed (old results deleted) or that "
                        "have unfinished structures (resumed)")
    p.add_argument("--only-retry", action="store_true",
                   help="with --retry-unconverged / --retry-failed: compute "
                        "only those structures; summary once at the end")
    p.add_argument("--redo", action="store_true",
                   help="ignore previous status.json (trajectories are "
                        "still resumed)")
    return p.parse_args(argv)


def run_substrate(sub, calcs, args):
    in_dir = step_dir(sub, "ads_initial")
    mpath = os.path.join(in_dir, "manifest.csv")
    if not os.path.isfile(mpath):
        print(f"[skip] {sub}: {mpath} not found (run 03a)")
        return
    os.makedirs(step_dir(sub, "ads"), exist_ok=True)
    if args.summary_only:
        summarize(sub, args)
        return
    manifest = read_csv(mpath)
    all_surfaces = sorted({r["surface"] for r in manifest})
    surfaces = args.surfaces or all_surfaces
    unknown = [s for s in surfaces if s not in all_surfaces]
    if unknown:
        sys.exit(f"Not in the 03a manifest of {sub}: {unknown}")
    if args.check_only:
        check_reconstructions(sub, calcs, args)
        summarize(sub, args)
        return
    if args.stale_only:
        surfaces = stale_surfaces(sub, surfaces, manifest, args)
        print(f"--stale-only: {len(surfaces)} surface(s) to compute: "
              f"{', '.join(surfaces) or '-'}", flush=True)
    retry = ({"unconverged"} if args.retry_unconverged else set()) | \
        ({"failed"} if args.retry_failed else set())
    if args.only_retry and not retry:
        sys.exit("--only-retry needs --retry-unconverged and/or "
                 "--retry-failed")
    work = {}
    out_dir = step_dir(sub, "ads")
    for r in manifest:
        if r["surface"] not in surfaces or r["adsorbate"] not in \
                args.adsorbates or r["site_type"] not in args.site_types:
            continue
        if args.only_retry:
            st = os.path.join(out_dir, r["surface"], r["adsorbate"],
                              r["site"], "status.json")
            if not (os.path.isfile(st)
                    and read_json(st).get("status") in retry):
                continue
        base = os.path.join(in_dir, r["surface"], r["adsorbate"], r["site"])
        work.setdefault(r["surface"], []).append(
            {"traj": base + ".traj", "sidecar": read_json(base + ".json")})
    n = sum(len(v) for v in work.values())
    print(f"{sub}: {n} adsorption structure(s) on {len(work)} surface(s)"
          + (f" with status {sorted(retry)}" if args.only_retry else ""),
          flush=True)
    for surface in surfaces:
        if surface in work:
            run_surface(sub, surface, work[surface], calcs, args)
            if not (args.only_retry or args.stale_only):
                summarize(sub, args)
    check_reconstructions(sub, calcs, args)
    summarize(sub, args)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    calcs = None if args.summary_only else Calculators(device=args.device)
    if calcs is not None:
        os.makedirs(GAS_DIR, exist_ok=True)
        gas_references(calcs, args)
    for sub in (cfg.ready_in_order() if args.all else args.substrates):
        cfg.get(sub)
        run_substrate(sub, calcs, args)


if __name__ == "__main__":
    main()
