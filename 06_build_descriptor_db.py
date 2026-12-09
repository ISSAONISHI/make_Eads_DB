# -*- coding: utf-8 -*-
"""
06_build_descriptor_db.py -- the descriptor database: one row per surface
(substrate x cocatalyst) with the seven adsorption energies, the energy
barrier descriptors derived from them and, where computed, the NEB
barriers of 05 (added 2026-12-03). Reads files only (standard library; any
environment).

  python 06_build_descriptor_db.py
  python 06_build_descriptor_db.py --substrates NaTaO3 SrTiO3
  python 06_build_descriptor_db.py --oer-total 4.92

Input: db/adsorption_energy_db.csv (04) and, if present,
structure/<substrate>/neb/summary.csv (05).

Columns
-------
  substrate, facet, termination, slab, surface, cocatalyst, cocatalyst_type
  E_<ads>      adsorption energy [eV] of ads = CO2, COOH, CO, H, OH, O, OOH
               (04 E_ads_eV: CHE references CO2 / H2 / H2O, electronic
               energies, no ZPE / entropy / -eU terms)
  src_<ads>    04 src of that value (own / filled:<M> / reacted / missing)
  n_own, n_filled, n_reacted, n_missing   counts of the seven src values
  Energy barrier descriptors (the largest step energy of a reaction, the
  formulas of the descriptor script 01_吸着エネルギー記述子構築.py vol2 /
  vol5; empty when an adsorption energy they need is missing):
    OER (H2O -> *OH -> *O -> *OOH -> O2; Rossmeisl et al., J. Electroanal.
    Chem. 607, 83 (2007); Man et al., ChemCatChem 3, 1159 (2011)):
      OER_dE1 = E_OH            OER_dE2 = E_O - E_OH
      OER_dE3 = E_OOH - E_O     OER_dE4 = --oer-total - E_OOH
      OER_dEmax   = max(dE1, dE2, dE3)   three steps, as the descriptor
                    script; OER_step: the step that is the largest (1-3)
      OER_dEmax4  = max(dE1, dE2, dE3, dE4)   four steps (the O2 release
                    step included); OER_step4 (1-4)
      --oer-total (default 4.92 eV) is the free energy of 2 H2O -> O2 +
      2 H2 (4 x 1.23 eV), the value the cited analyses use for the sum of
      the four steps instead of a computed O2 energy. E_<ads> here carry no
      ZPE / entropy terms, so dE4 mixes a free energy with electronic
      energies: an approximation, kept in separate columns.
    CO2RR (CO2 -> *COOH -> *CO):
      CO2RR_dE1 = E_COOH - E_CO2    CO2RR_dE2 = E_CO - E_COOH
      CO2RR_dEmax = max(dE1, dE2); CO2RR_step (1-2)
    HER: HER_absE = |E_H| (Norskov et al., J. Electrochem. Soc. 152, J23
      (2005))
    competition of CO2 reduction and H2 evolution (Bagger et al.,
    ChemPhysChem 18, 3266 (2017)):
      dE_COOH_H = E_COOH - E_H      dE_CO_H = E_CO - E_H
  layer_collapsed, layer_restrained   04 columns of the surface
  NEB barriers (05_neb_barriers.py; empty when not computed), per reaction
  R = OH_formation (O* + H* -> OH*), H2O_formation (OH* + H* -> H2O*),
  O2_dissociation (O2* -> 2 O*):
    Ea_<R>       forward barrier [eV]: highest image - initial state
    Ea_rev_<R>   reverse barrier [eV]: highest image - final state
    dE_<R>       reaction energy [eV]: final - initial state
    neb_<R>      status of the NEB (converged / unconverged / no_barrier /
                 the reason it was not run)

Output: db/descriptor_db.csv
"""

import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
from common import DB_CSV, DB_DIR, STRUCTURE_DIR  # noqa: E402

ADS = ["CO2", "COOH", "CO", "H", "OH", "O", "OOH"]
NEB_REACTIONS = ["OH_formation", "H2O_formation", "O2_dissociation"]
OER_TOTAL_EV = 4.92
OUT_CSV = os.path.join(DB_DIR, "descriptor_db.csv")

FIELDS = (["substrate", "facet", "termination", "slab", "surface",
           "cocatalyst", "cocatalyst_type"]
          + [f"E_{a}" for a in ADS] + [f"src_{a}" for a in ADS]
          + ["n_own", "n_filled", "n_reacted", "n_missing",
             "OER_dE1", "OER_dE2", "OER_dE3", "OER_dE4", "OER_dEmax",
             "OER_step", "OER_dEmax4", "OER_step4",
             "CO2RR_dE1", "CO2RR_dE2", "CO2RR_dEmax", "CO2RR_step",
             "HER_absE", "dE_COOH_H", "dE_CO_H",
             "layer_collapsed", "layer_restrained"]
          + [f"{p}_{r}" for r in NEB_REACTIONS
             for p in ("Ea", "Ea_rev", "dE", "neb")])


def barrier_descriptors(e, oer_total=OER_TOTAL_EV):
    """Energy barrier descriptors from {adsorbate: E_ads or None} (see the
    module docstring); a descriptor is left out when a value it needs is
    None."""
    out = {}

    def have(*names):
        return all(e.get(n) is not None for n in names)

    if have("OH", "O", "OOH"):
        steps = [e["OH"], e["O"] - e["OH"], e["OOH"] - e["O"],
                 oer_total - e["OOH"]]
        out.update({f"OER_dE{i + 1}": v for i, v in enumerate(steps)})
        out["OER_dEmax"] = max(steps[:3])
        out["OER_step"] = steps[:3].index(out["OER_dEmax"]) + 1
        out["OER_dEmax4"] = max(steps)
        out["OER_step4"] = steps.index(out["OER_dEmax4"]) + 1
    if have("CO2", "COOH", "CO"):
        steps = [e["COOH"] - e["CO2"], e["CO"] - e["COOH"]]
        out.update({"CO2RR_dE1": steps[0], "CO2RR_dE2": steps[1],
                    "CO2RR_dEmax": max(steps)})
        out["CO2RR_step"] = steps.index(out["CO2RR_dEmax"]) + 1
    if have("H"):
        out["HER_absE"] = abs(e["H"])
    if have("COOH", "H"):
        out["dE_COOH_H"] = e["COOH"] - e["H"]
    if have("CO", "H"):
        out["dE_CO_H"] = e["CO"] - e["H"]
    return out


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def neb_results(substrates):
    """{(substrate, surface, reaction): 05 summary row}."""
    out = {}
    for sub in substrates:
        path = os.path.join(STRUCTURE_DIR, sub, "neb", "summary.csv")
        if os.path.isfile(path):
            for r in read_rows(path):
                out[(sub, r["surface"], r["reaction"])] = r
    return out


def build(db_rows, neb, oer_total):
    order, grouped = [], {}
    for r in db_rows:
        key = (r["substrate"], r["surface"])
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(r)
    rows = []
    for key in order:
        rs = grouped[key]
        first = rs[0]
        coc = first["cocatalyst"]
        surface = first["surface"]
        slab = surface[:-len(coc) - 1] if surface.endswith("_" + coc) \
            else surface
        row = {k: first.get(k, "") for k in
               ("substrate", "facet", "termination", "surface", "cocatalyst",
                "cocatalyst_type", "layer_collapsed", "layer_restrained")}
        row["slab"] = slab
        e = {}
        for r in rs:
            a = r["adsorbate"]
            e[a] = float(r["E_ads_eV"]) if r.get("E_ads_eV") not in (
                None, "") else None
            row[f"E_{a}"] = "" if e[a] is None else e[a]
            row[f"src_{a}"] = r.get("src", "")
        srcs = [row.get(f"src_{a}", "missing") for a in ADS]
        row["n_own"] = sum(s == "own" for s in srcs)
        row["n_filled"] = sum(s.startswith("filled") for s in srcs)
        row["n_reacted"] = sum(s == "reacted" for s in srcs)
        row["n_missing"] = sum(s in ("missing", "") for s in srcs)
        row.update(barrier_descriptors(e, oer_total))
        for reac in NEB_REACTIONS:
            n = neb.get((first["substrate"], surface, reac))
            if n:
                row.update({f"Ea_{reac}": n.get("Ea_forward_eV", ""),
                            f"Ea_rev_{reac}": n.get("Ea_reverse_eV", ""),
                            f"dE_{reac}": n.get("dE_eV", ""),
                            f"neb_{reac}": n.get("status", "")})
        rows.append(row)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Build the descriptor DB")
    p.add_argument("--substrates", nargs="+", default=None,
                   help="default: every substrate of the adsorption DB")
    p.add_argument("--db", default=DB_CSV)
    p.add_argument("--out", default=OUT_CSV)
    p.add_argument("--oer-total", type=float, default=OER_TOTAL_EV,
                   help="sum of the four OER steps (eV) used for OER_dE4")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    if not os.path.isfile(args.db):
        sys.exit(f"{args.db} not found (run 04_build_db_csv.py)")
    db_rows = read_rows(args.db)
    if args.substrates:
        db_rows = [r for r in db_rows if r["substrate"] in args.substrates]
    subs = sorted({r["substrate"] for r in db_rows})
    rows = build(db_rows, neb_results(subs), args.oer_total)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for sub in subs:
        rs = [r for r in rows if r["substrate"] == sub]
        n_oer = sum("OER_dEmax" in r for r in rs)
        n_co2 = sum("CO2RR_dEmax" in r for r in rs)
        n_neb = sum(any(r.get(f"neb_{x}") for x in NEB_REACTIONS)
                    for r in rs)
        print(f"{sub}: {len(rs)} surfaces (OER descriptors {n_oer}, CO2RR "
              f"{n_co2}, with NEB results {n_neb})")
    print(f"{len(rows)} rows -> {args.out} (OER_dE4 = {args.oer_total} eV "
          f"- E_OOH)")


if __name__ == "__main__":
    main()
