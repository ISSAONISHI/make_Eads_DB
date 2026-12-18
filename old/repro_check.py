# -*- coding: utf-8 -*-
# 吸着構造の緩和を同じ初期構造から数回やり直し、吸着エネルギーの再現性を調べる道具
# 旧構成（module/, 番号付きの旧スクリプト 03b）向けのまま保管している。現在の eads/ では、import を直さないと動かない
"""
tools/repro_check.py -- are the 03b adsorption relaxations reproducible?
Reruns some 03b adsorption structures several times from the same 03a
start, with the same model, constraints and settings, and compares the
adsorption energies (reproduction-failure test of CatBench: three
independent relaxations, failure if the adsorption energies spread over
more than 0.2 eV; Moon et al., Cell Rep. Phys. Sci. 6, 102968 (2025),
Table 4).

Run in uma_env after 03b:
  python tools\\repro_check.py --substrate NaTaO3
  python tools\\repro_check.py --substrate NaTaO3 --surfaces NaTaO3_f001_Cr2O3 --per-surface 5 --repeats 3

Selection: per surface (default: every surface with 03b results), up to
--per-surface converged, non-reacted candidates of candidates.csv, drawn
at random (--seed). Each is relaxed --repeats times (route of
calculators.py, as 03b) in structure/<substrate>/repro/<surface>/
<adsorbate>/<site>/run<k>/. The clean surface and gas energies are the
03b ones, so the spread of the adsorption energies equals the spread of
the adsorbed-structure energies. The 03b result itself is listed as run 0.

Output: structure/<substrate>/repro/repro.csv (one row per run) and a
summary per structure (spread = max - min over run 0 .. repeats, failure if
above --threshold, 0.2 eV).
"""

import argparse
import importlib.util
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "module"))
from ase.constraints import FixAtoms  # noqa: E402
from ase.io import read  # noqa: E402

from adsorbates import BondWindowLeash, adsorption_energy  # noqa: E402
from calculators import MAX_STEPS, UMA_FMAX, Calculators  # noqa: E402
from common import (GAS_DIR, STRUCTURE_DIR, read_csv, read_json,  # noqa: E402
                    step_dir, write_csv)
from relax import fingerprint  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "relax03b", os.path.join(ROOT, "03b_relax_adsorption.py"))
relax03b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(relax03b)

FIELDS = ["surface", "adsorbate", "site", "run", "status", "relax_route",
          "steps", "energy_eV", "e_ads_eV"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--substrate", required=True)
    p.add_argument("--surfaces", nargs="+", default=None)
    p.add_argument("--per-surface", type=int, default=2)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.2,
                   help="eV; spread above this is a reproduction failure")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    sub = args.substrate
    ads_dir = step_dir(sub, "ads")
    in_dir = step_dir(sub, "ads_initial")
    out_dir = os.path.join(os.path.dirname(ads_dir), "repro")
    cands = [r for r in read_csv(os.path.join(ads_dir, "candidates.csv"))
             if r["status"] == "converged" and r.get("reacted") == "False"
             and r.get("e_ads_eV")]
    surfaces = args.surfaces or sorted({r["surface"] for r in cands})
    rng = random.Random(args.seed)
    chosen = []
    for s in surfaces:
        # the 03b results must come from the surface 03a uses now (e.g. not
        # between 03a --changed-only and 03b --stale-only)
        rows0 = [r for r in cands if r["surface"] == s]
        if not rows0:
            continue
        sc0 = read_json(os.path.join(in_dir, s, rows0[0]["adsorbate"],
                                     f"{rows0[0]['site']}.json"))
        st0 = read_json(os.path.join(ads_dir, s, "surface", "status.json"))
        fp = fingerprint(os.path.join(STRUCTURE_DIR, sc0["surface_source"]))
        if st0.get("source") != sc0["surface_source"] or \
                st0.get("source_fingerprint") != fp:
            print(f"[skip] {s}: its 03b results were computed from another "
                  f"surface than the one 03a uses now (run 03b "
                  f"--stale-only first)", flush=True)
            continue
        rows = [r for r in cands if r["surface"] == s]
        rng.shuffle(rows)
        chosen += rows[:args.per_surface]
    print(f"{len(chosen)} structure(s) x {args.repeats} run(s)", flush=True)
    gas = read_json(os.path.join(GAS_DIR, "gas_references.json"))
    rargs = argparse.Namespace(fmax=UMA_FMAX, max_steps=MAX_STEPS,
                               redo=False, retry_unconverged=False,
                               retry_failed=False, no_junction_leash=False,
                               no_substrate_tether=False)
    calcs = Calculators(device=args.device)
    rows, summary = [], []
    for c in chosen:
        surface, ads, site = c["surface"], c["adsorbate"], c["site"]
        sc = read_json(os.path.join(in_dir, surface, ads, f"{site}.json"))
        surf = read_json(os.path.join(ads_dir, surface, "surface",
                                      "status.json"))
        src_dir = os.path.dirname(os.path.join(STRUCTURE_DIR,
                                               sc["surface_source"]))
        surface_cons = relax03b.surface_constraints(src_dir, rargs)
        e_list = [float(c["e_ads_eV"])]
        rows.append({"surface": surface, "adsorbate": ads, "site": site,
                     "run": 0, "status": c["status"],
                     "relax_route": c.get("relax_route"),
                     "steps": c.get("steps"),
                     "energy_eV": c.get("e_combined_eV"),
                     "e_ads_eV": c["e_ads_eV"]})
        for k in range(1, args.repeats + 1):
            atoms = read(os.path.join(in_dir, surface, ads, f"{site}.traj"))
            leash = BondWindowLeash(sc["leash_pairs"], sc["leash_k"])
            atoms.set_constraint(
                [FixAtoms(indices=sorted(sc["fixed_indices"])), leash]
                + [x.copy() for x in surface_cons if x])
            atoms.pbc = True
            work = os.path.join(out_dir, surface, ads, site, f"run{k}")
            st = relax03b.relax(atoms, work, calcs, rargs,
                                {"name": f"{sc['name']}/run{k}"},
                                leash=leash, surface_cons=surface_cons)
            e_ads = (adsorption_energy(ads, st["energy_eV"],
                                       surf["energy_eV"], gas)
                     if st["status"] == "converged" else None)
            if e_ads is not None:
                e_list.append(e_ads)
            rows.append({"surface": surface, "adsorbate": ads, "site": site,
                         "run": k, "status": st["status"],
                         "relax_route": st.get("relax_route"),
                         "steps": st.get("steps"),
                         "energy_eV": st.get("energy_eV"), "e_ads_eV": e_ads})
        spread = max(e_list) - min(e_list)
        summary.append((surface, ads, site, len(e_list), spread))
        print(f"  {surface} {ads} {site}: E_ads "
              + " ".join(f"{e:.4f}" for e in e_list)
              + f" -> spread {spread:.4f} eV"
              + ("  [FAILURE]" if spread > args.threshold else ""),
              flush=True)
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "repro.csv"), rows, FIELDS)
    n_fail = sum(s[4] > args.threshold for s in summary)
    print(f"\n{len(summary)} structure(s); spread above {args.threshold} eV: "
          f"{n_fail}; largest spread "
          f"{max((s[4] for s in summary), default=0.0):.4f} eV -> "
          f"{os.path.join(out_dir, 'repro.csv')}")


if __name__ == "__main__":
    main()
