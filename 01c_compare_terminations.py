# -*- coding: utf-8 -*-
"""
01c_compare_terminations.py -- choose the termination of a substrate whose
termination is "auto" in config/substrates.py (two complementary
terminations X and Y of an AO / BO2-type stacking, e.g. CaTiO3 (001): CaO
and TiO2) from UMA surface energies (specification 3.2).

Run in uma_env (MACE, if needed, runs in mace_env by itself):
  python 01c_compare_terminations.py --substrates CaTiO3

Method
------
  Two symmetric slabs are cut from the 00b bulk with the slab settings of
  the substrate (same normal, in-plane repeats and plane types), with
  N_SYM = 7 planes: X/Y/X/Y/X/Y/X and Y/X/Y/X/Y/X/Y. Together they contain
  the planes of 7 bulk units (non-stoichiometric each, stoichiometric as a
  pair), so
    cleavage energy  E_cl = [E_u(X) + E_u(Y) - n_fu E_bulk] / (4 A)
  (unrelaxed slab energies E_u, n_fu formula units in both slabs, E_bulk
  per formula unit from 00b, area A; four surfaces, shared equally by the
  two terminations), and for each termination
    relaxation energy E_rel(T) = [E_r(T) - E_u(T)] / (2 A)
    surface energy    E_s(T)   = E_cl + E_rel(T).
  The middle plane of each slab is fixed (FixAtoms); both surfaces relax.
  UMA uma-s-1p2 / oc22 (calculators.py route, fmax 0.002 eV/A), pbc
  (True, True, True), 15 A vacuum in total. The termination with the lower
  E_s becomes the top plane of the 01a slab, the other one its bottom
  plane. (This is the usual cleavage + relaxation scheme for the two
  complementary (001) terminations of an ABO3 perovskite; it does not need
  chemical potentials. Its agreement with any particular paper was not
  checked here.)

Output (structure/<substrate>/slab_terminations/)
-------------------------------------------------
  <X>/, <Y>/ (unrelaxed slab, route folders), and
  structure/<substrate>/slab_initial/termination.json (top, bottom, the
  energies), read by 01a. An existing decision is kept unless --redo.
"""

import argparse
import os
import sys

import numpy as np
from ase.constraints import FixAtoms
from ase.io import read, write

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import importlib.util  # noqa: E402

import substrates as cfg  # noqa: E402
from adsorbates import model_energy  # noqa: E402
from calculators import (MAX_STEPS, UMA_FMAX, Calculators,  # noqa: E402
                         relax_with_route)
from common import read_json, step_dir, write_json  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "slabs01a", os.path.join(ROOT, "01a_build_slabs.py"))
slabs01a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(slabs01a)

N_SYM = 7
EV_A2_TO_J_M2 = 16.02176634


def symmetric_slab(bulk, sconf, outer, inner):
    sc = dict(sconf)
    sc.update({"top": outer, "bottom": outer, "n_layers": N_SYM,
               "n_fixed_layers": 0, "allow_nonstoichiometric": True})
    slab, info = slabs01a.build_slab(bulk, sc)
    if info["layer_types"][1] != inner:
        raise RuntimeError(f"unexpected stacking {info['layer_types']}")
    mid = [i for i, li in enumerate(info["layer_index"]) if li == N_SYM // 2]
    slab.set_constraint(FixAtoms(indices=mid))
    slab.pbc = True
    return slab, info


def main(argv=None):
    p = argparse.ArgumentParser(description="Choose the termination from "
                                            "UMA surface energies")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true",
                        help="every substrate with termination 'auto'")
    target.add_argument("--substrates", nargs="+")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fmax", type=float, default=UMA_FMAX)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--redo", action="store_true",
                   help="decide again even if termination.json exists")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    names = ([s for s in cfg.ready_in_order()
              if cfg.get(s)["termination"] == "auto"]
             if args.all else args.substrates)
    calcs = None
    for name in names:
        conf = cfg.get(name)
        if conf["termination"] != "auto":
            print(f"[skip] {name}: termination is {conf['termination']!r}, "
                  f"not 'auto'")
            continue
        out = slabs01a.termination_path(name)
        if os.path.isfile(out) and not args.redo:
            d = read_json(out)
            print(f"[skip] {name}: decided {d['top']} ({out})")
            continue
        x, y = conf["termination_candidates"]
        bdir = step_dir(name, "bulk")
        bulk_cif = os.path.join(bdir, f"{name}_bulk_{cfg.BULK_TASK}.cif")
        bulk_json = os.path.join(bdir, f"{name}_bulk_{cfg.BULK_TASK}.json")
        if not os.path.isfile(bulk_json):
            print(f"[skip] {name}: {bulk_json} not found (run 00b)")
            continue
        e_fu = read_json(bulk_json)["energy_per_fu_eV"]
        bulk = slabs01a.load_bulk(bulk_cif)
        if calcs is None:
            calcs = Calculators(device=args.device)
        wdir = os.path.join(step_dir(name, "bulk"), os.pardir,
                            "slab_terminations")
        wdir = os.path.abspath(wdir)
        res = {}
        b_site = conf["slab"]["anchor_element"]
        n_fu = 0
        for outer, inner in ((x, y), (y, x)):
            slab, info = symmetric_slab(bulk, conf["slab"], outer, inner)
            work = os.path.join(wdir, outer)
            os.makedirs(work, exist_ok=True)
            write(os.path.join(work, "unrelaxed.cif"), slab)
            area = float(np.linalg.norm(np.cross(slab.cell[0], slab.cell[1])))
            n_fu += slab.get_chemical_symbols().count(b_site)
            probe = slab.copy()
            probe.calc = calcs.uma()
            import torch
            with torch.no_grad():
                e_u = model_energy(probe)
            st = relax_with_route(
                slab, work, calcs,
                {"name": f"{name}/termination/{outer}", "substrate": name,
                 "outer_planes": outer, "layer_types": info["layer_types"]},
                fmax_uma=args.fmax, max_steps=args.max_steps)
            if st["status"] != "converged":
                sys.exit(f"{name}: {outer}-terminated slab is {st['status']}"
                         f" ({work}); cannot decide")
            res[outer] = {"E_unrelaxed_eV": e_u, "E_relaxed_eV":
                          st["energy_eV"], "area_A2": area,
                          "relax_route": st.get("relax_route"),
                          "formula": slab.get_chemical_formula()}
            print(f"  {name} {outer}-terminated ({slab.get_chemical_formula()}"
                  f"): E_u = {e_u:.4f}, E_r = {st['energy_eV']:.4f} eV",
                  flush=True)
        area = res[x]["area_A2"]
        e_cl = (res[x]["E_unrelaxed_eV"] + res[y]["E_unrelaxed_eV"]
                - n_fu * e_fu) / (4.0 * area)
        es = {}
        for t in (x, y):
            e_rel = (res[t]["E_relaxed_eV"] - res[t]["E_unrelaxed_eV"]) \
                / (2.0 * area)
            res[t]["relaxation_J_m2"] = e_rel * EV_A2_TO_J_M2
            es[t] = (e_cl + e_rel) * EV_A2_TO_J_M2
        top = min(es, key=es.get)
        bottom = y if top == x else x
        os.makedirs(os.path.dirname(out), exist_ok=True)
        write_json(out, {
            "substrate": name, "top": top, "bottom": bottom,
            "surface_energy_J_m2": {t: round(v, 4) for t, v in es.items()},
            "cleavage_J_m2": e_cl * EV_A2_TO_J_M2,
            "n_formula_units": n_fu, "bulk_energy_per_fu_eV": e_fu,
            "slabs": res, "n_planes": N_SYM,
            "settings": calcs.settings(),
            "method": "E_s = E_cl + E_rel (symmetric slabs, see 01c)"})
        print(f"{name}: surface energies "
              + ", ".join(f"{t} {v:.3f} J/m^2" for t, v in es.items())
              + f" -> top {top}, bottom {bottom} ({out})", flush=True)


if __name__ == "__main__":
    main()
