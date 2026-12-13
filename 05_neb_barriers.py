# -*- coding: utf-8 -*-
"""
05_neb_barriers.py -- reaction barriers of surface reactions by the nudged
elastic band (NEB) method with UMA (added 2026-12-03): the steps of the
reverse reaction of water splitting (water formation from adsorbed O and
H) and O2 dissociation, to compare a metal with its Cr-modified surfaces.

Run in uma_env (MACE, if an end-point relaxation needs it, runs in
mace_env by itself):
  python 05_neb_barriers.py --validate
  python 05_neb_barriers.py --validate --metals Pt Rh --task oc20
  python 05_neb_barriers.py --substrate NaTaO3
  python 05_neb_barriers.py --substrate NaTaO3 --surfaces Rh CrOx-on-Rh --reactions OH_formation
  python 05_neb_barriers.py --substrate NaTaO3 --summary-only

Reactions (--reactions; neutral slabs: chemical surface reactions without
an electrode potential; proton-electron transfer barriers are outside the
scope, see Chan and Norskov, J. Phys. Chem. Lett. 6, 2663 (2015))
  OH_formation     O* + H*  -> OH*      (water formation, step 1)
  H2O_formation    OH* + H* -> H2O*     (water formation, step 2)
  O2_dissociation  O2*      -> 2 O*

Surfaces
--------
  --substrate S [--surfaces ...]: surfaces of the pipeline (cocatalyst or
    surface names; default: the Cr family, M / CrOx-on-M / Cr2O3-on-M /
    M-on-Cr2O3 for M = Rh, Au, Ag). Needs the 03a / 03b results. Sites: the
    site set of the 03b most stable site of the base adsorbate (the M
    atoms for the Cr-modified surfaces, as in 03a). Constraints as 03b
    without the adsorbate leash: FixAtoms, junction leash, substrate
    tether and (restrained surfaces) the layer restraint.
  --validate: clean fcc(111) slabs of --metals (default Pt Rh), to compare
    UMA with DFT values of the literature before trusting the barriers:
    bulk lattice constant relaxed with UMA, 3 x 3 cell, 4 layers (bottom 2
    fixed), 10 A vacuum on each side; the base adsorbate on the top /
    bridge / fcc / hcp site, the most stable one taken.

End points (every one relaxed with the route of module/calculators.py,
fmax 0.002 eV/A; no adsorbate leash)
  base        the base adsorbate (O, OH, O) on its most stable site: the
              03b final structure
  separated   base + the second atom (H, H, O) on a neighbouring site: the
              --neighbours (4) sites nearest to the base atom with an
              in-plane distance of --d-low (1.5) to --d-high (3.6) A
              (sites of the same type at the same distance within 0.1 A
              count once), placed by the 03a rule; of those that stay
              separated the one lowest in energy
  bound       OH: H put on the O of the base; H2O: second H put on the O of
              the base OH (H-O-H 104.5 degrees); O2: a side-on O2 (O-O
              1.25 A) centred between the two O of the separated state
  A state is valid if the adsorbate atoms are bonded exactly as the state
  requires (bond: distance below 1.2 x the sum of the covalent radii),
  none is bonded to a surface O / H (the 03b reaction rule) and no
  fragment is farther than 3 A from the surface (4 A for the H2O product,
  which is only physisorbed; changed 2026-12-13). If the O2 start
  separates into two O during its relaxation the reaction is reported as
  "spontaneous" (no molecular O2 state found from this start, no barrier;
  this does not prove that there is no molecular state at all).
NEB: module/neb.py (IDPP start, improved tangent, climbing image, FIRE;
  --images 7, --k 0.1 eV/A^2, --fmax 0.05 eV/A, stage 1 without the
  climbing image to --fmax-pre 0.2 or --steps-pre 300, then at most --steps
  1000). UMA only; energies without constraint terms.
  surface_changed: a free surface atom moves more than 1 A between the
  initial and the final state (the path then also contains a rearrangement
  of the surface; the barrier is not that of the reaction alone).

Output
------
  structure/<substrate>/neb/<surface>/<reaction>/
      separated_<k>/, bound/   end-point relaxations (route folders)
      neb/                     band.traj, neb.traj (final band), path.csv,
                               neb.log, status.json
      status.json              result of the reaction
  structure/<substrate>/neb/summary.csv   (input of 06)
  --validate: structure/neb_validation/<task>/<M>111/... and
  structure/neb_validation/summary.csv (with the literature values).
  A finished reaction is skipped unless --redo; an interrupted NEB resumes
  from band.traj, and an "unconverged" one continues from it when --steps
  is larger than the steps already done. GIF of a band: tools/make_gif.py --traj <...>/neb/neb.traj
"""

import argparse
import glob
import importlib.util
import os
import sys
from argparse import Namespace

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111
from ase.constraints import FixAtoms
from ase.io import read

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import calculators  # noqa: E402
import neb as nebmod  # noqa: E402
from calculators import (MAX_STEPS, UMA_FMAX, UMA_TASK,  # noqa: E402
                         Calculators, relax_with_route)
from common import (STRUCTURE_DIR, read_csv, read_json,  # noqa: E402
                    step_dir, write_csv, write_json)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name,
                                                  os.path.join(ROOT, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build03a = _load("build03a", "03a_build_adsorption_structures.py")
relax03b = _load("relax03b", "03b_relax_adsorption.py")

# local indices: adsorbate atoms in the order base atoms, then the second
# atom. bound / separated: bonded pairs of the state; pair: the bond that
# forms or breaks; initial: the state the reaction starts from.
REACTIONS = {
    "OH_formation": {"equation": "O* + H* -> OH*", "base": "O",
                     "mobile": "H", "bound": {(0, 1)}, "separated": set(),
                     "pair": (0, 1), "initial": "separated"},
    "H2O_formation": {"equation": "OH* + H* -> H2O*", "base": "OH",
                      "mobile": "H", "bound": {(0, 1), (0, 2)},
                      "separated": {(0, 1)}, "pair": (0, 2),
                      "initial": "separated"},
    "O2_dissociation": {"equation": "O2* -> 2 O*", "base": "O",
                        "mobile": "O", "bound": {(0, 1)},
                        "separated": set(), "pair": (0, 1),
                        "initial": "bound"},
}
BASE_BONDS = {"O": set(), "OH": {(0, 1)}}
CR_METALS = ["Rh", "Au", "Ag"]
CR_FAMILY = [name for m in CR_METALS
             for name in (m, f"CrOx-on-{m}", f"Cr2O3-on-{m}",
                          f"{m}-on-Cr2O3")]
SURFACE_CHANGED_ANG = 1.0
VALIDATION_DIR = os.path.join(STRUCTURE_DIR, "neb_validation")
# DFT barriers [eV] as quoted in the abstracts / records found in the
# literature survey of 2026-12-03 (not read from the full texts; different
# functionals, cells and coverages; check the papers before citing):
#   Michaelides and Hu, J. Am. Chem. Soc. 123, 4235 (2001): Pt(111)
#   Wilke, Natoli and Cohen, J. Chem. Phys. 112, 9986 (2000): Rh(111),
#     Pt(111) (22 and 18 kcal/mol; the preprint abstract gives about 20
#     kcal/mol for Rh)
LITERATURE = {
    ("Pt", "OH_formation"): "about 1.0 (Michaelides and Hu 2001); about "
                            "0.78 (Wilke et al. 2000)",
    ("Pt", "H2O_formation"): "about 0.2 (Michaelides and Hu 2001)",
    ("Rh", "OH_formation"): "about 0.95 (Wilke et al. 2000; about 0.87 in "
                            "the preprint abstract)",
}

SUMMARY_FIELDS = [
    "substrate", "surface", "cocatalyst", "reaction", "equation", "status",
    "detail", "Ea_forward_eV", "Ea_reverse_eV", "dE_eV", "saddle_image",
    "n_images", "neb_fmax_eV_ang", "steps_stage1", "steps_stage2",
    "pair_dist_initial_ang", "pair_dist_saddle_ang", "pair_dist_final_ang",
    "base_site", "separated_site", "separated_dist_ang",
    "n_separated_valid", "surface_max_disp_ang", "surface_changed", "model",
    "task", "elapsed_s", "literature_eV",
]


# --------------------------------------------------------------------------
# surfaces
# --------------------------------------------------------------------------

class Surface:
    """A surface the reactions run on: its constraints, site atoms and the
    structure of a base adsorbate on its most stable site."""

    def __init__(self, substrate, name, cocatalyst, work, n_surface, fixed,
                 surface_cons, base):
        self.substrate = substrate
        self.name = name
        self.cocatalyst = cocatalyst
        self.work = work
        self.n = n_surface
        self.fixed = sorted(fixed)
        self.surface_cons = surface_cons
        self.base = base     # base(ads) -> (Atoms, info) or (None, reason)

    def constrain(self, atoms):
        atoms.set_constraint([FixAtoms(indices=self.fixed)]
                             + [c.copy() for c in self.surface_cons if c])
        atoms.pbc = True
        return atoms


def relax_state(ctx, atoms, work, name, calcs, args):
    """(status, final Atoms or None) of the relaxation of a state."""
    atoms = ctx.constrain(atoms.copy())
    st = relax_with_route(atoms, work, calcs, {"name": name},
                          fmax_uma=args.relax_fmax, max_steps=args.max_steps,
                          redo=args.redo)
    final = os.path.join(work, "final.traj")
    if st["status"] in ("converged", "unconverged") and os.path.isfile(final):
        return st, read(final)
    return st, None


def site_list(surface_part, site_atoms):
    """Top / bridge / hollow sites of 03a on the atoms `site_atoms`
    (bridges and hollows whose atoms are not neighbours dropped)."""
    sym = surface_part.get_chemical_symbols()
    sites, _ = build03a.enumerate_sites(surface_part, list(site_atoms))
    return [s for s in sites if build03a.site_shape(s, sym) != "drop"]


def add_at_site(atoms, symbol, site, n_surface, metal_set):
    """`atoms` + one atom on `site` (03a height rule, lifted until clear)."""
    out = atoms.copy()
    out.set_constraint()
    z = build03a.anchor_height(site)[0]
    out += Atoms(symbol, positions=[[site["xy"][0], site["xy"][1], z]])
    nebmod.lift_until_clear(
        out, [len(out) - 1], n_surface,
        build03a.SEAT_DIST_ANG if metal_set else 1.5)
    return out


def surface_name(substrate, wanted):
    rows = read_csv(os.path.join(step_dir(substrate, "loaded_initial"),
                                 "manifest.csv"))
    for r in rows:
        if wanted in (r["cocatalyst"], r["name"]):
            return r["name"], r["cocatalyst"]
    return None, None


def loaded_surface(substrate, name, cocatalyst):
    """Surface of the pipeline (03a / 03b results), or (None, reason)."""
    in_dir = os.path.join(step_dir(substrate, "ads_initial"), name)
    ads_dir = step_dir(substrate, "ads")
    bpath = os.path.join(ads_dir, "best_sites.csv")
    sites_path = os.path.join(in_dir, "sites.json")
    if not os.path.isfile(bpath) or not os.path.isfile(sites_path):
        return None, "no 03a / 03b results"
    _, _, any_sidecar = build03a.built_source(in_dir)
    if any_sidecar is None:
        return None, "no 03a adsorption structure"
    sc0 = read_json(any_sidecar)
    src_dir = os.path.dirname(os.path.join(STRUCTURE_DIR,
                                           sc0["surface_source"]))
    surface_cons = relax03b.surface_constraints(
        src_dir, Namespace(no_junction_leash=False,
                           no_substrate_tether=False))
    best = {r["adsorbate"]: r for r in read_csv(bpath)
            if r["surface"] == name}
    site_sets = read_json(sites_path)["site_sets"]

    def base(ads):
        row = best.get(ads)
        if row is None:
            return None, f"no most stable site of {ads} in best_sites.csv"
        site = row["best_site"]
        final = os.path.join(ads_dir, name, ads, site, "final.traj")
        sc_path = os.path.join(in_dir, ads, f"{site}.json")
        if not os.path.isfile(final) or not os.path.isfile(sc_path):
            return None, f"{final} or its 03a sidecar not found"
        sc = read_json(sc_path)
        site_set = sc.get("site_set", "surface")
        return read(final), {"site": site, "site_set": site_set,
                             "site_atoms": site_sets[site_set]["atoms"],
                             "metal_set": site_set == "metal"}

    work = os.path.join(STRUCTURE_DIR, substrate, "neb", name)
    return Surface(substrate, name, cocatalyst, work, sc0["n_surface"],
                   sc0["fixed_indices"], surface_cons, base), ""


def validation_surface(metal, calcs, args):
    """Clean fcc(111) slab of `metal` (see the module docstring)."""
    root = os.path.join(VALIDATION_DIR, calcs.uma_task, f"{metal}111")
    cell = bulk(metal, "fcc", cubic=True)
    st = relax_with_route(cell, os.path.join(root, "bulk"), calcs,
                          {"name": f"{metal} bulk"},
                          cell_mask=[True, True, True, False, False, False],
                          redo=args.redo)
    if st["status"] != "converged":
        return None, f"bulk relaxation {st['status']}"
    a = float(np.mean(read(os.path.join(root, "bulk", "final.traj"))
                      .cell.lengths()))
    slab = fcc111(metal, size=(3, 3, 4), a=a, vacuum=10.0)
    slab.pbc = True
    tags = slab.get_tags()
    n = len(slab)
    fixed = [int(i) for i in np.where(tags >= 3)[0]]
    top = [int(i) for i in np.where(tags == 1)[0]]
    second = [int(i) for i in np.where(tags == 2)[0]]
    ctx = Surface("validation", f"{metal}111", metal, root, n, fixed,
                  (None, None, None), None)
    st, clean = relax_state(ctx, slab, os.path.join(root, "surface"),
                            f"{metal}111/surface", calcs, args)
    if clean is None or st["status"] != "converged":
        return None, f"clean slab {st['status']}"
    print(f"\n=== {metal}(111): a = {a:.4f} A (UMA {calcs.uma_task}), "
          f"{n} atoms, clean slab E = {st['energy_eV']:.4f} eV", flush=True)
    cache = {}

    def site_classes():
        out = {}
        for s in site_list(clean, top):
            kind = s["type"]
            if kind == "hollow":
                below = min(nebmod.lateral_distance(
                    clean, s["xy"], clean.positions[j, :2]) for j in second)
                kind = "hcp" if below < 0.5 else "fcc"
            out.setdefault(kind, s)
        return out

    def base(ads):
        if ads in cache:
            return cache[ads]
        results = []
        for kind, s in site_classes().items():
            start = add_at_site(clean, "O", s, n, False)
            if ads == "OH":
                start += Atoms("H", positions=[nebmod.oh_h_position(start,
                                                                    n)])
            st, fin = relax_state(
                ctx, start, os.path.join(root, "base", ads, kind),
                f"{metal}111/{ads}/{kind}", calcs, args)
            reason = (nebmod.check_state(fin, n, BASE_BONDS[ads])
                      if fin is not None else st.get("failure") or "failed")
            print(f"  base {ads:2s} {kind:6s} {st['status']:11s} "
                  f"E={st.get('energy_eV')}"
                  + (f"  [{reason}]" if reason else ""), flush=True)
            if st["status"] == "converged" and not reason:
                results.append((st["energy_eV"], kind, fin))
        if not results:
            cache[ads] = (None, f"no valid {ads} structure")
        else:
            e, kind, fin = min(results, key=lambda x: x[0])
            cache[ads] = (fin, {"site": kind, "site_set": "surface",
                                "site_atoms": top, "metal_set": False})
        return cache[ads]

    ctx.base = base
    return ctx, ""


# --------------------------------------------------------------------------
# one reaction
# --------------------------------------------------------------------------

def run_reaction(ctx, reaction, calcs, args):
    spec = REACTIONS[reaction]
    n = ctx.n
    work = os.path.join(ctx.work, reaction)
    status_path = os.path.join(work, "status.json")
    if os.path.isfile(status_path) and not args.redo:
        old = read_json(status_path)
        more = old.get("status") == "unconverged" and \
            args.steps > (old.get("steps_stage2") or 0)
        if old.get("status") not in ("running", "failed") and not more:
            print(f"[skip] {ctx.name} {reaction}: {old.get('status')}",
                  flush=True)
            return old
    os.makedirs(work, exist_ok=True)
    out = {"substrate": ctx.substrate, "surface": ctx.name,
           "cocatalyst": ctx.cocatalyst, "reaction": reaction,
           "equation": spec["equation"], "status": "running", "detail": "",
           "model": calcs.uma_model, "task": calcs.uma_task}
    print(f"\n--- {ctx.name}: {reaction} ({spec['equation']})", flush=True)

    def finish(status, detail=""):
        out.update({"status": status, "detail": detail})
        write_json(status_path, out)
        print(f"  -> {status}" + (f": {detail}" if detail else ""),
              flush=True)
        return out

    base, binfo = ctx.base(spec["base"])
    if base is None:
        return finish("no_base_site", binfo)
    out["base_site"] = binfo["site"]
    reason = nebmod.check_state(base, n, BASE_BONDS[spec["base"]])
    if reason:
        return finish("no_base_site", f"base {spec['base']}: {reason}")
    try:
        sites = site_list(base[:n], binfo["site_atoms"])
    except Exception as exc:
        return finish("no_separated_state",
                      f"sites: {type(exc).__name__}: {exc}")

    # separated state: the second atom on a neighbouring site
    cands = []
    near = nebmod.neighbour_sites(base, sites, base.positions[n, :2],
                                  args.d_low, args.d_high, args.neighbours)
    for k, (d, s) in enumerate(near, start=1):
        start = add_at_site(base, spec["mobile"], s, n, binfo["metal_set"])
        st, fin = relax_state(ctx, start,
                              os.path.join(work, f"separated_{k}"),
                              f"{ctx.name}/{reaction}/separated_{k}", calcs,
                              args)
        reason = (nebmod.check_state(fin, n, spec["separated"])
                  if fin is not None else st.get("failure") or "failed")
        if st["status"] != "converged" and not reason:
            reason = st["status"]
        label = f"{s['type']}@{'-'.join(str(i) for i in s['atoms'])}"
        print(f"  separated_{k} ({label}, {d:.2f} A) {st['status']:11s} "
              f"E={st.get('energy_eV')}"
              + (f"  [{reason}]" if reason else ""), flush=True)
        if not reason:
            cands.append((st["energy_eV"], k, label, d, fin))
    out["n_separated_valid"] = len(cands)
    if not cands:
        return finish("no_separated_state",
                      f"none of {len(near)} neighbouring sites gave a "
                      f"separated state")
    _, k, label, d, separated = min(cands, key=lambda x: x[0])
    out.update({"separated_site": f"separated_{k} ({label})",
                "separated_dist_ang": d})

    # bound state
    if reaction == "OH_formation":
        start = base.copy()
        start.set_constraint()
        start += Atoms("H", positions=[nebmod.oh_h_position(base, n)])
    elif reaction == "H2O_formation":
        start = base.copy()
        start.set_constraint()
        start += Atoms("H", positions=[nebmod.water_h_position(base, n,
                                                               n + 1)])
    else:
        start = separated.copy()
        start.set_constraint()
        pa, pb = nebmod.o2_positions(separated, n, n + 1)
        start.positions[n], start.positions[n + 1] = pa, pb
        nebmod.lift_until_clear(start, [n, n + 1], n, build03a.SEAT_DIST_ANG)
    st, bound = relax_state(ctx, start, os.path.join(work, "bound"),
                            f"{ctx.name}/{reaction}/bound", calcs, args)
    attached = nebmod.ATTACHED_MOLECULE_ANG \
        if reaction == "H2O_formation" else None
    reason = (nebmod.check_state(bound, n, spec["bound"], attached)
              if bound is not None else st.get("failure") or "failed")
    if st["status"] != "converged" and not reason:
        reason = st["status"]
    print(f"  bound {st['status']:11s} E={st.get('energy_eV')}"
          + (f"  [{reason}]" if reason else ""), flush=True)
    if reason and reaction == "O2_dissociation" and bound is not None \
            and st["status"] == "converged" and \
            not nebmod.check_state(bound, n, spec["separated"]):
        # the O2 placed on the surface separated into two O during the
        # relaxation: no molecular state from this start, no barrier
        out.update({"pair_dist_final_ang": float(bound.get_distance(
            n, n + 1, mic=True))})
        return finish("spontaneous",
                      "O2 separates into 2 O during the relaxation of the "
                      "bound state (no molecular state from this start)")
    if reason:
        return finish("bound_state_invalid", reason)

    initial, final = (separated, bound) if spec["initial"] == "separated" \
        else (bound, separated)
    disp = nebmod.surface_displacement(initial, final, n, ctx.fixed)
    out.update({"surface_max_disp_ang": disp,
                "surface_changed": disp > SURFACE_CHANGED_ANG})
    pair = (n + spec["pair"][0], n + spec["pair"][1])
    st = nebmod.run_neb(
        initial, final, ctx.constrain, calcs.uma(),
        os.path.join(work, "neb"), pair=pair, n_images=args.images,
        k=args.k, fmax=args.fmax, fmax_pre=args.fmax_pre,
        steps_pre=args.steps_pre, steps=args.steps,
        grad_context=lambda: calculators._no_grad(True), redo=args.redo,
        info={"name": f"{ctx.name}/{reaction}"})
    if st["status"] == "failed":
        return finish("failed", st.get("failure") or "")
    out.update({key: st.get(key) for key in (
        "Ea_forward_eV", "Ea_reverse_eV", "dE_eV", "saddle_image",
        "neb_fmax_eV_ang", "steps_stage1", "steps_stage2",
        "pair_dist_initial_ang", "pair_dist_saddle_ang",
        "pair_dist_final_ang", "elapsed_s")})
    out["n_images"] = args.images
    res = finish(st["status"],
                 "surface changed between the end points" if
                 out["surface_changed"] else "")
    print(f"     Ea = {out['Ea_forward_eV']:.3f} eV (reverse "
          f"{out['Ea_reverse_eV']:.3f} eV), dE = {out['dE_eV']:+.3f} eV, "
          f"saddle image {out['saddle_image']}, bond "
          f"{out['pair_dist_saddle_ang']:.2f} A at the saddle", flush=True)
    return res


def summarize(root, path, literature=False):
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "*", "*", "status.json"))):
        s = read_json(p)
        if "reaction" not in s:
            continue
        if literature:
            s["literature_eV"] = LITERATURE.get((s.get("cocatalyst"),
                                                 s["reaction"]), "")
        rows.append({k: s.get(k, "") for k in SUMMARY_FIELDS})
    if not rows:
        return
    write_csv(path, rows, SUMMARY_FIELDS)
    print(f"\nsummary ({len(rows)} reactions) -> {path}")
    for r in rows:
        ea = r["Ea_forward_eV"]
        print(f"  {r['surface']:28s} {r['reaction']:16s} {r['status']:20s} "
              + (f"Ea {float(ea):.3f} eV, dE {float(r['dE_eV']):+.3f} eV"
                 if ea not in ("", None) else str(r["detail"])[:60])
              + (f"   [literature: {r['literature_eV']}]"
                 if r.get("literature_eV") else ""))


def parse_args(argv):
    p = argparse.ArgumentParser(description="NEB barriers with UMA")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--substrate")
    target.add_argument("--validate", action="store_true")
    p.add_argument("--surfaces", nargs="+", default=None,
                   help="cocatalyst or surface names (default: the Cr "
                        "family of Rh, Au, Ag)")
    p.add_argument("--metals", nargs="+", default=["Pt", "Rh"],
                   help="--validate: fcc metals")
    p.add_argument("--reactions", nargs="+", default=list(REACTIONS),
                   choices=list(REACTIONS))
    p.add_argument("--task", default=UMA_TASK,
                   help="UMA task (pipeline: oc22; --validate may compare "
                        "oc20)")
    p.add_argument("--neighbours", type=int, default=4)
    p.add_argument("--d-low", type=float, default=1.5)
    p.add_argument("--d-high", type=float, default=3.6)
    p.add_argument("--images", type=int, default=nebmod.DEFAULT_IMAGES)
    p.add_argument("--k", type=float, default=nebmod.DEFAULT_K)
    p.add_argument("--fmax", type=float, default=nebmod.DEFAULT_FMAX)
    p.add_argument("--fmax-pre", type=float, default=nebmod.DEFAULT_FMAX_PRE)
    p.add_argument("--steps-pre", type=int, default=nebmod.DEFAULT_STEPS_PRE)
    p.add_argument("--steps", type=int, default=nebmod.DEFAULT_STEPS)
    p.add_argument("--relax-fmax", type=float, default=UMA_FMAX)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--redo", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.validate:
        root_glob = os.path.join(VALIDATION_DIR, "*")
        summary = os.path.join(VALIDATION_DIR, "summary.csv")
    else:
        if args.task != UMA_TASK:
            sys.exit(f"--task {args.task}: the pipeline surfaces were "
                     f"computed with {UMA_TASK}; another task is only for "
                     f"--validate")
        root_glob = os.path.join(STRUCTURE_DIR, args.substrate, "neb")
        summary = os.path.join(root_glob, "summary.csv")
    if not args.summary_only:
        calcs = Calculators(device=args.device, uma_task=args.task)
        if args.validate:
            for metal in args.metals:
                ctx, why = validation_surface(metal, calcs, args)
                if ctx is None:
                    print(f"[skip] {metal}(111): {why}", flush=True)
                    continue
                for reaction in args.reactions:
                    run_reaction(ctx, reaction, calcs, args)
        else:
            for wanted in args.surfaces or CR_FAMILY:
                name, coc = surface_name(args.substrate, wanted)
                if name is None:
                    print(f"[skip] {wanted}: not a surface of "
                          f"{args.substrate}", flush=True)
                    continue
                ctx, why = loaded_surface(args.substrate, name, coc)
                if ctx is None:
                    print(f"[skip] {name}: {why}", flush=True)
                    continue
                for reaction in args.reactions:
                    run_reaction(ctx, reaction, calcs, args)
    if args.validate:
        for d in sorted(glob.glob(root_glob)):
            if os.path.isdir(d):
                summarize(d, os.path.join(d, "summary.csv"), literature=True)
        rows = []
        for d in sorted(glob.glob(root_glob)):
            f = os.path.join(d, "summary.csv")
            if os.path.isfile(f):
                rows += read_csv(f)
        if rows:
            write_csv(summary, rows, SUMMARY_FIELDS)
            print(f"\nall tasks -> {summary}")
    else:
        summarize(root_glob, summary)


if __name__ == "__main__":
    main()
