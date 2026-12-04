# -*- coding: utf-8 -*-
"""
04_build_db_csv.py -- the adsorption energy database (specification 3.7)
from the 03b results of every substrate. Reads files only (any environment
with ASE).

  python 04_build_db_csv.py            (every ready substrate)
  python 04_build_db_csv.py --substrates NaTaO3

One row per substrate x cocatalyst surface (02a manifest) x adsorbate (7),
including the combinations without a value (src "missing"), in the order
of config ORDER, the 02a manifest and the adsorbates.

Columns
-------
  substrate, facet, termination, bulk_mp_id, bulk_task
  surface, cocatalyst, cocatalyst_type
  adsorbate, reaction (CO2RR / HER / OER)
  E_ads_eV            CHE-referenced adsorption energy (03b, no ZPE /
                      entropy / -eU terms)
  src                 "own" (the surface's own 03b value), "filled:<M>"
                      (Cr-modified M without a usable site: the value of M
                      alone on the same substrate, as the previous 04),
                      "reacted" (added 2026-12-01: every converged
                      candidate reacted, e.g. CO2 bound to a surface O as
                      a carbonate; the lowest E_ads among the reacted
                      candidates whose reason is a bond only, without a
                      surface atom moved > 1 A; if there is none, the
                      lowest among all reacted candidates; candidates
                      with a contact across the vacuum, 03b, are used
                      only if there is no other), "missing" (no value)
  best_site, site_type, site_atoms, multiplicity  of the value used
  relax_route         route of the adsorbed structure (uma / mace->uma);
  surface_relax_route route of the clean surface (03b)
  surface_source      02b ("loaded") or 02c ("loaded_md") surface
  model, task         UMA model and task
  site_mode           03a site mode (most_exposed / all)
  quality flags:
    converged         the value comes from a converged relaxation
    reacted           True only for src "reacted"
    reaction_detail   03b reaction reason of the value used (src
                      "reacted")
    recon_check       03b energy test of the value used (passed / not run)
    leash_reachable   03a leash window reachable at the start
    layer_strain_max_pct  largest |in-plane strain| of the cocatalyst
                      layer (02a)
    fragmented        metal monolayers (metal cocatalysts and the M layer
                      of the Cr-modified ones): True if the layer atoms of
                      the surface used by 03a do not form one connected
                      in-plane network (neighbours: distance below
                      FRAG_SCALE x 2 x covalent radius, periodic images
                      included); empty for other layers
    surface_disp_gt_0p5, site_changed  03b quality columns
    layer integrity of the surface used by 03a (module/layers.py, added
    2026-12-03; empty for the bare substrate):
      layer_crossings   layered Cr-modified layers: atoms crossing the mean
                        height of the neighbouring part
      layer_n_oo_bonds  bonded O-O pairs with a layer O
      layer_n_detached  layer O/H groups bonded to nothing else (H2O, ...)
      layer_collapsed   any of the three above
      layer_restrained  the surface was computed with the layer restraint
                        (tools/restrain_surfaces.py)
    across_vacuum     (added 2026-12-04) the surface used by 03a has an
                      atom closer than 6 A to the periodic image of another
                      atom along z (module/surface.py z_image_contact; e.g.
                      "O163 - image of Ba3 3.05 A"): an atom left through
                      the vacuum to the bottom face of the slab. Every
                      adsorption structure on such a surface has src
                      "reacted". Empty if there is none.
    n_candidates, n_converged, n_reacted  of the surface x adsorbate

Output: db/adsorption_energy_db.csv
"""

import argparse
import os
import sys

import numpy as np
from ase.data import covalent_radii
from ase.io import read

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import layers  # noqa: E402
import substrates as cfg  # noqa: E402
from adsorbates import ADSORBATE_ORDER, ADSORBATE_REACTION  # noqa: E402
from calculators import UMA_MODEL, UMA_TASK  # noqa: E402
from common import (DB_CSV, STRUCTURE_DIR, read_csv, read_json,  # noqa: E402
                    sidecar_path, step_dir, write_csv)
from surface import ACROSS_VACUUM, z_image_text  # noqa: E402

FRAG_SCALE = 1.25

FIELDS = [
    "substrate", "facet", "termination", "bulk_mp_id", "bulk_task",
    "surface", "cocatalyst", "cocatalyst_type", "adsorbate", "reaction",
    "E_ads_eV", "src", "best_site", "site_type", "site_atoms",
    "multiplicity", "relax_route", "surface_relax_route", "surface_source",
    "model", "task", "site_mode", "converged", "reacted",
    "reaction_detail", "recon_check",
    "leash_reachable", "layer_strain_max_pct", "fragmented",
    "surface_disp_gt_0p5", "site_changed", "n_candidates", "n_converged",
    "n_reacted", "layer_crossings", "layer_n_oo_bonds", "layer_n_detached",
    "layer_collapsed", "layer_restrained", "across_vacuum",
]


def fragmented(atoms, idx):
    """True if the atoms `idx` do not form one connected network
    (minimum-image distances below FRAG_SCALE x 2 x covalent radius)."""
    if len(idx) < 2:
        return False
    d = atoms.get_all_distances(mic=True)[np.ix_(idx, idx)]
    r = covalent_radii[atoms.numbers[idx]]
    adj = d < FRAG_SCALE * (r[:, None] + r[None, :])
    seen, stack = {0}, [0]
    while stack:
        i = stack.pop()
        for j in np.where(adj[i])[0]:
            if int(j) not in seen:
                seen.add(int(j))
                stack.append(int(j))
    return len(seen) < len(idx)


def metal_layer_indices(sc):
    """Indices of the metal monolayer (metal cocatalysts, M of the
    Cr-modified ones), or None."""
    layer = sc.get("layer") or {}
    ns = sc["n_slab"]
    if sc.get("cocatalyst_type") == "metal":
        return sc["layer_indices"]
    if sc.get("cocatalyst_type") == "Cr-modified":
        if "n_middle" in layer:          # Cr2O3 layer / M / cluster
            i0 = ns + layer["n_lower"]
            return list(range(i0, i0 + layer["n_middle"]))
        return list(range(ns, ns + layer["n_lower"]))   # M / cluster
    return None


def reacted_fallback(cands):
    """Value of a surface x adsorbate whose converged candidates all
    reacted (see src "reacted" above), or None."""
    rs = [c for c in cands if c.get("status") == "converged"
          and c.get("reacted") == "True" and c.get("e_ads_eV")]
    if not rs:
        return None
    inside = [c for c in rs if ACROSS_VACUUM not in c.get(
        "reaction_detail", "")]
    bond_only = [c for c in (inside or rs) if "moved >" not in c.get(
        "reaction_detail", "")]
    pick = min(bond_only or inside or rs,
               key=lambda c: float(c["e_ads_eV"]))
    return pick, len(cands), sum(c.get("status") == "converged"
                                 for c in cands), len(rs)


def substrate_rows(sub, args):
    conf = cfg.get(sub)
    init_dir = step_dir(sub, "loaded_initial")
    ads_dir = step_dir(sub, "ads")
    mpath = os.path.join(init_dir, "manifest.csv")
    bpath = os.path.join(ads_dir, "best_sites.csv")
    if not os.path.isfile(mpath) or not os.path.isfile(bpath):
        print(f"[skip] {sub}: no 02a manifest or no 03b best_sites.csv")
        return []
    best = {(r["surface"], r["adsorbate"]): r for r in read_csv(bpath)}
    cpath = os.path.join(ads_dir, "candidates.csv")
    cands = {}
    if os.path.isfile(cpath):
        for c in read_csv(cpath):
            cands.setdefault((c["surface"], c["adsorbate"]), []).append(c)
    meta_path = os.path.join(step_dir(sub, "bulk"), f"{sub}_mp.json")
    mp_id = read_json(meta_path).get("material_id") \
        if os.path.isfile(meta_path) else ""
    rows = []
    for m in read_csv(mpath):
        name = m["name"]
        sc = read_json(sidecar_path(init_dir, name))
        layer = sc.get("layer") or {}
        metal = layer.get("metal") if layer.get("site_elements") else None
        # surface used by 03a (sidecar of any adsorption structure)
        src_rel, site_mode, frag = "", "", ""
        adir = os.path.join(step_dir(sub, "ads_initial"), name)
        if os.path.isfile(os.path.join(adir, "sites.json")):
            site_mode = read_json(os.path.join(adir, "sites.json")).get(
                "site_mode", "all")
            for a in ADSORBATE_ORDER:
                d = os.path.join(adir, a)
                js = sorted(f for f in os.listdir(d) if f.endswith(".json")) \
                    if os.path.isdir(d) else []
                if js:
                    src_rel = read_json(os.path.join(d, js[0]))[
                        "surface_source"]
                    break
        mi = metal_layer_indices(sc)
        used = read(os.path.join(STRUCTURE_DIR, src_rel)) if src_rel else None
        if mi and used is not None:
            frag = fragmented(used, mi)
        integ = {"across_vacuum": z_image_text(used)
                 if used is not None else ""}
        if used is not None and sc.get("layer_indices"):
            f = layers.integrity(used, sc)
            integ.update({
                "layer_crossings": f["n_crossings"],
                "layer_n_oo_bonds": f["n_oo_bonds"],
                "layer_n_detached": f["n_detached"],
                "layer_collapsed": f["collapsed"],
                "layer_restrained": layers.is_restrained(sub, name)})
        surf_st = os.path.join(ads_dir, name, "surface", "status.json")
        surf_route = read_json(surf_st).get("relax_route") \
            if os.path.isfile(surf_st) else ""
        for ads in ADSORBATE_ORDER:
            b, src = best.get((name, ads)), "own"
            if b is None and metal:
                b = best.get((f"{sc['slab']}_{metal}", ads))
                src = f"filled:{metal}"
            fb = None
            if b is None:
                fb = reacted_fallback(cands.get((name, ads), []))
                src = "reacted" if fb else "missing"
            row = {"substrate": sub, "facet": conf["facet"],
                   "termination": conf["termination"],
                   "bulk_mp_id": mp_id, "bulk_task": cfg.BULK_TASK,
                   "surface": name, "cocatalyst": m["cocatalyst"],
                   "cocatalyst_type": m.get("cocatalyst_type"),
                   "adsorbate": ads, "reaction": ADSORBATE_REACTION[ads],
                   "src": src, "surface_relax_route": surf_route,
                   "surface_source": ("loaded_md" if "/loaded_md/" in src_rel
                                      else "loaded" if src_rel else ""),
                   "model": UMA_MODEL, "task": UMA_TASK,
                   "site_mode": site_mode,
                   "layer_strain_max_pct": m.get("layer_strain_max_pct"),
                   "fragmented": frag, **integ}
            if b is not None:
                row.update({"E_ads_eV": b["e_ads_eV"],
                            "best_site": b["best_site"],
                            "site_type": b["site_type"],
                            "site_atoms": b["site_atoms"],
                            "multiplicity": b.get("multiplicity"),
                            "relax_route": b.get("relax_route"),
                            "converged": True, "reacted": False,
                            "recon_check": b.get("recon_check") or
                            "not needed",
                            "leash_reachable": b.get("leash_reachable"),
                            "surface_disp_gt_0p5":
                                b.get("surface_disp_gt_0p5"),
                            "site_changed": b.get("site_changed"),
                            "n_candidates": b.get("n_candidates"),
                            "n_converged": b.get("n_converged"),
                            "n_reacted": b.get("n_reacted")})
            elif fb is not None:
                c, n_c, n_conv, n_r = fb
                row.update({"E_ads_eV": c["e_ads_eV"],
                            "best_site": c["site"],
                            "site_type": c["site_type"],
                            "site_atoms": c["site_atoms"],
                            "multiplicity": c.get("multiplicity"),
                            "relax_route": c.get("relax_route"),
                            "converged": True, "reacted": True,
                            "reaction_detail": c.get("reaction_detail"),
                            "recon_check": c.get("recon_check") or
                            "not needed",
                            "leash_reachable": c.get("leash_reachable"),
                            "surface_disp_gt_0p5":
                                c.get("surface_disp_gt_0p5"),
                            "site_changed": c.get("site_changed"),
                            "n_candidates": n_c, "n_converged": n_conv,
                            "n_reacted": n_r})
            rows.append(row)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Build the adsorption energy DB")
    target = p.add_mutually_exclusive_group()
    target.add_argument("--substrates", nargs="+")
    p.add_argument("--out", default=DB_CSV)
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    subs = args.substrates or cfg.ready_in_order()
    rows = []
    for sub in subs:
        r = substrate_rows(sub, args)
        n_own = sum(x["src"] == "own" for x in r)
        n_fill = sum(x["src"].startswith("filled") for x in r)
        n_reac = sum(x["src"] == "reacted" for x in r)
        n_miss = sum(x["src"] == "missing" for x in r)
        if r:
            print(f"{sub}: {len(r)} rows (own {n_own}, filled {n_fill}, "
                  f"reacted {n_reac}, missing {n_miss})")
        rows += r
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_csv(args.out, rows, FIELDS)
    print(f"{len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
