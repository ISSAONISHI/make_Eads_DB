# -*- coding: utf-8 -*-
# 2つの光触媒の間の吸着エネルギーの差を、助触媒の層の構造の違いと比べる道具
# 旧構成（module/）向けのまま保管している。現在の eads/ では、import を直さないと動かない
"""
tools/compare_structures.py -- is the difference of E_ads between two
substrates a difference of structure? (added 2026-12-03, seminar feedback).
Reads files only (any environment with ASE and numpy).

  python tools\\compare_structures.py --substrates NaTaO3 SrTiO3
  python tools\\compare_structures.py --substrates NaTaO3 SrTiO3 --db db\\adsorption_energy_db.csv --out analysis

For every cocatalyst surface present on both substrates:
  dE_ads        mean and max |E_ads(B) - E_ads(A)| over the adsorbates with
                a value on both (database CSV), and the number of adsorbates
                whose most stable site type (top / bridge / hollow, surface
                or metal site set) differs
and structural metrics of the surface 03a used on each substrate (module/
layers.py; bond: 1.2 x the sum of the covalent radii):
  recon_dE      02c energy change of the surface vs the 02b structure
                relaxed again (loaded_md manifest; 0 if not adopted)
  layer_height  mean height of the layer cations above the topmost
                substrate atom (A)
  cation_cn     mean O coordination of the layer cations
  frac_sub_bond fraction of layer cations bonded to a substrate O
  collapsed     layer integrity flag (layers.integrity)
  strain        largest in-plane strain of the layer (02a, %)
Their substrate differences |B - A| are compared with mean |dE_ads| by the
Pearson and Spearman correlation over the surfaces (printed). Note: the
grid oxides and the bare substrate have no strain value (0 on both), so
abs_diff_strain separates metals from oxides rather than measuring a
mismatch effect.

Output (folder --out, default analysis/):
  compare_<A>_<B>_surfaces.csv     one row per surface (metrics of A, B)
  compare_<A>_<B>_adsorbates.csv   one row per surface x adsorbate
"""

import argparse
import csv
import os
import sys

import numpy as np
from ase.io import read

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "module"))
import layers  # noqa: E402
from common import (DB_CSV, read_csv, read_json, sidecar_path,  # noqa: E402
                    step_dir, write_csv)

ADS = ["CO2", "COOH", "CO", "H", "OH", "O", "OOH"]
METRICS = ["recon_dE", "layer_height", "cation_cn", "frac_sub_bond",
           "collapsed", "strain"]


def surface_metrics(substrate, cocatalyst):
    init_dir = step_dir(substrate, "loaded_initial")
    name = f"{substrate}_f001_{cocatalyst}"
    sc_path = sidecar_path(init_dir, name)
    if not os.path.isfile(sc_path):
        rows = [r for r in read_csv(os.path.join(init_dir, "manifest.csv"))
                if r["cocatalyst"] == cocatalyst]
        if not rows:
            return None
        name = rows[0]["name"]
        sc_path = sidecar_path(init_dir, name)
    sc = read_json(sc_path)
    fin = os.path.join(layers.used_surface_dir(substrate, name), "final.traj")
    if not os.path.isfile(fin):
        return None
    atoms = read(fin)
    sym = atoms.get_chemical_symbols()
    ns = sc["n_slab"]
    layer = list(sc.get("layer_indices") or [])
    out = {"recon_dE": 0.0, "layer_height": np.nan, "cation_cn": np.nan,
           "frac_sub_bond": np.nan, "collapsed": 0,
           "strain": sc.get("layer_strain_max_pct") or 0.0}
    st = os.path.join(step_dir(substrate, "loaded_md"), name, "status.json")
    if os.path.isfile(st):
        s = read_json(st)
        if s.get("status") == "converged" and s.get("adopt", True) and \
                s.get("dE_vs_02b_relaxed_eV") is not None:
            out["recon_dE"] = float(s["dE_vs_02b_relaxed_eV"])
    if not layer:
        return out
    bonds = layers.bond_matrix(atoms)
    cat = [i for i in layer if sym[i] not in ("O", "H")]
    sub_o = [i for i in range(ns) if sym[i] == "O"]
    o_all = [i for i in range(len(atoms)) if sym[i] == "O"]
    zt = atoms.positions[:ns, 2].max()
    if cat:
        out["layer_height"] = float(atoms.positions[cat, 2].mean() - zt)
        out["cation_cn"] = float(np.mean([bonds[i, o_all].sum()
                                          for i in cat]))
        out["frac_sub_bond"] = float(np.mean([bonds[i, sub_o].any()
                                              for i in cat]))
    out["collapsed"] = int(layers.integrity(atoms, sc)["collapsed"])
    return out


def site_kind(row):
    """'metal/bridge', 'surface/top', ... from the best site name and type."""
    site = row.get("best_site") or ""
    return ("metal/" if site.startswith("metal_") else "surface/") + \
        (row.get("site_type") or "")


def rank(x):
    order = np.argsort(x)
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    # average ranks of ties
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def correlations(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return len(x), np.nan, np.nan
    return (len(x), float(np.corrcoef(x, y)[0, 1]),
            float(np.corrcoef(rank(x), rank(y))[0, 1]))


def main():
    p = argparse.ArgumentParser(description="E_ads differences between two "
                                            "substrates vs structure")
    p.add_argument("--substrates", nargs=2, required=True,
                   metavar=("A", "B"))
    p.add_argument("--db", default=DB_CSV)
    p.add_argument("--out", default="analysis")
    args = p.parse_args()
    a, b = args.substrates
    with open(args.db, newline="", encoding="utf-8") as f:
        db = {(r["substrate"], r["cocatalyst"], r["adsorbate"]): r
              for r in csv.DictReader(f)}
    cocs = sorted({k[1] for k in db if k[0] == a} &
                  {k[1] for k in db if k[0] == b})
    surf_rows, ads_rows = [], []
    for c in cocs:
        diffs, n_site = [], 0
        for ads in ADS:
            ra, rb = db.get((a, c, ads)), db.get((b, c, ads))
            if not ra or not rb or not ra["E_ads_eV"] or not rb["E_ads_eV"]:
                continue
            ea, eb = float(ra["E_ads_eV"]), float(rb["E_ads_eV"])
            same = site_kind(ra) == site_kind(rb)
            n_site += not same
            diffs.append(abs(eb - ea))
            ads_rows.append({"cocatalyst": c, "adsorbate": ads,
                             f"E_ads_{a}": ea, f"E_ads_{b}": eb,
                             "dE_ads": eb - ea, f"site_{a}": site_kind(ra),
                             f"site_{b}": site_kind(rb),
                             "same_site_type": same,
                             f"src_{a}": ra["src"], f"src_{b}": rb["src"]})
        if not diffs:
            continue
        ma, mb = surface_metrics(a, c), surface_metrics(b, c)
        if ma is None or mb is None:
            continue
        row = {"cocatalyst": c, "n_adsorbates": len(diffs),
               "mean_abs_dE_ads": float(np.mean(diffs)),
               "max_abs_dE_ads": float(np.max(diffs)),
               "n_site_type_diff": n_site}
        for m in METRICS:
            row[f"{m}_{a}"] = ma[m]
            row[f"{m}_{b}"] = mb[m]
            row[f"abs_diff_{m}"] = abs(mb[m] - ma[m])
        surf_rows.append(row)
    if not surf_rows:
        sys.exit("no surface on both substrates")
    os.makedirs(args.out, exist_ok=True)
    sp = os.path.join(args.out, f"compare_{a}_{b}_surfaces.csv")
    ap = os.path.join(args.out, f"compare_{a}_{b}_adsorbates.csv")
    write_csv(sp, surf_rows, list(surf_rows[0].keys()))
    write_csv(ap, ads_rows, list(ads_rows[0].keys()))

    print(f"{b} vs {a}: {len(surf_rows)} surfaces "
          f"(mean |dE_ads| over their adsorbates)\n")
    print(f"  {'cocatalyst':14s} {'mean|dE|':>8s} {'max|dE|':>8s} "
          f"{'site':>4s} {'|d recon|':>9s} {'|d height|':>10s} "
          f"{'|d CN|':>7s} {'collapsed':>9s}")
    for r in sorted(surf_rows, key=lambda r: -r["mean_abs_dE_ads"]):
        print(f"  {r['cocatalyst']:14s} {r['mean_abs_dE_ads']:8.2f} "
              f"{r['max_abs_dE_ads']:8.2f} {r['n_site_type_diff']:4d} "
              f"{r['abs_diff_recon_dE']:9.2f} "
              f"{r['abs_diff_layer_height']:10.2f} "
              f"{r['abs_diff_cation_cn']:7.2f} "
              f"{str(r[f'collapsed_{a}']) + '/' + str(r[f'collapsed_{b}']):>9s}")
    y = np.array([r["mean_abs_dE_ads"] for r in surf_rows])
    print(f"\n  correlation of mean |dE_ads| with (n, Pearson r, Spearman "
          f"rho):")
    for m in METRICS + ["n_site_type_diff"]:
        key = m if m == "n_site_type_diff" else f"abs_diff_{m}"
        x = np.array([float(r[key]) for r in surf_rows])
        n, pr, sr = correlations(x, y)
        print(f"    {key:24s} n={n:2d}  r={pr:+.2f}  rho={sr:+.2f}")
    either = np.array([max(r[f"collapsed_{a}"], r[f"collapsed_{b}"])
                       for r in surf_rows]) > 0
    if either.any() and (~either).any():
        print(f"\n  mean |dE_ads|: collapsed on either substrate "
              f"{y[either].mean():.2f} eV (n={either.sum()}), neither "
              f"{y[~either].mean():.2f} eV (n={(~either).sum()})")
    same = [r["same_site_type"] for r in ads_rows]
    d_same = [abs(r["dE_ads"]) for r in ads_rows if r["same_site_type"]]
    d_diff = [abs(r["dE_ads"]) for r in ads_rows if not r["same_site_type"]]
    if d_same and d_diff:
        print(f"  |dE_ads| per surface x adsorbate: same site type "
              f"{np.mean(d_same):.2f} eV (n={len(d_same)}), different "
              f"{np.mean(d_diff):.2f} eV (n={len(d_diff)}) of {len(same)}")
    print(f"\n-> {sp}\n-> {ap}")


if __name__ == "__main__":
    main()
