# -*- coding: utf-8 -*-
"""
tools/plot_ooh_bond.py -- the O-O distance of adsorbed OOH against
E_OOH - E_OH for every surface (seminar slides; added 2026-12-09). It shows
where the known relation E_OOH = E_OH + 3.2 eV fails: on surfaces where the
O-O bond of OOH is stretched. Needs ase (reads the final structures), numpy
and matplotlib (default font, text 20 pt, labels in English).

  python tools\\plot_ooh_bond.py
  python tools\\plot_ooh_bond.py --root C:\\path\\to\\make_Eads_DB_data --out figs

Input (below --root, default the repository root)
  db/adsorption_energy_db.csv
  structure/<substrate>/ads/best_sites.csv and
  structure/<substrate>/ads/<surface>/OOH/<best_site>/final.traj
  (the adsorbate atoms are the last three atoms: O, O, H)

Output (folder --out, default figs/)
  ooh_bond.png   one point per surface (colour = kind of surface);
        dashed lines: the bond criterion of the pipeline for O-O
        (1.2 x the sum of the covalent radii) and E_OOH - E_OH = 3.2 eV
The numbers are printed (per kind and per metal).
"""

import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_db import CELL_FONT, METALS  # noqa: E402

INK = "#191919"
GRID = "#d9d9d9"
MUTED = "#8a8a8a"
COLOR = {"Bare surface": "#8a8a8a", "Metal": "#257de0", "Oxide": "#f47230",
         "Cr-modified": "#00b894"}
BOND_SCALE = 1.2
OFFSET = 3.2            # eV, E_OOH = E_OH + 3.2 (universal scaling)


def kind_of(c):
    if c == "None":
        return "Bare surface"
    if c in METALS:
        return "Metal"
    return "Cr-modified" if "-on-" in c else "Oxide"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.dirname(HERE))
    p.add_argument("--out", default="figs")
    args = p.parse_args()
    from ase.data import covalent_radii
    from ase.io import read
    limit = BOND_SCALE * 2 * covalent_radii[8]
    with open(os.path.join(args.root, "db", "adsorption_energy_db.csv"),
              newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    e = {(r["substrate"], r["cocatalyst"], r["adsorbate"]):
         float(r["E_ads_eV"]) for r in rows if r["E_ads_eV"]}
    subs = list(dict.fromkeys(r["substrate"] for r in rows))
    pts = []                          # (kind, cocatalyst, d_OO, dE)
    for s in subs:
        best = os.path.join(args.root, "structure", s, "ads",
                            "best_sites.csv")
        if not os.path.exists(best):
            print(f"  {s}: no {best}")
            continue
        with open(best, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["adsorbate"] != "OOH":
                    continue
                traj = os.path.join(args.root, "structure", s, "ads",
                                    r["surface"], "OOH", r["best_site"],
                                    "final.traj")
                key = (s, r["cocatalyst"])
                if not os.path.exists(traj) or key + ("OOH",) not in e \
                        or key + ("OH",) not in e:
                    continue
                atoms = read(traj)
                n = len(atoms)
                o = [i for i in range(n - 3, n) if atoms.symbols[i] == "O"]
                if len(o) != 2:
                    continue
                d = atoms.get_distance(o[0], o[1], mic=True)
                pts.append((kind_of(r["cocatalyst"]), r["cocatalyst"], d,
                            e[key + ("OOH",)] - e[key + ("OH",)]))
    if not pts:
        sys.exit("no OOH structures found below " + args.root)
    os.makedirs(args.out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.0, 7.6))
    for k, colour in COLOR.items():
        x = [q[2] for q in pts if q[0] == k]
        y = [q[3] for q in pts if q[0] == k]
        ax.scatter(x, y, s=80, color=colour, edgecolor="white",
                   linewidth=1.0, zorder=3, label=k)
    ax.axvline(limit, color=MUTED, lw=1.5, ls=(0, (5, 4)), zorder=1)
    ax.axhline(OFFSET, color=MUTED, lw=1.5, ls=(0, (5, 4)), zorder=1)
    x_all = np.array([q[2] for q in pts])
    y_all = np.array([q[3] for q in pts])
    ax.set_ylim(min(y_all.min(), 0) - 0.3, max(y_all.max(), OFFSET) + 0.9)
    ax.text(limit + 0.008, ax.get_ylim()[0] + 0.12,
            f"bond criterion {limit:.2f} $\\mathrm{{\\AA}}$", ha="left",
            va="bottom", fontsize=CELL_FONT, color=INK)
    ax.text(x_all.max(), OFFSET + 0.08, f"{OFFSET} eV", ha="right",
            va="bottom", fontsize=CELL_FONT, color=INK)
    ax.set_xlabel("O$-$O distance of adsorbed OOH ($\\mathrm{\\AA}$)")
    ax.set_ylabel("E$_{\\mathrm{ads}}$(OOH) $-$ E$_{\\mathrm{ads}}$(OH) (eV)")
    ax.legend(frameon=False, loc="lower left", fontsize=CELL_FONT,
              handletextpad=0.3)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    out = os.path.join(args.out, "ooh_bond.png")
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("saved", out)
    print(f"  {len(pts)} surfaces; O-O above {limit:.2f} A: "
          f"{int((x_all > limit).sum())}; r(O-O distance, E_OOH - E_OH) = "
          f"{np.corrcoef(x_all, y_all)[0, 1]:+.2f}")
    for k in COLOR:
        x = np.array([q[2] for q in pts if q[0] == k])
        y = np.array([q[3] for q in pts if q[0] == k])
        if len(x):
            print(f"    {k:12s} n = {len(x):3d}, O-O above the criterion "
                  f"{int((x > limit).sum()):3d}, mean O-O {x.mean():.2f} A, "
                  f"mean E_OOH - E_OH {y.mean():+.2f} eV")
    stretched = y_all[x_all > limit]
    intact = y_all[x_all <= limit]
    if len(stretched) and len(intact):
        print(f"    E_OOH - E_OH: {intact.mean():+.2f} +- {intact.std():.2f} "
              f"eV where O-O is within the criterion (n = {len(intact)}), "
              f"{stretched.mean():+.2f} +- {stretched.std():.2f} eV where "
              f"it is above (n = {len(stretched)})")
    for m in METALS:
        x = np.array([q[2] for q in pts if q[1] == m])
        if len(x):
            print(f"    {m:3s} O-O {x.mean():.2f} A "
                  f"({x.min():.2f}-{x.max():.2f}), above the criterion "
                  f"{int((x > limit).sum())}/{len(x)}")


if __name__ == "__main__":
    main()
