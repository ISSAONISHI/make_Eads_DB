# -*- coding: utf-8 -*-
# 清浄な光触媒表面の吸着エネルギーを、光触媒のバンドギャップに対して描く道具
# 現在の計算の流れでは使わないので保管している。module/, config/ は使わないが、同じフォルダの plot_db.py を import するので、
# 動かすには tools/plot_db.py を import できるようにする（sys.path に tools/ を足す）必要がある。band_gap_reference.csv は同じフォルダから読む
"""
tools/plot_band_compare.py -- adsorption energies on the bare substrates
against the band gap of the substrate (seminar slides; added 2026-12-09).
Reads CSV files only (numpy and matplotlib; default font, all text 20 pt,
labels in English, as tools/plot_db.py).

  python tools\\plot_band_compare.py
  python tools\\plot_band_compare.py --db C:\\path\\to\\adsorption_energy_db.csv --mp db\\mp_band_data.csv --out figs

Band gaps (one figure for each source that is found):
  --mp   CSV of tools/fetch_mp_bands.py (column band_gap_eV): calculated
         gap of the Materials Project entry the pipeline used
  --exp  CSV with the columns substrate, Eg_exp_eV (default
         tools/band_gap_reference.csv): measured gaps; that file states for
         every value where it comes from and how far it was checked

Output (folder --out, default figs/):
  band_gap_vs_eads_mp.png, band_gap_vs_eads_exp.png   one panel for each
        adsorbate of --adsorbates (default OH O H); every point is one
        substrate (bare surface), labelled with its formula
For every panel the Pearson correlation over the substrates is printed (n is
the number of substrates, so it is a description of these points and not a
test).
"""

import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_db import ADS, CELL_FONT, sub  # noqa: E402

INK = "#191919"
GRID = "#d9d9d9"
POINT = "#257de0"
HERE = os.path.dirname(os.path.abspath(__file__))


def bare(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["cocatalyst"] == "None"]
    subs = list(dict.fromkeys(r["substrate"] for r in rows))
    e = {(r["substrate"], r["adsorbate"]): float(r["E_ads_eV"])
         for r in rows if r["E_ads_eV"]}
    return subs, e


def gaps(path, column):
    if not path or not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["substrate"]: float(r[column])
                for r in csv.DictReader(f) if r.get(column) not in (None, "")}


def spread_labels(x, y, gap, near):
    """label heights: the points' own; labels of points closer than `near`
    in x are pushed apart to at least `gap`"""
    out = np.array(y, dtype=float)
    placed = []
    for i in np.argsort(y):
        for j in placed:
            if abs(x[i] - x[j]) < near and out[i] - out[j] < gap:
                out[i] = out[j] + gap
        placed.append(i)
    return out


def figure(subs, e, gap, ads, xlabel, out):
    names = [s for s in subs if s in gap]
    if len(names) < 3:
        print(f"  {out}: fewer than 3 substrates with a band gap, skipped")
        return
    x = np.array([gap[s] for s in names])
    fig, axes = plt.subplots(1, len(ads), figsize=(8.2 * len(ads), 7.4),
                             squeeze=False)
    span = x.max() - x.min()
    for ax, a in zip(axes[0], ads):
        y = np.array([e[(s, a)] for s in names])
        ax.scatter(x, y, s=130, color=POINT, edgecolor="white",
                   linewidth=2, zorder=3)
        yl = spread_labels(x, y, 0.075 * (y.max() - y.min()),
                           0.30 * span)
        gap_y = 0.075 * (y.max() - y.min())
        any_left = False
        for i, s in enumerate(names):
            # a label goes to the left when another point sits where the
            # label on the right would be
            blocked = any(j != i and 0 < x[j] - x[i] < 0.30 * span
                          and abs(y[j] - yl[i]) < 0.6 * gap_y
                          for j in range(len(names)))
            any_left = any_left or blocked
            side = -1 if blocked else 1
            ax.annotate(sub(s), (x[i], y[i]),
                        xytext=(x[i] + side * 0.035 * span, yl[i]),
                        fontsize=CELL_FONT, color=INK, va="center",
                        ha="right" if blocked else "left",
                        arrowprops=dict(arrowstyle="-", color="#8a8a8a",
                                        lw=0.8, shrinkA=0, shrinkB=5))
        ax.set_xlim(x.min() - (0.30 if any_left else 0.08) * span,
                    x.max() + 0.40 * span)
        ax.set_ylim(y.min() - 0.08 * (y.max() - y.min()),
                    max(y.max(), yl.max()) + 0.08 * (y.max() - y.min()))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"E$_{{\\mathrm{{ads}}}}$ of {sub(a)} on the bare "
                      "surface (eV)")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        r = np.corrcoef(x, y)[0, 1]
        print(f"  {a:5s} vs gap: Pearson r = {r:+.2f} (n = {len(names)})")
    fig.tight_layout(w_pad=3.0)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("saved", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=os.path.join("db",
                                                "adsorption_energy_db.csv"))
    p.add_argument("--mp", default=os.path.join("db", "mp_band_data.csv"))
    p.add_argument("--exp", default=os.path.join(HERE,
                                                 "band_gap_reference.csv"))
    p.add_argument("--adsorbates", nargs="+", default=["OH", "O", "H"],
                   choices=ADS)
    p.add_argument("--out", default="figs")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    subs, e = bare(args.db)
    for tag, path, col, xl in (
            ("mp", args.mp, "band_gap_eV",
             "Band gap, Materials Project (calculated) (eV)"),
            ("exp", args.exp, "Eg_exp_eV", "Band gap, measured (eV)")):
        g = gaps(path, col)
        if not g:
            print(f"no band gaps from {path} ({tag}), figure skipped")
            continue
        print(f"{tag}: " + ", ".join(f"{s} {g[s]:.2f}" for s in subs
                                      if s in g))
        figure(subs, e, g, args.adsorbates, xl,
               os.path.join(args.out, f"band_gap_vs_eads_{tag}.png"))


if __name__ == "__main__":
    main()
