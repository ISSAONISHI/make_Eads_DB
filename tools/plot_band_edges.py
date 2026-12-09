# -*- coding: utf-8 -*-
"""
tools/plot_band_edges.py -- band-edge positions of the substrates (literature)
against the limiting potentials of the reactions on the surfaces of the
descriptor DB (seminar slides; added 2026-12-09). Reads CSV files only (numpy
and matplotlib; default font, all text 20 pt, labels in English, as
tools/plot_db.py).

  python tools\\plot_band_edges.py
  python tools\\plot_band_edges.py --db C:\\path\\to\\descriptor_db.csv --out figs

Input
  --db     db/descriptor_db.csv (06_build_descriptor_db.py)
  --bands  CSV with the columns substrate, CB_V_RHE, VB_V_RHE (default
           tools/band_edge_reference.csv). That file states for every value
           the method, the source and how far it was checked; substrates
           without a value are left out of the figures.

Limiting potentials (V vs RHE; computational hydrogen electrode, from the
energies of the DB: no zero-point, entropy or solvation terms)
  HER       U_L = -|E_H|            (both steps downhill below U_L)
  CO2 -> CO U_L = -CO2RR_dEmax      (max(E_COOH - E_CO2, E_CO - E_COOH))
  OER       U_L = +OER_dEmax4       (largest of the four steps)
A reduction counts as within reach of the conduction-band electrons when
U_L > CB, the OER as within reach of the valence-band holes when U_L < VB.
This compares energies only: it says nothing about rates, band bending,
recombination or the transfer between substrate and cocatalyst.

Output (folder --out, default figs/)
  band_edges.png   CB and VB of each substrate with the H+/H2 (0 V) and
                   O2/H2O (1.23 V) levels
  band_reach.png   for each substrate the number of loaded surfaces (of 29)
                   whose HER, CO2 -> CO and OER limiting potentials are
                   within reach of its band edges
  band_cb_vs_eads.png   for each adsorbate of --adsorbates (default H
                   COOH) the mean E_ads over the loaded surfaces of each
                   substrate against its CB; the bars are the standard
                   deviation over the cocatalysts, the dashed line the mean
                   over all substrates
  band_summary.png one wide figure for a slide: the band diagram on the
                   left and the panels of band_cb_vs_eads.png on the right
                   (shared axis of E_ads; text 24 / 20 pt because the figure
                   is shown at about half its size)
The numbers are printed.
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
MUTED = "#8a8a8a"
COLOR = {"HER": "#257de0", "CO2RR": "#00b894", "OER": "#f47230"}
NAME = {"HER": "HER", "CO2RR": "CO$_2$ $\\rightarrow$ CO", "OER": "OER"}
HERE = os.path.dirname(os.path.abspath(__file__))


def load_bands(path):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("CB_V_RHE") not in (None, "") and \
                    r.get("VB_V_RHE") not in (None, ""):
                out[r["substrate"]] = (float(r["CB_V_RHE"]),
                                       float(r["VB_V_RHE"]))
    return out


def load_db(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    subs = list(dict.fromkeys(r["substrate"] for r in rows))
    return subs, rows


def limits(r):
    """{reaction: U_L (V vs RHE)}; None where a value is missing"""
    def num(k):
        return float(r[k]) if r.get(k) not in (None, "") else None
    h, c, o = num("HER_absE"), num("CO2RR_dEmax"), num("OER_dEmax4")
    return {"HER": None if h is None else -h,
            "CO2RR": None if c is None else -c,
            "OER": o}


def band_diagram(names, band, out):
    fig, ax = plt.subplots(figsize=(1.75 * len(names) + 3.2, 7.6))
    w = 0.34
    for i, s in enumerate(names):
        cb, vb = band[s]
        ax.plot([i, i], [cb, vb], color=MUTED, lw=1.2, zorder=1)
        ax.plot([i - w, i + w], [cb, cb], color=INK, lw=5,
                solid_capstyle="butt", zorder=3)
        ax.plot([i - w, i + w], [vb, vb], color=INK, lw=5,
                solid_capstyle="butt", zorder=3)
        ax.text(i, cb - 0.10, f"{cb:+.2f}", ha="center", va="bottom",
                fontsize=CELL_FONT, color=INK)
        ax.text(i, vb + 0.10, f"{vb:+.2f}", ha="center", va="top",
                fontsize=CELL_FONT, color=INK)
    for u, lab in ((0.0, "H$^+$/H$_2$"), (1.23, "O$_2$/H$_2$O")):
        ax.axhline(u, color=MUTED, lw=1.5, ls=(0, (5, 4)), zorder=0)
        ax.text(len(names) - 0.42, u - 0.05, lab, ha="left", va="bottom",
                fontsize=CELL_FONT, color=INK)
    ax.set_xlim(-0.6, len(names) + 0.45)
    lo = min(b[0] for b in band.values())
    hi = max(b[1] for b in band.values())
    ax.set_ylim(hi + 0.55, lo - 0.55)           # negative potentials on top
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([sub(s) for s in names], rotation=45, ha="right")
    ax.set_ylabel("Potential (V vs RHE)")
    ax.text(-0.5, lo - 0.42, "CB", fontsize=CELL_FONT, color=INK,
            va="center")
    ax.text(-0.5, hi + 0.42, "VB", fontsize=CELL_FONT, color=INK,
            va="center")
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("saved", out)


def reach(names, band, rows, out):
    count = {k: [] for k in COLOR}
    total = []
    for s in names:
        cb, vb = band[s]
        loaded = [limits(r) for r in rows
                  if r["substrate"] == s and r["cocatalyst"] != "None"]
        total.append(len(loaded))
        count["HER"].append(sum(u["HER"] is not None and u["HER"] > cb
                                for u in loaded))
        count["CO2RR"].append(sum(u["CO2RR"] is not None and u["CO2RR"] > cb
                                  for u in loaded))
        count["OER"].append(sum(u["OER"] is not None and u["OER"] < vb
                                for u in loaded))
    fig, ax = plt.subplots(figsize=(1.9 * len(names) + 2.8, 7.2))
    x = np.arange(len(names))
    w = 0.27
    for j, k in enumerate(COLOR):
        xs = x + (j - 1) * w
        ax.bar(xs, count[k], width=w, color=COLOR[k], edgecolor="white",
               linewidth=1.5, label=NAME[k])
        for xi, v in zip(xs, count[k]):
            ax.text(xi, v + 0.4, str(v), ha="center", va="bottom",
                    fontsize=CELL_FONT, color=INK)
    n = max(total)
    ax.set_ylim(0, n * 1.22)
    ax.set_xticks(x)
    ax.set_xticklabels([sub(s) for s in names], rotation=45, ha="right")
    ax.set_ylabel(f"Loaded surfaces within reach\nof the band edge (of {n})")
    ax.legend(frameon=False, loc="upper right", ncol=3,
              columnspacing=1.2, handlelength=1.2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("saved", out)
    for i, s in enumerate(names):
        cb, vb = band[s]
        print(f"  {s:8s} CB {cb:+.2f} VB {vb:+.2f} V | within reach: "
              + ", ".join(f"{k} {count[k][i]}/{total[i]}" for k in COLOR))


def cb_vs_eads(names, subs, band, rows, ads, out):
    def values(s, a):
        return np.array([float(r[f"E_{a}"]) for r in rows
                         if r["substrate"] == s and r["cocatalyst"] != "None"
                         and r.get(f"E_{a}") not in (None, "")])
    x = np.array([band[s][0] for s in names])
    span = x.max() - x.min()
    fig, axes = plt.subplots(1, len(ads), figsize=(8.6 * len(ads), 7.4),
                             squeeze=False)
    for ax, a in zip(axes[0], ads):
        mean = np.array([values(s, a).mean() for s in names])
        sd = np.array([values(s, a).std() for s in names])
        every = np.mean([values(s, a).mean() for s in subs])
        ax.axhline(every, color=MUTED, lw=1.5, ls=(0, (5, 4)), zorder=1)
        ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=MUTED,
                    elinewidth=2, capsize=6, zorder=2)
        ax.scatter(x, mean, s=150, color=COLOR["HER"], edgecolor="white",
                   linewidth=2, zorder=3)
        for xi, yi, si, s in zip(x, mean, sd, names):
            ax.text(xi, yi + si + 0.06, sub(s), ha="center", va="bottom",
                    fontsize=CELL_FONT, color=INK, rotation=90)
        ax.set_xlim(x.min() - 0.10 * span, x.max() + 0.10 * span)
        ax.set_ylim((mean - sd).min() - 0.15, (mean + sd).max() + 1.25)
        ax.set_xlabel("CB of the photocatalyst (V vs RHE)")
        ax.set_ylabel(f"E$_{{\\mathrm{{ads}}}}$ of {sub(a)}, loaded "
                      "surfaces (eV)")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        r = np.corrcoef(x, mean)[0, 1]
        print(f"  {a:5s} mean over the loaded surfaces: "
              + ", ".join(f"{s} {m:+.2f}" for s, m in zip(names, mean)))
        print(f"        range {mean.max() - mean.min():.2f} eV, SD over the "
              f"cocatalysts {sd.min():.2f}-{sd.max():.2f} eV, r with CB = "
              f"{r:+.2f} (n = {len(names)})")
    fig.tight_layout(w_pad=3.0)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("saved", out)


def spread_apart(x, gap):
    """label positions: x, neighbours pushed apart to at least `gap`"""
    order = np.argsort(x)
    p = np.array(x, dtype=float)[order]
    for _ in range(50):
        moved = False
        for i in range(len(p) - 1):
            lack = gap - (p[i + 1] - p[i])
            if lack > 1e-9:
                p[i] -= lack / 2
                p[i + 1] += lack / 2
                moved = True
        if not moved:
            break
    out = np.empty(len(p))
    out[order] = p
    return out


def summary(names, subs, band, rows, ads, out, big=24, small=20):
    def values(s, a):
        return np.array([float(r[f"E_{a}"]) for r in rows
                         if r["substrate"] == s and r["cocatalyst"] != "None"
                         and r.get(f"E_{a}") not in (None, "")])
    panel = 6.4                                   # inches, each E_ads panel
    left = 1.25 * len(names) + 2.6
    space = 1.9                 # inches, room for the axis label of panel 1
    fig = plt.figure(figsize=(left + space + panel * len(ads) + 1.6, 9.0))
    grid = fig.add_gridspec(1, 2 + len(ads), wspace=0.10,
                            width_ratios=[left, space] + [panel] * len(ads))
    # --- band diagram
    ax = fig.add_subplot(grid[0])
    w = 0.36
    for i, s in enumerate(names):
        cb, vb = band[s]
        ax.plot([i, i], [cb, vb], color=MUTED, lw=1.5, zorder=1)
        for u in (cb, vb):
            ax.plot([i - w, i + w], [u, u], color=INK, lw=6,
                    solid_capstyle="butt", zorder=3)
        ax.text(i, cb - 0.10, f"{cb:+.2f}", ha="center", va="bottom",
                fontsize=small, color=INK)
        ax.text(i, vb + 0.10, f"{vb:+.2f}", ha="center", va="top",
                fontsize=small, color=INK)
    lo = min(band[s][0] for s in names)
    hi = max(band[s][1] for s in names)
    for u, lab in ((0.0, "H$^+$/H$_2$"), (1.23, "O$_2$/H$_2$O")):
        ax.axhline(u, color=MUTED, lw=1.5, ls=(0, (5, 4)), zorder=0)
        ax.text(len(names) - 0.42, u - 0.05, lab, ha="left", va="bottom",
                fontsize=small, color=INK)
    ax.set_xlim(-0.6, len(names) + 0.75)
    ax.set_ylim(hi + 0.55, lo - 0.55)           # negative potentials on top
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([sub(s) for s in names], rotation=45, ha="right",
                       fontsize=big)
    ax.set_ylabel("Potential (V vs RHE)", fontsize=big)
    ax.tick_params(axis="y", labelsize=big)
    ax.tick_params(axis="x", length=0)
    ax.text(-0.5, lo - 0.40, "CB", fontsize=small, color=INK, va="center")
    ax.text(-0.5, hi + 0.40, "VB", fontsize=small, color=INK, va="center")
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    # --- mean E_ads of the loaded surfaces against the CB
    x = np.array([band[s][0] for s in names])
    span = x.max() - x.min()
    stat = {a: (np.array([values(s, a).mean() for s in names]),
                np.array([values(s, a).std() for s in names])) for a in ads}
    ylo = min((m - d).min() for m, d in stat.values()) - 0.15
    yhi = max((m + d).max() for m, d in stat.values()) + 1.55
    xlim = (x.min() - 0.10 * span, x.max() + 0.10 * span)
    # a rotated label is about 1.3 x its font size wide
    gap = 1.3 * small / 72.0 / panel * (xlim[1] - xlim[0]) / 0.80
    first = None
    for k, a in enumerate(ads):
        ax = fig.add_subplot(grid[2 + k], sharey=first)
        first = first or ax
        mean, sd = stat[a]
        every = np.mean([values(s, a).mean() for s in subs])
        ax.axhline(every, color=MUTED, lw=1.5, ls=(0, (5, 4)), zorder=1)
        ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=MUTED,
                    elinewidth=2.5, capsize=7, zorder=2)
        ax.scatter(x, mean, s=190, color=COLOR["HER"], edgecolor="white",
                   linewidth=2, zorder=3)
        for xi, xt, top, s in zip(x, spread_apart(x, gap), mean + sd, names):
            ax.text(xt, top + 0.08, sub(s), ha="center", va="bottom",
                    fontsize=small, color=INK, rotation=90)
        ax.set_xlim(*xlim)
        ax.set_ylim(ylo, yhi)
        ax.set_title(sub(a), fontsize=big, loc="left", color=INK)
        ax.set_xlabel("CB (V vs RHE)", fontsize=big)
        ax.tick_params(labelsize=big)
        if k == 0:
            ax.set_ylabel("Mean E$_{\\mathrm{ads}}$ on the loaded "
                          "surfaces (eV)", fontsize=big)
        else:
            ax.tick_params(axis="y", labelleft=False, length=0)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("saved", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=os.path.join("db", "descriptor_db.csv"))
    p.add_argument("--bands", default=os.path.join(
        HERE, "band_edge_reference.csv"))
    p.add_argument("--adsorbates", nargs="+", default=["H", "COOH"],
                   choices=ADS)
    p.add_argument("--out", default="figs")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    band = load_bands(args.bands)
    subs, rows = load_db(args.db)
    names = [s for s in subs if s in band]
    missing = [s for s in subs if s not in band]
    if missing:
        print("no band edges (left out):", ", ".join(missing))
    if not names:
        sys.exit(f"no substrate of {args.db} has band edges in {args.bands}")
    print("bare surfaces, limiting potentials (V vs RHE):")
    for s in subs:
        r = [x for x in rows if x["substrate"] == s
             and x["cocatalyst"] == "None"]
        if r:
            u = limits(r[0])
            print(f"  {s:8s} " + "  ".join(
                f"{k} {u[k]:+.2f}" for k in COLOR if u[k] is not None))
    band_diagram(names, band, os.path.join(args.out, "band_edges.png"))
    reach(names, band, rows, os.path.join(args.out, "band_reach.png"))
    cb_vs_eads(names, subs, band, rows, args.adsorbates,
               os.path.join(args.out, "band_cb_vs_eads.png"))
    summary(names, subs, band, rows, args.adsorbates,
            os.path.join(args.out, "band_summary.png"))


if __name__ == "__main__":
    main()
