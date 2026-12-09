# -*- coding: utf-8 -*-
"""
tools/plot_overview.py -- overview figures over all substrates of
db/adsorption_energy_db.csv (seminar slides; added 2026-12-09). Reads the
CSV only (numpy and matplotlib; default font, all text 20 pt, labels in
English, as tools/plot_db.py).

  python tools\\plot_overview.py
  python tools\\plot_overview.py --db C:\\path\\to\\adsorption_energy_db.csv --out figs

Output (folder --out, default figs/):
  overview_pairwise_mae.png   mean absolute difference of E_ads between
        every two substrates (over the 30 surfaces x 7 adsorbates both
        have), as a matrix
  overview_spread_by_cocatalyst.png   for every cocatalyst surface the
        standard deviation of E_ads over the substrates, averaged over the
        7 adsorbates (ranked bars, colour = kind of cocatalyst); the text
        at each bar gives in how many substrates the layer collapsed
        (04 column layer_collapsed), if the CSV has that column
  overview_spread_by_adsorbate.png    the same standard deviation averaged
        over the cocatalysts of each kind, per adsorbate (grouped bars)
  overview_spread_by_kind.png   the same standard deviation averaged over
        the 7 adsorbates and the surfaces of each kind: bare surface, metal,
        oxide, Cr-modified (4 bars)
  overview_bare_surface.png   E_ads on the bare substrates (substrate x
        adsorbate); a black frame marks a value from a candidate that
        reacted (src "reacted")
The numbers behind the figures are printed.
"""

import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_db import ADS, CELL_FONT, FONT, METALS, sub  # noqa: E402

KINDS = ["Metal", "Oxide", "Cr-modified"]
KIND_COLOR = {"Metal": "#257de0", "Oxide": "#f47230",
              "Cr-modified": "#00b894"}
BARE = "Bare surface"
BARE_COLOR = "#8a8a8a"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
INK = "#191919"
GRID = "#d9d9d9"


def kind_of(cocatalyst):
    if cocatalyst == "None":
        return None
    if cocatalyst in METALS:
        return "Metal"
    return "Cr-modified" if "-on-" in cocatalyst else "Oxide"


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    subs = list(dict.fromkeys(r["substrate"] for r in rows))
    cocs = list(dict.fromkeys(r["cocatalyst"] for r in rows))
    e, src, collapsed = {}, {}, {}
    for r in rows:
        key = (r["substrate"], r["cocatalyst"], r["adsorbate"])
        e[key] = float(r["E_ads_eV"]) if r["E_ads_eV"] else np.nan
        src[key] = r.get("src", "")
        if r.get("layer_collapsed") not in (None, ""):
            collapsed[(r["substrate"], r["cocatalyst"])] = \
                r["layer_collapsed"] == "True"
    return subs, cocs, e, src, collapsed


def clean_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK)


def pairwise_mae(subs, cocs, e, out):
    n = len(subs)
    m = np.full((n, n), np.nan)
    for i, a in enumerate(subs):
        for j, b in enumerate(subs):
            if i == j:
                continue
            d = [abs(e[(a, c, x)] - e[(b, c, x)]) for c in cocs for x in ADS
                 if (a, c, x) in e and (b, c, x) in e]
            m[i, j] = np.nanmean(d)
    cell = 1.15
    fig, ax = plt.subplots(figsize=(cell * n + 4.2, cell * n + 2.6))
    lo, hi = np.nanmin(m), np.nanmax(m)
    im = ax.imshow(m, cmap=SEQ, vmin=lo, vmax=hi)
    ax.set_xticks(range(n))
    ax.set_xticklabels([sub(s) for s in subs], rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels([sub(s) for s in subs])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(n):
        for j in range(n):
            if i != j:
                dark = (m[i, j] - lo) > 0.55 * (hi - lo)
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center",
                        fontsize=CELL_FONT, color="white" if dark else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Mean |$\\Delta$E$_{\\mathrm{ads}}$| (eV)", fontsize=FONT)
    cb.ax.tick_params(labelsize=FONT)
    cb.outline.set_visible(False)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("saved", out)
    off = m[~np.isnan(m)]
    print(f"  pairwise mean |dE_ads|: {off.min():.2f} - {off.max():.2f} eV "
          f"(mean {off.mean():.2f})")
    for i, s in enumerate(subs):
        print(f"    {s:8s} mean to the others {np.nanmean(m[i]):.3f}")


def spread(subs, cocs, e):
    """{cocatalyst: {adsorbate: SD over the substrates}}"""
    out = {}
    for c in cocs:
        out[c] = {}
        for x in ADS:
            v = [e[(s, c, x)] for s in subs if (s, c, x) in e
                 and not np.isnan(e[(s, c, x)])]
            out[c][x] = float(np.std(v)) if len(v) > 1 else np.nan
    return out


def spread_by_cocatalyst(subs, cocs, e, collapsed, out):
    sd = spread(subs, cocs, e)
    names = [c for c in cocs if kind_of(c)]
    mean = {c: float(np.nanmean(list(sd[c].values()))) for c in names}
    names.sort(key=lambda c: mean[c])
    n_col = {c: sum(collapsed.get((s, c), False) for s in subs)
             for c in names}
    fig, ax = plt.subplots(figsize=(13.5, 0.5 * len(names) + 1.8))
    y = np.arange(len(names))
    ax.barh(y, [mean[c] for c in names], height=0.66,
            color=[KIND_COLOR[kind_of(c)] for c in names],
            edgecolor="white", linewidth=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels([sub(c) for c in names])
    ax.set_ylim(-0.7, len(names) - 0.3)
    xmax = max(mean.values())
    ax.set_xlim(0, xmax * 1.30)
    ax.set_xlabel("SD of E$_{\\mathrm{ads}}$ over the photocatalysts (eV)")
    if collapsed:
        for i, c in enumerate(names):
            ax.text(mean[c] + 0.012 * xmax, i, f"{n_col[c]}/{len(subs)}",
                    va="center", ha="left", fontsize=CELL_FONT, color=INK)
        ax.text(0.99, 0.02, "n/%d: photocatalysts on which\nthe layer "
                "collapsed" % len(subs), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=CELL_FONT, color=INK)
    handles = [Rectangle((0, 0), 1, 1, color=KIND_COLOR[k]) for k in KINDS]
    ax.legend(handles, KINDS, frameon=False, loc="lower right",
              bbox_to_anchor=(1.0, 0.16))
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    clean_axes(ax)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("saved", out)
    for k in KINDS:
        v = [mean[c] for c in names if kind_of(c) == k]
        print(f"  {k:12s} mean SD {np.mean(v):.3f} eV (n = {len(v)})")
    if collapsed:
        x = np.array([n_col[c] for c in names], dtype=float)
        yv = np.array([mean[c] for c in names])
        print(f"  SD vs number of collapsed substrates: Pearson r = "
              f"{np.corrcoef(x, yv)[0, 1]:.2f} (n = {len(names)})")
        ox = [c for c in names if kind_of(c) != "Metal"]
        x = np.array([n_col[c] for c in ox], dtype=float)
        yv = np.array([mean[c] for c in ox])
        print(f"    oxides and Cr-modified only: r = "
              f"{np.corrcoef(x, yv)[0, 1]:.2f} (n = {len(ox)})")
    print("  ranking:", ", ".join(f"{c} {mean[c]:.2f}"
                                  for c in reversed(names)))


def spread_by_adsorbate(subs, cocs, e, out):
    sd = spread(subs, cocs, e)
    val = {k: [float(np.nanmean([sd[c][x] for c in cocs
                                 if kind_of(c) == k])) for x in ADS]
           for k in KINDS}
    fig, ax = plt.subplots(figsize=(12.5, 6.5))
    x = np.arange(len(ADS))
    w = 0.26
    for i, k in enumerate(KINDS):
        ax.bar(x + (i - 1) * w, val[k], width=w, color=KIND_COLOR[k],
               edgecolor="white", linewidth=1.5, label=k)
    ax.set_xticks(x)
    ax.set_xticklabels([sub(a) for a in ADS])
    ax.set_xlabel("Adsorbate")
    ax.set_ylabel("SD of E$_{\\mathrm{ads}}$ over\nthe photocatalysts (eV)")
    ax.legend(frameon=False, loc="upper left")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    clean_axes(ax)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("saved", out)
    for k in KINDS:
        print(f"  {k:12s} " + "  ".join(f"{a} {v:.2f}"
                                        for a, v in zip(ADS, val[k])))


def spread_by_kind(subs, cocs, e, out):
    sd = spread(subs, cocs, e)
    labels = [BARE] + KINDS
    val = [float(np.nanmean(list(sd["None"].values())))]
    val += [float(np.nanmean([sd[c][x] for c in cocs if kind_of(c) == k
                              for x in ADS])) for k in KINDS]
    n = [1] + [sum(kind_of(c) == k for c in cocs) for k in KINDS]
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    x = np.arange(len(labels))
    ax.bar(x, val, width=0.6, color=[BARE_COLOR] + [KIND_COLOR[k]
                                                    for k in KINDS])
    for i, v in enumerate(val):
        ax.text(i, v + 0.02 * max(val), f"{v:.2f}", ha="center",
                va="bottom", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n(n = {m})" for k, m in zip(labels, n)])
    ax.set_ylim(0, max(val) * 1.12)
    ax.set_ylabel("SD of E$_{\\mathrm{ads}}$ over\nthe photocatalysts (eV)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    clean_axes(ax)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("saved", out)
    for k, v, m in zip(labels, val, n):
        print(f"  {k:12s} mean SD {v:.3f} eV (n = {m} surfaces)")


def bare_surface(subs, e, src, vlim, out):
    v = np.array([[e.get((s, "None", a), np.nan) for a in ADS]
                  for s in subs])
    cw, ch = 1.25, 0.62
    fig, ax = plt.subplots(figsize=(cw * len(ADS) + 4.6,
                                    ch * len(subs) + 1.8))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vlim, vmax=vlim)
    im = ax.imshow(v, cmap="coolwarm", norm=norm, aspect="auto")
    ax.set_xticks(range(len(ADS)))
    ax.set_xticklabels([sub(a) for a in ADS])
    ax.set_yticks(range(len(subs)))
    ax.set_yticklabels([sub(s) for s in subs])
    ax.set_xlabel("Adsorbate")
    ax.set_ylabel("Photocatalyst (bare surface)")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, s in enumerate(subs):
        for j, a in enumerate(ADS):
            if np.isnan(v[i, j]):
                continue
            ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center",
                    fontsize=CELL_FONT,
                    color="white" if abs(v[i, j]) > 0.65 * vlim else INK)
            if src.get((s, "None", a)) == "reacted":
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                       ec="black", lw=3))
    if any(src.get((s, "None", a)) == "reacted" for s in subs for a in ADS):
        ax.text(1.0, -0.17, "Black frame: the adsorbate reacted with the "
                "surface", transform=ax.transAxes, ha="right", va="top",
                fontsize=CELL_FONT, color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("E$_{\\mathrm{ads}}$ (eV)", fontsize=FONT)
    cb.ax.tick_params(labelsize=FONT)
    cb.outline.set_visible(False)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("saved", out)
    for j, a in enumerate(ADS):
        col = v[:, j]
        print(f"  {a:5s} {np.nanmin(col):+.2f} "
              f"({subs[int(np.nanargmin(col))]}) to {np.nanmax(col):+.2f} "
              f"({subs[int(np.nanargmax(col))]}), SD {np.nanstd(col):.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=os.path.join("db",
                                                "adsorption_energy_db.csv"))
    p.add_argument("--out", default="figs")
    p.add_argument("--vlim", type=float, default=3.0,
                   help="colour limit of the bare-surface map (eV)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    subs, cocs, e, src, collapsed = load(args.db)
    print(f"{len(subs)} substrates, {len(cocs)} surfaces each")
    pairwise_mae(subs, cocs, e,
                 os.path.join(args.out, "overview_pairwise_mae.png"))
    spread_by_cocatalyst(subs, cocs, e, collapsed, os.path.join(
        args.out, "overview_spread_by_cocatalyst.png"))
    spread_by_adsorbate(subs, cocs, e, os.path.join(
        args.out, "overview_spread_by_adsorbate.png"))
    spread_by_kind(subs, cocs, e,
                   os.path.join(args.out, "overview_spread_by_kind.png"))
    bare_surface(subs, e, src, args.vlim,
                 os.path.join(args.out, "overview_bare_surface.png"))


if __name__ == "__main__":
    main()
