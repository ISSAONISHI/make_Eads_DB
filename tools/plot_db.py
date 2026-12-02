# -*- coding: utf-8 -*-
"""
tools/plot_db.py -- figures from db/adsorption_energy_db.csv (seminar slides).

  python tools\\plot_db.py --substrates NaTaO3 SrTiO3
  python tools\\plot_db.py --db C:\\path\\to\\adsorption_energy_db.csv --out figs

Reads the CSV only (any environment with numpy and matplotlib; default font,
all text 20 pt, labels in English). Output (folder --out, default figs/):
  heatmap_<substrate>.png  E_ads of every surface x adsorbate (eV, CHE).
                           A black frame marks a value that comes from a
                           candidate that reacted (src "reacted").
  parity_<A>_vs_<B>.png    E_ads on substrate B against substrate A for the
                           same surface and adsorbate (first two substrates)
  diff_<A>_vs_<B>.png      the difference B - A as a heatmap
The numbers of the comparison (n, MAE, mean difference, Pearson r) are
printed.
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FONT = 20
plt.rcParams.update({"font.size": FONT, "axes.titlesize": FONT,
                     "axes.labelsize": FONT, "xtick.labelsize": FONT,
                     "ytick.labelsize": FONT, "legend.fontsize": FONT,
                     "figure.titlesize": FONT})

ADS = ["CO2", "COOH", "CO", "H", "OH", "O", "OOH"]
METALS = ["Fe", "Co", "Ni", "Cu", "Ru", "Rh", "Pd", "Ag", "Os", "Ir", "Pt",
          "Au"]
OXIDES = ["CoOx", "MnOx", "FeOOH", "NiO", "Cu2O", "Cr2O3", "IrOx", "RuO2"]
CR = [n for m in ("Rh", "Au", "Ag")
      for n in (f"CrOx-on-{m}", f"Cr2O3-on-{m}", f"{m}-on-Cr2O3")]
LEFT = ["None"] + METALS            # bare substrate and metals
RIGHT = OXIDES + CR                 # oxides and Cr-modified

CELL_W, CELL_H = 0.95, 0.45         # inches per heatmap cell


def load(path):
    """{(substrate, cocatalyst, adsorbate): (E_ads or nan, src)}"""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            e = float(r["E_ads_eV"]) if r["E_ads_eV"] else np.nan
            out[(r["substrate"], r["cocatalyst"], r["adsorbate"])] = \
                (e, r["src"])
    return out


def matrix(db, sub, names, sub2=None):
    """values (rows names x ADS); with sub2 the difference sub2 - sub."""
    v = np.full((len(names), len(ADS)), np.nan)
    reacted = np.zeros(v.shape, dtype=bool)
    for i, n in enumerate(names):
        for j, a in enumerate(ADS):
            e, src = db.get((sub, n, a), (np.nan, ""))
            if sub2 is None:
                v[i, j] = e
                reacted[i, j] = src == "reacted"
            else:
                e2, src2 = db.get((sub2, n, a), (np.nan, ""))
                v[i, j] = e2 - e
                reacted[i, j] = "reacted" in (src, src2)
    return v, reacted


def draw_panel(fig, rect, vals, reacted, names, norm, cmap, ylabel_names=True):
    ax = fig.add_axes(rect)
    im = ax.imshow(vals, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(ADS)))
    ax.set_xticklabels(ADS)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    lo, hi = norm.vmin, norm.vmax
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                ax.text(j, i, "-", ha="center", va="center", fontsize=FONT)
                continue
            dark = abs(v) > 0.65 * max(abs(lo), abs(hi))
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=FONT, color="white" if dark else "black")
            if reacted[i, j]:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                       ec="black", lw=3))
    return ax, im


def two_panel_figure(left, right, norm, cmap, title, cbar_label, out):
    n_l, n_r = len(LEFT), len(RIGHT)
    w_ax = CELL_W * len(ADS)
    top, bottom = 1.55, 0.25
    h = CELL_H * n_r + top + bottom
    lab_l, lab_r, gap, cb_w, cb_pad, cb_lab = 0.95, 2.15, 0.25, 0.3, 0.3, 1.5
    w = lab_l + w_ax + gap + lab_r + w_ax + cb_pad + cb_w + cb_lab
    fig = plt.figure(figsize=(w, h))

    def rect(x0, rows):
        return [x0 / w, (h - top - CELL_H * rows) / h, w_ax / w,
                CELL_H * rows / h]

    x_l = lab_l
    x_r = lab_l + w_ax + gap + lab_r
    draw_panel(fig, rect(x_l, n_l), left[0], left[1], LEFT, norm, cmap)
    _, im = draw_panel(fig, rect(x_r, n_r), right[0], right[1], RIGHT, norm,
                       cmap)
    cax = fig.add_axes([(x_r + w_ax + cb_pad) / w, (h - top - 4.5) / h,
                        cb_w / w, 4.5 / h])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(cbar_label, fontsize=FONT)
    cb.ax.tick_params(labelsize=FONT)
    fig.text(0.01, 1 - 0.28 / h, title, fontsize=FONT, va="center",
             ha="left")
    fig.savefig(out, dpi=120, facecolor="white")
    plt.close(fig)
    print("saved", out)


def parity(db, a, b, out):
    pts = {ad: ([], []) for ad in ADS}
    xs, ys = [], []
    for n in LEFT + RIGHT:
        for ad in ADS:
            ea = db.get((a, n, ad), (np.nan, ""))[0]
            eb = db.get((b, n, ad), (np.nan, ""))[0]
            if np.isfinite(ea) and np.isfinite(eb):
                pts[ad][0].append(ea)
                pts[ad][1].append(eb)
                xs.append(ea)
                ys.append(eb)
    xs, ys = np.array(xs), np.array(ys)
    d = ys - xs
    r = np.corrcoef(xs, ys)[0, 1]
    print(f"{b} vs {a}: n = {len(xs)}, MAE = {np.abs(d).mean():.3f} eV, "
          f"mean({b}-{a}) = {d.mean():+.3f} eV, Pearson r = {r:.3f}")
    fig, ax = plt.subplots(figsize=(11.5, 8))
    colors = plt.get_cmap("tab10")
    for k, ad in enumerate(ADS):
        ax.scatter(*pts[ad], s=70, color=colors(k), label=ad,
                   edgecolor="white", lw=0.6)
    lo = min(xs.min(), ys.min()) - 0.3
    hi = max(xs.max(), ys.max()) + 0.3
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"E_ads on {a} (eV)")
    ax.set_ylabel(f"E_ads on {b} (eV)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.text(0.03, 0.97, f"n = {len(xs)}\nMAE = {np.abs(d).mean():.2f} eV\n"
            f"r = {r:.2f}", transform=ax.transAxes, va="top", fontsize=FONT)
    fig.tight_layout()
    fig.savefig(out, dpi=120, facecolor="white")
    plt.close(fig)
    print("saved", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=os.path.join("db",
                                                "adsorption_energy_db.csv"))
    p.add_argument("--out", default="figs")
    p.add_argument("--substrates", nargs="+", default=["NaTaO3", "SrTiO3"])
    p.add_argument("--vlim", type=float, default=3.0,
                   help="color range of the E_ads heatmaps (+-eV)")
    p.add_argument("--dlim", type=float, default=1.5,
                   help="color range of the difference heatmap (+-eV)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    db = load(args.db)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-args.vlim, vmax=args.vlim)
    for s in args.substrates:
        two_panel_figure(matrix(db, s, LEFT), matrix(db, s, RIGHT), norm,
                         "coolwarm",
                         f"{s}: adsorption energy E_ads (eV)   "
                         f"[black frame: reacted candidate]",
                         "E_ads (eV)",
                         os.path.join(args.out, f"heatmap_{s}.png"))
    if len(args.substrates) >= 2:
        a, b = args.substrates[:2]
        parity(db, a, b, os.path.join(args.out, f"parity_{a}_vs_{b}.png"))
        dn = TwoSlopeNorm(vcenter=0.0, vmin=-args.dlim, vmax=args.dlim)
        two_panel_figure(matrix(db, a, LEFT, b), matrix(db, a, RIGHT, b), dn,
                         "PuOr_r", f"E_ads({b}) - E_ads({a}) (eV)",
                         "difference (eV)",
                         os.path.join(args.out, f"diff_{a}_vs_{b}.png"))


if __name__ == "__main__":
    main()
