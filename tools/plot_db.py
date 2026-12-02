# -*- coding: utf-8 -*-
"""
tools/plot_db.py -- figures from db/adsorption_energy_db.csv (seminar slides).

  python tools\\plot_db.py --substrates NaTaO3 SrTiO3
  python tools\\plot_db.py --db C:\\path\\to\\adsorption_energy_db.csv --out figs

Reads the CSV only (any environment with numpy and matplotlib; default font,
all text 20 pt, labels in English). Output (folder --out, default figs/):
  heatmap_<substrate>_<group>.png  E_ads (eV, CHE) of surface x adsorbate,
                           one figure per group (metals / oxides = bare
                           substrate + oxides / crmod = Cr-modified), each
                           about slide size so that 20 pt text stays large.
                           A black frame marks a value that comes from a
                           candidate that reacted (src "reacted").
  parity_<A>_vs_<B>.png    E_ads on substrate B against substrate A for the
                           same surface and adsorbate (first two substrates);
                           marker by reaction (HER circle, OER star, CO2RR
                           square), colour by adsorbate; no metrics in the
                           figure
  diff_<A>_vs_<B>_<group>.png  the difference B - A as a heatmap
  crmod_bars_<substrate>_<M>.png   E_ads of the metal M (Rh, Au, Ag) alone and
                           with the three Cr modifications (grouped bars)
  crmod_diff_<substrate>.png  E_ads(Cr-modified) - E_ads(M alone) heatmap
The numbers of the comparison (n, MAE, mean difference, Pearson r) are
printed.
"""

import argparse
import csv
import os
import re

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
GROUPS = {"metals": METALS,                 # 12 rows
          "oxides": ["None"] + OXIDES,      # bare substrate + 8 oxides
          "crmod": CR}                      # 9 Cr-modified
ALL = [n for g in GROUPS.values() for n in g]

CELL_W, CELL_H = 1.05, 0.58         # inches per heatmap cell
CELL_FONT = 16                      # numbers inside the cells (pt)


def sub(text):
    """Chemical formula with subscripts (matplotlib mathtext):
    CO2 -> CO$_2$, Cr2O3-on-Rh -> Cr$_2$O$_3$-on-Rh, CoOx -> CoO$_x$."""
    text = re.sub(r"(?<=[A-Za-z])(\d+)", r"$_{\1}$", text)
    return re.sub(r"(?<=O)x(?=$|-)", r"$_x$", text)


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


def heatmap_figure(vals, reacted, names, norm, cmap, cbar_label, out):
    w_ax, h_ax = CELL_W * len(ADS), CELL_H * len(names)
    lab = 0.9 + 0.17 * max(len(n) for n in names)     # tick labels + ylabel
    w, h = lab + w_ax + 2.0, h_ax + 1.4
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([lab / w, 0.95 / h, w_ax / w, h_ax / h])
    im = ax.imshow(vals, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(ADS)))
    ax.set_xticklabels([sub(a) for a in ADS])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([sub(n) for n in names])
    ax.set_xlabel("Adsorbate")
    ax.set_ylabel("Cocatalyst")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    lo, hi = norm.vmin, norm.vmax
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                ax.text(j, i, "-", ha="center", va="center", fontsize=CELL_FONT)
                continue
            dark = abs(v) > 0.65 * max(abs(lo), abs(hi))
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=CELL_FONT, color="white" if dark else "black")
            if reacted[i, j]:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                       ec="black", lw=3))
    cax = fig.add_axes([(lab + w_ax + 0.25) / w, 0.95 / h, 0.3 / w,
                        h_ax / h])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(cbar_label, fontsize=FONT)
    cb.ax.tick_params(labelsize=FONT)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("saved", out)


def parity(db, a, b, out):
    pts = {ad: ([], []) for ad in ADS}
    xs, ys = [], []
    for n in ALL:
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
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    colors = plt.get_cmap("tab10")
    # marker by reaction: HER circle, OER star, CO2RR square
    marker = {"HER": ("o", 70), "OER": ("*", 190), "CO2RR": ("s", 70)}
    rname = {"CO2": "CO2RR", "COOH": "CO2RR", "CO": "CO2RR", "H": "HER",
             "OH": "OER", "O": "OER", "OOH": "OER"}
    ad_handles = []
    for k, ad in enumerate(ADS):
        m, size = marker[rname[ad]]
        ax.scatter(*pts[ad], s=size, marker=m, color=colors(k),
                   edgecolor="white", lw=0.6)
        ad_handles.append(plt.Line2D([], [], ls="", marker=m, color=colors(k),
                                     markersize=11 if m != "*" else 16,
                                     label=sub(ad)))
    lo = min(xs.min(), ys.min()) - 0.3
    hi = max(xs.max(), ys.max()) + 0.3
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"E$_{{\\mathrm{{ads}}}}$ on {sub(a)} (eV)")
    ax.set_ylabel(f"E$_{{\\mathrm{{ads}}}}$ on {sub(b)} (eV)")
    rx_handles = [plt.Line2D([], [], ls="", marker=marker[r][0], color="gray",
                             markersize=11 if r != "OER" else 16,
                             label=sub(r)) for r in ("CO2RR", "HER", "OER")]
    leg_rx = ax.legend(handles=rx_handles, loc="lower right", frameon=True,
                       framealpha=0.95, edgecolor="none", borderpad=0.4)
    ax.add_artist(leg_rx)
    ax.legend(handles=ad_handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              frameon=False, title="Adsorbate", title_fontsize=FONT)
    fig.savefig(out, dpi=120, facecolor="white", bbox_inches="tight",
                pad_inches=0.15)
    plt.close(fig)
    print("saved", out)


def crmod_bars(db, sub_name, metal, out):
    names = [metal, f"CrOx-on-{metal}", f"Cr2O3-on-{metal}",
             f"{metal}-on-Cr2O3"]
    colors = ["#555555", "tab:blue", "tab:orange", "tab:green"]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    w = 0.2
    for k, n in enumerate(names):
        y = [db.get((sub_name, n, a), (np.nan, ""))[0] for a in ADS]
        ax.bar(np.arange(len(ADS)) + (k - 1.5) * w, y, w, color=colors[k],
               label=sub(n))
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(len(ADS)))
    ax.set_xticklabels([sub(a) for a in ADS])
    ax.set_ylabel("E$_{\\mathrm{ads}}$ (eV)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              frameon=False, columnspacing=1.2, handlelength=1.2)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.15)
    plt.close(fig)
    print("saved", out)


def crmod_diff(db, sub_name, lim, out):
    names, vals = [], []
    for n in CR:
        base = n.split("-on-")[1] if n.split("-on-")[1] in METALS \
            else n.split("-on-")[0]
        names.append(n)
        vals.append([db.get((sub_name, n, a), (np.nan, ""))[0]
                     - db.get((sub_name, base, a), (np.nan, ""))[0]
                     for a in ADS])
    vals = np.array(vals)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    heatmap_figure(vals, np.zeros(vals.shape, dtype=bool), names, norm,
                   "PuOr_r", "$\\Delta$E$_{\\mathrm{ads}}$ (eV)",
                   out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=os.path.join("db",
                                                "adsorption_energy_db.csv"))
    p.add_argument("--out", default="figs")
    p.add_argument("--substrates", nargs="+", default=["NaTaO3", "SrTiO3"])
    p.add_argument("--cell-font", type=float, default=CELL_FONT,
                   help="font size of the numbers inside the cells (pt)")
    p.add_argument("--vlim", type=float, default=3.0,
                   help="color range of the E_ads heatmaps (+-eV)")
    p.add_argument("--dlim", type=float, default=1.5,
                   help="color range of the difference heatmap (+-eV)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    globals()["CELL_FONT"] = args.cell_font
    db = load(args.db)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-args.vlim, vmax=args.vlim)
    for s in args.substrates:
        for g, names in GROUPS.items():
            v, rc = matrix(db, s, names)
            heatmap_figure(v, rc, names, norm, "coolwarm", "E$_{\\mathrm{ads}}$ (eV)",
                           os.path.join(args.out, f"heatmap_{s}_{g}.png"))
    for s_ in args.substrates:
        for m in ("Rh", "Au", "Ag"):
            crmod_bars(db, s_, m,
                       os.path.join(args.out, f"crmod_bars_{s_}_{m}.png"))
        crmod_diff(db, s_, args.dlim,
                   os.path.join(args.out, f"crmod_diff_{s_}.png"))
    if len(args.substrates) >= 2:
        a, b = args.substrates[:2]
        parity(db, a, b, os.path.join(args.out, f"parity_{a}_vs_{b}.png"))
        dn = TwoSlopeNorm(vcenter=0.0, vmin=-args.dlim, vmax=args.dlim)
        for g, names in GROUPS.items():
            v, rc = matrix(db, a, names, b)
            heatmap_figure(v, rc, names, dn, "PuOr_r",
                           f"E$_{{\\mathrm{{ads}}}}$({sub(b)}) - E$_{{\\mathrm{{ads}}}}$({sub(a)}) (eV)",
                           os.path.join(args.out, f"diff_{a}_vs_{b}_{g}.png"))


if __name__ == "__main__":
    main()
