# -*- coding: utf-8 -*-
"""
tools/plot_neb.py -- energy profiles of the NEB bands of 05_neb_barriers.py
(added 2026-12-03). Reads files only (any environment with numpy and
matplotlib; default font, all text 20 pt, labels in English).

  python tools\\plot_neb.py --substrate NaTaO3
  python tools\\plot_neb.py --substrate NaTaO3 --metals Rh --reactions OH_formation
  python tools\\plot_neb.py --validate

Input: structure/<substrate>/neb/<surface>/<reaction>/neb/path.csv and the
reaction's status.json (--validate: structure/neb_validation/<task>/...).
Output (folder --out, default figs/):
  neb_<substrate>_<M>_<reaction>.png   energy relative to the initial state
        against the path length, one line per surface of the Cr family of
        the metal M (M alone, CrOx-on-M, Cr2O3-on-M, M-on-Cr2O3); the
        marker of the highest image is filled; a dashed line marks a band
        that is not converged, a dotted one a band whose surface changed
        between the end points
  neb_validation_<task>_<reaction>.png   the same for the clean fcc(111)
        slabs of --validate
The barriers are printed.
"""

import argparse
import csv
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRUCTURE_DIR = os.path.join(ROOT, "structure")

FONT = 20
plt.rcParams.update({"font.size": FONT, "axes.titlesize": FONT,
                     "axes.labelsize": FONT, "xtick.labelsize": FONT,
                     "ytick.labelsize": FONT, "legend.fontsize": FONT,
                     "figure.titlesize": FONT})

REACTIONS = {"OH_formation": "O* + H* $\\rightarrow$ OH*",
             "H2O_formation": "OH* + H* $\\rightarrow$ H$_2$O*",
             "O2_dissociation": "O$_2$* $\\rightarrow$ 2 O*"}
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def sub(text):
    """Chemical formula with subscripts (as tools/plot_db.py)."""
    text = re.sub(r"(?<=[A-Za-z])(\d+)", r"$_{\1}$", text)
    return re.sub(r"(?<=O)x(?=$|-)", r"$_x$", text)


def load(reaction_dir):
    """(status dict, path length list, relative energy list) or None."""
    st_path = os.path.join(reaction_dir, "status.json")
    path = os.path.join(reaction_dir, "neb", "path.csv")
    if not os.path.isfile(st_path) or not os.path.isfile(path):
        return None
    with open(st_path) as f:
        st = json.load(f)
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return (st, [float(r["path_length_ang"]) for r in rows],
            [float(r["rel_energy_eV"]) for r in rows])


def figure(entries, title, out):
    """entries: [(label, status, s, e)]"""
    fig, ax = plt.subplots(figsize=(10, 7))
    for k, (label, st, s, e) in enumerate(entries):
        color = COLORS[k % len(COLORS)]
        style = ("--" if st.get("status") == "unconverged" else
                 ":" if st.get("surface_changed") else "-")
        ax.plot(s, e, style, color=color, marker="o", markersize=9,
                markerfacecolor="white",
                label=label if "(" in label else sub(label))
        i = max(range(len(e)), key=lambda j: e[j])
        ax.plot([s[i]], [e[i]], "o", color=color, markersize=9)
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_xlabel("Path length ($\\mathrm{\\AA}$)")
    ax.set_ylabel("Energy relative to the initial state (eV)")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"-> {out}")


def main():
    p = argparse.ArgumentParser(description="NEB energy profiles")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--substrate")
    target.add_argument("--validate", action="store_true")
    p.add_argument("--metals", nargs="+", default=["Rh", "Au", "Ag"])
    p.add_argument("--reactions", nargs="+", default=list(REACTIONS),
                   choices=list(REACTIONS))
    p.add_argument("--structure-dir", default=STRUCTURE_DIR)
    p.add_argument("--out", default="figs")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.validate:
        vdir = os.path.join(args.structure_dir, "neb_validation")
        tasks = sorted(d for d in os.listdir(vdir)
                       if os.path.isdir(os.path.join(vdir, d))) \
            if os.path.isdir(vdir) else []
        groups = [(f"validation_{t}", os.path.join(vdir, t), None,
                   f"fcc(111), UMA {t}") for t in tasks]
    else:
        groups = [(f"{args.substrate}_{m}",
                   os.path.join(args.structure_dir, args.substrate, "neb"),
                   m, f"{sub(args.substrate)}, {m}") for m in args.metals]
    n = 0
    for tag, root, metal, where in groups:
        if not os.path.isdir(root):
            continue
        if metal:
            names = [metal, f"CrOx-on-{metal}", f"Cr2O3-on-{metal}",
                     f"{metal}-on-Cr2O3"]
            dirs = {c: next((d for d in sorted(os.listdir(root))
                             if d.endswith("_" + c)), None) for c in names}
        else:
            dirs = {re.sub(r"^([A-Z][a-z]?)(\d{3})$", r"\1(\2)", d): d
                    for d in sorted(os.listdir(root))
                    if os.path.isdir(os.path.join(root, d))}
        for reaction in args.reactions:
            entries = []
            for label, d in dirs.items():
                got = load(os.path.join(root, d, reaction)) if d else None
                if got is None:
                    continue
                st, s, e = got
                entries.append((label, st, s, e))
                print(f"  {tag:24s} {reaction:16s} {label:14s} "
                      f"{st.get('status'):12s} Ea "
                      f"{st.get('Ea_forward_eV', float('nan')):.3f} eV, "
                      f"dE {st.get('dE_eV', float('nan')):+.3f} eV"
                      + ("  [surface changed]" if st.get("surface_changed")
                         else ""))
            if entries:
                figure(entries, f"{REACTIONS[reaction]} ({where})",
                       os.path.join(args.out, f"neb_{tag}_{reaction}.png"))
                n += 1
    if not n:
        print("no NEB band found (run 05_neb_barriers.py first)")


if __name__ == "__main__":
    main()
