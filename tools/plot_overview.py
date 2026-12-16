# -*- coding: utf-8 -*-
# 吸着エネルギーのデータベース（db/adsorption_energy_db.csv）の全光触媒を見渡す図を作る道具（CSV を読むだけ）
# 使い方: python tools\plot_overview.py
#         python tools\plot_overview.py --db C:\path\to\adsorption_energy_db.csv --out figs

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
from plot_db import ADS, ALL, CELL_FONT, FONT, METALS, sub  # noqa: E402

# 助触媒の種類と色（図の中の文字はすべて英語。文字の大きさなどは tools/plot_db.py と同じ）
KINDS = ["Metal", "Oxide", "Cr-modified"]
KIND_COLOR = {"Metal": "#257de0", "Oxide": "#f47230",
              "Cr-modified": "#00b894"}
BARE = "Bare surface"
BARE_COLOR = "#8a8a8a"
SHARE = [("Cocatalyst", "#257de0"), ("Combination", "#b5b5b5"),
         ("Photocatalyst", "#f47230")]
# 拘束を外した OOH の行き先（06_features.py の OOH_class）: 値 -> (凡例の文字, 色)
OOH_CLASSES = {"kept": ("O\u2013O bond kept", "#257de0"),
               "split": ("O\u2013O bond broken", "#f47230"),
               "h_transfer": ("H transferred", "#17b08a"),
               "depends": ("Depends on the release", "#8a8a8a")}
OOH_OH_OFFSET = 3.2     # E_OOH = E_OH + 3.2 の関係（universal scaling）の定数 [eV]
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
INK = "#191919"
GRID = "#d9d9d9"


def kind_of(cocatalyst):
    """助触媒の名前から種類（Metal, Oxide, Cr-modified）を返す。助触媒なしは None"""
    if cocatalyst == "None":
        return None
    if cocatalyst in METALS:
        return "Metal"
    return "Cr-modified" if "-on-" in cocatalyst else "Oxide"


def load(path):
    """
    DB の CSV を読み込む

    Returns
    -------
    subs : list of str
        光触媒の名前
    cocs : list of str
        助触媒の名前
    e : dict
        {(光触媒, 助触媒, 吸着種): E_ads [eV] または nan}
    src : dict
        {(光触媒, 助触媒, 吸着種): src の値}
    collapsed : dict
        {(光触媒, 助触媒): 助触媒の層がつぶれたかどうか}（05_adsorption_energy.py が書く列 layer_collapsed。
        列が無ければ空）
    """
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


def load_ooh_class(descriptor, release):
    """
    拘束を外した OOH の行き先を読み込む

    特徴量の DB（06_features.py が作る。列 OOH_class）を優先し、その列が無ければ
    tools/release_adsorbate.py が作る db/ooh_release.csv（列 ooh_class。h_transfer の区別は無い）を使う

    Returns
    -------
    ooh_class : dict
        {(光触媒, 助触媒): "kept" / "split" / "h_transfer" / "depends"}（どちらのファイルも無ければ空）
    """
    for path, column in ((descriptor, "OOH_class"), (release, "ooh_class")):
        if not os.path.isfile(path):
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        out = {(r["substrate"], r["cocatalyst"]): r[column] for r in rows
               if r.get(column)}
        if out:
            return out
    return {}


def clean_axes(ax):
    """上と右の枠を消し、残りの枠と目盛りの色をそろえる"""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK)


def pairwise_mae(subs, cocs, e, out):
    """光触媒の組ごとの E_ads の差の絶対値の平均（両方にある表面 x 吸着種について）を行列で描く（overview_pairwise_mae.png）"""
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
    print("保存:", out)
    off = m[~np.isnan(m)]
    print(f"  pairwise mean |dE_ads|: {off.min():.2f} - {off.max():.2f} eV "
          f"(mean {off.mean():.2f})")
    for i, s in enumerate(subs):
        print(f"    {s:8s} mean to the others {np.nanmean(m[i]):.3f}")


def spread(subs, cocs, e):
    """{助触媒: {吸着種: 光触媒についての E_ads の標準偏差}} を返す"""
    out = {}
    for c in cocs:
        out[c] = {}
        for x in ADS:
            v = [e[(s, c, x)] for s in subs if (s, c, x) in e
                 and not np.isnan(e[(s, c, x)])]
            out[c][x] = float(np.std(v)) if len(v) > 1 else np.nan
    return out


def spread_by_cocatalyst(subs, cocs, e, collapsed, out):
    """
    助触媒ごとに、光触媒についての E_ads の標準偏差（7 吸着種の平均）を小さい順に描く（overview_spread_by_cocatalyst.png）

    色は助触媒の種類。CSV に列 layer_collapsed があれば、層がつぶれた光触媒の数を棒の横に書く
    """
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
    print("保存:", out)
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
    """同じ標準偏差を、助触媒の種類ごとに平均して、吸着種ごとに描く（overview_spread_by_adsorbate.png）"""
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
    print("保存:", out)
    for k in KINDS:
        print(f"  {k:12s} " + "  ".join(f"{a} {v:.2f}"
                                        for a, v in zip(ADS, val[k])))


def spread_by_kind(subs, cocs, e, out):
    """同じ標準偏差を、7 吸着種と表面の種類（助触媒なし、金属、酸化物、Cr 修飾）ごとに平均して描く（overview_spread_by_kind.png）"""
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
    print("保存:", out)
    for k, v, m in zip(labels, val, n):
        print(f"  {k:12s} mean SD {v:.3f} eV (n = {m} surfaces)")


def heat(ax, fig, v, xlabels, ylabels, vlim, font=FONT, cell_font=CELL_FONT):
    """光触媒について平均した E_ads のヒートマップを ax に描く"""
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vlim, vmax=vlim)
    im = ax.imshow(v, cmap="coolwarm", norm=norm, aspect="auto")
    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels, fontsize=font)
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=font)
    ax.set_xlabel("Adsorbate", fontsize=font)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if not np.isnan(v[i, j]):
                ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center",
                        fontsize=cell_font,
                        color="white" if abs(v[i, j]) > 0.65 * vlim else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    # 2行に分ける（1行では、4行のヒートマップの高さより長くなる）
    cb.set_label("Mean E$_{\\mathrm{ads}}$ over the\nphotocatalysts (eV)",
                 fontsize=font)
    cb.ax.tick_params(labelsize=font)
    cb.outline.set_visible(False)


def mean_maps(subs, cocs, e, vlim, out_kind, out_all):
    """
    光触媒について平均した E_ads のヒートマップを2枚保存する

    overview_mean_by_kind.png: 表面の種類ごとの平均（4 種類 x 7 吸着種）
    overview_mean_eads.png: 表面ごとの平均（全表面 x 7 吸着種）
    """
    def mean(sel, a):
        v = [e[(s, c, a)] for s in subs for c in sel if (s, c, a) in e]
        return float(np.nanmean(v)) if v else np.nan
    groups = [(BARE, ["None"])] + [(k, [c for c in cocs if kind_of(c) == k])
                                   for k in KINDS]
    v = np.array([[mean(sel, a) for a in ADS] for _, sel in groups])
    # 小さいヒートマップはスライドに大きく載せるので、文字をほかの図より 4 pt 大きくする
    fig, ax = plt.subplots(figsize=(1.55 * len(ADS) + 6.4, 1.15 * 4 + 1.8))
    heat(ax, fig, v, [sub(a) for a in ADS], [g for g, _ in groups], vlim,
         font=FONT + 4, cell_font=CELL_FONT + 4)
    fig.savefig(out_kind, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("保存:", out_kind)
    for (g, _), row in zip(groups, v):
        print(f"  {g:12s} " + "  ".join(f"{a} {x:+.2f}"
                                        for a, x in zip(ADS, row)))
    names = [c for c in ALL if c in cocs]
    v = np.array([[mean([c], a) for a in ADS] for c in names])
    fig, ax = plt.subplots(figsize=(1.25 * len(ADS) + 5.6,
                                    0.55 * len(names) + 1.6))
    heat(ax, fig, v, [sub(a) for a in ADS],
         [BARE if c == "None" else sub(c) for c in names], vlim)
    kinds = ["Bare" if c == "None" else kind_of(c) for c in names]
    for i in range(1, len(names)):
        if kinds[i] != kinds[i - 1]:
            ax.axhline(i - 0.5, color="white", lw=6)
    fig.savefig(out_all, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("保存:", out_all)


def scaling(subs, cocs, e, out):
    """
    全表面について E_OH を E_O に対して、E_OOH を E_OH に対して描く（overview_scaling.png）

    色は表面の種類。直線は最小二乗法の当てはめ。2枚目のパネルには E_OOH = E_OH + 3.2 eV も描く
    """
    pairs = [("O", "OH", None), ("OH", "OOH", OOH_OH_OFFSET)]
    fig, axes = plt.subplots(1, 2, figsize=(17.0, 7.6))
    for ax, (xa, ya, offset) in zip(axes, pairs):
        allx, ally = [], []
        for k, colour in [("Bare", BARE_COLOR)] + list(KIND_COLOR.items()):
            sel = ["None"] if k == "Bare" else \
                [c for c in cocs if kind_of(c) == k]
            x = [e[(s, c, xa)] for s in subs for c in sel]
            y = [e[(s, c, ya)] for s in subs for c in sel]
            ax.scatter(x, y, s=70, color=colour, edgecolor="white",
                       linewidth=1.0, zorder=3,
                       label=BARE if k == "Bare" else k)
            allx += x
            ally += y
        x, y = np.array(allx), np.array(ally)
        slope, icpt = np.polyfit(x, y, 1)
        r = np.corrcoef(x, y)[0, 1]
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, slope * xs + icpt, color=INK, lw=2.5, zorder=4,
                label=f"fit: slope {slope:.2f}")
        if offset is not None:
            ax.plot(xs, xs + offset, color=INK, lw=2.5, ls=(0, (5, 4)),
                    zorder=4, label=f"E$_{{\\mathrm{{{xa}}}}}$ + {offset}")
        ax.set_xlabel(f"E$_{{\\mathrm{{ads}}}}$ of {sub(xa)} (eV)")
        ax.set_ylabel(f"E$_{{\\mathrm{{ads}}}}$ of {sub(ya)} (eV)")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        clean_axes(ax)
        ax.legend(frameon=False, loc="upper left", fontsize=CELL_FONT,
                  handlelength=1.4)
        print(f"  E_{ya} vs E_{xa}: slope {slope:.2f}, intercept "
              f"{icpt:+.2f} eV, r = {r:.2f}, n = {len(x)}; mean "
              f"(E_{ya} - E_{xa}) = {np.mean(y - x):+.2f} +- "
              f"{np.std(y - x):.2f} eV")
        for k in KINDS:
            sel = [c for c in cocs if kind_of(c) == k]
            xk = np.array([e[(s, c, xa)] for s in subs for c in sel])
            yk = np.array([e[(s, c, ya)] for s in subs for c in sel])
            sk = np.polyfit(xk, yk, 1)[0]
            print(f"    {k:12s} slope {sk:.2f}, mean difference "
                  f"{np.mean(yk - xk):+.2f} +- {np.std(yk - xk):.2f} eV "
                  f"(n = {len(xk)})")
    fig.tight_layout(w_pad=3.0)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("保存:", out)


def scaling_by_ooh_class(subs, cocs, e, ooh_class, out):
    """
    全表面について E_OOH を E_OH に対して描き、拘束を外した OOH の行き先で色を分ける
    （overview_scaling_ooh_class.png）

    破線は E_OOH = E_OH + 3.2 eV。O-O 結合が切れる表面の E_OOH は、拘束で O-O をつないだまま
    緩和した構造の値なので、この関係から外れる
    """
    fig, ax = plt.subplots(figsize=(9.6, 7.6))
    xs_all = []
    print("  E_OOH - E_OH by the fate of OOH after the release:")
    for key, (label, colour) in OOH_CLASSES.items():
        pts = [(e[(s, c, "OH")], e[(s, c, "OOH")]) for s in subs
               for c in cocs if ooh_class.get((s, c)) == key]
        pts = [p for p in pts if not np.isnan(p[0]) and not np.isnan(p[1])]
        if not pts:
            continue
        x, y = np.array(pts).T
        ax.scatter(x, y, s=70, color=colour, edgecolor="white",
                   linewidth=1.0, zorder=3, label=f"{label} ({len(x)})")
        xs_all += list(x)
        print(f"    {key:11s} n = {len(x):3d}, mean {np.mean(y - x):+.2f} "
              f"+- {np.std(y - x):.2f} eV")
    xs = np.array([min(xs_all), max(xs_all)])
    ax.plot(xs, xs + OOH_OH_OFFSET, color=INK, lw=2.5, ls=(0, (5, 4)),
            zorder=4, label=f"E$_{{\\mathrm{{OH}}}}$ + {OOH_OH_OFFSET}")
    ax.set_xlabel(f"E$_{{\\mathrm{{ads}}}}$ of OH (eV)")
    ax.set_ylabel(f"E$_{{\\mathrm{{ads}}}}$ of OOH (eV)")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    clean_axes(ax)
    ax.legend(frameon=False, loc="upper left", fontsize=CELL_FONT,
              handlelength=1.4)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("保存:", out)


def ooh_broken_by_cocatalyst(subs, cocs, ooh_class, out):
    """
    助触媒ごとに、拘束を外した OOH の O-O 結合が切れた光触媒の数を描く
    （overview_ooh_broken_by_cocatalyst.png）

    助触媒なしの表面も含める。棒の色は表面の種類
    """
    count = {c: sum(ooh_class.get((s, c)) == "split" for s in subs)
             for c in cocs}
    names = sorted(cocs, key=lambda c: (count[c], c))
    colour = {c: KIND_COLOR.get(kind_of(c), BARE_COLOR) for c in names}
    fig, ax = plt.subplots(figsize=(11.5, 0.5 * len(names) + 2.0))
    y = np.arange(len(names))
    ax.barh(y, [count[c] for c in names], height=0.66,
            color=[colour[c] for c in names], edgecolor="white",
            linewidth=1.5)
    for yi, c in zip(y, names):
        ax.text(count[c] + 0.12, yi, str(count[c]), va="center", ha="left",
                fontsize=CELL_FONT, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([BARE if c == "None" else sub(c) for c in names])
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_xlim(0, len(subs) + 0.9)
    ax.set_xticks(range(0, len(subs) + 1, 3))
    ax.set_xlabel(f"Photocatalysts on which the O\u2013O bond of OOH broke "
                  f"(of {len(subs)})")
    labels = KINDS + [BARE]
    ax.legend([Rectangle((0, 0), 1, 1,
                         color=KIND_COLOR.get(k, BARE_COLOR)) for k in labels],
              labels, frameon=False, loc="lower right")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    clean_axes(ax)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("保存:", out)
    print("  O-O bond of OOH broken after the release:")
    for k in labels:
        sel = [c for c in cocs if (kind_of(c) or BARE) == k]
        n = sum(count[c] for c in sel)
        print(f"    {k:12s} {n} of {len(sel) * len(subs)}")
    print("    by cocatalyst: " + ", ".join(
        f"{c} {count[c]}" for c in reversed(names)))


def shares(subs, sel, e, a):
    """
    1つの吸着種の E_ads のばらつきを、助触媒・組み合わせ・光触媒に分ける

    1マスに値が1つの二元配置の平方和: 助触媒（光触媒についての平均）、光触媒（助触媒についての平均）、
    組み合わせに固有の部分（残り）

    Returns
    -------
    share : numpy.ndarray
        平方和の割合 [%]（助触媒, 組み合わせ, 光触媒）
    sd_cocatalyst, sd_substrate, sd_rest : float
        助触媒の平均、光触媒の平均、残りの標準偏差 [eV]
    """
    m = np.array([[e[(s, c, a)] for c in sel] for s in subs])
    g = m.mean()
    row = m.mean(axis=1) - g
    col = m.mean(axis=0) - g
    rest = m - g - row[:, None] - col[None, :]
    ss = np.array([len(subs) * (col ** 2).sum(), (rest ** 2).sum(),
                   len(sel) * (row ** 2).sum()])
    return 100.0 * ss / ss.sum(), col.std(), row.std(), rest.std()


def variance_share(subs, cocs, e, out):
    """吸着種ごとに、助触媒担持表面（光触媒 x 助触媒）での E_ads の分散の内訳を描く（overview_variance_share.png）"""
    loaded = [c for c in cocs if kind_of(c)]
    rows, sds = [], []
    for a in ADS:
        sh, sc, sr, si = shares(subs, loaded, e, a)
        rows.append(sh)
        sds.append((sc, sr, si))
    rows.append(np.mean(rows, axis=0))
    labels = [sub(a) for a in ADS] + ["Mean"]
    fig, ax = plt.subplots(figsize=(13.5, 0.78 * len(labels) + 2.2))
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    for j, (name, colour) in enumerate(SHARE):
        v = np.array([r[j] for r in rows])
        ax.barh(y, v, left=left, height=0.66, color=colour,
                edgecolor="white", linewidth=1.5, label=name)
        for yi, li, vi in zip(y, left, v):
            if j < 2 and vi >= 8:
                ax.text(li + vi / 2, yi, f"{vi:.0f}", ha="center",
                        va="center", fontsize=CELL_FONT,
                        color="white" if j == 0 else INK)
            elif j == 2:
                ax.text(101.5, yi, f"{vi:.1f}", ha="left", va="center",
                        fontsize=CELL_FONT, color=INK)
        left += v
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of the variance of E$_{\\mathrm{ads}}$ (%)")
    ax.legend(frameon=False, loc="lower center", ncol=3,
              bbox_to_anchor=(0.46, 1.0), columnspacing=1.5,
              handlelength=1.2)
    ax.tick_params(axis="y", length=0)
    clean_axes(ax)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("保存:", out)
    print(f"  loaded surfaces: {len(subs)} substrates x {len(loaded)} "
          "cocatalysts; share (%) cocatalyst / combination / substrate; "
          "SD (eV) of the cocatalyst means / substrate means / rest")
    for lab, r, sd in zip(ADS, rows, sds):
        print(f"    {lab:5s} {r[0]:5.1f} {r[1]:5.1f} {r[2]:5.1f}   "
              f"{sd[0]:.2f} {sd[1]:.2f} {sd[2]:.2f}")
    print(f"    mean  {rows[-1][0]:5.1f} {rows[-1][1]:5.1f} "
          f"{rows[-1][2]:5.1f}")
    for k in KINDS:
        sel = [c for c in cocs if kind_of(c) == k]
        m = np.mean([shares(subs, sel, e, a)[0] for a in ADS], axis=0)
        print(f"    within {k:12s} {m[0]:5.1f} {m[1]:5.1f} {m[2]:5.1f}")


def collapse_by_cocatalyst(subs, cocs, collapsed, out):
    """
    酸化物と Cr 修飾の助触媒ごとに、層がつぶれた光触媒の数を描く（overview_collapse_by_cocatalyst.png）

    CSV に列 layer_collapsed（05_adsorption_energy.py が書く）が無ければ描かない
    """
    if not collapsed:
        print("列 layer_collapsed が無いので、層がつぶれた数の図は作りません")
        return
    count = {c: sum(collapsed.get((s, c), False) for s in subs)
             for c in cocs if kind_of(c)}
    names = [c for c in count if kind_of(c) != "Metal"]
    names.sort(key=lambda c: (count[c], c))
    fig, ax = plt.subplots(figsize=(11.5, 0.5 * len(names) + 2.0))
    y = np.arange(len(names))
    ax.barh(y, [count[c] for c in names], height=0.66,
            color=[KIND_COLOR[kind_of(c)] for c in names],
            edgecolor="white", linewidth=1.5)
    for yi, c in zip(y, names):
        ax.text(count[c] + 0.12, yi, str(count[c]), va="center", ha="left",
                fontsize=CELL_FONT, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([sub(c) for c in names])
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_xlim(0, len(subs) + 0.9)
    ax.set_xticks(range(0, len(subs) + 1, 3))
    ax.set_xlabel(f"Photocatalysts on which the layer collapsed "
                  f"(of {len(subs)})")
    kinds = [k for k in KINDS if k != "Metal"]
    ax.legend([Rectangle((0, 0), 1, 1, color=KIND_COLOR[k]) for k in kinds],
              kinds, frameon=False, loc="lower right")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    clean_axes(ax)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("保存:", out)
    total = len(subs) * (len(count) + 1)
    n_all = sum(count.values())
    print(f"  collapsed: {n_all} of {total} surfaces "
          f"({100.0 * n_all / total:.0f} %)")
    for k in KINDS:
        v = [count[c] for c in count if kind_of(c) == k]
        print(f"    {k:12s} {sum(v)} of {len(v) * len(subs)} "
              f"({100.0 * sum(v) / (len(v) * len(subs)):.0f} %)")


def bare_surface(subs, e, src, vlim, out):
    """
    助触媒なしの表面の E_ads（光触媒 x 吸着種）を描く（overview_bare_surface.png）

    吸着種が表面と反応した候補から得た値（src が "reacted"）を黒い枠で囲む
    """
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
    print("保存:", out)
    for j, a in enumerate(ADS):
        col = v[:, j]
        print(f"  {a:5s} {np.nanmin(col):+.2f} "
              f"({subs[int(np.nanargmin(col))]}) to {np.nanmax(col):+.2f} "
              f"({subs[int(np.nanargmax(col))]}), SD {np.nanstd(col):.2f}")


def main():
    """DB を読み、全部の図を保存して、図の元になった数値を表示する"""
    p = argparse.ArgumentParser(description="全光触媒を見渡す図を作る")
    p.add_argument("--db", default=os.path.join("db",
                                                "adsorption_energy_db.csv"),
                   help="DB の CSV")
    p.add_argument("--out", default="figs", help="図を保存するフォルダ")
    p.add_argument("--descriptor", default=os.path.join("db", "descriptor_db.csv"),
                   help="特徴量の DB（OOH の行き先の列 OOH_class を読む）")
    p.add_argument("--release", default=os.path.join("db", "ooh_release.csv"),
                   help="tools/release_adsorbate.py の結果（特徴量の DB に OOH_class が無いときに使う）")
    p.add_argument("--vlim", type=float, default=3.0,
                   help="ヒートマップの色の範囲 [eV]")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    subs, cocs, e, src, collapsed = load(args.db)
    print(f"光触媒 {len(subs)} 種、それぞれ {len(cocs)} 表面")
    mean_maps(subs, cocs, e, args.vlim,
              os.path.join(args.out, "overview_mean_by_kind.png"),
              os.path.join(args.out, "overview_mean_eads.png"))
    scaling(subs, cocs, e, os.path.join(args.out, "overview_scaling.png"))
    ooh_class = load_ooh_class(args.descriptor, args.release)
    if ooh_class:
        scaling_by_ooh_class(subs, cocs, e, ooh_class, os.path.join(
            args.out, "overview_scaling_ooh_class.png"))
        ooh_broken_by_cocatalyst(subs, cocs, ooh_class, os.path.join(
            args.out, "overview_ooh_broken_by_cocatalyst.png"))
    else:
        print(f"[skip] overview_scaling_ooh_class.png: {args.descriptor} に "
              f"OOH_class の列が無く、{args.release} もありません")
    variance_share(subs, cocs, e, os.path.join(
        args.out, "overview_variance_share.png"))
    pairwise_mae(subs, cocs, e,
                 os.path.join(args.out, "overview_pairwise_mae.png"))
    spread_by_cocatalyst(subs, cocs, e, collapsed, os.path.join(
        args.out, "overview_spread_by_cocatalyst.png"))
    spread_by_adsorbate(subs, cocs, e, os.path.join(
        args.out, "overview_spread_by_adsorbate.png"))
    spread_by_kind(subs, cocs, e,
                   os.path.join(args.out, "overview_spread_by_kind.png"))
    collapse_by_cocatalyst(subs, cocs, collapsed, os.path.join(
        args.out, "overview_collapse_by_cocatalyst.png"))
    bare_surface(subs, e, src, args.vlim,
                 os.path.join(args.out, "overview_bare_surface.png"))


if __name__ == "__main__":
    main()
