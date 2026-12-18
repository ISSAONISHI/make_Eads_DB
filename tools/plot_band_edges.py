# -*- coding: utf-8 -*-
# 光触媒のバンド端の位置（文献値）と、特徴量の DB（db/descriptor_db.csv）の表面での反応の限界電位を比べる図を作る道具
# 使い方: python tools\plot_band_edges.py
#         python tools\plot_band_edges.py --db C:\path\to\descriptor_db.csv --out figs

import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_db import ADS, CELL_FONT, FONT, sub  # noqa: E402

INK = "#191919"
GRID = "#d9d9d9"
MUTED = "#8a8a8a"
COLOR = {"HER": "#257de0", "CO2RR": "#00b894", "OER": "#f47230"}
NAME = {"HER": "HER", "CO2RR": "CO$_2$ $\\rightarrow$ CO", "OER": "OER"}  # 凡例に書く反応の名前
HERE = os.path.dirname(os.path.abspath(__file__))


def load_bands(path):
    """
    バンド端の CSV（列 substrate, CB_V_RHE, VB_V_RHE）を読み、{光触媒: (CB, VB)} [V vs RHE] を返す

    既定の tools/band_edge_reference.csv には、値ごとに測定方法・出典・どこまで確かめたかが書いてある。
    値の無い光触媒は図に入れない
    """
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("CB_V_RHE") not in (None, "") and \
                    r.get("VB_V_RHE") not in (None, ""):
                out[r["substrate"]] = (float(r["CB_V_RHE"]),
                                       float(r["VB_V_RHE"]))
    return out


def load_db(path):
    """特徴量の DB（06_features.py が作る db/descriptor_db.csv）を読み、(光触媒の名前のリスト, 全行) を返す"""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    subs = list(dict.fromkeys(r["substrate"] for r in rows))
    return subs, rows


def limits(r):
    """
    1つの表面の、反応ごとの限界電位 U_L [V vs RHE] を返す

    計算水素電極（CHE）で、DB のエネルギーから求める（ゼロ点エネルギー・エントロピー・溶媒和の項は入れない）
      HER        U_L = -|E_H|           （U_L より負の電位で2つの段階がどちらも下り坂になる）
      CO2 -> CO  U_L = -CO2RR_dEmax     （max(E_COOH - E_CO2, E_CO - E_COOH)）
      OER        U_L = +OER_dEmax4      （4つの段階のうち最大のもの）
    還元反応は U_L > CB のとき伝導帯の電子で進められる、OER は U_L < VB のとき価電子帯の正孔で進められるとみなす。
    これはエネルギーだけの比較であり、速度、バンドの曲がり、再結合、光触媒と助触媒の間の移動については何も言えない

    Parameters
    ----------
    r : dict
        特徴量の DB の1行

    Returns
    -------
    limits : dict
        {反応: U_L}。値が無いときは None
    """
    def num(k):
        return float(r[k]) if r.get(k) not in (None, "") else None
    h, c, o = num("HER_absE"), num("CO2RR_dEmax"), num("OER_dEmax4")
    return {"HER": None if h is None else -h,
            "CO2RR": None if c is None else -c,
            "OER": o}


def band_diagram(names, band, out):
    """各光触媒の CB と VB を、H+/H2 (0 V) と O2/H2O (1.23 V) の準位とともに描く（band_edges.png）"""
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
    ax.set_ylim(hi + 0.55, lo - 0.55)           # 負の電位を上にする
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
    print("保存:", out)


def reach(names, band, rows, out):
    """光触媒ごとに、HER, CO2 -> CO, OER の限界電位がバンド端の内側にある助触媒担持表面の数を描く（band_reach.png）"""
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
    print("保存:", out)
    for i, s in enumerate(names):
        cb, vb = band[s]
        print(f"  {s:8s} CB {cb:+.2f} VB {vb:+.2f} V | within reach: "
              + ", ".join(f"{k} {count[k][i]}/{total[i]}" for k in COLOR))


def loaded_values(rows, s, a):
    """光触媒 s の助触媒担持表面での、吸着種 a の E_ads の配列を返す"""
    return np.array([float(r[f"E_{a}"]) for r in rows
                     if r["substrate"] == s and r["cocatalyst"] != "None"
                     and r.get(f"E_{a}") not in (None, "")])


def eads_panel(ax, order, subs, rows, a, font, marker=150):
    """
    光触媒ごとの、助触媒担持表面での E_ads の平均を描く

    誤差棒は助触媒についての標準偏差、破線は全光触媒の平均。order は CB の順に並べた光触媒で、等間隔に置く

    Returns
    -------
    mean : numpy.ndarray
        光触媒ごとの平均 [eV]
    sd : numpy.ndarray
        光触媒ごとの標準偏差 [eV]
    """
    mean = np.array([loaded_values(rows, s, a).mean() for s in order])
    sd = np.array([loaded_values(rows, s, a).std() for s in order])
    every = np.mean([loaded_values(rows, s, a).mean() for s in subs])
    x = np.arange(len(order))
    ax.axhline(every, color=MUTED, lw=1.5, ls=(0, (5, 4)), zorder=1)
    ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=MUTED, elinewidth=2.5,
                capsize=7, zorder=2)
    ax.scatter(x, mean, s=marker, color=COLOR["HER"], edgecolor="white",
               linewidth=2, zorder=3)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([sub(s) for s in order], rotation=45, ha="right",
                       fontsize=font)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", labelsize=font)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return mean, sd


def cb_vs_eads(names, subs, band, rows, ads, out):
    """吸着種ごとに、光触媒を CB の順（負の側が左）に並べて E_ads の平均を描く（band_cb_vs_eads.png）"""
    order = sorted(names, key=lambda s: band[s][0])
    cb = np.array([band[s][0] for s in order])
    fig, axes = plt.subplots(1, len(ads), figsize=(8.6 * len(ads), 7.4),
                             squeeze=False)
    for ax, a in zip(axes[0], ads):
        mean, sd = eads_panel(ax, order, subs, rows, a, FONT)
        ax.set_xlabel("Photocatalyst (CB: negative $\\rightarrow$ positive)")
        ax.set_ylabel(f"E$_{{\\mathrm{{ads}}}}$ of {sub(a)}, loaded "
                      "surfaces (eV)")
        r = np.corrcoef(cb, mean)[0, 1]
        print(f"  {a:5s} mean over the loaded surfaces: "
              + ", ".join(f"{s} {m:+.2f}" for s, m in zip(order, mean)))
        print(f"        range {mean.max() - mean.min():.2f} eV, SD over the "
              f"cocatalysts {sd.min():.2f}-{sd.max():.2f} eV, r with CB = "
              f"{r:+.2f} (n = {len(order)})")
    fig.tight_layout(w_pad=3.0)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("保存:", out)


def summary(names, subs, band, rows, ads, out, big=24, small=20):
    """
    スライド用の横長の図を保存する（band_summary.png）

    左にバンドの図、右に band_cb_vs_eads.png と同じパネルを置く。光触媒はどちらも CB の順に並べ、E_ads の軸は共通。
    図は半分ほどの大きさで表示されるので、文字を 24 / 20 pt にする
    """
    order = sorted(names, key=lambda s: band[s][0])
    panel = 0.62 * len(order) + 1.4               # E_ads のパネル1枚の幅 [inch]
    left = 1.25 * len(order) + 2.6
    space = 1.9                 # 最初のパネルの軸ラベルを置く幅 [inch]
    fig = plt.figure(figsize=(left + space + panel * len(ads) + 1.6, 9.0))
    grid = fig.add_gridspec(1, 2 + len(ads), wspace=0.10,
                            width_ratios=[left, space] + [panel] * len(ads))
    # バンドの図
    ax = fig.add_subplot(grid[0])
    w = 0.36
    for i, s in enumerate(order):
        cb, vb = band[s]
        ax.plot([i, i], [cb, vb], color=MUTED, lw=1.5, zorder=1)
        for u in (cb, vb):
            ax.plot([i - w, i + w], [u, u], color=INK, lw=6,
                    solid_capstyle="butt", zorder=3)
        ax.text(i, cb - 0.10, f"{cb:+.2f}", ha="center", va="bottom",
                fontsize=small, color=INK)
        ax.text(i, vb + 0.10, f"{vb:+.2f}", ha="center", va="top",
                fontsize=small, color=INK)
    lo = min(band[s][0] for s in order)
    hi = max(band[s][1] for s in order)
    for u, lab in ((0.0, "H$^+$/H$_2$"), (1.23, "O$_2$/H$_2$O")):
        ax.axhline(u, color=MUTED, lw=1.5, ls=(0, (5, 4)), zorder=0)
        ax.text(len(order) - 0.42, u - 0.05, lab, ha="left", va="bottom",
                fontsize=small, color=INK)
    ax.set_xlim(-0.6, len(order) + 0.75)
    ax.set_ylim(hi + 0.55, lo - 0.55)           # 負の電位を上にする
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([sub(s) for s in order], rotation=45, ha="right",
                       fontsize=big)
    ax.set_ylabel("Potential (V vs RHE)", fontsize=big)
    ax.tick_params(axis="y", labelsize=big)
    ax.tick_params(axis="x", length=0)
    ax.text(-0.5, lo - 0.40, "CB", fontsize=small, color=INK, va="center")
    ax.text(-0.5, hi + 0.40, "VB", fontsize=small, color=INK, va="center")
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    # 助触媒担持表面での E_ads の平均（光触媒は同じ順）
    first = None
    for k, a in enumerate(ads):
        ax = fig.add_subplot(grid[2 + k], sharey=first)
        first = first or ax
        eads_panel(ax, order, subs, rows, a, big, marker=190)
        ax.set_title(sub(a), fontsize=big, loc="left", color=INK)
        if k == 0:
            ax.set_ylabel("Mean E$_{\\mathrm{ads}}$ on the loaded "
                          "surfaces (eV)", fontsize=big)
        else:
            ax.tick_params(axis="y", labelleft=False, length=0)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight",
                pad_inches=0.1)
    plt.close(fig)
    print("保存:", out)


def main():
    """バンド端と DB を読み、4枚の図を保存して、数値を表示する"""
    p = argparse.ArgumentParser(description="バンド端の位置と反応の限界電位を比べる図を作る")
    p.add_argument("--db", default=os.path.join("db", "descriptor_db.csv"),
                   help="特徴量の DB（06_features.py が作る）")
    p.add_argument("--bands", default=os.path.join(
        HERE, "band_edge_reference.csv"),
        help="バンド端の CSV（列 substrate, CB_V_RHE, VB_V_RHE）")
    p.add_argument("--adsorbates", nargs="+", default=["H", "COOH"],
                   choices=ADS, help="E_ads の平均を描く吸着種")
    p.add_argument("--out", default="figs", help="図を保存するフォルダ")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    band = load_bands(args.bands)
    subs, rows = load_db(args.db)
    names = [s for s in subs if s in band]
    missing = [s for s in subs if s not in band]
    if missing:
        print("バンド端の値が無い光触媒（図に入れない）:", ", ".join(missing))
    if not names:
        sys.exit(f"{args.db} の光触媒のバンド端の値が {args.bands} に1つもありません")
    print("助触媒なしの表面の限界電位 (V vs RHE):")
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
