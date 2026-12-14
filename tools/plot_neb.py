# -*- coding: utf-8 -*-
# 07_neb.py の NEB の結果から、反応経路に沿ったエネルギーの図を作る道具（ファイルを読むだけ）
# 使い方: python tools\plot_neb.py --substrate NaTaO3
#         python tools\plot_neb.py --substrate NaTaO3 --metals Rh --reactions OH_formation
#         python tools\plot_neb.py --validate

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

FONT = 20  # 図の中の文字の大きさ [pt]（図の文字はすべて英語）
plt.rcParams.update({"font.size": FONT, "axes.titlesize": FONT,
                     "axes.labelsize": FONT, "xtick.labelsize": FONT,
                     "ytick.labelsize": FONT, "legend.fontsize": FONT,
                     "figure.titlesize": FONT})

# 反応の名前 -> 図の題に書く反応式
REACTIONS = {"OH_formation": "O* + H* $\\rightarrow$ OH*",
             "H2O_formation": "OH* + H* $\\rightarrow$ H$_2$O*",
             "O2_dissociation": "O$_2$* $\\rightarrow$ 2 O*"}
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def sub(text):
    """化学式の数字を下付きにした文字列を返す（tools/plot_db.py と同じ）"""
    text = re.sub(r"(?<=[A-Za-z])(\d+)", r"$_{\1}$", text)
    return re.sub(r"(?<=O)x(?=$|-)", r"$_x$", text)


def load(reaction_dir):
    """
    1つの反応の NEB の結果を読み込む

    Parameters
    ----------
    reaction_dir : str
        反応のフォルダ（status.json と neb/path.csv がある）

    Returns
    -------
    result : tuple or None
        (status.json の内容, 経路の長さのリスト [Å], 始状態を基準にしたエネルギーのリスト [eV])。
        ファイルが無ければ None
    """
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
    """
    経路の長さに対して、始状態を基準にしたエネルギーを描いて保存する

    最もエネルギーの高いイメージの印を塗りつぶす。破線は収束していない NEB、点線は両端の構造の間で
    表面が変わった NEB を表す

    Parameters
    ----------
    entries : list of tuple
        (凡例の名前, status.json の内容, 経路の長さのリスト, エネルギーのリスト)
    title : str
        図の題
    out : str
        保存先
    """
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
    """
    NEB の結果を読み、図を保存して、障壁を表示する

    入力: structure/<光触媒>/neb/<表面>/<反応>/neb/path.csv と、反応のフォルダの status.json
    （--validate のときは structure/neb_validation/<タスク>/...）
    出力: neb_<光触媒>_<M>_<反応>.png（金属 M の Cr 修飾の組: M だけ, CrOx-on-M, Cr2O3-on-M, M-on-Cr2O3 を1枚に描く）、
    neb_validation_<タスク>_<反応>.png（--validate の清浄な fcc(111) スラブ）
    """
    p = argparse.ArgumentParser(description="NEB のエネルギーの図を作る")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--substrate", help="光触媒の名前")
    target.add_argument("--validate", action="store_true",
                        help="検証用の清浄な金属 fcc(111) 表面の結果を描く")
    p.add_argument("--metals", nargs="+", default=["Rh", "Au", "Ag"], help="金属の名前")
    p.add_argument("--reactions", nargs="+", default=list(REACTIONS),
                   choices=list(REACTIONS), help="反応の名前")
    p.add_argument("--structure-dir", default=STRUCTURE_DIR, help="structure フォルダの場所")
    p.add_argument("--out", default="figs", help="図を保存するフォルダ")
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
        print("NEB の結果が見つかりません（先に 07_neb.py を実行してください）")


if __name__ == "__main__":
    main()
