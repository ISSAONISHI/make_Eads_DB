# -*- coding: utf-8 -*-
# 助触媒の層がつぶれた表面を調べて一覧にする道具（ファイルを読むだけ）
# 使い方: python tools\flag_layers.py --substrates NaTaO3 SrTiO3
#         python tools\flag_layers.py --substrates SrTiO3 --step 02b

import argparse
import os
import sys

from ase.io import read

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eads import layers  # noqa: E402
from eads.paths import (STRUCTURE_DIR, read_csv, read_json,  # noqa: E402
                        sidecar_path, step_dir, write_csv)

# layer_flags.csv の列
FIELDS = ["substrate", "surface", "cocatalyst", "structure", "restrained",
          "order_kept", "n_crossings", "n_oo_bonds", "n_detached",
          "detached", "collapsed"]


def flags_path(substrate):
    """structure/<光触媒>/layer_flags.csv のパスを返す"""
    return os.path.join(STRUCTURE_DIR, substrate, "layer_flags.csv")


def substrate_flags(substrate, step="used"):
    """
    1つの光触媒の、助触媒を載せた表面ごとの層の健全性（eads/layers.py の integrity）を返す

    結合の基準は tools/check_layers.py、05_adsorption_energy.py の反応の検査と同じ
      n_crossings  積層型の Cr 修飾の層で、隣の部分の平均の高さを越えた原子の数
                   （order_kept は最大 / 最小で比べる厳しい判定。参考）
      n_oo_bonds   層の O を含む O-O 結合の数
      n_detached   ほかのどの原子にも結合していない層の O/H/C/N の集まりの数（H2O, H2O2, ...）
      collapsed    越えた原子、O-O 結合、離れた集まりのどれかがあれば True

    Parameters
    ----------
    substrate : str
        光触媒の名前
    step : str
        調べる構造。"used": 04_adsorption_sites.py / 05_adsorption_energy.py が使う表面
        （MD で平衡化した構造 loaded_md が採用されていればそれ、そうでなければ緩和後の構造 loaded）,
        "02b": loaded, "02c": loaded_md

    Returns
    -------
    rows : list of dict
        表面ごとの結果（FIELDS の列）
    """
    init_dir = step_dir(substrate, "loaded_initial")
    mpath = os.path.join(init_dir, "manifest.csv")
    if not os.path.isfile(mpath):
        print(f"[skip] {substrate}: {mpath} がありません")
        return []
    rows = []
    for m in read_csv(mpath):
        name = m["name"]
        if m["cocatalyst"] == "None":
            continue
        if step == "used":
            d = layers.used_surface_dir(substrate, name)
        else:
            d = os.path.join(step_dir(substrate, "loaded" if step == "02b"
                                      else "loaded_md"), name)
        fin = os.path.join(d, "final.traj")
        if not os.path.isfile(fin):
            continue
        sc = read_json(sidecar_path(init_dir, name))
        f = layers.integrity(read(fin), sc)
        rows.append({"substrate": substrate, "surface": name,
                     "cocatalyst": m["cocatalyst"],
                     "structure": os.path.relpath(fin, STRUCTURE_DIR)
                     .replace(os.sep, "/"),
                     "restrained": layers.is_restrained(substrate, name),
                     "order_kept": f["order_kept"],
                     "n_crossings": f["n_crossings"],
                     "n_oo_bonds": f["n_oo_bonds"],
                     "n_detached": f["n_detached"],
                     "detached": " ".join(f["detached"]),
                     "collapsed": f["collapsed"]})
    return rows


def main():
    """層の健全性の表を表示し、--step が "used" のときは structure/<光触媒>/layer_flags.csv に保存する"""
    p = argparse.ArgumentParser(description="助触媒の層がつぶれた表面を調べる")
    p.add_argument("--substrates", nargs="+", required=True, help="光触媒の名前")
    p.add_argument("--step", choices=["used", "02b", "02c"], default="used",
                   help="used: 吸着の計算に使う表面, 02b: 緩和後の構造（loaded）, "
                        "02c: MD で平衡化した構造（loaded_md）")
    args = p.parse_args()
    for sub in args.substrates:
        rows = substrate_flags(sub, args.step)
        if not rows:
            continue
        print(f"\n=== {sub} ({args.step})")
        print(f"  {'cocatalyst':14s} {'cross':>5s} {'O-O':>4s} {'det':>4s}  "
              f"collapsed  restrained")
        for r in rows:
            cross = "-" if r["n_crossings"] is None else str(r["n_crossings"])
            print(f"  {r['cocatalyst']:14s} {cross:>5s} {r['n_oo_bonds']:4d} "
                  f"{r['n_detached']:4d}  {str(r['collapsed']):9s}  "
                  f"{r['restrained']}"
                  + (f"   ({r['detached']})" if r["detached"] else ""))
        bad = [r["cocatalyst"] for r in rows if r["collapsed"]]
        print(f"  collapsed: {len(bad)} / {len(rows)}"
              + (f": {', '.join(bad)}" if bad else ""))
        if args.step == "used":
            write_csv(flags_path(sub), rows, FIELDS)
            print(f"  -> {flags_path(sub)}")


if __name__ == "__main__":
    main()
