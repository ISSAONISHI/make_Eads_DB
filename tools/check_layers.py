# -*- coding: utf-8 -*-
# 助触媒の層が緩和（または MD による平衡化）でどう変わったかを、初期構造と比べて表示する道具（ファイルを読むだけ）
# 使い方: python tools\check_layers.py --substrate NaTaO3
#         python tools\check_layers.py --substrate NaTaO3 --cocatalysts NiO RuO2
#         python tools\check_layers.py --substrate NaTaO3 --step 02c

import argparse
import os
import sys
from collections import Counter

import numpy as np
from ase.data import covalent_radii
from ase.io import read

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
from eads.paths import read_csv, read_json, sidecar_path, step_dir  # noqa: E402

# 距離が共有結合半径の和のこの倍数より小さければ結合とみなす（05_adsorption_energy.py の反応の検査と同じ）
BOND_SCALE = 1.2


def bond_matrix(atoms):
    """全原子の組について、結合しているかどうかの行列を返す"""
    d = atoms.get_all_distances(mic=True)
    r = covalent_radii[atoms.numbers]
    b = d < BOND_SCALE * (r[:, None] + r[None, :])
    np.fill_diagonal(b, False)
    return b


def parts_of(sc):
    """
    助触媒の層を部分に分けて返す

    Cr で修飾した積層型の層は lower / middle / upper、それ以外は層全体を1つの部分 "layer" とする

    Parameters
    ----------
    sc : dict
        助触媒担持スラブの情報ファイルの内容

    Returns
    -------
    parts : dict
        {部分の名前: 原子の番号のリスト}
    """
    ns = sc["n_slab"]
    layer = sc.get("layer") or {}
    if "n_lower" in layer:
        out, i0 = {}, ns
        for k in ("lower", "middle", "upper"):
            n = layer.get(f"n_{k}")
            if n:
                out[k] = list(range(i0, i0 + n))
                i0 += n
        return out
    return {"layer": sc["layer_indices"]}


def heights(atoms, sc, parts):
    """部分ごと・元素ごとに、光触媒の最上位の原子からの高さ（平均と範囲）を文字列で返す"""
    ns = sc["n_slab"]
    sym = atoms.get_chemical_symbols()
    zt = atoms.positions[:ns, 2].max()
    txt = []
    for k, idx in parts.items():
        for e in sorted({sym[i] for i in idx}):
            z = np.array([atoms.positions[i, 2] - zt for i in idx
                          if sym[i] == e])
            txt.append(f"{k}:{e}{len(z)} {z.mean():+.2f} "
                       f"[{z.min():+.2f},{z.max():+.2f}]")
    return " | ".join(txt)


def order_kept(atoms, parts):
    """積層型の層で、部分の z 方向の順番が保たれているか（下の部分の最大 < 上の部分の最小）を返す。積層型でなければ None"""
    keys = [k for k in ("lower", "middle", "upper") if k in parts]
    if len(keys) < 2:
        return None
    z = atoms.positions[:, 2]
    return all(z[parts[a]].max() < z[parts[b]].min()
               for a, b in zip(keys, keys[1:]))


def cation_o_cn(atoms, bonds, cations):
    """陽イオンの O 配位数（層の O と光触媒の O）の分布を返す"""
    sym = atoms.get_chemical_symbols()
    return Counter(int(sum(1 for j in np.where(bonds[i])[0]
                           if sym[j] == "O")) for i in cations)


def detached_fragments(atoms, bonds, ns, layer):
    """
    層の中で、表面から離れた原子の集まりを探す

    結合でつながった層の原子（O, H, C, N）の集まりのうち、陽イオンを含まず、陽イオンにも光触媒の原子にも
    結合していないもの（例: 層の中でできた H2O, OH, H2, O2）

    Returns
    -------
    fragments : list of str
        集まりごとの説明（組成、高さ、集まりの外の最も近い原子までの距離）
    """
    sym = atoms.get_chemical_symbols()
    light = {"O", "H", "C", "N"}
    cand = [i for i in layer if sym[i] in light]
    cand_set = set(cand)
    seen, frags = set(), []
    for i in cand:
        if i in seen:
            continue
        group, stack, attached = [], [i], False
        seen.add(i)
        while stack:
            k = stack.pop()
            group.append(k)
            for j in np.where(bonds[k])[0]:
                j = int(j)
                if j in cand_set:
                    if j not in seen:
                        seen.add(j)
                        stack.append(j)
                else:
                    attached = True
        if not attached:
            frags.append(sorted(group))
    if not frags:
        return []
    d = atoms.get_all_distances(mic=True)
    zt = atoms.positions[:ns, 2].max()
    out = []
    for g in frags:
        rest = [k for k in range(len(atoms)) if k not in g]
        dmin = float(d[np.ix_(g, rest)].min())
        far = rest[int(np.argmin(d[np.ix_(g, rest)].min(axis=0)))]
        formula = "".join(f"{e}{n if n > 1 else ''}" for e, n in
                          sorted(Counter(sym[k] for k in g).items()))
        z = atoms.positions[g, 2] - zt
        out.append(f"{formula} (atoms {g}) height {z.mean():+.2f}, "
                   f"nearest outside atom {sym[far]}{far} at {dmin:.2f} A")
    return out


def main():
    """
    助触媒を載せた表面ごとに、層の原子の高さと結合を、初期構造（03_cocatalyst.py が作った構造）と緩和後で比べて表示する

    - 層の元素ごと（積層型の層は部分ごと）の高さと、部分の z 方向の順番が保たれているか
    - 層の O: 層の陽イオン・光触媒の陽イオンとの結合の数と、層の陽イオンの平均の高さより下にある O の数
    - 層の陽イオン: O 配位数（初期 / 緩和後）と、光触媒の O に結合している数（全体と元素ごと）
    - 陽イオンに結合していない層の O: 高さと、結合している原子（例: OH / H2O の H、別の O = O-O 結合）
    - 表面から離れた原子の集まり（detached_fragments）
    """
    p = argparse.ArgumentParser(description="助触媒の層の高さと結合を、初期構造と緩和後で比べる")
    p.add_argument("--substrate", required=True, help="光触媒の名前")
    p.add_argument("--step", choices=["02b", "02c"], default="02b",
                   help="02b: 緩和後の構造（loaded）, 02c: MD で平衡化した構造（loaded_md）")
    p.add_argument("--cocatalysts", nargs="+", default=None, help="助触媒の名前（省略すると全部）")
    args = p.parse_args()
    init_dir = step_dir(args.substrate, "loaded_initial")
    out_dir = step_dir(args.substrate,
                       "loaded" if args.step == "02b" else "loaded_md")
    for row in read_csv(os.path.join(init_dir, "manifest.csv")):
        name = row["name"]
        if args.cocatalysts and row["cocatalyst"] not in args.cocatalysts:
            continue
        fin = os.path.join(out_dir, name, "final.traj")
        if not os.path.isfile(fin) or row["cocatalyst"] == "None":
            continue
        sc = read_json(sidecar_path(init_dir, name))
        a0 = read(os.path.join(init_dir, f"{name}.traj"))
        a1 = read(fin)
        ns = sc["n_slab"]
        sym = a1.get_chemical_symbols()
        layer = sc["layer_indices"]
        parts = parts_of(sc)
        print(f"\n=== {name} ({a1[ns:].get_chemical_formula()})")
        print(f"  初期  : {heights(a0, sc, parts)}")
        print(f"  緩和後: {heights(a1, sc, parts)}")
        kept = order_kept(a1, parts)
        if kept is not None:
            print(f"  部分の z 方向の順番が保たれている: {kept}")
        b0, b1 = bond_matrix(a0), bond_matrix(a1)
        cat = [i for i in layer if sym[i] not in ("O", "H")]
        sub_cat = [i for i in range(ns) if sym[i] not in ("O", "H")]
        sub_o = [i for i in range(ns) if sym[i] == "O"]
        o_layer = [i for i in layer if sym[i] == "O"]
        if o_layer:
            zt = a1.positions[:ns, 2].max()
            zc = np.mean(a1.positions[cat, 2]) - zt if cat else np.nan
            below = sum(a1.positions[i, 2] - zt < zc for i in o_layer)
            kinds = Counter((int(b1[i, cat].sum()), int(b1[i, sub_cat].sum()))
                            for i in o_layer)
            print(f"  層の O ({len(o_layer)}): 層の陽イオンの平均の高さより下 "
                  f"{below}; (層の陽イオンとの結合の数, 光触媒の陽イオンとの"
                  f"結合の数): {dict(sorted(kinds.items()))}")
        if cat:
            print(f"  層の陽イオン ({len(cat)}): O 配位数 初期 "
                  f"{dict(sorted(cation_o_cn(a0, b0, cat).items()))} -> "
                  f"緩和後 {dict(sorted(cation_o_cn(a1, b1, cat).items()))}; "
                  f"光触媒の O に結合: "
                  f"{sum(bool(b1[i, sub_o].any()) for i in cat)}")
            for e in sorted({sym[i] for i in cat}):
                idx = [i for i in cat if sym[i] == e]
                print(f"    {e} ({len(idx)}): O 配位数 初期 "
                      f"{dict(sorted(cation_o_cn(a0, b0, idx).items()))} -> "
                      f"緩和後 "
                      f"{dict(sorted(cation_o_cn(a1, b1, idx).items()))}; "
                      f"光触媒の O に結合: "
                      f"{sum(bool(b1[i, sub_o].any()) for i in idx)}")
        if o_layer:
            d1 = a1.get_all_distances(mic=True)
            zt1 = a1.positions[:ns, 2].max()
            free_o = [i for i in o_layer
                      if not b1[i, cat].any() and not b1[i, sub_cat].any()]
            for i in free_o:
                nb = ", ".join(
                    f"{sym[j]}{j}{'(substrate)' if j < ns else ''} "
                    f"{d1[i, j]:.2f} A" for j in np.where(b1[i])[0])
                print(f"    O{i} は陽イオンに結合していない: 高さ "
                      f"{a1.positions[i, 2] - zt1:+.2f}, 結合している原子: "
                      f"{nb or 'nothing'}")
        frags = detached_fragments(a1, b1, ns, layer)
        print(f"  表面から離れた原子の集まり（陽イオンにも光触媒にも"
              f"結合していない）: {len(frags)}")
        for f in frags:
            print(f"    {f}")


if __name__ == "__main__":
    main()
