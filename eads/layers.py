# -*- coding: utf-8 -*-
# 助触媒層が壊れていないかの判定と、助触媒層の形を保つ拘束

import os
from collections import Counter

import numpy as np
from ase.data import covalent_radii

from .paths import STRUCTURE_DIR, read_json, step_dir, write_json

BOND_SCALE = 1.2  # 距離が共有結合半径の和のこの倍数より小さければ結合とみなす
LIGHT = {"O", "H", "C", "N"}  # 表面から離れた原子の集まりを探す対象の元素
PART_ORDER = ("lower", "middle", "upper")  # 積層型の層の部分（下から順）

# 助触媒層の拘束の既定値
DEFAULT_BOND_TOL = 0.20  # 結合の leash の窓の幅（結合長に対する割合）
DEFAULT_OO_MIN_ANG = 2.2  # O-O の距離の下限 [Å]
DEFAULT_OO_CUTOFF_ANG = 5.0  # O-O の leash を付ける距離の上限 [Å]
DEFAULT_ORDER_GAP_ANG = 0.5  # 部分の順番の拘束で保つ高さの差 [Å]
DEFAULT_K = 20.0  # 力の定数 [eV/Å^2]
OO_HIGH_ANG = 1.0e3     # O-O の窓の「上限なし」を表す値 [Å]


# --------------------------------------------------------------------------
# 構造を調べる補助関数
# --------------------------------------------------------------------------

def bond_matrix(atoms):
    """原子の組が結合しているかどうかの行列を返す（距離が共有結合半径の和の BOND_SCALE 倍より小さければ結合）"""
    d = atoms.get_all_distances(mic=True)
    r = covalent_radii[atoms.numbers]
    b = d < BOND_SCALE * (r[:, None] + r[None, :])
    np.fill_diagonal(b, False)
    return b


def parts_of(sc):
    """
    助触媒層を構成する部分ごとの原子番号を返す

    Parameters
    ----------
    sc : dict
        助触媒担持スラブの情報ファイル（03_cocatalyst.py が作る）の内容

    Returns
    -------
    parts : dict
        Cr で修飾した積層型の層（layer に n_lower, n_middle, n_upper がある）は
        {"lower": [...], "middle": [...], "upper": [...]}（原子がある部分だけ）、
        それ以外は {"layer": layer_indices}
    """
    ns = sc["n_slab"]
    layer = sc.get("layer") or {}
    if "n_lower" in layer:
        out, i0 = {}, ns
        for k in PART_ORDER:
            n = layer.get(f"n_{k}")
            if n:
                out[k] = list(range(i0, i0 + n))
                i0 += n
        return out
    return {"layer": list(sc["layer_indices"])}


def order_kept(atoms, parts):
    """
    積層型の層の上下の順番が完全に保たれているかを返す

    各部分の最大の z が、その上の部分の最小の z より小さければ True。
    厳しい判定なので参考値（Cr2O3 層の一番上の O に載った金属層でも False になる）。
    層が1つだけのときは None
    """
    keys = [k for k in PART_ORDER if k in parts]
    if len(keys) < 2:
        return None
    z = atoms.positions[:, 2]
    return bool(all(z[parts[a]].max() < z[parts[b]].min()
                    for a, b in zip(keys, keys[1:])))


def order_crossings(atoms, parts):
    """
    積層型の層で、隣の部分の平均の高さを越えた原子の数を返す

    下の部分の平均の高さより下にある原子と、上の部分の平均の高さより上にある原子を数える
    （部分の順番の拘束と同じ基準）。層が1つだけのときは None
    """
    keys = [k for k in PART_ORDER if k in parts]
    if len(keys) < 2:
        return None
    z = atoms.positions[:, 2]
    n = 0
    for a, b in zip(keys, keys[1:]):
        za, zb = z[parts[a]], z[parts[b]]
        n += int((zb < za.mean()).sum()) + int((za > zb.mean()).sum())
    return n


def detached_groups(atoms, bonds, layer):
    """
    表面から離れた原子の集まりを返す

    助触媒層の O / H / C / N のうち、ほかの原子（陽イオン、光触媒の原子）と結合していない、
    つながった集まり（例: 表面に残った H2O, H2O2）

    Parameters
    ----------
    atoms : ase.Atoms
        調べる構造
    bonds : numpy.array
        bond_matrix の結果
    layer : list of int
        助触媒層の原子番号

    Returns
    -------
    groups : list of list
        集まりごとの原子番号（小さい順）
    """
    sym = atoms.get_chemical_symbols()
    cand = [i for i in layer if sym[i] in LIGHT]
    cand_set = set(cand)
    seen, groups = set(), []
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
            groups.append(sorted(group))
    return groups


def oo_bonds(atoms, bonds, layer):
    """結合している O-O の組 (i, j)（i < j）のうち、少なくとも一方が助触媒層の O であるものを返す"""
    sym = atoms.get_chemical_symbols()
    layer = set(layer)
    o_all = [i for i in range(len(atoms)) if sym[i] == "O"]
    out = []
    for a, i in enumerate(o_all):
        for j in o_all[a + 1:]:
            if bonds[i, j] and (i in layer or j in layer):
                out.append((i, j))
    return out


def formula(atoms, idx):
    """原子番号 idx の原子の組成式を返す（例: 'H2O'）"""
    sym = atoms.get_chemical_symbols()
    return "".join(f"{e}{n if n > 1 else ''}"
                   for e, n in sorted(Counter(sym[k] for k in idx).items()))


def integrity(atoms, sc):
    """
    助触媒層が壊れていないかを調べる

    結合の判定は、距離が共有結合半径の和の BOND_SCALE（1.2）倍より小さいこと

    Parameters
    ----------
    atoms : ase.Atoms
        調べる構造
    sc : dict
        助触媒担持スラブの情報ファイル（03_cocatalyst.py が作る）の内容

    Returns
    -------
    result : dict
        order_kept   積層型の層の上下の順番が完全に保たれているか（order_kept。参考値）
        n_crossings  隣の部分の平均の高さを越えた原子の数（order_crossings）
        n_oo_bonds   少なくとも一方が助触媒層の O である O-O 結合の数
                     （過酸化物のような O-O、約 1.3〜1.5 Å。FeOOH / CoOx で見られた）
        n_detached   表面から離れた原子の集まりの数（detached_groups）
        detached     その集まりの組成式
        collapsed    n_crossings, n_oo_bonds, n_detached のどれかが 0 より大きければ True
    """
    bonds = bond_matrix(atoms)
    layer = list(sc["layer_indices"])
    parts = parts_of(sc)
    kept = order_kept(atoms, parts)
    cross = order_crossings(atoms, parts)
    oo = oo_bonds(atoms, bonds, layer)
    det = detached_groups(atoms, bonds, layer)
    return {"order_kept": kept, "n_crossings": cross,
            "n_oo_bonds": len(oo), "n_detached": len(det),
            "detached": [formula(atoms, g) for g in det],
            "collapsed": bool(cross or oo or det)}


# --------------------------------------------------------------------------
# 助触媒層の拘束
# --------------------------------------------------------------------------

def restraint_spec(atoms, sc, tol=DEFAULT_BOND_TOL, oo_min=DEFAULT_OO_MIN_ANG,
                   oo_cutoff=DEFAULT_OO_CUTOFF_ANG,
                   gap=DEFAULT_ORDER_GAP_ANG, k=DEFAULT_K):
    """
    助触媒層の形を保つ拘束の内容を作る（adsorbates.LayerRestraint の入力。JSON に書ける形）

    結合の leash: 助触媒を載せた直後の構造で結合している助触媒層の組のうち、
    O と O 以外の組（陽イオン-O, O-H）。距離の窓は [d0 (1 - tol), d0 (1 + tol)]
    O-O の leash: 助触媒層の O の組のうち、oo_cutoff より近く、結合していないもの。
    窓は [oo_min, 上限なし)（O-O 結合ができないようにする）
    部分の順番: Cr で修飾した積層型の層で、各部分の原子が、下の部分の平均の高さより
    gap 以上高く、上の部分の平均の高さより gap 以上低い位置にとどまるようにする。
    力の定数 k はすべて共通（接合部の leash、光触媒の原子の tether と同じ値）。
    ほかの leash と同じく、力は窓の外でだけ働き、そのエネルギーは記録するエネルギーに
    含めない（adsorbates.model_energy）

    Parameters
    ----------
    atoms : ase.Atoms
        助触媒を載せた直後（緩和前）の構造
    sc : dict
        その構造の情報ファイルの内容
    tol : float
        結合の leash の窓の幅（結合長に対する割合）
    oo_min : float
        O-O の距離の下限 [Å]
    oo_cutoff : float
        O-O の leash を付ける距離の上限 [Å]
    gap : float
        部分の順番の拘束で保つ高さの差 [Å]
    k : float
        力の定数 [eV/Å^2]

    Returns
    -------
    spec : dict
        bond_pairs, oo_pairs, groups, gap, k, settings
    """
    sym = atoms.get_chemical_symbols()
    layer = sorted(int(i) for i in sc["layer_indices"])
    bonds = bond_matrix(atoms)
    d = atoms.get_all_distances(mic=True)
    bond_pairs, oo_pairs = [], []
    for a, i in enumerate(layer):
        for j in layer[a + 1:]:
            oi, oj = sym[i] == "O", sym[j] == "O"
            if bonds[i, j] and oi != oj:
                d0 = float(d[i, j])
                bond_pairs.append([i, j, d0 * (1.0 - tol), d0 * (1.0 + tol)])
            elif oi and oj and not bonds[i, j] and d[i, j] < oo_cutoff:
                lo = min(float(oo_min), 0.9 * float(d[i, j]))
                oo_pairs.append([i, j, lo, OO_HIGH_ANG])
    parts = parts_of(sc)
    groups = [parts[p] for p in PART_ORDER if p in parts]
    if len(groups) < 2:
        groups = []
    return {"bond_pairs": bond_pairs, "oo_pairs": oo_pairs,
            "groups": groups, "gap": float(gap), "k": float(k),
            "settings": {"bond_tol": tol, "oo_min_ang": oo_min,
                         "oo_cutoff_ang": oo_cutoff, "order_gap_ang": gap,
                         "k": k, "reference": "02a structure"}}


def used_surface_dir(substrate, name):
    """
    吸着構造を作るとき・緩和するときに使う表面のフォルダを返す

    MD で平衡化した表面（loaded_md/<name>）の status が converged で、採用されていれば
    そのフォルダ、そうでなければ緩和後の助触媒担持スラブ（loaded/<name>）
    """
    md = os.path.join(step_dir(substrate, "loaded_md"), name)
    st = os.path.join(md, "status.json")
    if os.path.isfile(st):
        s = read_json(st)
        if s.get("status") == "converged" and s.get("adopt", True):
            return md
    return os.path.join(step_dir(substrate, "loaded"), name)


def is_restrained(substrate, name):
    """<name> の助触媒担持スラブの緩和が、助触媒層の拘束を付けて計算されていれば True を返す"""
    st = os.path.join(step_dir(substrate, "loaded"), name, "status.json")
    return bool(os.path.isfile(st) and read_json(st).get("layer_restraint"))


# --------------------------------------------------------------------------
# 拘束を付ける表面の一覧（tools/restrain_surfaces.py が書き、03_cocatalyst.py が読む）
# --------------------------------------------------------------------------

def marker_path(substrate):
    """拘束を付ける表面の一覧 structure/<光触媒>/layer_restraint.json のパスを返す"""
    return os.path.join(STRUCTURE_DIR, substrate, "layer_restraint.json")


def read_marker(substrate):
    """拘束を付ける表面の一覧を読み込む（無ければ None）"""
    path = marker_path(substrate)
    return read_json(path) if os.path.isfile(path) else None


def write_marker(substrate, data):
    """拘束を付ける表面の一覧を書き出す"""
    write_json(marker_path(substrate), data)
