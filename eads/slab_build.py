# -*- coding: utf-8 -*-
# 緩和済みのバルクから光触媒のスラブを切り出す

import hashlib
import math
import os
from fractions import Fraction

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.formula import Formula
from ase.io import read, write

from . import substrates as cfg
from .paths import (read_csv, read_json, sidecar_path, step_dir, write_csv,
                    write_json)

ANGLE_TOL_DEG = 0.1    # バルクのセルの角度に許す90度からのずれ [度]
MANIFEST_FIELDS = ["name", "substrate", "facet", "termination", "bulk_task",
                   "n_atoms", "formula", "cell_a_ang", "cell_b_ang",
                   "thickness_ang"]


def slab_name(substrate, facet):
    """スラブの名前（<光触媒>_f<面>）を返す"""
    return f"{substrate}_f{facet}"


def file_sha256(path):
    """ファイルの SHA-256 ハッシュ値を返す"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def load_bulk(path):
    """
    緩和済みのバルクを読み込み、角度をちょうど90度にした対角セルに置き直す

    Parameters
    ----------
    path : str
        バルクの CIF。セルが直交していなければ ValueError

    Returns
    -------
    bulk : ase.Atoms
        バルク構造
    """
    bulk = read(path)
    angles = bulk.cell.angles()
    if np.max(np.abs(angles - 90.0)) > ANGLE_TOL_DEG:
        raise ValueError(f"バルクのセルが直交していません: 角度={angles}")
    return Atoms(bulk.get_chemical_symbols(),
                 scaled_positions=bulk.get_scaled_positions(),
                 cell=np.diag(bulk.cell.lengths()), pbc=True)


def ratio(counts):
    """元素の数を最も少ない元素の数で割った比（分数）を返す"""
    m = min(counts.values())
    return {e: Fraction(n, m) for e, n in counts.items()}


def layer_type(symbols, layer_types):
    """
    原子面の組成から、その面の種類を判定する

    Parameters
    ----------
    symbols : list of str
        面に含まれる原子の元素記号
    layer_types : dict
        面の種類の名前 -> 組成（元素 -> 数）。元素の比で照合する

    Returns
    -------
    name : str or None
        面の種類の名前。どれにも合わなければ None
    """
    counts = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    if not counts:
        return None
    r = ratio(counts)
    for name, comp in layer_types.items():
        if set(comp) == set(r) and ratio(comp) == r:
            return name
    return None


def orient(bulk, normal_axis, inplane_repeat, n_periods):
    """
    表面の法線にする軸が z になるようにバルクの軸を巡回置換し、繰り返す

    Parameters
    ----------
    bulk : ase.Atoms
        バルク構造（直交セル）
    normal_axis : int
        表面の法線にする軸（0, 1, 2）
    inplane_repeat : list of int
        面内の2軸（巡回順）の繰り返し数
    n_periods : int
        法線方向の繰り返し数

    Returns
    -------
    oriented : ase.Atoms
        向きを変えて繰り返した構造
    perm : list of int
        軸の置換（新しい x, y, z に対応する元の軸）
    """
    perm = [(normal_axis + 1) % 3, (normal_axis + 2) % 3, normal_axis]
    lengths = bulk.cell.lengths()[perm]
    frac = bulk.get_scaled_positions()[:, perm]
    oriented = Atoms(bulk.get_chemical_symbols(), scaled_positions=frac,
                     cell=np.diag(lengths), pbc=True)
    reps = (int(inplane_repeat[0]), int(inplane_repeat[1]), int(n_periods))
    return oriented.repeat(reps), perm


def build_slab_miller(bulk, sconf):
    """
    ミラー指数で指定した面のスラブを切り出す（法線がセルの軸でない面。例: アナターゼ (101)）

    ase.build.surface で積層を作り（面内のセルは長方形であること）、面内に繰り返す。
    原子を高さの順に並べ、隣り合う原子の高さの差が unit_gap_ang を超えるところで
    区切って「単位」に分ける。各単位の組成を layer_types と照合し、bottom の種類で始まり
    top の種類で終わる n_layers 個の単位のうち、最も下にあるものを残す

    Parameters
    ----------
    bulk : ase.Atoms
        バルク構造
    sconf : dict
        スラブの設定（eads/substrates.py の "slab"）

    Returns
    -------
    slab : ase.Atoms
        切り出した原子（真空や固定はまだ設定していない）
    layer_index : list of int
        各原子が属する単位の番号（下から 0, 1, ...）
    layer_types : list of str
        各単位の種類（下から）
    extra : dict
        付属ファイルに記録する情報
    """
    from ase.build import surface
    n_layers = int(sconf["n_layers"])
    s = surface(bulk, tuple(sconf["miller"]), n_layers + 4, vacuum=10.0)
    cell = np.array(s.cell)
    if abs(cell[0] @ cell[1]) > 1e-6 * np.linalg.norm(cell[0]) * \
            np.linalg.norm(cell[1]) or np.abs(cell[2, :2]).max() > 1e-6:
        raise ValueError(f"面 {sconf['miller']}: 面内のセルが長方形でないか、"
                         f"c 軸が面に垂直ではありません: {cell}")
    s = s.repeat((int(sconf["inplane_repeat"][0]),
                  int(sconf["inplane_repeat"][1]), 1))
    z = s.positions[:, 2]
    order = np.argsort(z, kind="stable")
    unit = np.zeros(len(s), dtype=int)
    u = 0
    for a, b in zip(order[:-1], order[1:]):
        unit[a] = u
        if z[b] - z[a] > float(sconf["unit_gap_ang"]):
            u += 1
    unit[order[-1]] = u
    n_units = u + 1
    symbols = s.get_chemical_symbols()
    types = {}
    for kk in range(n_units):
        members = [symbols[i] for i in range(len(s)) if unit[i] == kk]
        types[kk] = layer_type(members, sconf["layer_types"])
    top, bottom = sconf["top"], sconf["bottom"]
    k0 = next((kk for kk in range(1, n_units - n_layers)
               if all(types[kk + j] is not None for j in range(n_layers))
               and types[kk] == bottom
               and types[kk + n_layers - 1] == top), None)
    if k0 is None:
        raise RuntimeError(f"{bottom} から {top} までの、組成のそろった "
                           f"{n_layers} 個の単位がありません。単位の種類 {types}")
    keep = [i for i in range(len(s)) if k0 <= unit[i] < k0 + n_layers]
    slab = s[keep]
    layer_index = [int(unit[i] - k0) for i in keep]
    layer_types = [types[k0 + j] for j in range(n_layers)]
    return slab, layer_index, layer_types, {
        "miller": list(sconf["miller"]),
        "unit_gap_ang": float(sconf["unit_gap_ang"])}


def build_slab(bulk, sconf):
    """
    バルクからスラブを切り出す

    1. normal_axis（"longest": 最も長い軸、"shortest": 最も短い軸、または 0 / 1 / 2）を
       表面の法線にし、残りの2軸を inplane_repeat 回ずつ繰り返す
    2. 原子を等間隔の理想的な面（間隔 = 法線方向の周期 / planes_per_period、anchor_element の
       最も低い原子を基準）に割り当てる。どの原子も面から plane_tol_frac（面間隔に対する割合）
       以内にあること。各面の組成は layer_types のどれかに合うこと
    3. bottom の種類の面で始まり top の種類の面（終端）で終わる n_layers 枚の面のうち、
       最も下にあるもの（繰り返したセルの境界は避ける）を切り出す
    4. finish_slab で組成の確認、並べ替え、真空、原子の固定を行う
    sconf の mode が "miller" のときは、1〜3 の代わりに build_slab_miller を使う

    Parameters
    ----------
    bulk : ase.Atoms
        バルク構造（直交セル）
    sconf : dict
        スラブの設定（eads/substrates.py の "slab"）

    Returns
    -------
    slab : ase.Atoms
        スラブ（周期境界は (True, True, False)、下側の面を固定）
    info : dict
        面の種類、固定した原子、厚さなどの情報
    """
    if sconf.get("mode") == "miller":
        slab, layer_index, layer_types, extra = build_slab_miller(bulk, sconf)
        return finish_slab(bulk, slab, layer_index, layer_types, sconf,
                           extra)
    lengths = bulk.cell.lengths()
    na = sconf["normal_axis"]
    normal = (int(np.argmax(lengths)) if na == "longest" else
              int(np.argmin(lengths)) if na == "shortest" else int(na))
    n_layers = int(sconf["n_layers"])
    ppp = int(sconf["planes_per_period"])
    period = lengths[normal]
    n_periods = math.ceil(n_layers / ppp) + 2
    big, perm = orient(bulk, normal, sconf["inplane_repeat"], n_periods)

    spacing = period / ppp
    n_planes = ppp * n_periods
    z = big.positions[:, 2]
    symbols = big.get_chemical_symbols()
    anchor = sconf["anchor_element"]
    z0 = np.min(z[[i for i, s in enumerate(symbols) if s == anchor]])
    k_raw = (z - z0) / spacing
    k = np.rint(k_raw).astype(int)
    resid = np.abs(k_raw - k)
    if resid.max() > sconf["plane_tol_frac"]:
        raise ValueError(f"最も近い理想的な面から面間隔の {resid.max():.2f} 倍"
                         f"離れた原子があり、面への割り当てが決まりません")
    k = np.mod(k, n_planes)
    types = {}
    for kk in range(n_planes):
        members = [symbols[i] for i in range(len(big)) if k[i] == kk]
        t = layer_type(members, sconf["layer_types"])
        if t is None:
            raise ValueError(f"面 {kk} の組成 {sorted(members)} は設定にありません")
        types[kk] = t
    top, bottom = sconf["top"], sconf["bottom"]
    k0 = next((kk for kk in range(1, n_planes - n_layers)
               if types[kk] == bottom
               and types[kk + n_layers - 1] == top), None)
    if k0 is None:
        raise RuntimeError(f"{bottom}（下端）から {top}（上端）までの "
                           f"{n_layers} 枚の面がありません")
    keep = [i for i in range(len(big)) if k0 <= k[i] < k0 + n_layers]
    slab = big[keep]
    layer_index = [int(k[i] - k0) for i in keep]
    layer_types = [types[k0 + j] for j in range(n_layers)]
    return finish_slab(bulk, slab, layer_index, layer_types, sconf,
                       {"normal_bulk_axis": normal,
                        "axis_permutation": [int(p) for p in perm]})


def finish_slab(bulk, slab, layer_index, layer_types, sconf, extra):
    """
    切り出した原子をスラブに仕上げる

    スラブの組成がバルクと同じ（化学量論組成）ことを確かめ、原子を面（下から）、元素、x、y の
    順に並べ替える。z 方向の中央に置いて合計 vacuum_total_ang の真空（上下に半分ずつ）を入れ、
    周期境界を (True, True, False) にし、下から n_fixed_layers 枚の面の原子を固定する

    Parameters
    ----------
    bulk : ase.Atoms
        バルク構造
    slab : ase.Atoms
        切り出した原子
    layer_index : list of int
        各原子が属する面の番号（下から 0, 1, ...）
    layer_types : list of str
        各面の種類（下から）
    sconf : dict
        スラブの設定
    extra : dict
        付属ファイルに記録する情報

    Returns
    -------
    slab : ase.Atoms
        スラブ
    info : dict
        面の種類、固定した原子、厚さなどの情報
    """
    n_layers = int(sconf["n_layers"])
    bulk_ratio = ratio(Formula(bulk.get_chemical_formula()).count())
    slab_ratio = ratio(Formula(slab.get_chemical_formula()).count())
    if slab_ratio != bulk_ratio and not sconf.get("allow_nonstoichiometric"):
        raise RuntimeError(f"スラブ {slab.get_chemical_formula()} は"
                           f"化学量論組成ではありません")

    sym = slab.get_chemical_symbols()
    order = sorted(range(len(slab)),
                   key=lambda i: (layer_index[i], sym[i],
                                  round(slab.positions[i, 0], 3),
                                  round(slab.positions[i, 1], 3)))
    slab = slab[order]
    layer_index = [layer_index[i] for i in order]

    vacuum = float(sconf["vacuum_total_ang"])
    cell = np.array(slab.cell)
    zs = slab.positions[:, 2]
    thickness = float(zs.max() - zs.min())
    cell[2] = [0.0, 0.0, thickness + vacuum]
    slab.set_cell(cell, scale_atoms=False)
    slab.pbc = [True, True, False]
    slab.center(axis=2)
    n_fixed = int(sconf["n_fixed_layers"])
    fixed = [i for i, li in enumerate(layer_index) if li < n_fixed]
    slab.set_constraint(FixAtoms(indices=fixed))
    info = {**extra,
            "inplane_repeat": list(sconf["inplane_repeat"]),
            "n_layers": n_layers, "layer_types": layer_types,
            "layer_index": layer_index, "n_fixed_layers": n_fixed,
            "fixed_indices": fixed, "thickness_ang": thickness,
            "vacuum_total_ang": vacuum,
            "cell_lengths_ang": [float(x) for x in slab.cell.lengths()]}
    return slab, info


def termination_path(substrate):
    """終端の決定を保存するファイル（slab_initial/termination.json）の場所を返す"""
    return os.path.join(step_dir(substrate, "slab_initial"),
                        "termination.json")


def resolve_termination(substrate, conf):
    """
    スラブの設定と終端を決める

    設定の終端が "auto" のときは、eads/slab_termination.py が決めた上端と下端の面
    （slab_initial/termination.json）を使う

    Parameters
    ----------
    substrate : str
        光触媒の名前
    conf : dict
        光触媒の設定（eads/substrates.py）

    Returns
    -------
    sconf : dict or None
        スラブの設定。終端が "auto" でまだ決まっていなければ None
    termination : str or None
        終端の名前
    termination_source : str or None
        終端の根拠
    """
    sconf = dict(conf["slab"])
    if conf["termination"] != "auto":
        return sconf, conf["termination"], conf["termination_source"]
    path = termination_path(substrate)
    if not os.path.isfile(path):
        return None, None, None
    d = read_json(path)
    sconf["top"], sconf["bottom"] = d["top"], d["bottom"]
    return sconf, d["top"], (f"01c: UMA surface energies "
                             f"{d['surface_energy_J_m2']} J/m^2")


def build_and_save_slab(name, bulk_task, overwrite=False):
    """
    光触媒のスラブを作って保存する（structure/<光触媒>/slab_initial/）

    <名前>.traj（緩和の入力）、<名前>.cif、<名前>.json（面の種類、終端、固定した原子、
    使ったバルクなどの記録）を保存し、manifest.csv を更新する

    Parameters
    ----------
    name : str
        光触媒の名前（例: 'NaTaO3'）
    bulk_task : str
        使うバルクを緩和した UMA のタスク（<光触媒>_bulk_<タスク>.cif を読む）
    overwrite : bool
        True なら作成済みのスラブも作り直す
    """
    conf = cfg.get(name)
    out = step_dir(name, "slab_initial")
    sname = slab_name(name, conf["facet"])
    traj = os.path.join(out, f"{sname}.traj")
    if os.path.isfile(traj) and not overwrite:
        print(f"[skip] {sname}: {traj} は作成済みです（作り直すには settings.py の "
              f"rebuild_slab を True にする。スラブの緩和がこのファイルを"
              f"使っている場合があります）")
        return
    bulk_cif = os.path.join(step_dir(name, "bulk"),
                            f"{name}_bulk_{bulk_task}.cif")
    if not os.path.isfile(bulk_cif):
        print(f"[skip] {name}: {bulk_cif} がありません（先に 01_bulk.py を"
              f"実行してください）")
        return
    bulk = load_bulk(bulk_cif)
    sconf, term, term_src = resolve_termination(name, conf)
    if sconf is None:
        print(f"[skip] {name}: 終端 'auto' がまだ決まっていません")
        return
    slab, info = build_slab(bulk, sconf)
    os.makedirs(out, exist_ok=True)
    write(traj, slab)
    write(os.path.join(out, f"{sname}.cif"), slab)
    write_json(sidecar_path(out, sname), {
        "name": sname, "substrate": name, "facet": conf["facet"],
        "termination": term, "termination_source": term_src,
        "bulk_task": bulk_task,
        "bulk_cif": os.path.abspath(bulk_cif),
        "bulk_sha256": file_sha256(bulk_cif),
        "symbols": slab.get_chemical_symbols(),
        "slab_config": sconf, **info})
    row = {"name": sname, "substrate": name, "facet": conf["facet"],
           "termination": term,
           "bulk_task": bulk_task, "n_atoms": len(slab),
           "formula": slab.get_chemical_formula(),
           "cell_a_ang": info["cell_lengths_ang"][0],
           "cell_b_ang": info["cell_lengths_ang"][1],
           "thickness_ang": info["thickness_ang"]}
    mpath = os.path.join(out, "manifest.csv")
    rows = [r for r in (read_csv(mpath) if os.path.isfile(mpath)
                        else []) if r["name"] != sname] + [row]
    write_csv(mpath, rows, MANIFEST_FIELDS)
    print(f"{sname}: {slab.get_chemical_formula()}（{len(slab)} 原子）, "
          f"セル {np.round(slab.cell.lengths(), 3).tolist()} A, "
          f"厚さ {info['thickness_ang']:.2f} A, 面（下から上へ） "
          f"{info['layer_types']}, {len(info['fixed_indices'])} 原子を固定 "
          f"-> {traj}")
