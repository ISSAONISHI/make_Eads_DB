# -*- coding: utf-8 -*-
# 助触媒の層を緩和済みのスラブに載せた初期構造の作成

import os

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc100, surface
from ase.constraints import FixAtoms
from ase.data import atomic_numbers, covalent_radii, reference_states
from ase.io import read, write

from . import substrates as cfg
from .paths import (COCATALYST_BULK_DIR, read_csv, read_json, sidecar_path,
                    step_dir, write_csv, write_json)

METALS = ["Fe", "Co", "Ni", "Cu", "Ru", "Rh", "Pd", "Ag", "Os", "Ir", "Pt",
          "Au"]
# 格子状の酸化物の層: 助触媒 -> (陽イオン, 陽イオン1個あたりの O の数, H の数)
GRID_OXIDES = {
    "CoOx": ("Co", 6.0 / 4.0, 1.0 / 4.0),   # Co:O:H = 4:6:1
    "MnOx": ("Mn", 6.0 / 4.0, 0.0),         # Mn:O = 4:6
    "FeOOH": ("Fe", 2.0, 1.0),              # Fe:O:H = 1:2:1
    "NiO": ("Ni", 1.0, 0.0),                # Ni:O = 1:1
    "Cu2O": ("Cu", 0.5, 0.0),               # Cu:O = 2:1
    "Cr2O3": ("Cr", 3.0 / 2.0, 0.0),        # Cr:O = 2:3
}
# "M-on-Cr2O3" で M の単原子層の下に敷く Cr2O3 の層
CR2O3_GRID = GRID_OXIDES["Cr2O3"]
# ルチル型の層: 助触媒 -> (金属, 01_bulk.py で取得するバルクの組成式)
RUTILE = {"IrOx": ("Ir", "IrO2"), "RuO2": ("Ru", "RuO2")}
RUTILE_SPACEGROUP = 136   # P4_2/mnm
CR_METALS = ["Rh", "Au", "Ag"]
# Cr 修飾金属で M を覆う殻の層: 名前 -> (陽イオン, 陽イオン1個あたりの O の数, H の数)
# （格子状の酸化物の層として面内いっぱいに敷く）
CR_SHELLS = {
    "Cr2O3": CR2O3_GRID,          # Cr:O = 2:3
    "CrOOH": ("Cr", 2.0, 1.0),    # Cr:O:H = 1:2:1（水和した Cr(III) 酸化物）
}
# Cr 修飾金属: 名前 -> (種類, M, 殻の組成)
# "shell": M の単原子層 + 殻の層（M を覆いきる）
# "sandwich": Cr2O3 の層 + M の単原子層 + 殻の層（M を覆いきる）
CR_COMPOSITES = {}
for _m in CR_METALS:
    CR_COMPOSITES[f"CrOx-on-{_m}"] = ("shell", _m, "CrOOH")
    CR_COMPOSITES[f"Cr2O3-on-{_m}"] = ("shell", _m, "Cr2O3")
    CR_COMPOSITES[f"{_m}-on-Cr2O3"] = ("sandwich", _m, "CrOOH")
COCATALYSTS = (["None"] + METALS + list(GRID_OXIDES) + list(RUTILE)
               + list(CR_COMPOSITES))
CR_O_CR_DEG = 120.0         # Cr4 クラスターの Cr-O-Cr 角 [度]
TERMINAL_TILT_DEG = 35.0    # 水和クラスターの末端 OH の傾き [度]

OH_BOND_ANG = 0.97          # O-H 距離 [Å]
# 層の面内ひずみの絶対値がこれ [%] を超えたら警告を記録する（計算は続ける）
CONFIRM_STRAIN_PCT = 5.0

MANIFEST_FIELDS = ["name", "substrate", "slab", "cocatalyst",
                   "cocatalyst_type", "n_atoms", "layer_formula",
                   "strain_a_pct", "strain_b_pct", "layer_strain_max_pct",
                   "contact_ratio_min"]


def cocatalyst_type(name):
    """助触媒の種類（none / metal / oxide / rutile / Cr-modified）を返す"""
    if name == "None":
        return "none"
    if name in METALS:
        return "metal"
    if name in GRID_OXIDES:
        return "oxide"
    if name in RUTILE:
        return "rutile"
    return "Cr-modified"


def load_substrate(substrate, name, allow_unconverged=False):
    """
    緩和済みのスラブ（structure/<光触媒>/slab/<スラブ>/final.traj）を読み込む

    Parameters
    ----------
    substrate : str
        光触媒の名前
    name : str
        スラブの名前
    allow_unconverged : bool
        True なら status が unconverged のスラブも使う（既定は converged だけ）

    Returns
    -------
    slab : ase.Atoms or None
        スラブ。使えない status のときは None
    status : dict
        スラブの緩和の status.json の中身
    """
    sdir = os.path.join(step_dir(substrate, "slab"), name)
    status_path = os.path.join(sdir, "status.json")
    status = read_json(status_path) if os.path.isfile(status_path) else {}
    ok = status.get("status") == "converged" or (
        allow_unconverged and status.get("status") == "unconverged")
    if not ok:
        print(f"[skip] {name}: スラブの緩和（02_slab.py）の status は "
              f"{status.get('status', 'missing')} です")
        return None, status
    slab = read(os.path.join(sdir, "final.traj"))
    slab.calc = None
    if not slab.constraints:
        raise RuntimeError(f"{name}: final.traj に FixAtoms がありません")
    if list(slab.pbc) != [True, True, False]:
        raise RuntimeError(f"{name}: pbc は (True, True, False) で"
                           f"なければなりません")
    cell = np.array(slab.cell)
    if np.abs(cell[2, :2]).max() > 1e-8 or np.abs(cell[:2, 2]).max() > 1e-8:
        raise RuntimeError(f"{name}: c 軸は a-b 面に垂直でなければなりません")
    return slab, status


def _to_target_cell(layer, target_cell_2d):
    """層の面内のセルを光触媒のセルに合わせる（原子の分率座標は保つ）"""
    old_cell_2d = layer.cell[:2, :2]
    positions = layer.get_positions()
    frac_ab = np.linalg.solve(old_cell_2d.T, positions[:, :2].T).T
    positions[:, :2] = frac_ab @ target_cell_2d
    layer.set_positions(positions)
    new_cell = np.eye(3)
    new_cell[:2, :2] = target_cell_2d
    new_cell[2, 2] = 20.0  # 仮の値。スラブと合わせるときに置き換える
    layer.set_cell(new_cell)
    layer.pbc = [True, True, False]
    return layer


def fcc_lattice_constant(symbol):
    """
    金属の fcc 格子定数を返す

    ASE の基準状態が fcc の金属は ASE の基準の格子定数を使う。それ以外
    （Fe: bcc、Co / Ru / Os: hcp）は、基準状態の原子1個あたりの体積 V から
    a = (4 V)^(1/3) とする

    Parameters
    ----------
    symbol : str
        元素記号

    Returns
    -------
    a : float
        fcc 格子定数 [Å]
    source : str
        値の求め方（層の情報 a_fcc_source に記録する）
    """
    ref = reference_states[atomic_numbers[symbol]]
    if ref and ref.get("symmetry") == "fcc":
        a = float(bulk(symbol, "fcc", cubic=True).cell.lengths()[0])
        return a, "ASE reference fcc lattice constant"
    b = bulk(symbol)
    v = b.get_volume() / len(b)
    return float((4.0 * v) ** (1.0 / 3.0)), (
        f"(4 V)^(1/3), V = {v:.4f} A^3/atom of the ASE reference state "
        f"({ref.get('symmetry')})")


def build_metal_layer(symbol, target_cell_2d):
    """
    金属の fcc(100) 単原子層を作る

    単位格子を n_a x n_b 個（光触媒のセルに最も近い整数）並べ、光触媒のセルに
    合わせて伸縮する。ひずみは記録する

    Parameters
    ----------
    symbol : str
        元素記号
    target_cell_2d : numpy.array
        光触媒の面内のセル（2 x 2）

    Returns
    -------
    layer : ase.Atoms
        層
    info : dict
        層の情報（格子定数、並べた数、ひずみ [%]）
    """
    a_cubic, source = fcc_lattice_constant(symbol)
    unit = fcc100(symbol, size=(1, 1, 1), a=a_cubic, vacuum=0.0)
    unit_a, unit_b = unit.cell.lengths()[:2]
    target_a, target_b = np.linalg.norm(target_cell_2d, axis=1)
    nx = max(1, round(target_a / unit_a))
    ny = max(1, round(target_b / unit_b))
    layer = fcc100(symbol, size=(nx, ny, 1), a=a_cubic, vacuum=0.0)
    strain = [100.0 * (target_a - nx * unit_a) / (nx * unit_a),
              100.0 * (target_b - ny * unit_b) / (ny * unit_b)]
    info = {"type": "fcc(100) monolayer", "a_fcc_ang": a_cubic,
            "a_fcc_source": source,
            "grid": [nx, ny], "strain_pct": [float(s) for s in strain]}
    return _to_target_cell(layer, target_cell_2d), info


def bridge_sites(nx, ny, o_ratio):
    """
    陽イオンの間のブリッジ位置を、O を置く順に並べて返す

    O/陽イオン >= 1 のとき: x 方向のブリッジ（陽イオン (i, j) と (i+1, j) の間）
    すべて、次に y 方向のブリッジのうち i + j が偶数のもの、奇数のもの。
    O/陽イオン < 1（Cu2O）のとき: x 方向のブリッジのうち i + j が偶数のもの
    （市松模様）、奇数のもの、次に y 方向のブリッジを上と同じ順

    Parameters
    ----------
    nx, ny : int
        陽イオンの格子の数
    o_ratio : float
        陽イオン1個あたりの O の数

    Returns
    -------
    sites : list of tuple
        (a 方向の分率座標, b 方向の分率座標, 陽イオンの番号,
        0 = x 方向のブリッジ / 1 = y 方向のブリッジ)
    """
    x = [((i + 0.5) / nx, j / ny, i * ny + j, 0, (i + j) % 2)
         for i in range(nx) for j in range(ny)]
    if o_ratio < 1.0:
        x = [s for s in x if s[4] == 0] + [s for s in x if s[4] == 1]
    sites = [s[:4] for s in x]
    for parity in (0, 1):
        sites += [(i / nx, (j + 0.5) / ny, i * ny + j, 1)
                  for i in range(nx) for j in range(ny)
                  if (i + j) % 2 == parity]
    return sites


def build_grid_oxide_layer(name, target_cell_2d, spec=None):
    """
    格子状の酸化物の層を作る

    陽イオンを n_a x n_b の格子（間隔は共有結合半径の2倍から決める）で光触媒の
    セルに均等に並べ、O を隣り合う陽イオンの間のブリッジ位置に置く。O の高さは、
    両側の陽イオンとの距離が共有結合半径の和になるように決める。
    H（CoOx, FeOOH）は、陽イオンの x 方向のブリッジの O の真上 0.97 Å に置き、
    陽イオンに均等に割り振る（最終的な位置は緩和で決まる）

    Parameters
    ----------
    name : str
        助触媒の名前（GRID_OXIDES のキー）
    target_cell_2d : numpy.array
        光触媒の面内のセル（2 x 2）
    spec : tuple or None
        (陽イオン, 陽イオン1個あたりの O の数, H の数)。None なら GRID_OXIDES[name]

    Returns
    -------
    layer : ase.Atoms
        層
    info : dict
        層の情報（格子の数、陽イオン・O・H の数）
    """
    cation, o_ratio, h_ratio = spec or GRID_OXIDES[name]
    r_cation = covalent_radii[atomic_numbers[cation]]
    r_o = covalent_radii[atomic_numbers["O"]]
    spacing = 2.0 * r_cation
    target_a, target_b = np.linalg.norm(target_cell_2d, axis=1)
    nx = max(1, round(target_a / spacing))
    ny = max(1, round(target_b / spacing))
    n_cat = nx * ny

    positions, symbols = [], []
    for i in range(nx):
        for j in range(ny):
            xy = (i / nx) * target_cell_2d[0] + (j / ny) * target_cell_2d[1]
            positions.append([xy[0], xy[1], 0.0])
            symbols.append(cation)

    n_o = round(n_cat * o_ratio)
    bond = r_cation + r_o
    if n_o > 2 * n_cat:
        raise ValueError(f"{name}: ブリッジ位置 {2 * n_cat} 個に対して O が "
                         f"{n_o} 個あります")
    first_o_of_cation = {}
    half = {0: target_a / nx / 2.0, 1: target_b / ny / 2.0}
    for fa, fb, idx, axis in bridge_sites(nx, ny, o_ratio)[:n_o]:
        xy = fa * target_cell_2d[0] + fb * target_cell_2d[1]
        dz = np.sqrt(max(bond ** 2 - half[axis] ** 2, 0.1))
        if axis == 0:
            first_o_of_cation.setdefault(idx, len(positions))
        positions.append([xy[0], xy[1], dz])
        symbols.append("O")

    n_h = round(n_cat * h_ratio)
    h_cations = (np.linspace(0, n_cat, n_h, endpoint=False).astype(int)
                 if n_h else [])
    for idx in h_cations:
        if idx not in first_o_of_cation:
            raise ValueError(f"{name}: 陽イオン {idx} に H を付ける x 方向の"
                             f"ブリッジの O がありません")
        o_pos = np.array(positions[first_o_of_cation[idx]])
        positions.append(list(o_pos + [0.0, 0.0, OH_BOND_ANG]))
        symbols.append("H")

    cell3 = np.eye(3)
    cell3[:2, :2] = target_cell_2d
    cell3[2, 2] = 20.0
    layer = Atoms(symbols=symbols, positions=positions, cell=cell3,
                  pbc=[True, True, False])
    info = {"type": "grid oxide, O on cation-cation bridges",
            "bridge_order": ("x-bridges i+j even, then odd, then y-bridges"
                             if o_ratio < 1.0 else
                             "x-bridges, then y-bridges i+j even, then odd"),
            "grid": [nx, ny],
            "n_cation": n_cat, "n_O": n_o, "n_H": n_h,
            "O_per_cation": n_o / n_cat}
    return layer, info


def build_rutile110_layer(metal, target_cell_2d, cif_path, meta_path):
    """
    ルチル型酸化物の (110) 面の層（O-M2O2-O の3原子層、組成 MO2）を作る

    Materials Project のルチル型バルク（P4_2/mnm）から (110) 面を切り出し、金属の
    面1枚とその面間隔の半分以内にある原子を取り出す。これを n1 x n2 個並べ
    （90度回転した向きも試す）、光触媒のセルに合わせて伸縮する。ひずみの絶対値の
    大きい方が最も小さくなる組み合わせを使う

    Parameters
    ----------
    metal : str
        金属の元素記号
    target_cell_2d : numpy.array
        光触媒の面内のセル（2 x 2）
    cif_path : str
        バルク構造の CIF
    meta_path : str
        バルク構造の情報の JSON（空間群の確認に使う）

    Returns
    -------
    layer : ase.Atoms
        層
    info : dict
        層の情報（並べた数、回転の有無、ひずみ [%]）
    """
    if not os.path.isfile(cif_path):
        raise FileNotFoundError(f"{cif_path} がありません。先に 01_bulk.py を"
                                f"実行してください")
    meta = read_json(meta_path) if os.path.isfile(meta_path) else {}
    if meta.get("spacegroup_number") != RUTILE_SPACEGROUP:
        raise ValueError(f"{cif_path}: 空間群 "
                         f"{meta.get('spacegroup_number')} はルチル型"
                         f"（P4_2/mnm, {RUTILE_SPACEGROUP}）ではありません")
    rutile = read(cif_path)
    slab = surface(rutile, (1, 1, 0), 3, vacuum=None)
    z = slab.positions[:, 2]
    sym = np.array(slab.get_chemical_symbols())
    planes = np.unique(np.round(z[sym == metal], 2))
    if len(planes) < 3:
        raise ValueError(f"{metal} の面が3枚あるはずですが、{planes} でした")
    z_mid = planes[len(planes) // 2]
    d = float(np.min(np.diff(planes)))
    keep = np.abs(z - z_mid) < d / 2.0
    tri = slab[keep]
    n_m = int((sym[keep] == metal).sum())
    n_o = int((sym[keep] == "O").sum())
    if n_m == 0 or n_o != 2 * n_m:
        raise ValueError(f"取り出した層は {metal}{n_m}O{n_o} で、{metal}O2 "
                         f"ではありません")
    v1, v2 = np.array(slab.cell)[0, :2], np.array(slab.cell)[1, :2]
    if abs(v1 @ v2) > 1e-6 * np.linalg.norm(v1) * np.linalg.norm(v2):
        raise ValueError("ルチル (110) 面のセルが長方形ではありません")
    l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    frac = np.linalg.solve(np.array([v1, v2]).T, tri.positions[:, :2].T).T
    frac %= 1.0
    target_a, target_b = np.linalg.norm(target_cell_2d, axis=1)

    best = None
    for rotated in (False, True):
        la, lb = (l2, l1) if rotated else (l1, l2)
        for n1 in range(1, 9):
            for n2 in range(1, 9):
                strain = (target_a / (n1 * la) - 1.0,
                          target_b / (n2 * lb) - 1.0)
                key = max(abs(strain[0]), abs(strain[1]))
                if best is None or key < best[0] - 1e-12:
                    best = (key, rotated, n1, n2, strain)
    _, rotated, n1, n2, strain = best

    positions, symbols = [], []
    zt = tri.positions[:, 2] - tri.positions[:, 2].min()
    for i in range(n1):
        for j in range(n2):
            for f, zz, e in zip(frac, zt, tri.get_chemical_symbols()):
                # rotated: 層を90度回転する（鏡映ではない）
                fa, fb = (f[1], 1.0 - f[0]) if rotated else (f[0], f[1])
                xy = ((fa + i) / n1) * target_cell_2d[0] + \
                     ((fb + j) / n2) * target_cell_2d[1]
                positions.append([xy[0], xy[1], zz])
                symbols.append(e)
    cell3 = np.eye(3)
    cell3[:2, :2] = target_cell_2d
    cell3[2, 2] = 20.0
    layer = Atoms(symbols=symbols, positions=positions, cell=cell3,
                  pbc=[True, True, False])
    info = {"type": f"rutile (110) O-{metal}2O2-O trilayer",
            "material_id": meta.get("material_id"),
            "spacegroup": meta.get("spacegroup_symbol"),
            "surface_cell_ang": [l1, l2], "rotated_90deg": rotated,
            "repeats": [n1, n2], f"n_{metal}": n1 * n2 * n_m,
            "n_O": n1 * n2 * n_o,
            "strain_pct": [100.0 * strain[0], 100.0 * strain[1]]}
    return layer, info


def build_cr4_cluster(hydrated):
    """
    Cr4 クラスターを作る

    アダマンタン型の Cr4O6 のかご（Cr 1個が上、3個が下）、または水和した
    Cr4O8H4。Cr の重心を x = y = 0、最も低い原子を z = 0 に置く

    Parameters
    ----------
    hydrated : bool
        True なら水和した Cr4O8H4

    Returns
    -------
    cluster : ase.Atoms
        クラスター
    info : dict
        クラスターの情報（Cr-O 距離 [Å]、Cr-O-Cr 角 [度]）
    """
    bond = covalent_radii[atomic_numbers["Cr"]] + \
        covalent_radii[atomic_numbers["O"]]
    # Cr は s(+-1, +-1, +-1)（符号の積が正）、O は t(+-1,0,0) など。
    # Cr-O-Cr 角を a とすると (t - s)^2 = 2 s^2 (1 + cos a) / (1 - cos a)
    c = np.cos(CR_O_CR_DEG * np.pi / 180.0)
    k = np.sqrt(2.0 * (1.0 + c) / (1.0 - c))
    s = bond / np.sqrt(k ** 2 + 2.0)
    t = s * (1.0 + k)
    cr = s * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    o = t * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                      [0, 0, 1], [0, 0, -1]], dtype=float)
    cl = Atoms("Cr4O6", positions=np.vstack([cr, o]))
    cl.rotate((1, 1, 1), (0, 0, 1))          # Cr0 を上にする
    pos = cl.positions
    top = int(np.argmax(pos[:4, 2]))
    if hydrated:
        sym = cl.get_chemical_symbols()
        extra = []
        # 上の Cr に末端 OH を2個付ける。x-z 面内で +z から
        # +-TERMINAL_TILT_DEG 傾け、H は各 O の真上に置く
        # （クラスターの占める範囲からはみ出さないようにする）
        tilt = TERMINAL_TILT_DEG * np.pi / 180.0
        for sign in (1.0, -1.0):
            o_t = pos[top] + bond * np.array([sign * np.sin(tilt), 0.0,
                                              np.cos(tilt)])
            extra += [("O", o_t), ("H", o_t + [0.0, 0.0, OH_BOND_ANG])]
        # 上の Cr に橋かけしている3個の O のうち2個に、外向きに H を付ける
        upper = [j for j in range(4, 10)
                 if np.linalg.norm(pos[j] - pos[top]) < bond + 1e-6]
        centre = pos[:4].mean(axis=0)
        for j in sorted(upper)[:2]:
            r = pos[j] - centre
            r = r / np.linalg.norm(r)
            extra.append(("H", pos[j] + OH_BOND_ANG * r))
        cl = Atoms(sym + [e for e, _ in extra],
                   positions=np.vstack([pos] + [p for _, p in extra]))
    cl.translate(-np.array([*cl.positions[:4, :2].mean(axis=0),
                            cl.positions[:, 2].min()]))
    return cl, {"type": ("hydrated Cr4 cluster (Cr4O8H4 = 2 Cr2O3.H2O)"
                         if hydrated else "Cr4O6 cluster (2 Cr2O3)"),
                "Cr_O_ang": float(bond), "Cr_O_Cr_deg": CR_O_CR_DEG}


def at_cell_centre(part, cell2d, z0=0.0):
    """部品をセルの面内の中心に移した写しを返す"""
    part = part.copy()
    part.translate([*(0.5 * (cell2d[0] + cell2d[1])), z0])
    return part


def build_cr_composite(name, slab, cell2d):
    """
    Cr 修飾金属の層を作り、スラブに載せる

    M を Cr 酸化物の殻で覆いきった構造（Kotani et al., EES Catal. 1, 255 (2023) の
    Cr 酸化物で覆われた金属を、格子状の層で簡略化したもの）。
    CrOx-on-M: M の fcc(100) 単原子層 + CrOOH の格子状の層（水和）。
    Cr2O3-on-M: M の fcc(100) 単原子層 + Cr2O3 の格子状の層。
    M-on-Cr2O3: Cr2O3 の格子状の層 / M の単原子層 / CrOOH の格子状の層。
    殻の層は本番の Cr2O3 と同じ作り方（build_grid_oxide_layer）で面内いっぱいに敷く。
    各部品は、それより下にあるものすべての上に順に載せる。
    吸着サイトは、ほかの表面と同じく表面の原子（殻）から作る

    Parameters
    ----------
    name : str
        助触媒の名前（CR_COMPOSITES のキー）
    slab : ase.Atoms
        スラブ
    cell2d : numpy.array
        光触媒の面内のセル（2 x 2）

    Returns
    -------
    layer : ase.Atoms
        スラブに載せた位置にある層
    info : dict
        層の情報
    contact : float
        最も近い原子対の距離 / 共有結合半径の和（各部品の最小値）
    """
    kind, metal, shell = CR_COMPOSITES[name]
    m_layer, mi = build_metal_layer(metal, cell2d)
    shell_layer, si = build_grid_oxide_layer(shell, cell2d,
                                             spec=CR_SHELLS[shell])
    if kind == "shell":
        keys = ["lower", "upper"]
        parts, infos = [m_layer, shell_layer], [mi, si]
    else:
        oxide, oi = build_grid_oxide_layer("Cr2O3", cell2d, spec=CR2O3_GRID)
        keys = ["lower", "middle", "upper"]
        parts, infos = [oxide, m_layer, shell_layer], [oi, mi, si]
    below = slab.copy()
    below.set_constraint()
    layer, contacts, info = None, [], {}
    for key, part, part_info in zip(keys, parts, infos):
        part.set_cell(below.cell)
        part.pbc = below.pbc
        part, c = seat_layer_z(below, part)
        contacts.append(c)
        below += part
        if layer is None:
            layer = part.copy()
        else:
            layer += part
        info[key] = part_info
        info[f"n_{key}"] = len(part)
    info = {"type": (f"M monolayer + full {shell} grid layer" if kind == "shell"
                     else f"Cr2O3 layer + M monolayer + full {shell} grid "
                          f"layer"),
            "metal": metal, "shell": shell, **info,
            "strain_pct": mi.get("strain_pct")}
    return layer, info, min(contacts)


def seat_layer_z(slab, layer, gap_ang=0.0):
    """
    層をスラブの上に下ろす

    層とスラブのすべての原子対のうち最も近い対が、ちょうど共有結合半径の和
    （+ gap_ang）で接する高さまで層を下げる（面内は最近接の周期像で測る）

    Parameters
    ----------
    slab : ase.Atoms
        スラブ
    layer : ase.Atoms
        層
    gap_ang : float
        共有結合半径の和に足す距離 [Å]

    Returns
    -------
    layer : ase.Atoms
        高さを決めた層
    min_ratio : float
        最も近い原子対の距離 / 共有結合半径の和
    """
    layer = layer.copy()
    slab_pos = slab.get_positions()
    slab_num = slab.get_atomic_numbers()
    lay_num = layer.get_atomic_numbers()
    cell2d = slab.cell[:2, :2]

    def inplane_mic(dxy):
        frac = np.linalg.solve(cell2d.T, dxy)
        frac -= np.round(frac)
        return frac @ cell2d

    lay_pos = layer.get_positions()
    lay_pos[:, 2] += slab_pos[:, 2].max() - lay_pos[:, 2].min() + 2.0
    best = -np.inf
    for i in range(len(layer)):
        for j in range(len(slab)):
            dxy = np.linalg.norm(inplane_mic(lay_pos[i, :2] - slab_pos[j, :2]))
            target = covalent_radii[lay_num[i]] + covalent_radii[slab_num[j]] \
                + gap_ang
            if dxy >= target:
                continue
            delta = slab_pos[j, 2] + np.sqrt(target ** 2 - dxy ** 2) \
                - lay_pos[i, 2]
            best = max(best, delta)
    if best > -np.inf:
        lay_pos[:, 2] += best
    layer.set_positions(lay_pos)

    min_ratio = np.inf
    for i in range(len(layer)):
        for j in range(len(slab)):
            dxy = inplane_mic(layer.positions[i, :2] - slab_pos[j, :2])
            dz = layer.positions[i, 2] - slab_pos[j, 2]
            d = np.sqrt(dxy @ dxy + dz ** 2)
            min_ratio = min(min_ratio, d / (covalent_radii[lay_num[i]]
                                            + covalent_radii[slab_num[j]]))
    return layer, float(min_ratio)


def merge(slab, layer, vacuum):
    """
    スラブと層を1つの構造にまとめる

    セルの高さを「層を載せたスラブの厚さ + 真空層」に取り直し、構造を z 方向の
    中央に置く。固定する原子（FixAtoms）はスラブで固定していた原子と同じで、
    層の原子は固定しない

    Parameters
    ----------
    slab : ase.Atoms
        スラブ
    layer : ase.Atoms
        スラブに載せた位置にある層
    vacuum : float
        真空層の厚さ（上下の合計）[Å]

    Returns
    -------
    loaded : ase.Atoms
        層を載せたスラブ（原子の順はスラブ、層）
    fixed : list of int
        固定した原子の番号
    """
    loaded = slab.copy()
    loaded.set_constraint()
    loaded += layer
    z = loaded.positions[:, 2]
    cell = np.array(slab.cell)
    cell[2] = [0.0, 0.0, (z.max() - z.min()) + vacuum]
    loaded.set_cell(cell, scale_atoms=False)
    loaded.pbc = [True, True, False]
    loaded.center(axis=2)
    fixed = slab.constraints[0].get_indices().tolist()
    loaded.set_constraint(FixAtoms(indices=fixed))
    return loaded, fixed


def build_layer(cocat, slab, cell2d):
    """
    助触媒の層を作り、スラブに載せる高さに置く

    Parameters
    ----------
    cocat : str
        助触媒の名前（'None' は担持なし）
    slab : ase.Atoms
        スラブ
    cell2d : numpy.array
        光触媒の面内のセル（2 x 2）

    Returns
    -------
    layer : ase.Atoms or None
        層。担持なしのときは None
    info : dict
        層の情報
    contact : float or None
        最も近い原子対の距離 / 共有結合半径の和。担持なしのときは None
    """
    if cocat == "None":
        return None, {"type": "bare substrate"}, None
    if cocat in METALS:
        layer, info = build_metal_layer(cocat, cell2d)
    elif cocat in RUTILE:
        metal, formula = RUTILE[cocat]
        layer, info = build_rutile110_layer(
            metal, cell2d,
            os.path.join(COCATALYST_BULK_DIR, f"{formula}_mp.cif"),
            os.path.join(COCATALYST_BULK_DIR, f"{formula}_mp.json"))
    elif cocat in CR_COMPOSITES:
        return build_cr_composite(cocat, slab, cell2d)
    else:
        layer, info = build_grid_oxide_layer(cocat, cell2d)
    layer, contact = seat_layer_z(slab, layer)
    return layer, info, contact


def build_substrate(substrate, cocatalysts=COCATALYSTS, overwrite=False,
                    update=False, allow_unconverged=False):
    """
    1つの光触媒について、助触媒を載せた初期構造を作る

    structure/<光触媒>/loaded_initial/ に、<スラブ>_<助触媒>.traj / .cif（表示用）/
    .json（層の情報）と、一覧の manifest.csv を保存する

    Parameters
    ----------
    substrate : str
        光触媒の名前
    cocatalysts : list of str
        載せる助触媒（COCATALYSTS にある名前）
    overwrite : bool
        True なら manifest.csv があっても全部作り直す
    update : bool
        True なら cocatalysts の助触媒だけ作り直し、manifest.csv のその行を
        置き換える（ほかの構造と行は残す）
    allow_unconverged : bool
        True なら緩和が未収束（unconverged）のスラブも使う
    """
    unknown = [c for c in cocatalysts if c not in COCATALYSTS]
    if unknown:
        raise SystemExit(f"助触媒 {unknown} には対応していません"
                         f"（使える名前: {COCATALYSTS}）")
    conf = cfg.get(substrate)
    out_dir = step_dir(substrate, "loaded_initial")
    manifest_path = os.path.join(out_dir, "manifest.csv")
    if os.path.exists(manifest_path) and not (overwrite or update):
        print(f"[skip] {substrate}: {manifest_path} は作成済みです"
              f"（全部作り直すには settings.py の rebuild_loaded_slabs、"
              f"一部だけ作り直すには update_loaded_slabs を True にする）")
        return
    smanifest = os.path.join(step_dir(substrate, "slab_initial"),
                             "manifest.csv")
    if not os.path.isfile(smanifest):
        print(f"[skip] {substrate}: {smanifest} がありません"
              f"（先に 02_slab.py を実行する）")
        return
    os.makedirs(out_dir, exist_ok=True)
    vacuum = float(conf["slab"]["vacuum_total_ang"])
    rows = []
    for slab_name in [r["name"] for r in read_csv(smanifest)]:
        slab, slab_status = load_substrate(substrate, slab_name,
                                           allow_unconverged)
        if slab is None:
            continue
        cell2d = np.array(slab.cell)[:2, :2]
        print(f"\n{slab_name}: {slab.get_chemical_formula()} "
              f"({len(slab)} 原子), 面内 "
              f"{np.round(np.linalg.norm(cell2d, axis=1), 3).tolist()} A, "
              f"スラブの緩和の status {slab_status.get('status')}")
        for cocat in cocatalysts:
            layer, info, contact = build_layer(cocat, slab, cell2d)
            loaded, fixed = merge(slab, layer if layer is not None
                                  else Atoms(cell=slab.cell), vacuum)
            name = f"{slab_name}_{cocat}"
            write(os.path.join(out_dir, f"{name}.traj"), loaded)
            write(os.path.join(out_dir, f"{name}.cif"), loaded)
            n_slab = len(slab)
            z = loaded.positions[:, 2]
            strain = info.get("strain_pct")
            smax = max(abs(s) for s in strain) if strain else None
            warnings = []
            if smax is not None and smax > CONFIRM_STRAIN_PCT:
                warnings.append(f"in-plane strain {smax:.2f}% above "
                                f"{CONFIRM_STRAIN_PCT}%")
            write_json(sidecar_path(out_dir, name), {
                "name": name, "substrate": substrate, "slab": slab_name,
                "cocatalyst": cocat, "cocatalyst_type": cocatalyst_type(cocat),
                "slab_status_01b": slab_status.get("status"),
                "n_slab": n_slab, "n_layer": len(loaded) - n_slab,
                "layer_indices": list(range(n_slab, len(loaded))),
                "fixed_indices": fixed,
                "symbols": loaded.get_chemical_symbols(),
                "layer": info, "contact_ratio_min": contact,
                "layer_strain_max_pct": smax, "warnings": warnings,
                "vacuum_total_ang": vacuum,
                "cell_lengths_ang": [float(x) for x in loaded.cell.lengths()],
                "vacuum_below_above_ang": [float(z.min()),
                                           float(loaded.cell[2, 2] - z.max())],
            })
            note = (f"ひずみ a={strain[0]:+.2f}% b={strain[1]:+.2f}%"
                    if strain else
                    f"陽イオン {info.get('n_cation', '')} 個" if layer
                    else "")
            print(f"  {name}: +{len(loaded) - n_slab} 原子 "
                  f"({(loaded[n_slab:].get_chemical_formula() or '-')}) "
                  f"{note}"
                  + (f", 最も近い原子対は共有結合半径の和の {contact:.3f} 倍"
                     if contact else ""))
            for w in warnings:
                print(f"    [WARNING] {w}")
            rows.append({"name": name, "substrate": substrate,
                         "slab": slab_name, "cocatalyst": cocat,
                         "cocatalyst_type": cocatalyst_type(cocat),
                         "n_atoms": len(loaded),
                         "layer_formula":
                             loaded[n_slab:].get_chemical_formula(),
                         "strain_a_pct": strain[0] if strain else "",
                         "strain_b_pct": strain[1] if strain else "",
                         "layer_strain_max_pct": smax if smax is not None
                         else "",
                         "contact_ratio_min": contact if contact else ""})
    n_built = len(rows)
    if update and os.path.exists(manifest_path):
        new = {r["name"]: r for r in rows}
        old = read_csv(manifest_path)
        rows = [new.pop(r["name"], r) for r in old] + list(new.values())
    write_csv(manifest_path, rows, MANIFEST_FIELDS)
    print(f"\n{substrate}: {n_built} 個の構造と {manifest_path}"
          f"（{len(rows)} 行）を保存しました")
