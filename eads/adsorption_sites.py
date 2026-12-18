# -*- coding: utf-8 -*-
# 吸着サイトの列挙と、吸着種を置いた初期構造の作成（エネルギー計算はしない）

import itertools
import os
import shutil

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.data import atomic_numbers, covalent_radii
from ase.geometry import find_mic
from ase.io import read, write
from scipy.spatial import Delaunay

from . import substrates as cfg
from .adsorbates import (ADS_LEASH_K_EV_ANG2, ADSORBATE_ORDER, D_ADS_HIGH,
                         D_ADS_LOW, adsorption_leash_pairs, build_adsorbate)
from .paths import (STRUCTURE_DIR, is_oxide_surface, read_csv, read_json,
                    sidecar_path, step_dir, write_csv, write_json)
from .relax import fingerprint

HEIGHT_ANG = 0.9         # 最も高い原子からこの高さ [Å] 以内の自由な原子を表面原子とする
SEAT_DIST_ANG = 1.8      # 吸着種を置くときの、サイトの原子（金属サイトでは全表面原子）との最小距離 [Å]
RAISE_STEP_ANG = 0.05    # 金属サイトで吸着種を持ち上げる刻み [Å]
MAX_RAISE_ANG = 5.0      # 持ち上げる高さの上限 [Å]
DEFAULT_SYMPREC = 0.1    # 対称性の判定の許容値 [Å]
SITE_TYPES = ("top", "bridge", "hollow")
SITE_MODES = ("most_exposed", "all")
NON_METALS = {"O", "H"}
NN_RATIO = 1.3           # サイトの原子間距離 / 共有結合半径の和 がこれ以下なら "nn"
LONG_RATIO = 1.6         # これ以下なら "long"、超えるサイトは使わない

MANIFEST_FIELDS = [
    "name", "substrate", "surface", "slab", "cocatalyst", "adsorbate",
    "site", "site_type", "site_set", "site_atoms", "multiplicity",
    "leash_reachable", "max_site_r_ang", "min_ads_surface_dist_ang",
    "vacuum_above_ang",
]


def surface_atoms(atoms, free):
    """
    表面原子（最も高い原子から HEIGHT_ANG 以内にある自由な原子）の番号を返す

    Parameters
    ----------
    atoms : ase.Atoms
        表面の構造
    free : numpy.array
        固定していない原子を True とした配列

    Returns
    -------
    surface_atom_numbers : list
        表面原子の番号
    """
    z = atoms.positions[:, 2]
    return [int(i) for i in np.where(free & (z >= z.max() - HEIGHT_ANG))[0]]


def site_shape(site, symbols):
    """
    サイトの原子どうしが隣り合っているかを判定する

    サイトの原子の組ごとに 距離 / 共有結合半径の和 を求め、その最大値で分類する

    Parameters
    ----------
    site : dict
        サイト（enumerate_sites の結果の1つ）
    symbols : list
        表面の全原子の元素記号

    Returns
    -------
    shape : str
        'nn'（最大値が NN_RATIO 以下）、'long'（LONG_RATIO 以下）、'drop'（それより大きい。使わない）
    """
    worst = 0.0
    for a, b in itertools.combinations(range(len(site["atoms"])), 2):
        d = float(np.linalg.norm(site["pos"][a] - site["pos"][b]))
        r = covalent_radii[atomic_numbers[symbols[site["atoms"][a]]]] + \
            covalent_radii[atomic_numbers[symbols[site["atoms"][b]]]]
        worst = max(worst, d / r)
    if worst <= NN_RATIO:
        return "nn"
    return "long" if worst <= LONG_RATIO else "drop"


def is_metal(symbol):
    """O と H 以外の元素なら True を返す"""
    return symbol not in NON_METALS


def metal_surface_atoms(atoms, free, elements=None):
    """
    自由な金属原子のうち、その中で最も高い原子から HEIGHT_ANG 以内にあるものの番号を返す

    Parameters
    ----------
    atoms : ase.Atoms
        表面の構造
    free : numpy.array
        固定していない原子を True とした配列
    elements : set or None
        対象とする元素。None なら O と H 以外のすべて

    Returns
    -------
    metal_atom_numbers : list
        金属原子の番号（該当する原子が無ければ空）
    """
    metal = free & np.array([(s in elements) if elements else is_metal(s)
                             for s in atoms.get_chemical_symbols()])
    if not metal.any():
        return []
    z = atoms.positions[:, 2]
    z_top = z[metal].max()
    return [int(i) for i in np.where(metal & (z >= z_top - HEIGHT_ANG))[0]]


def acute(tri_xy):
    """
    三角形のすべての角が90度未満なら True を返す

    pymatgen と同じ判定（頂点から出る2辺の単位ベクトルの内積が 1e-5 未満なら鈍角または直角とみなす）

    Parameters
    ----------
    tri_xy : numpy.array
        三角形の3頂点の x, y 座標（3 x 2）
    """
    for c in range(3):
        v = [tri_xy[o] - tri_xy[c] for o in range(3) if o != c]
        v = [x / np.linalg.norm(x) for x in v]
        if np.dot(*v) < 1e-5:
            return False
    return True


def enumerate_sites(atoms, surf):
    """
    top / bridge / hollow のサイトをすべて列挙する

    pymatgen の AdsorbateSiteFinder（pymatgen 2024.11.13, pymatgen/analysis/adsorption.py;
    Montoya and Persson, npj Comput. Mater. 3, 14 (2017)）と同じ規則を ASE / scipy で実装したもの。
    top は各原子の位置、bridge は x-y 平面に投影した周期的な Delaunay 三角形分割の各辺の中点、
    hollow はすべての角が90度未満の三角形の重心

    Parameters
    ----------
    atoms : ase.Atoms
        表面の構造
    surf : list
        サイトを作る原子の番号

    Returns
    -------
    sites : list of dict
        サイトの一覧。各サイトは type（種類）、atoms（サイトの原子の番号）、
        pos（サイトの原子の位置。周期境界で折り返さない座標）、xy（サイトの x, y 座標）を持つ
    n_triangles : int
        セル1つ分の三角形の数
    """
    cell2d = np.array(atoms.cell)[:2, :2]
    base = atoms.positions[surf]
    # 三角形分割のときだけ、各原子に 1e-5 Å の決まったずれを加える（周期像にも同じずれ）。
    # 点がちょうど同一円周上に並ぶ場合（正方格子など）でも分割が1通りに決まり、
    # すべての周期像で同じ対角線が選ばれる
    jitter = np.random.default_rng(0).uniform(-1e-5, 1e-5, (len(surf), 2))
    pts, ids, imgs = [], [], []
    for a, b in itertools.product((-1, 0, 1), repeat=2):
        pts.append(base[:, :2] + jitter + a * cell2d[0] + b * cell2d[1])
        ids.extend(surf)
        imgs.extend([(a, b)] * len(surf))
    pts = np.vstack(pts)
    ids = np.array(ids)
    imgs = np.array(imgs)
    shifts = np.zeros((len(pts), 3))
    shifts[:, :2] = imgs @ cell2d
    tri = Delaunay(pts)

    def cart(k):
        return atoms.positions[ids[k]] + shifts[k]

    sites = [{"type": "top", "atoms": [i], "pos": [atoms.positions[i]],
              "xy": atoms.positions[i, :2].copy()} for i in surf]
    seen_edges = set()
    n_triangles = 0
    for simplex in tri.simplices:
        centroid = np.mean([cart(k)[:2] for k in simplex], axis=0)
        frac = np.linalg.solve(cell2d.T, centroid)
        if np.any(np.floor(frac + 1e-7) != 0):
            continue                      # 重心が元のセルにある三角形だけを使う
        n_triangles += 1
        if acute(np.array([cart(k)[:2] for k in simplex])):
            sites.append({"type": "hollow",
                          "atoms": [int(ids[k]) for k in simplex],
                          "pos": [cart(k) for k in simplex], "xy": centroid})
        for k1, k2 in itertools.combinations(simplex, 2):
            # 周期境界を考えた辺の区別: 2つの原子の番号と、相対的な格子の並進（整数）
            if ids[k1] > ids[k2]:
                k1, k2 = k2, k1
            rel = tuple(int(v) for v in imgs[k2] - imgs[k1])
            if ids[k1] == ids[k2]:
                rel = max(rel, tuple(-v for v in rel))
            key = (int(ids[k1]), int(ids[k2]), rel)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            sites.append({"type": "bridge",
                          "atoms": [int(ids[k1]), int(ids[k2])],
                          "pos": [cart(k1), cart(k2)],
                          "xy": (cart(k1)[:2] + cart(k2)[:2]) / 2.0})
    return sites, n_triangles


def inplane_symmetry_ops(atoms, symprec):
    """
    構造全体を自分自身に重ねる面内の対称操作を求める

    Parameters
    ----------
    atoms : ase.Atoms
        表面の構造
    symprec : float
        重なったとみなす距離の許容値 [Å]

    Returns
    -------
    ops : list of tuple
        対称操作 (R, t) の一覧。x-y の分率座標 f を f' = R f + t に移し（z は変えない）、
        すべての原子が同じ元素の原子に symprec 以内で重なるもの
    """
    cell2d = np.array(atoms.cell)[:2, :2]
    metric = cell2d @ cell2d.T
    frac = np.linalg.solve(cell2d.T, atoms.positions[:, :2].T).T
    z = atoms.positions[:, 2]
    num = atoms.numbers
    elems, counts = np.unique(num, return_counts=True)
    ref_elem = elems[np.argmin(counts)]
    ref = np.where(num == ref_elem)[0]
    tol_metric = 2.0 * symprec * np.sqrt(metric.diagonal().max())
    ops = []
    for entries in itertools.product((-1, 0, 1), repeat=4):
        R = np.array(entries, dtype=float).reshape(2, 2)
        if abs(abs(np.linalg.det(R)) - 1.0) > 1e-9:
            continue
        if np.abs(R.T @ metric @ R - metric).max() > tol_metric:
            continue
        for j in ref:
            t = frac[j] - R @ frac[ref[0]]
            mapped = frac @ R.T + t
            ok = True
            for e in elems:
                sel = np.where(num == e)[0]
                d = mapped[sel][:, None, :] - frac[sel][None, :, :]
                d -= np.round(d)
                dxy = np.linalg.norm(d @ cell2d, axis=2)
                dz = np.abs(z[sel][:, None] - z[sel][None, :])
                if not np.all(np.any((dxy < symprec) & (dz < symprec),
                                     axis=1)):
                    ok = False
                    break
            if ok:
                ops.append((R, t))
    return ops


def site_classes(sites, ops, cell2d, symprec):
    """
    対称操作で重なるサイトを1つの組にまとめる

    Parameters
    ----------
    sites : list of dict
        サイトの一覧（set と type を持つもの）
    ops : list of tuple
        inplane_symmetry_ops の結果
    cell2d : numpy.array
        面内の格子ベクトル（2 x 2）
    symprec : float
        重なったとみなす距離の許容値 [Å]

    Returns
    -------
    representatives : list
        各サイトが属する組の代表サイトの番号（組の中で最も小さい番号）
    """
    rep = list(range(len(sites)))

    def find(i):
        while rep[i] != i:
            rep[i] = rep[rep[i]]
            i = rep[i]
        return i

    fr = np.array([np.linalg.solve(cell2d.T, s["xy"]) for s in sites])
    zz = np.array([np.mean([p[2] for p in s["pos"]]) for s in sites])
    types = np.array([f"{s['set']}:{s['type']}" for s in sites])
    for R, t in ops:
        mapped = fr @ R.T + t
        for i in range(len(sites)):
            same = np.where(types == types[i])[0]
            d = mapped[i] - fr[same]
            d -= np.round(d)
            dxy = np.linalg.norm(d @ cell2d, axis=1)
            hit = same[(dxy < symprec) & (np.abs(zz[same] - zz[i]) < symprec)]
            for j in hit:
                a, b = find(i), find(int(j))
                if a != b:
                    rep[max(a, b)] = min(a, b)
    return [find(i) for i in range(len(sites))]


def anchor_height(site):
    """
    吸着種の結合原子（アンカー）を置く高さを求める

    サイトの x, y の位置で、サイトのどの原子からも d_t 以上離れる最も低い高さ
    z = max_k [ z_k + sqrt(d_t^2 - r_k^2) ] とする（r_k はサイトの原子 k までの面内距離）。
    d_t は、max r_k < SEAT_DIST_ANG なら SEAT_DIST_ANG、
    SEAT_DIST_ANG <= max r_k < D_ADS_HIGH なら (max r_k + D_ADS_HIGH) / 2、
    それ以外（拘束の距離の範囲に入れられない）なら max r_k + 0.1 Å

    Parameters
    ----------
    site : dict
        サイト

    Returns
    -------
    z : float
        アンカーの高さ [Å]
    r : list
        サイトの各原子までの面内距離 [Å]
    d_t : float
        アンカーとサイトの原子の距離の目標値 [Å]
    """
    xy = np.asarray(site["xy"])
    r = [float(np.linalg.norm(p[:2] - xy)) for p in site["pos"]]
    r_max = max(r)
    if r_max < SEAT_DIST_ANG:
        d_t = SEAT_DIST_ANG
    elif r_max < D_ADS_HIGH:
        d_t = (r_max + D_ADS_HIGH) / 2.0
    else:
        d_t = r_max + 0.1
    z = max(p[2] + np.sqrt(d_t ** 2 - rk ** 2)
            for p, rk in zip(site["pos"], r))
    return z, r, d_t


def min_dist(surface, frag):
    """表面の原子と frag の原子の最小距離 [Å] を返す（周期境界を考慮）"""
    pos = np.vstack([surface.positions, frag.positions])
    n = len(surface)
    _, d = find_mic((pos[n:, None, :] - pos[None, :n, :]).reshape(-1, 3),
                    surface.cell, surface.pbc)
    return float(d.min())


def probe_lift(surface, site):
    """
    アンカーの位置に置いた原子1個を、すべての表面原子から SEAT_DIST_ANG 以上離すのに必要な持ち上げ量を返す

    place と同じ刻み（RAISE_STEP_ANG）で持ち上げる

    Parameters
    ----------
    surface : ase.Atoms
        表面の構造
    site : dict
        サイト

    Returns
    -------
    lift : float
        持ち上げ量 [Å]
    """
    z, _, _ = anchor_height(site)
    probe = Atoms("X", positions=[[site["xy"][0], site["xy"][1], z]])
    lift = 0.0
    while min_dist(surface, probe) < SEAT_DIST_ANG and lift < MAX_RAISE_ANG:
        probe.translate([0.0, 0.0, RAISE_STEP_ANG])
        lift += RAISE_STEP_ANG
    return lift


def most_exposed_per_group(surface, sites, reps, symbols):
    """
    サイトを（サイトの組、種類、サイトの原子の元素）でまとめ、各まとまりから最も露出したサイトを選ぶ

    金属サイトは probe_lift の持ち上げ量が最も小さいもの（同じならサイトの原子の平均の高さが最も高いもの）、
    そのほかのサイトはサイトの原子の平均の高さが最も高いものを選ぶ

    Parameters
    ----------
    surface : ase.Atoms
        表面の構造
    sites : list of dict
        サイトの一覧
    reps : list
        対称性で区別されるサイト（代表サイト）の番号
    symbols : list
        表面の全原子の元素記号

    Returns
    -------
    chosen : dict
        {まとまりのキー: 選んだサイトの番号}
    groups : dict
        {まとまりのキー: 属するサイトの番号の一覧}
    """
    groups = {}
    for i in reps:
        s = sites[i]
        key = (s["set"], s["type"] + ("-long" if s["shape"] == "long"
                                      else ""),
               "-".join(sorted(symbols[k] for k in s["atoms"])))
        groups.setdefault(key, []).append(i)

    def exposure(i):
        s = sites[i]
        lift = probe_lift(surface, s) if s["set"] == "metal" else 0.0
        return (round(lift, 6), -float(np.mean([p[2] for p in s["pos"]])))

    return {k: min(v, key=exposure) for k, v in groups.items()}, groups


def place(surface, site, ads_name, fixed):
    """
    表面のサイトに吸着種を置いた構造を作る

    アンカーを anchor_height の高さに置く。金属サイトでは、吸着種のどの原子も表面原子から
    SEAT_DIST_ANG 以上離れるまで RAISE_STEP_ANG ずつ持ち上げる

    Parameters
    ----------
    surface : ase.Atoms
        表面の構造
    site : dict
        サイト
    ads_name : str
        吸着種の名前
    fixed : list
        固定する原子の番号

    Returns
    -------
    combined : ase.Atoms
        表面 + 吸着種の構造
    anchor : int
        アンカーの原子の番号
    r : list
        サイトの各原子までの面内距離 [Å]
    dmin : float
        吸着種と表面の最小距離 [Å]
    d_t : float
        アンカーとサイトの原子の距離の目標値 [Å]
    raised : float
        anchor_height の高さから持ち上げた量 [Å]
    """
    frag, anchor_local, magmoms = build_adsorbate(ads_name)
    xy = np.asarray(site["xy"])
    z, r, d_t = anchor_height(site)
    frag.translate(np.array([xy[0], xy[1], z])
                   - frag.positions[anchor_local])
    raised = 0.0
    if site["set"] == "metal":
        # 金属サイトは O / H より低い位置にあることがあるので、吸着種のすべての原子が
        # どの表面原子からも SEAT_DIST_ANG 以上離れるまで持ち上げる
        while min_dist(surface, frag) < SEAT_DIST_ANG \
                and raised < MAX_RAISE_ANG:
            frag.translate([0.0, 0.0, RAISE_STEP_ANG])
            raised += RAISE_STEP_ANG
    combined = surface.copy()
    combined.set_constraint()
    n_surface = len(surface)
    combined += frag
    combined.set_cell(surface.cell)
    combined.pbc = surface.pbc
    combined.set_constraint(FixAtoms(indices=sorted(fixed)))
    base_m = np.zeros(n_surface)
    combined.set_initial_magnetic_moments(np.concatenate([base_m, magmoms]))
    anchor = n_surface + anchor_local
    dmin = min(float(combined.get_distances(i, list(range(n_surface)),
                                            mic=True).min())
               for i in range(n_surface, len(combined)))
    return combined, anchor, r, dmin, d_t, raised


def surface_dir(substrate, name):
    """
    吸着種を置く表面の構造があるフォルダを返す

    loaded_md/<name>（助触媒の平衡化の結果）の status が converged で採用（adopt）されていればそのフォルダ、
    そうでなければ loaded/<name>（助触媒を載せた表面の緩和の結果）

    Parameters
    ----------
    substrate : str
        光触媒の名前
    name : str
        表面の名前
    """
    md = os.path.join(step_dir(substrate, "loaded_md"), name)
    st = os.path.join(md, "status.json")
    if os.path.isfile(st):
        s = read_json(st)
        if s.get("status") == "converged" and s.get("adopt", True):
            return md
    return os.path.join(step_dir(substrate, "loaded"), name)


def rel_source(path):
    """structure フォルダからの相対パス（区切りは /）を返す"""
    return os.path.relpath(path, STRUCTURE_DIR).replace(os.sep, "/")


def built_source(out):
    """
    作成済みの吸着構造が、どの表面の構造から作られたかを調べる

    Parameters
    ----------
    out : str
        表面ごとの出力フォルダ（ads_initial/<表面>）

    Returns
    -------
    surface_source : str or None
        元にした表面の構造の相対パス
    surface_fingerprint : str or None
        元にした表面の構造の指紋（原子位置のハッシュ）
    sidecar : str or None
        これらを読んだ JSON のパス。吸着構造が1つも無ければ3つとも None
    """
    for ads in ADSORBATE_ORDER:
        adir = os.path.join(out, ads)
        if os.path.isdir(adir):
            for fn in sorted(os.listdir(adir)):
                if fn.endswith(".json"):
                    p = os.path.join(adir, fn)
                    s = read_json(p)
                    return s.get("surface_source"), \
                        s.get("surface_fingerprint"), p
    return None, None, None


def source_changed(out, src_path, src_rel):
    """
    作成済みの吸着構造が、今の表面とは別の構造から作られていれば True を返す

    パスが違う場合と、パスは同じでも中身（原子位置のハッシュ）が違う場合

    Parameters
    ----------
    out : str
        表面ごとの出力フォルダ
    src_path : str
        今の表面の構造（final.traj）のパス
    src_rel : str
        そのパスの structure フォルダからの相対パス
    """
    old_rel, old_fp, sidecar = built_source(out)
    if old_rel != src_rel:
        return True
    if old_fp is not None:
        return old_fp != fingerprint(src_path)
    return os.path.getmtime(src_path) > os.path.getmtime(sidecar)


def check_layout(atoms, sidecar):
    """表面の構造の原子の並びと周期境界条件が、助触媒を載せたときの記録（sidecar）と合っているか確かめる"""
    if atoms.get_chemical_symbols() != sidecar["symbols"]:
        raise RuntimeError("原子の順序または元素が、助触媒を載せた構造の記録"
                           "（loaded_initial の JSON）と違います")
    if list(atoms.pbc) != [True, True, False]:
        raise RuntimeError(f"pbc は (True, True, False) でなければなりません"
                           f"（{atoms.pbc}）")


def build_surface(substrate, name, adsorbates=ADSORBATE_ORDER,
                  site_mode="most_exposed", site_types=SITE_TYPES,
                  symprec=DEFAULT_SYMPREC, changed_only=False,
                  overwrite=False, add_sites=False):
    """
    1つの表面について、サイトを列挙し、吸着種を置いた初期構造を保存する

    出力は structure/<光触媒>/ads_initial/<表面>/ の sites.json と <吸着種>/<サイト>.traj / .cif / .json。
    サイトは、表面原子から作る組（surface）のほかに、表面原子に金属が無い（O と H だけの）ときは
    最も高い自由な金属原子から HEIGHT_ANG 以内の金属原子から作る組（metal。名前は metal_top001 など）も作る。
    sidecar に layer.site_elements = [M] がある表面（旧モデルの Cr 修飾金属。今の Cr 修飾金属は殻で覆うので無い）では、
    M の原子から作る metal の組だけにする。
    サイトの名前は site_mode によらず全サイトの一覧から付けるので、site_mode を変えても同じサイトは同じ名前になる。
    拘束（leash）は サイトの原子とアンカーの組ごとに D_ADS_LOW〜D_ADS_HIGH の範囲で、
    開始時にこの範囲に入れられないサイトは leash_reachable = False とする

    Parameters
    ----------
    substrate : str
        光触媒の名前
    name : str
        表面の名前
    adsorbates : list
        吸着種
    site_mode : str
        'most_exposed' なら（サイトの組、種類、元素）ごとに最も露出したサイトだけ、
        'all' なら対称性で区別されるすべてのサイトに吸着種を置く
    site_types : list
        使うサイトの種類（'top', 'bridge', 'hollow'）
    symprec : float
        対称性の判定の許容値 [Å]
    changed_only : bool
        True なら、作成済みの表面は、元にした構造または site_mode が変わったときだけ作り直す
    overwrite : bool
        True なら作成済みの表面を作り直す
    add_sites : bool
        True なら作成済みのフォルダを残し、adsorbates のうちまだ無い構造だけを足す

    Returns
    -------
    n_written : int
        保存した構造の数
    """
    most_exposed_only = site_mode == "most_exposed"
    out = os.path.join(step_dir(substrate, "ads_initial"), name)
    add = add_sites and os.path.isdir(out)
    src_dir = surface_dir(substrate, name)
    src = os.path.join(src_dir, "final.traj")
    source_rel = rel_source(src)
    if add:
        if source_changed(out, src, source_rel):
            print(f"[skip] {name}: add_sites が True ですが、表面の構造が "
                  f"{source_rel} に変わっています（先に changed_only = True "
                  f"で作り直してください）")
            return 0
    elif os.path.isdir(out):
        sj = os.path.join(out, "sites.json")
        old_mode = read_json(sj).get("site_mode", "all") \
            if os.path.isfile(sj) else None
        new_mode = "most_exposed" if most_exposed_only else "all"
        if changed_only and old_mode != new_mode:
            print(f"[mode] {name}: 作成時の site_mode は {old_mode}、今は "
                  f"{new_mode} なので作り直します")
        elif changed_only:
            if not source_changed(out, src, source_rel):
                return 0
            print(f"[changed] {name}: 表面の構造が {source_rel} に"
                  f"変わりました")
        elif not overwrite:
            print(f"[skip] {name}: {out} は作成済みです（作り直すには "
                  f"overwrite = True）")
            return 0
        shutil.rmtree(out)
    sidecar = read_json(sidecar_path(step_dir(substrate, "loaded_initial"),
                                     name))
    surface = read(src)
    check_layout(surface, sidecar)
    surface_fp = fingerprint(src)
    if is_oxide_surface(sidecar, surface.get_chemical_symbols()) and \
            src_dir != os.path.join(step_dir(substrate, "loaded_md"), name):
        print(f"  [WARNING] {name}: 酸化物の表面ですが、採用された平衡化"
              f"（loaded_md）の結果がありません。{source_rel} を使います")
    fixed = sorted(sidecar["fixed_indices"])
    free = np.ones(len(surface), dtype=bool)
    free[fixed] = False
    cell2d = np.array(surface.cell)[:2, :2]

    symbols = surface.get_chemical_symbols()
    surf = surface_atoms(surface, free)
    site_sets = [("surface", surf)]
    site_elements = (sidecar.get("layer") or {}).get("site_elements")
    if site_elements:
        # 旧モデルの Cr 修飾金属: M の原子だけからサイトを作る（layer.site_elements）
        site_sets = [("metal", metal_surface_atoms(surface, free,
                                                   set(site_elements)))]
    elif not any(is_metal(symbols[i]) for i in surf):
        metal = metal_surface_atoms(surface, free)
        if metal:
            site_sets.append(("metal", metal))
    sites, set_info, warnings = [], {}, []
    for set_name, atoms_set in site_sets:
        ss, n_tri = enumerate_sites(surface, atoms_set)
        for s in ss:
            s["set"] = set_name
        n_t = sum(s["type"] == "top" for s in ss)
        n_b = sum(s["type"] == "bridge" for s in ss)
        n_h = sum(s["type"] == "hollow" for s in ss)
        if n_t - n_b + n_tri != 0:   # トーラスのオイラー標数
            warnings.append(f"{set_name} sites: triangulation not closed: "
                            f"vertices {n_t} - edges {n_b} + triangles "
                            f"{n_tri} != 0")
        kept = []
        for s in ss:
            s["shape"] = site_shape(s, symbols)
            if s["shape"] != "drop":
                kept.append(s)
        set_info[set_name] = {"atoms": atoms_set, "n_triangles": n_tri,
                              "counts_all": {"top": n_t, "bridge": n_b,
                                             "hollow": n_h},
                              "n_dropped_long": len(ss) - len(kept)}
        sites.extend(kept)
    ops = inplane_symmetry_ops(surface, symprec)
    rep = site_classes(sites, ops, cell2d, symprec)
    mult = {i: rep.count(i) for i in set(rep)}

    labels = {}
    counters = {(n, t): 0 for n, _ in site_sets for t in SITE_TYPES}
    for i, s in enumerate(sites):
        if rep[i] == i:
            key = (s["set"], s["type"])
            counters[key] += 1
            prefix = "" if s["set"] == "surface" else f"{s['set']}_"
            labels[i] = f"{prefix}{s['type']}{counters[key]:03d}"
    for n, info in set_info.items():
        info["counts_unique"] = {t: counters[(n, t)] for t in SITE_TYPES}
        info["symbols"] = [symbols[i] for i in info["atoms"]]
    os.makedirs(out, exist_ok=add)
    if not add:
        write_json(os.path.join(out, "sites.json"), {
            "surface": name, "site_sets": set_info,
            "site_mode": ("most_exposed" if most_exposed_only
                          else "all"),
            "n_symmetry_ops": len(ops), "symprec_ang": symprec,
            "warnings": warnings,
            "sites": [{"type": s["type"], "set": s["set"],
                       "atoms": s["atoms"],
                       "xy": [float(v) for v in s["xy"]],
                       "representative": int(rep[i]),
                       "label": labels.get(rep[i])}
                      for i, s in enumerate(sites)]})
    print(f"\n=== {name}: 対称操作 {len(ops)} 個")
    for n, info in set_info.items():
        ca, cu = info["counts_all"], info["counts_unique"]
        print(f"  {n} のサイト: 原子 {len(info['atoms'])} 個 "
              f"({''.join(sorted(set(info['symbols'])))}); サイトの数 "
              f"全部/対称性で区別: "
              f"top {ca['top']}/{cu['top']}, bridge {ca['bridge']}/"
              f"{cu['bridge']}, hollow {ca['hollow']}/{cu['hollow']} "
              f"（hollow を作らない鈍角・直角の三角形 "
              f"{info['n_triangles'] - ca['hollow']} 個、サイトの原子が"
              f"隣り合っていないため除いたサイト {info['n_dropped_long']} 個）")
    for w in warnings:
        print(f"  [WARNING] {w}")

    reps = [i for i in range(len(sites)) if rep[i] == i]
    group_of = {}
    if most_exposed_only and not add:
        chosen, groups = most_exposed_per_group(surface, sites, reps, symbols)
        for key, members in groups.items():
            for i in members:
                group_of[i] = ("/".join(key), len(members))
        keep = set(chosen.values())
        print(f"  {len(reps)} 個のサイトを {len(groups)} 個のまとまり"
              f"（組/種類/元素）に分け、それぞれ最も露出したサイトを残します:")
        for key in sorted(groups):
            print(f"    {'/'.join(key):28s} {len(groups[key]):3d} サイト -> "
                  f"{labels[chosen[key]]}")
        sites_json = read_json(os.path.join(out, "sites.json"))
        sites_json["groups"] = {"/".join(k): {
            "members": [labels[i] for i in v],
            "chosen": labels[chosen[k]]} for k, v in groups.items()}
        write_json(os.path.join(out, "sites.json"), sites_json)
    else:
        keep = set(reps)

    n_written = n_unreach = 0
    for i, s in enumerate(sites):
        if i not in keep or s["type"] not in site_types:
            continue
        for ads in adsorbates:
            if add and os.path.isfile(os.path.join(out, ads,
                                                   labels[i] + ".json")):
                continue
            combined, anchor, r, dmin, d_t, raised = place(surface, s, ads,
                                                           fixed)
            if s["set"] == "metal":
                # 持ち上げた後の開始位置で、拘束の距離の範囲に入っている必要がある
                reachable = max(float(combined.get_distance(anchor, k,
                                                            mic=True))
                                for k in s["atoms"]) <= D_ADS_HIGH
            else:
                reachable = max(r) < D_ADS_HIGH
            label = labels[i]
            n_surface = len(surface)
            pairs = adsorption_leash_pairs(ads, s["atoms"], anchor, n_surface)
            work = os.path.join(out, ads)
            os.makedirs(work, exist_ok=True)
            base = os.path.join(work, label)
            write(base + ".traj", combined)
            write(base + ".cif", combined)
            vac_above = float(combined.cell[2, 2]
                              - combined.positions[:, 2].max())
            write_json(base + ".json", {
                "name": f"{name}/{ads}/{label}", "substrate": substrate,
                "surface": name, "slab": sidecar["slab"],
                "cocatalyst": sidecar["cocatalyst"],
                "cocatalyst_type": sidecar.get("cocatalyst_type"),
                "adsorbate": ads, "site": label, "site_type": s["type"],
                "site_set": s["set"],
                "site_atoms": s["atoms"],
                "site_symbols": [symbols[k] for k in s["atoms"]],
                "site_xy": [float(v) for v in s["xy"]],
                "site_inplane_r_ang": r, "multiplicity": mult[i],
                "leash_reachable": bool(reachable),
                "anchor_index": int(anchor), "n_surface": n_surface,
                "leash_pairs": [list(p) for p in pairs],
                "leash_k": ADS_LEASH_K_EV_ANG2,
                "d_ads_window_ang": [D_ADS_LOW, D_ADS_HIGH],
                "initial_anchor_site_dist_ang": d_t,
                "raised_for_clash_ang": raised,
                "site_group": group_of.get(i, (None, 1))[0],
                "group_size": group_of.get(i, (None, 1))[1],
                "fixed_indices": fixed,
                "symbols": combined.get_chemical_symbols(),
                "initial_magmoms": [float(m) for m in
                                    combined.get_initial_magnetic_moments()],
                "min_ads_surface_dist_ang": dmin,
                "vacuum_above_ang": vac_above,
                "surface_source": source_rel,
                "surface_fingerprint": surface_fp})
            n_written += 1
            n_unreach += not reachable
    print(f"  {n_written} 個の構造を保存しました（うち {n_unreach} 個は"
          f"拘束の距離の範囲に入れられません）")
    return n_written


def rebuild_manifest(substrate):
    """
    吸着構造の一覧（structure/<光触媒>/ads_initial/manifest.csv）を、保存済みの構造から作り直す

    Parameters
    ----------
    substrate : str
        光触媒の名前

    Returns
    -------
    path : str
        manifest.csv のパス
    rows : list of dict
        一覧の各行
    """
    out_dir = step_dir(substrate, "ads_initial")
    rows = []
    for surface in sorted(os.listdir(out_dir)):
        sdir = os.path.join(out_dir, surface)
        if not os.path.isfile(os.path.join(sdir, "sites.json")):
            continue
        for ads in ADSORBATE_ORDER:
            adir = os.path.join(sdir, ads)
            if not os.path.isdir(adir):
                continue
            for fn in sorted(os.listdir(adir)):
                if not fn.endswith(".json"):
                    continue
                s = read_json(os.path.join(adir, fn))
                rows.append({
                    "name": s["name"], "substrate": substrate,
                    "surface": s["surface"], "slab": s["slab"],
                    "cocatalyst": s["cocatalyst"],
                    "adsorbate": s["adsorbate"], "site": s["site"],
                    "site_type": s["site_type"],
                    "site_set": s.get("site_set", "surface"),
                    "site_atoms": " ".join(f"{e}@{i}" for e, i in
                                           zip(s["site_symbols"],
                                               s["site_atoms"])),
                    "multiplicity": s["multiplicity"],
                    "leash_reachable": s["leash_reachable"],
                    "max_site_r_ang": f"{max(s['site_inplane_r_ang']):.3f}",
                    "min_ads_surface_dist_ang":
                        f"{s['min_ads_surface_dist_ang']:.3f}",
                    "vacuum_above_ang": f"{s['vacuum_above_ang']:.3f}"})
    path = os.path.join(out_dir, "manifest.csv")
    write_csv(path, rows, MANIFEST_FIELDS)
    return path, rows


def build_adsorption_structures(substrate, adsorbates=ADSORBATE_ORDER,
                                surfaces=None, site_mode="most_exposed",
                                site_types=SITE_TYPES,
                                symprec=DEFAULT_SYMPREC,
                                allow_unconverged=False, changed_only=False,
                                overwrite=False, add_sites=False):
    """
    1つの光触媒のすべての表面について、吸着種を置いた初期構造を作り、一覧（manifest.csv）を作り直す

    対象は、助触媒を載せた表面の一覧（structure/<光触媒>/loaded/manifest.csv）にある表面のうち、
    緩和の status が converged のもの

    Parameters
    ----------
    substrate : str
        光触媒の名前
    adsorbates : list
        吸着種
    surfaces : list or None
        計算する表面の名前の一覧。None なら全部
    site_mode : str
        'most_exposed' なら（サイトの組、種類、元素）ごとに最も露出したサイトだけ、
        'all' なら対称性で区別されるすべてのサイトに吸着種を置く
    site_types : list
        使うサイトの種類（'top', 'bridge', 'hollow'）
    symprec : float
        対称性の判定の許容値 [Å]
    allow_unconverged : bool
        True なら、緩和の status が unconverged の表面も対象にする
    changed_only : bool
        True なら、作成済みの表面は、元にした構造または site_mode が変わったときだけ作り直す
    overwrite : bool
        True なら作成済みの表面を作り直す
    add_sites : bool
        True なら作成済みのフォルダを残し、adsorbates のうちまだ無い構造だけを足す
    """
    if site_mode not in SITE_MODES:
        raise SystemExit(f"site_mode {site_mode!r} には対応していません"
                         f"（'most_exposed' または 'all'）")
    print(f"サイトの選び方: "
          f"{'まとまりごとに最も露出したサイト' if site_mode == 'most_exposed' else 'すべてのサイト'}")
    sub = substrate
    cfg.get(sub)
    mpath = os.path.join(step_dir(sub, "loaded"), "manifest.csv")
    if not os.path.isfile(mpath):
        print(f"[skip] {sub}: {mpath} がありません"
              f"（先に 03_cocatalyst.py を実行してください）")
        return
    manifest_02b = read_csv(mpath)
    ok = {"converged"} | ({"unconverged"} if allow_unconverged
                          else set())
    os.makedirs(step_dir(sub, "ads_initial"), exist_ok=True)
    for r in manifest_02b:
        name = r["name"]
        if surfaces and name not in surfaces:
            continue
        if r["status"] not in ok:
            print(f"[skip] {name}: 助触媒を載せた表面の緩和の status は "
                  f"{r['status']} です")
            continue
        build_surface(sub, name, adsorbates=adsorbates, site_mode=site_mode,
                      site_types=site_types, symprec=symprec,
                      changed_only=changed_only, overwrite=overwrite,
                      add_sites=add_sites)
    path, rows = rebuild_manifest(sub)
    n_surf = len({r["surface"] for r in rows})
    print(f"\n{sub}: {n_surf} 個の表面に {len(rows)} 個の吸着構造 -> {path}")
    per_ads = {}
    for r in rows:
        per_ads[r["adsorbate"]] = per_ads.get(r["adsorbate"], 0) + 1
    print("  吸着種ごとの数: " + ", ".join(f"{a} {per_ads.get(a, 0)}"
                                           for a in ADSORBATE_ORDER))
