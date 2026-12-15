# -*- coding: utf-8 -*-
# NEB 法（nudged elastic band）の実行と、そのための構造の補助関数（ASE と numpy のみ。計算機は引数で受け取る）

import os
import time

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.geometry import find_mic
from ase.io import read, write
from ase.optimize import FIRE

try:
    from ase.mep import NEB
    from ase.mep.neb import idpp_interpolate, interpolate
except ImportError:                      # ASE 3.23 より前
    from ase.neb import NEB, idpp_interpolate, interpolate

from .paths import read_json, write_csv, write_json

BOND_SCALE = 1.2          # 結合の判定: 距離 < BOND_SCALE x 共有結合半径の和
ATTACHED_ANG = 3.0        # どの表面原子からもこれより遠い断片は、表面から離れたとみなす [Å]
# 閉殻の生成物の分子（H2O）は物理吸着しかしない: Pt(111) では UMA oc22 で
# 表面から 3.12 Å の高さになる
ATTACHED_MOLECULE_ANG = 4.0
R_OH = 0.97               # O-H の距離 [Å]
ANGLE_HOH_DEG = 104.5     # H-O-H の角度 [度]
R_OO_START = 1.25         # 吸着した O2 の開始構造の O-O の距離 [Å]

DEFAULT_IMAGES = 7        # 中間イメージの数
DEFAULT_K = 0.1           # ばね定数 [eV/Å^2]
DEFAULT_FMAX = 0.05       # NEB を終える力のしきい値 [eV/Å]
DEFAULT_FMAX_PRE = 0.2    # 第1段階（climbing image なし）を終える力のしきい値 [eV/Å]
DEFAULT_STEPS_PRE = 300   # 第1段階の最大ステップ数
DEFAULT_STEPS = 1000      # 第2段階（climbing image あり）の最大ステップ数
CHECKPOINT_EVERY = 10     # バンドを band.traj に保存する間隔（ステップ数）
PRINT_EVERY = 50          # 途中経過を表示する間隔（ステップ数）

PATH_FIELDS = ["image", "path_length_ang", "energy_eV", "rel_energy_eV",
               "pair_dist_ang", "fmax_eV_ang"]


# --------------------------------------------------------------------------
# 状態: 吸着種のどの原子どうしが結合しているか
# --------------------------------------------------------------------------

def _bond_limit(numbers, i, j):
    """原子 i と j が結合しているとみなす距離の上限を返す"""
    return BOND_SCALE * (covalent_radii[numbers[i]] + covalent_radii[numbers[j]])


def adsorbate_state(atoms, n_surface, attached=None):
    """
    吸着種の原子（番号 n_surface 以降）の結合を調べる

    Parameters
    ----------
    atoms : ase.Atoms
        表面 + 吸着種の構造
    n_surface : int
        表面の原子の数
    attached : float or None
        表面から離れたとみなす距離 [Å]。None なら ATTACHED_ANG

    Returns
    -------
    state : dict
        bonds: 互いに結合している吸着種の原子の組（吸着種の中での番号）の集合,
        surface_bonds: 表面の O または H と結合している吸着種の原子（["H121-O87 0.98 A", ...]。
        吸着エネルギーの計算で「反応した」と判定するのと同じ規則）,
        detached: どの表面原子からも attached より遠い断片の原子（吸着種の中での番号）
    """
    num = atoms.numbers
    sym = atoms.get_chemical_symbols()
    ads = list(range(n_surface, len(atoms)))
    surf = list(range(n_surface))
    bonds, surface_bonds = set(), []
    dmin = {}
    for a, i in enumerate(ads):
        d = atoms.get_distances(i, surf, mic=True)
        dmin[a] = float(d.min())
        for j in np.where(d < BOND_SCALE * (covalent_radii[num[i]]
                                            + covalent_radii[num[surf]]))[0]:
            if sym[j] in ("O", "H"):
                surface_bonds.append(f"{sym[i]}{i}-{sym[j]}{j} {d[j]:.2f} A")
        for b in range(a + 1, len(ads)):
            j = ads[b]
            if atoms.get_distance(i, j, mic=True) < _bond_limit(num, i, j):
                bonds.add((a, b))
    # 吸着種の原子を、結合でつながった断片に分ける
    parent = list(range(len(ads)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in bonds:
        parent[find(b)] = find(a)
    detached = []
    for root in {find(a) for a in range(len(ads))}:
        members = [a for a in range(len(ads)) if find(a) == root]
        if min(dmin[a] for a in members) > (attached or ATTACHED_ANG):
            detached += members
    return {"bonds": bonds, "surface_bonds": surface_bonds,
            "detached": sorted(detached)}


def check_state(atoms, n_surface, expected_bonds, attached=None):
    """
    吸着種の状態が期待どおりかどうかを調べる

    Parameters
    ----------
    atoms : ase.Atoms
        表面 + 吸着種の構造
    n_surface : int
        表面の原子の数
    expected_bonds : set
        結合しているはずの吸着種の原子の組（吸着種の中での番号）の集合
    attached : float or None
        表面から離れたとみなす距離 [Å]。None なら ATTACHED_ANG

    Returns
    -------
    reasons : str
        吸着種の原子が expected_bonds のとおりに結合し、表面の O / H と結合せず、
        表面から離れた断片も無ければ ''。そうでなければその理由
    """
    st = adsorbate_state(atoms, n_surface, attached)
    sym = atoms.get_chemical_symbols()
    expected = {tuple(sorted(p)) for p in expected_bonds}
    reasons = []

    def name(p):
        return "-".join(f"{sym[n_surface + k]}{n_surface + k}" for k in p)

    for p in sorted(st["bonds"] - expected):
        reasons.append(f"unexpected bond {name(p)}")
    for p in sorted(expected - st["bonds"]):
        reasons.append(f"bond {name(p)} missing")
    if st["surface_bonds"]:
        reasons.append("bonded to a surface O/H: "
                       + ", ".join(st["surface_bonds"]))
    if st["detached"]:
        reasons.append("left the surface: " + " ".join(
            f"{sym[n_surface + k]}{n_surface + k}" for k in st["detached"]))
    return "; ".join(reasons)


# --------------------------------------------------------------------------
# 原子の配置
# --------------------------------------------------------------------------

def min_ads_distance(i, j, numbers):
    """結合してはいけない吸着種の原子2つの、開始構造での最小距離を返す:
    max(1.5 Å, 1.3 x 共有結合半径の和)"""
    return max(1.5, 1.3 * (covalent_radii[numbers[i]]
                           + covalent_radii[numbers[j]]))


def lift_until_clear(atoms, moved, n_surface, d_surface, step=0.05,
                     max_lift=5.0):
    """
    原子 moved をまとめて z 方向に持ち上げる（atoms を直接書き換える）

    どの原子も、すべての表面原子から d_surface 以上、ほかの吸着種の原子から
    min_ads_distance 以上離れるまで持ち上げる

    Parameters
    ----------
    atoms : ase.Atoms
        表面 + 吸着種の構造
    moved : list of int
        持ち上げる原子の番号
    n_surface : int
        表面の原子の数
    d_surface : float
        表面原子との最小距離 [Å]
    step : float
        1回に持ち上げる高さ [Å]
    max_lift : float
        持ち上げる高さの上限 [Å]

    Returns
    -------
    lift : float
        持ち上げた高さ [Å]
    """
    num = atoms.numbers
    surf = list(range(n_surface))
    others = [k for k in range(n_surface, len(atoms)) if k not in moved]
    lift = 0.0
    while lift < max_lift:
        ok = True
        for i in moved:
            if atoms.get_distances(i, surf, mic=True).min() < d_surface:
                ok = False
                break
            for j in others:
                if atoms.get_distance(i, j, mic=True) < \
                        min_ads_distance(i, j, num):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            break
        atoms.positions[moved, 2] += step
        lift += step
    return lift


def lateral_distance(atoms, xy_a, xy_b):
    """x-y 面内の2点の距離（周期境界で最も近い像との距離）を返す"""
    v = np.array([[xy_b[0] - xy_a[0], xy_b[1] - xy_a[1], 0.0]])
    _, d = find_mic(v, atoms.cell, [True, True, False])
    return float(d[0])


def neighbour_sites(atoms, sites, xy0, d_low, d_high, n):
    """
    点 xy0 からの面内距離が d_low〜d_high のサイトを、近い順に n 個まで選ぶ

    すでに選んだサイトと種類が同じで距離の差が 0.1 Å 以内のサイト（対称な表面では xy0 の
    まわりの等価なサイト。同じ種類の別のサイトがたまたま同じ距離にある場合もまとめられる）と、
    すでに選んだサイトから 0.3 Å 以内にあるサイトは選ばない

    Parameters
    ----------
    atoms : ase.Atoms
        構造（セルを使う）
    sites : list of dict
        サイトの一覧
    xy0 : array-like
        基準の点の x, y 座標
    d_low, d_high : float
        面内距離の範囲 [Å]
    n : int
        選ぶサイトの数の上限

    Returns
    -------
    out : list of tuple
        [(距離, サイト), ...]
    """
    cand = sorted(((lateral_distance(atoms, xy0, s["xy"]), k)
                   for k, s in enumerate(sites)), key=lambda x: x[0])
    out = []
    for d, k in cand:
        if d < d_low or d > d_high:
            continue
        if any((s["type"] == sites[k]["type"] and abs(d - d2) < 0.1)
               or lateral_distance(atoms, sites[k]["xy"], s["xy"]) < 0.3
               for d2, s in out):
            continue
        out.append((d, sites[k]))
        if len(out) == n:
            break
    return out


def oh_h_position(atoms, o, clear=1.6):
    """
    O 原子 o に付けて OH にする H の位置を返す（O-H の距離は R_OH）

    吸着構造の *OH と同じ向き（+z から +x の側に 17 度傾ける）の H がほかのすべての原子から
    clear 以上離れていれば、その位置。そうでなければ、傾き 17, 45, 75, 100 度、方位角 30 度刻みの
    順に調べて最初に clear 以上離れる向き。どれも満たさなければ、ほかの原子から最も遠い向き

    Parameters
    ----------
    atoms : ase.Atoms
        構造
    o : int
        O 原子の番号
    clear : float
        H とほかの原子の最小距離 [Å]

    Returns
    -------
    position : numpy.array
        H の位置
    """
    others = [k for k in range(len(atoms)) if k != o]
    best, best_d = None, -1.0
    for tilt in np.deg2rad([17.2, 45.0, 75.0, 100.0]):
        for phi in np.deg2rad(np.arange(0.0, 360.0, 30.0)):
            d = np.array([np.sin(tilt) * np.cos(phi),
                          np.sin(tilt) * np.sin(phi), np.cos(tilt)])
            p = atoms.positions[o] + R_OH * d
            _, dist = find_mic(atoms.positions[others] - p, atoms.cell,
                               atoms.pbc)
            if dist.min() >= clear:
                return p
            if dist.min() > best_d:
                best, best_d = p, float(dist.min())
    return best


def water_h_position(atoms, o, h):
    """
    OH の O 原子 o に付けて H2O にする2つ目の H の位置を返す

    O-H の距離は R_OH、H-O-H の角度は ANGLE_HOH_DEG。その条件を満たす円錐上の向き
    （30 度刻み）のうち、ほかの原子から最も遠いものを選ぶ

    Parameters
    ----------
    atoms : ase.Atoms
        構造
    o : int
        OH の O 原子の番号
    h : int
        OH の H 原子の番号

    Returns
    -------
    position : numpy.array
        2つ目の H の位置
    """
    vec, _ = find_mic(np.array([atoms.positions[h] - atoms.positions[o]]),
                      atoms.cell, atoms.pbc)
    u = vec[0] / np.linalg.norm(vec[0])
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 \
        else np.array([0.0, 1.0, 0.0])
    w1 = np.cross(u, ref)
    w1 /= np.linalg.norm(w1)
    w2 = np.cross(u, w1)
    a = np.deg2rad(ANGLE_HOH_DEG)
    others = [k for k in range(len(atoms)) if k not in (o, h)]
    best, best_d = None, -1.0
    for phi in np.deg2rad(np.arange(0.0, 360.0, 30.0)):
        d = np.cos(a) * u + np.sin(a) * (np.cos(phi) * w1 + np.sin(phi) * w2)
        p = atoms.positions[o] + R_OH * d
        _, dist = find_mic(atoms.positions[others] - p, atoms.cell, atoms.pbc)
        if dist.min() > best_d:
            best, best_d = p, float(dist.min())
    return best


def o2_positions(atoms, a, b):
    """
    横向きに置く O2 の2つの O の位置を返す

    原子 a と b の中間（周期境界で最も近い像）を中心に、x-y 面内で a から b の向きに、
    O-O の距離 R_OO_START で置く。高さは a と b の高い方

    Parameters
    ----------
    atoms : ase.Atoms
        構造
    a, b : int
        2つの O 原子の番号

    Returns
    -------
    position_a, position_b : numpy.array
        2つの O の位置
    """
    vec, _ = find_mic(np.array([atoms.positions[b] - atoms.positions[a]]),
                      atoms.cell, atoms.pbc)
    v = vec[0]
    mid = atoms.positions[a] + 0.5 * v
    u = np.array([v[0], v[1], 0.0])
    u /= np.linalg.norm(u)
    mid[2] = max(atoms.positions[a, 2], atoms.positions[a, 2] + v[2])
    return mid - 0.5 * R_OO_START * u, mid + 0.5 * R_OO_START * u


def surface_displacement(a, b, n_surface, fixed):
    """構造 a と b の間で、固定していない表面原子が動いた距離の最大値 [Å] を返す"""
    disp, _ = find_mic(b.positions[:n_surface] - a.positions[:n_surface],
                       a.cell, a.pbc)
    free = np.ones(n_surface, dtype=bool)
    free[list(fixed)] = False
    return float(np.linalg.norm(disp, axis=1)[free].max())


def configuration_distance(a, b):
    """構造 a と b の間の、配置空間での直線距離 [Å]（全原子の変位の2乗和の平方根。周期境界を考慮）を返す"""
    disp, _ = find_mic(b.positions - a.positions, a.cell, a.pbc)
    return float(np.sqrt((disp ** 2).sum()))


# --------------------------------------------------------------------------
# NEB
# --------------------------------------------------------------------------

def _plain(atoms, energy=None, forces=None):
    """拘束を FixAtoms だけにした複写を返す（ほかの拘束は traj に書けない）。
    energy と forces を渡すと、その値を持たせる"""
    out = atoms.copy()
    out.calc = None
    out.set_constraint([c for c in atoms.constraints
                        if isinstance(c, FixAtoms)])
    if energy is not None:
        out.calc = SinglePointCalculator(out, energy=float(energy),
                                         forces=np.array(forces))
    return out


def _path_length(images):
    """始状態から各イメージまでの経路の長さ [Å] のリストを返す"""
    s = [0.0]
    for a, b in zip(images, images[1:]):
        d, _ = find_mic(b.positions - a.positions, a.cell, a.pbc)
        s.append(s[-1] + float(np.sqrt((d ** 2).sum())))
    return s


def _band_fmax(neb):
    """中間イメージにかかる NEB の力の最大値 [eV/Å] を返す"""
    f = neb.get_forces()
    return float(np.sqrt((f ** 2).sum(axis=1).max()))


def run_neb(initial, final, constrain, calc, work, *, pair=None,
            n_images=DEFAULT_IMAGES, k=DEFAULT_K, fmax=DEFAULT_FMAX,
            fmax_pre=DEFAULT_FMAX_PRE, steps_pre=DEFAULT_STEPS_PRE,
            steps=DEFAULT_STEPS, grad_context=None, redo=False, info=None):
    """
    緩和済みの2つの構造の間で NEB 法の計算を行い、エネルギー障壁を求める

    方法（ASE の ase.mep を使う）:
        NEB             Jonsson, Mills and Jacobsen, in Classical and Quantum Dynamics in
                        Condensed Phase Simulations (World Scientific, 1998), p. 385
        接線            improvedtangent: Henkelman and Jonsson, J. Chem. Phys. 113, 9978 (2000)
        climbing image  Henkelman, Uberuaga and Jonsson, J. Chem. Phys. 113, 9901 (2000)
        初期経路        IDPP: Smidstrup, Pedersen, Stokbro and Jonsson, J. Chem. Phys. 140,
                        214106 (2014)。周期境界で最も近い像を使う
        最適化          FIRE（ase.optimize.FIRE）でバンド全体を動かす
    イメージは 始状態 + 中間イメージ n_images 個 + 終状態。どのイメージにも同じ拘束を付ける
    （経路の途中で結合が生成・切断するので、吸着種の拘束は付けない）。中間イメージは1つの計算機を
    共有し、両端は最初に1回だけ計算する。
        第1段階: climbing image なしで、fmax_pre または steps_pre まで
        第2段階: climbing image あり（最もエネルギーの高いイメージが鞍点に登る）で、fmax または steps まで
    第2段階のあと、中間イメージの NEB の力の最大値が fmax 未満なら "converged"。
    障壁: Ea_forward = E(最も高いイメージ) - E(始状態), Ea_reverse = E(最も高いイメージ) - E(終状態),
    dE = E(終状態) - E(始状態)。最も高いイメージが端の状態なら "no_barrier"（経路上の2つの状態の
    間に鞍点が無い）。鞍点であることを振動解析では確かめていない。
    出力するエネルギーはモデルのエネルギー（拘束のエネルギーの項は含まない）。最適化の中では
    拘束の項を力とエネルギーの両方に含める（拘束が効いていない間は 0）。
    出力（work の中）: band.traj（10 ステップごとに保存するバンド。中断した計算はここから再開し、
    "unconverged" の計算は steps を増やして呼ぶと続きから計算する）, progress.json, neb.log（FIRE）,
    neb.traj（最後のバンド。エネルギーと力つき）, path.csv（イメージごとの経路の長さ、エネルギー、
    pair の距離、拘束を適用した力の最大値。NEB の射影をしていない力なので、小さくなるのは両端と
    鞍点だけ）, status.json

    Parameters
    ----------
    initial, final : ase.Atoms
        始状態と終状態の緩和済みの構造（原子の順番は同じ）
    constrain : function
        constrain(atoms) でイメージに拘束と周期境界条件を設定する関数
    calc : ase.calculators.calculator.Calculator
        計算機
    work : str
        計算のフォルダ
    pair : tuple of int or None
        経路に沿って距離を記録する2つの原子の番号（生成または切断する結合）
    n_images : int
        中間イメージの数
    k : float
        ばね定数 [eV/Å^2]
    fmax : float
        NEB を終える力のしきい値 [eV/Å]
    fmax_pre : float
        第1段階を終える力のしきい値 [eV/Å]
    steps_pre : int
        第1段階の最大ステップ数
    steps : int
        第2段階の最大ステップ数
    grad_context : function or None
        計算機を呼ぶ処理を包むコンテキストマネージャを返す関数（UMA では torch.no_grad）
    redo : bool
        True なら以前の結果を無視して計算し直す
    info : dict or None
        status.json に足す項目

    Returns
    -------
    status : dict
        結果（status.json の内容）
    """
    import contextlib
    grad_context = grad_context or contextlib.nullcontext
    os.makedirs(work, exist_ok=True)
    status_path = os.path.join(work, "status.json")
    band_path = os.path.join(work, "band.traj")
    prog_path = os.path.join(work, "progress.json")
    if os.path.isfile(status_path) and not redo:
        old = read_json(status_path)
        more = old.get("status") == "unconverged" and \
            steps > (old.get("steps_stage2") or 0)
        if old.get("status") in ("converged", "unconverged", "no_barrier") \
                and not more:
            return old
    if redo:
        for p in (band_path, prog_path):
            if os.path.isfile(p):
                os.remove(p)
    status = {**(info or {}), "status": "running", "failure": None,
              "settings": {"n_images": n_images, "k_eV_ang2": k,
                           "fmax": fmax, "fmax_pre": fmax_pre,
                           "steps_pre": steps_pre, "steps": steps,
                           "method": "improvedtangent",
                           "climbing_image": True, "initial_path": "idpp",
                           "optimizer": "FIRE"}}
    write_json(status_path, status)
    t0 = time.time()
    try:
        images = [initial.copy()] + [initial.copy() for _ in range(n_images)] \
            + [final.copy()]
        for im in images:
            im.calc = None
            # fairchem の計算機は続けて計算する構造の atoms.info を "!=" で比べるので、
            # 配列の値があると "truth value of an array is ambiguous" のエラーになる
            # （O2 の開始構造で起きた）。単純な値だけを残す
            im.info = {key: v for key, v in im.info.items()
                       if isinstance(v, (str, bool, int, float))}
            constrain(im)
        prog = read_json(prog_path) if os.path.isfile(prog_path) else {}
        saved = read(band_path, index=":") if os.path.isfile(band_path) \
            and prog else []
        if len(saved) == len(images):
            for im, s in zip(images, saved):
                im.set_positions(s.positions, apply_constraint=False)
        else:
            prog = {"stage": 1, "steps_1": 0, "steps_2": 0}
            interpolate(images, mic=True, apply_constraint=False)
            idpp_interpolate(NEB(images, method="improvedtangent"),
                             traj=None, log=None, mic=True, fmax=0.1,
                             steps=200)
            for im in images:
                im.calc = None

        with grad_context():
            for im in (images[0], images[-1]):
                im.calc = calc
                e = im.get_potential_energy(apply_constraint=False)
                f = im.get_forces(apply_constraint=False)
                im.calc = SinglePointCalculator(im, energy=float(e),
                                                forces=np.array(f))
        for im in images[1:-1]:
            im.calc = calc
        neb = NEB(images, k=k, climb=prog["stage"] == 2,
                  method="improvedtangent", allow_shared_calculator=True)

        def checkpoint():
            write(band_path, [_plain(im) for im in images])
            write_json(prog_path, prog)

        def stage(number, target, limit):
            key = f"steps_{number}"
            if prog[key] >= limit:
                return
            done = prog[key]
            with open(os.path.join(work, "neb.log"), "a") as log:
                log.write(f"# stage {number} (climb {neb.climb}), from step "
                          f"{done}\n")
                opt = FIRE(neb, logfile=log)

                def watch():
                    prog[key] = done + opt.nsteps
                    if opt.nsteps and opt.nsteps % CHECKPOINT_EVERY == 0:
                        checkpoint()
                    if opt.nsteps and opt.nsteps % PRINT_EVERY == 0:
                        print(f"    第{number}段階 ステップ {prog[key]}: "
                              f"E_max - E_IS = "
                              f"{neb.emax - neb.energies[0]:+.3f} eV, "
                              f"残差 {neb.get_residual():.3f} eV/A",
                              flush=True)

                opt.attach(watch, interval=1)
                with grad_context():
                    opt.run(fmax=target, steps=limit - done)
                prog[key] = done + opt.nsteps
            checkpoint()

        if prog["stage"] == 1:
            stage(1, fmax_pre, steps_pre)
            prog["stage"] = 2
            neb.climb = True
            checkpoint()
        stage(2, fmax, steps)

        # 全イメージを1つずつ計算し直す: 計算機を共有していると、NEB が持つ
        # イメージごとの結果が同じ配列を指していることがある
        energies, real_f, cons_f = [], [], []
        with grad_context():
            fmax_now = _band_fmax(neb)
            for im in images:
                energies.append(float(im.get_potential_energy(
                    apply_constraint=False)))
                real_f.append(np.array(im.get_forces(apply_constraint=False)))
                cons_f.append(np.array(im.get_forces()))
        band = [_plain(im, e, f) for im, e, f in zip(images, energies,
                                                     real_f)]
        write(os.path.join(work, "neb.traj"), band)
        s = _path_length(images)
        rows = []
        for i, im in enumerate(images):
            rows.append({
                "image": i, "path_length_ang": f"{s[i]:.4f}",
                "energy_eV": energies[i],
                "rel_energy_eV": energies[i] - energies[0],
                "pair_dist_ang": (f"{im.get_distance(*pair, mic=True):.4f}"
                                  if pair else ""),
                "fmax_eV_ang":
                    f"{np.sqrt((cons_f[i] ** 2).sum(axis=1).max()):.4f}"})
        write_csv(os.path.join(work, "path.csv"), rows, PATH_FIELDS)
        imax = int(np.argmax(energies))
        interior = 0 < imax < len(images) - 1
        status.update({
            "status": ("no_barrier" if not interior else
                       "converged" if fmax_now < fmax else "unconverged"),
            "Ea_forward_eV": energies[imax] - energies[0],
            "Ea_reverse_eV": energies[imax] - energies[-1],
            "dE_eV": energies[-1] - energies[0],
            "saddle_image": imax, "energies_eV": energies,
            "path_length_ang": s, "neb_fmax_eV_ang": fmax_now,
            "steps_stage1": prog["steps_1"], "steps_stage2": prog["steps_2"],
            "elapsed_s": float(time.time() - t0)})
        if pair:
            status.update({
                "pair_dist_initial_ang": float(images[0].get_distance(
                    *pair, mic=True)),
                "pair_dist_saddle_ang": float(images[imax].get_distance(
                    *pair, mic=True)),
                "pair_dist_final_ang": float(images[-1].get_distance(
                    *pair, mic=True))})
    except Exception as exc:
        import traceback
        text = traceback.format_exc()
        with open(os.path.join(work, "traceback.txt"), "w") as f:
            f.write(text)
        print(text, flush=True)
        status.update({"status": "failed",
                       "failure": f"{type(exc).__name__}: {exc}",
                       "elapsed_s": float(time.time() - t0)})
    write_json(status_path, status)
    return status
