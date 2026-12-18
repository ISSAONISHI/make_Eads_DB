# -*- coding: utf-8 -*-
# 助触媒を載せたスラブ（担持なしを含む）の UMA による緩和

import os
import shutil

import numpy as np
from ase.constraints import FixAtoms
from ase.io import read, write

from . import layers
from . import substrates as cfg
from .adsorbates import BondWindowLeash, LayerRestraint, ZWindowTether
from .calculators import MAX_STEPS, UMA_FMAX, relax_with_route
from .paths import read_csv, read_json, sidecar_path, step_dir, write_csv

# 接合部の拘束: 層の原子と光触媒の原子の距離をこの窓 [Å] の中に保つ
JUNCTION_WINDOW_ANG = (2.0, 3.0)
JUNCTION_K = 20.0               # 接合部の拘束のばね定数 [eV/Å^2]
# 層の最も低い原子からこの高さ [Å] 以内の層の原子を、接触面の原子とする
CONTACT_PLANE_ANG = 1.0
# 光触媒の拘束: 固定していない光触媒の原子を、初期構造の高さの +- この幅 [Å] に保つ
SUBSTRATE_DZ_ANG = 1.0
SUBSTRATE_K = 20.0              # 光触媒の拘束のばね定数 [eV/Å^2]
VACUUM_MARGIN_WARN_ANG = 4.0    # z = 0 または z = L にこれより近い原子があれば警告
DZ_WARN_ANG = 2.0               # 固定していない原子が z 方向にこれ以上動いたら警告

MANIFEST_FIELDS = [
    "name", "substrate", "slab", "cocatalyst", "cocatalyst_type", "n_atoms",
    "status", "relax_route", "route_reason", "initial_fmax_eV_ang", "steps",
    "hessian_resets", "energy_eV", "fmax_eV_ang", "max_dz_ang",
    "max_substrate_dz_ang", "junction_leash_max_strain_ang",
    "substrate_tether_max_strain_ang", "min_vacuum_margin_ang", "warnings",
    "elapsed_s", "failure", "layer_restrained",
    "layer_restraint_max_strain_ang"]


def check_layout(atoms, sidecar):
    """初期構造の原子の順・固定原子・pbc が、作成時の記録（sidecar）と同じか確かめる"""
    if atoms.get_chemical_symbols() != sidecar["symbols"]:
        raise RuntimeError("原子の順または元素が、初期構造の記録（.json）と"
                           "違います")
    fixed = sorted(atoms.constraints[0].get_indices().tolist()) \
        if atoms.constraints else []
    if fixed != sorted(sidecar["fixed_indices"]):
        raise RuntimeError("FixAtoms の原子が、初期構造の記録（.json）と"
                           "違います")
    if list(atoms.pbc) != [True, True, False]:
        raise RuntimeError(f"pbc は (True, True, False) でなければ"
                           f"なりません（{atoms.pbc}）")


def junction_pairs(atoms, sidecar, window):
    """
    接合部の拘束をかける原子対を決める

    初期構造の接触面の層の原子（層の最も低い原子から CONTACT_PLANE_ANG 以内:
    金属の原子、酸化物の陽イオン、ルチル型の層の最下段の O）それぞれについて、
    最も近い光触媒の原子との対を1つ作る

    Parameters
    ----------
    atoms : ase.Atoms
        初期構造
    sidecar : dict
        初期構造の記録（.json）
    window : sequence of float
        距離の窓（下限, 上限）[Å]

    Returns
    -------
    pairs : list of tuple
        (層の原子の番号, 光触媒の原子の番号, 下限, 上限)
    """
    layer = sidecar.get("layer_indices") or []
    if not layer:
        return []
    n_sub = sidecar["n_slab"]
    z = atoms.positions[:, 2]
    z_low = z[layer].min()
    pairs = []
    for i in layer:
        if z[i] - z_low > CONTACT_PLANE_ANG:
            continue
        d = atoms.get_distances(i, list(range(n_sub)), mic=True)
        pairs.append((int(i), int(np.argmin(d)), float(window[0]),
                      float(window[1])))
    return pairs


def substrate_tether_entries(atoms, sidecar, dz):
    """
    光触媒の拘束をかける原子を決める（固定していない光触媒の原子すべて）

    Parameters
    ----------
    atoms : ase.Atoms
        初期構造
    sidecar : dict
        初期構造の記録（.json）
    dz : float
        z 方向に動ける幅（+-）[Å]

    Returns
    -------
    entries : list of tuple
        (原子の番号, 初期構造での z, -dz, +dz)
    """
    fixed = set(sidecar["fixed_indices"])
    z = atoms.positions[:, 2]
    return [(i, float(z[i]), -float(dz), float(dz))
            for i in range(sidecar["n_slab"]) if i not in fixed]


def relax_loaded(substrate, name, calcs, force_threshold=UMA_FMAX,
                 maximum_steps=MAX_STEPS, redo=False, retry_unconverged=False,
                 retry_failed=False, no_junction_leash=False,
                 junction_window=JUNCTION_WINDOW_ANG,
                 no_substrate_tether=False, substrate_dz=SUBSTRATE_DZ_ANG):
    """
    助触媒を載せたスラブ1つを緩和する（structure/<光触媒>/loaded/<名前>/）

    セルは初期構造のまま。緩和の間は pbc を (True, True, True) とし、保存する
    final.traj では (True, True, False) に戻す。光触媒の下2面は固定する。
    拘束（どれもばね。記録するエネルギーには拘束のエネルギーを含めない）:
    接合部の拘束（BondWindowLeash、junction_pairs の原子対）、
    光触媒の拘束（ZWindowTether、substrate_tether_entries の原子）、
    層の拘束（LayerRestraint。structure/<光触媒>/layer_restraint.json に
    挙げた表面だけ。層の構造を保つ）。
    使った拘束は status.json（junction_leash, substrate_tether, layer_restraint）に
    記録し、後の段階でも同じ拘束を使う

    Parameters
    ----------
    substrate : str
        光触媒の名前
    name : str
        構造の名前（<スラブ>_<助触媒>）
    calcs : eads.calculators.Calculators
        計算機
    force_threshold : float
        緩和を終える力のしきい値 [eV/Å]
    maximum_steps : int
        緩和の最大ステップ数
    redo : bool
        True なら以前の結果を無視して計算し直す
    retry_unconverged : bool
        True なら未収束の構造を続きから計算する
    retry_failed : bool
        True なら失敗した構造を計算し直す
    no_junction_leash : bool
        True なら接合部の拘束をかけない（検証用）
    junction_window : sequence of float
        接合部の拘束の距離の窓（下限, 上限）[Å]
    no_substrate_tether : bool
        True なら光触媒の拘束をかけない（検証用）
    substrate_dz : float
        光触媒の拘束の z 方向の幅（+-）[Å]

    Returns
    -------
    st : dict
        緩和の結果（status.json の中身）
    """
    in_dir = step_dir(substrate, "loaded_initial")
    work = os.path.join(step_dir(substrate, "loaded"), name)
    sidecar = read_json(sidecar_path(in_dir, name))
    atoms = read(os.path.join(in_dir, f"{name}.traj"))
    check_layout(atoms, sidecar)
    pairs = [] if no_junction_leash else \
        junction_pairs(atoms, sidecar, junction_window)
    leash = BondWindowLeash(pairs, JUNCTION_K) if pairs else None
    entries = [] if no_substrate_tether else \
        substrate_tether_entries(atoms, sidecar, substrate_dz)
    tether = ZWindowTether(entries, SUBSTRATE_K) if entries else None
    marker = layers.read_marker(substrate) or {}
    layer_spec = None
    if name in (marker.get("surfaces") or []):
        layer_spec = layers.restraint_spec(atoms, sidecar,
                                           **(marker.get("settings") or {}))
    layer_r = LayerRestraint.from_spec(layer_spec) if layer_spec else None
    fix = FixAtoms(indices=sorted(sidecar["fixed_indices"]))
    atoms.set_constraint([fix] + [c for c in (leash, tether, layer_r) if c])
    z_start = atoms.positions[:, 2].copy()
    free = np.ones(len(atoms), dtype=bool)
    free[sidecar["fixed_indices"]] = False
    n_sub = sidecar["n_slab"]
    atoms.pbc = True

    def report(final):
        dz_all = np.abs(final.positions[:, 2] - z_start)
        dz = dz_all[free]
        dz_sub = dz_all[:n_sub][free[:n_sub]]
        z = final.positions[:, 2]
        margin = float(min(z.min(), final.cell[2, 2] - z.max()))
        warnings = []
        if dz.max() > DZ_WARN_ANG:
            warnings.append(f"free atom moved {dz.max():.2f} A along z")
        if margin < VACUUM_MARGIN_WARN_ANG:
            warnings.append(f"atom within {margin:.2f} A of the cell "
                            f"boundary")
        return {"max_dz_ang": float(dz.max()),
                "max_substrate_dz_ang": (float(dz_sub.max()) if dz_sub.size
                                         else 0.0),
                "junction_leash_max_strain_ang": (leash.max_strain(final)
                                                  if leash else None),
                "substrate_tether_max_strain_ang": (tether.max_strain(final)
                                                    if tether else None),
                "layer_restraint_max_strain_ang": (layer_r.max_strain(final)
                                                   if layer_r else None),
                "min_vacuum_margin_ang": margin, "warnings": warnings}

    print(f"\n=== {name} ({len(atoms)} 原子, 接合部の拘束の原子対 "
          f"{len(pairs)}, 光触媒の拘束の原子 {len(entries)}"
          + (f", 層の拘束: 結合 {len(layer_spec['bond_pairs'])}, "
             f"O-O 対 {len(layer_spec['oo_pairs'])}, "
             f"順序を保つ部品 {len(layer_spec['groups'])}"
             if layer_spec else "") + ")", flush=True)
    st = relax_with_route(
        atoms, work, calcs,
        {"name": name, "substrate": substrate, "slab": sidecar["slab"],
         "cocatalyst": sidecar["cocatalyst"],
         "cocatalyst_type": sidecar.get("cocatalyst_type"),
         "n_atoms": len(atoms), "pbc_relax": [True, True, True],
         "junction_leash": {"pairs": pairs, "k": JUNCTION_K},
         "substrate_tether": {"entries": entries, "k": SUBSTRATE_K},
         "layer_restraint": layer_spec, "layer_restrained": bool(layer_spec)},
        fmax_uma=force_threshold, max_steps=maximum_steps, redo=redo,
        retry_unconverged=retry_unconverged,
        retry_failed=retry_failed, report=report)
    final_path = os.path.join(work, "final.traj")
    if st["status"] in ("converged", "unconverged") and \
            os.path.isfile(final_path):
        final = read(final_path)
        if list(final.pbc) != [True, True, False]:
            final.pbc = [True, True, False]   # 初期構造と同じ pbc に戻す
            write(final_path, final)
            write(os.path.join(work, "final.cif"), final)
    for w in st.get("warnings") or []:
        print(f"  [WARNING] {w}")
    print(f"  -> {st['status']} ({st.get('relax_route')}"
          + (f", {st['route_reason']}" if st.get("route_reason") else "")
          + f"): E={st.get('energy_eV')}, fmax={st.get('fmax_eV_ang')}, "
          f"steps={st.get('steps')}, {st.get('elapsed_s', 0):.0f} s",
          flush=True)
    if st["status"] == "failed":
        print(f"  [FAILED] {st.get('failure')}", flush=True)
    return st


def rebuild_manifest(substrate, names):
    """緩和の結果の一覧（structure/<光触媒>/loaded/manifest.csv）を作り直す"""
    out_dir = step_dir(substrate, "loaded")
    rows = []
    for name in names:
        path = os.path.join(out_dir, name, "status.json")
        if not os.path.isfile(path):
            continue
        s = read_json(path)
        row = {k: s.get(k) for k in MANIFEST_FIELDS}
        row["warnings"] = "; ".join(s.get("warnings") or [])
        rows.append(row)
    write_csv(os.path.join(out_dir, "manifest.csv"), rows, MANIFEST_FIELDS)


def relax_loaded_slabs(substrate, calcs, cocatalysts=None,
                       force_threshold=UMA_FMAX, maximum_steps=MAX_STEPS,
                       redo=False, retry_unconverged=False, retry_failed=False,
                       clean_failed=False, **relax_options):
    """
    1つの光触媒について、助触媒を載せたスラブをすべて緩和する

    構造を1つ緩和するたびに manifest.csv を作り直す

    Parameters
    ----------
    substrate : str
        光触媒の名前
    calcs : eads.calculators.Calculators
        計算機
    cocatalysts : list of str or None
        この助触媒だけ緩和する。None なら初期構造の一覧（loaded_initial/
        manifest.csv）にあるものすべて
    force_threshold : float
        緩和を終える力のしきい値 [eV/Å]
    maximum_steps : int
        緩和の最大ステップ数
    redo : bool
        True なら以前の結果を無視して計算し直す
    retry_unconverged : bool
        True なら未収束の構造を続きから計算する
    retry_failed : bool
        True なら失敗した構造を計算し直す
    clean_failed : bool
        True なら status が failed / unconverged の構造のフォルダを消して、
        最初から計算する
    **relax_options
        relax_loaded に渡すそのほかのキーワード引数（検証用の no_junction_leash,
        junction_window, no_substrate_tether, substrate_dz）
    """
    cfg.get(substrate)
    mpath = os.path.join(step_dir(substrate, "loaded_initial"), "manifest.csv")
    if not os.path.isfile(mpath):
        print(f"[skip] {substrate}: {mpath} がありません"
              f"（先に初期構造を作る）")
        return
    rows = read_csv(mpath)
    all_names = [r["name"] for r in rows]
    names = [r["name"] for r in rows if cocatalysts is None
             or r["cocatalyst"] in cocatalysts]
    out_dir = step_dir(substrate, "loaded")
    os.makedirs(out_dir, exist_ok=True)
    if clean_failed:
        for name in names:
            st = os.path.join(out_dir, name, "status.json")
            if os.path.isfile(st) and read_json(st).get("status") in \
                    ("failed", "unconverged"):
                shutil.rmtree(os.path.join(out_dir, name))
                print(f"[clean] {name}: 削除しました")
    for name in names:
        relax_loaded(substrate, name, calcs, force_threshold=force_threshold,
                     maximum_steps=maximum_steps, redo=redo,
                     retry_unconverged=retry_unconverged,
                     retry_failed=retry_failed, **relax_options)
        rebuild_manifest(substrate, all_names)
    print(f"\n一覧: {os.path.join(out_dir, 'manifest.csv')}")
