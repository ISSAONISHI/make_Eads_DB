# -*- coding: utf-8 -*-
# 光触媒のスラブを UMA で緩和する

import os
import shutil

import numpy as np
from ase.io import read, write

from . import substrates as cfg
from .calculators import MAX_STEPS, UMA_FMAX, relax_with_route
from .paths import (read_csv, read_json, sidecar_path, step_dir, write_csv,
                    write_json)

VACUUM_MARGIN_WARN_ANG = 4.0    # z = 0 または z = L からこの距離より近い原子があれば警告 [Å]
DZ_WARN_ANG = 2.0               # 固定していない原子が z 方向にこれより大きく動いたら警告 [Å]
MANIFEST_FIELDS = ["name", "substrate", "n_atoms", "status", "relax_route",
                   "route_reason", "initial_fmax_eV_ang", "steps",
                   "energy_eV", "fmax_eV_ang", "max_dz_ang",
                   "min_vacuum_margin_ang", "warnings", "elapsed_s",
                   "failure"]


def check_layout(atoms, sidecar):
    """
    読み込んだスラブが、作成時の記録（元素の並び、固定した原子、周期境界）と一致するか確かめる

    Parameters
    ----------
    atoms : ase.Atoms
        スラブ
    sidecar : dict
        スラブの作成時の記録（slab_initial/<名前>.json）
    """
    if atoms.get_chemical_symbols() != sidecar["symbols"]:
        raise RuntimeError("原子の順序または元素が、スラブ作成時の記録と違います")
    fixed = sorted(atoms.constraints[0].get_indices().tolist()) \
        if atoms.constraints else []
    if fixed != sorted(sidecar["fixed_indices"]):
        raise RuntimeError("固定した原子の番号が、スラブ作成時の記録と違います")
    if list(atoms.pbc) != [True, True, False]:
        raise RuntimeError(f"pbc は (True, True, False) でなければなりません"
                           f"（実際は {atoms.pbc}）")


def relax_slab(substrate, name, calcs, force_threshold=UMA_FMAX,
               maximum_steps=MAX_STEPS, redo=False, retry_unconverged=False,
               retry_failed=False):
    """
    スラブを UMA で緩和する（structure/<光触媒>/slab/<名前>/）

    セルと固定する原子（下側の面）はスラブの作成時のまま。緩和の間は周期境界を
    (True, True, True) にし、final.traj には (True, True, False) に戻して保存する。
    計算済みのスラブは飛ばし、途中で止まったスラブは続きから計算する

    Parameters
    ----------
    substrate : str
        光触媒の名前（例: 'NaTaO3'）
    name : str
        スラブの名前（例: 'NaTaO3_f001'）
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

    Returns
    -------
    st : dict
        緩和の結果（status.json の内容）
    """
    in_dir = step_dir(substrate, "slab_initial")
    work = os.path.join(step_dir(substrate, "slab"), name)
    sidecar = read_json(sidecar_path(in_dir, name))
    atoms = read(os.path.join(in_dir, f"{name}.traj"))
    check_layout(atoms, sidecar)
    z_start = atoms.positions[:, 2].copy()
    free = np.ones(len(atoms), dtype=bool)
    free[sidecar["fixed_indices"]] = False
    atoms.pbc = True

    def report(final):
        # 緩和後の構造について、z 方向の最大の変位と、セルの境界までの最小の距離を調べる
        dz = np.abs(final.positions[:, 2] - z_start)[free]
        z = final.positions[:, 2]
        margin = float(min(z.min(), final.cell[2, 2] - z.max()))
        warnings = []
        if dz.max() > DZ_WARN_ANG:
            warnings.append(f"free atom moved {dz.max():.2f} A along z")
        if margin < VACUUM_MARGIN_WARN_ANG:
            warnings.append(f"atom within {margin:.2f} A of the cell "
                            f"boundary")
        return {"max_dz_ang": float(dz.max()),
                "min_vacuum_margin_ang": margin, "warnings": warnings}

    print(f"\n=== {name}（{len(atoms)} 原子）", flush=True)
    st = relax_with_route(
        atoms, work, calcs,
        {"name": name, "substrate": substrate, "n_atoms": len(atoms),
         "pbc_relax": [True, True, True]},
        fmax_uma=force_threshold, max_steps=maximum_steps, redo=redo,
        retry_unconverged=retry_unconverged,
        retry_failed=retry_failed, report=report)
    final_path = os.path.join(work, "final.traj")
    if st["status"] in ("converged", "unconverged") and \
            os.path.isfile(final_path):
        final = read(final_path)
        if list(final.pbc) != [True, True, False]:
            final.pbc = [True, True, False]   # 作成時のスラブと同じ周期境界に戻す
            write(final_path, final)
            write(os.path.join(work, "final.cif"), final)
    for w in st.get("warnings") or []:
        print(f"  [WARNING] {w}")
    print(f"  -> {st['status']} ({st.get('relax_route')}"
          + (f", {st['route_reason']}" if st.get("route_reason") else "")
          + f"): E={st.get('energy_eV')}, fmax={st.get('fmax_eV_ang')}, "
          f"steps={st.get('steps')}", flush=True)
    if st["status"] == "failed":
        print(f"  [FAILED] {st.get('failure')}", flush=True)
    return st


def rebuild_manifest(substrate, names):
    """
    スラブの緩和結果の一覧（structure/<光触媒>/slab/manifest.csv）を作り直す

    Parameters
    ----------
    substrate : str
        光触媒の名前
    names : list of str
        スラブの名前
    """
    out_dir = step_dir(substrate, "slab")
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


def relax_slabs(sub, calcs, force_threshold=UMA_FMAX, maximum_steps=MAX_STEPS,
                redo=False, retry_unconverged=False, retry_failed=False,
                clean_failed=False):
    """
    光触媒の作成済みのスラブ（slab_initial/manifest.csv にあるもの）をすべて緩和する

    スラブを1つ緩和するたびに、結果の一覧（slab/manifest.csv）を作り直す

    Parameters
    ----------
    sub : str
        光触媒の名前（例: 'NaTaO3'）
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
    clean_failed : bool
        True なら失敗・未収束のスラブのフォルダを消して最初から計算する
    """
    cfg.get(sub)
    mpath = os.path.join(step_dir(sub, "slab_initial"), "manifest.csv")
    if not os.path.isfile(mpath):
        print(f"[skip] {sub}: {mpath} がありません（スラブがまだ作られていません）")
        return
    names = [r["name"] for r in read_csv(mpath)]
    out_dir = step_dir(sub, "slab")
    os.makedirs(out_dir, exist_ok=True)
    if clean_failed:
        for name in names:
            st = os.path.join(out_dir, name, "status.json")
            if os.path.isfile(st) and read_json(st).get("status") in \
                    ("failed", "unconverged"):
                shutil.rmtree(os.path.join(out_dir, name))
                print(f"[clean] {name}: フォルダを削除しました")
    for name in names:
        relax_slab(sub, name, calcs, force_threshold=force_threshold,
                   maximum_steps=maximum_steps, redo=redo,
                   retry_unconverged=retry_unconverged,
                   retry_failed=retry_failed)
        rebuild_manifest(sub, names)
    print(f"\n一覧: {os.path.join(out_dir, 'manifest.csv')}")
