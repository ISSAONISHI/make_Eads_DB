# -*- coding: utf-8 -*-
# バルク構造の取得と緩和

import importlib.util
import os
import subprocess

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.units import GPa

from . import substrates as cfg
from .calculators import MACE_ENV, MAX_STEPS, UMA_FMAX, relax_with_route
from .materials_project import fetch_selected
from . import paths
from .paths import (BASE_DIR, COCATALYST_BULK_DIR, read_csv, read_json,
                    step_dir, write_csv, write_json)

ANGLE_TOL_DEG = 0.5
NEAR_ANGLE_TOL_DEG = 1.5    # bulk_cell "near_orthogonal" のとき
ORTHO_MASK = [True, True, True, False, False, False]
RUTILE_SPACEGROUP = 136
# 実験の格子定数（出典と注意は CSV の source, note の列）
LATTICE_REFERENCE_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "bulk_lattice_reference.csv")
LITERATURE_FIELDS = ["substrate", "task", "status", "a_ang", "b_ang", "c_ang",
                     "a_ref_ang", "b_ref_ang", "c_ref_ang", "da_pct",
                     "db_pct", "dc_pct", "mean_abs_dlength_pct",
                     "volume_per_fu_A3", "volume_per_fu_ref_A3",
                     "dvolume_pct", "reference_temperature",
                     "reference_source", "reference_note"]
COMPARE_FIELDS = ["substrate", "task", "status", "relax_route",
                  "route_reason", "mp_id", "a_mp", "b_mp", "c_mp", "a", "b",
                  "c", "volume_change_vs_mp_pct", "energy_per_fu_eV"]


def fetch_from_materials_project(formula, cif_path, meta_path,
                                 spacegroup_number):
    """
    Materials Project から構造を取得して保存する

    mp-api が入っていない環境（uma_env）では、mace_env で取得を実行する。
    API キーは環境変数 MP_API_KEY から読む

    Parameters
    ----------
    formula : str
        組成式
    cif_path : str
        構造の保存先（CIF）
    meta_path : str
        候補の一覧と選んだ構造の情報の保存先（JSON）
    spacegroup_number : int or None
        空間群番号。None なら energy above hull が最も低い構造
    """
    print(f"\n=== {formula}", flush=True)
    if importlib.util.find_spec("mp_api") is not None:
        fetch_selected(formula, None, cif_path, meta_path,
                       spacegroup_number=spacegroup_number)
        return
    if not os.environ.get("MP_API_KEY"):
        raise SystemExit(f"{cif_path} を Materials Project から取得するには、"
                         f"先に環境変数 MP_API_KEY を設定してください")
    conda = os.environ.get("CONDA_EXE") or "conda"
    command = [conda, "run", "-n", MACE_ENV, "--no-capture-output", "python",
               "-m", "eads.materials_project", formula, cif_path, meta_path,
               str(spacegroup_number)]
    if subprocess.run(command, cwd=BASE_DIR).returncode:
        raise SystemExit(f"{formula} の取得に失敗しました")


def fetch_photocatalyst_bulk(name, refetch=False):
    """
    光触媒のバルク構造を取得する（structure/<光触媒>/bulk/<光触媒>_mp.cif）

    Parameters
    ----------
    name : str
        光触媒の名前
    refetch : bool
        True なら取得済みでも取り直す。False でも、保存済みの構造の空間群が
        設定（mp_spacegroup）と違うときは取り直す
    """
    conf = cfg.get_any(name)
    d = step_dir(name, "bulk")
    cif = os.path.join(d, f"{name}_mp.cif")
    meta = os.path.join(d, f"{name}_mp.json")
    if os.path.isfile(cif) and not refetch:
        want = conf["mp_spacegroup"]
        have = read_json(meta).get("spacegroup_number") \
            if os.path.isfile(meta) else None
        if want is None or have == want:
            print(f"[skip] {name}: {cif} は取得済みです")
            return
        print(f"[refetch] {name}: 保存済みの構造の空間群は {have}、設定は "
              f"{want} です")
    fetch_from_materials_project(conf["formula"], cif, meta,
                                 conf["mp_spacegroup"])


def fetch_cocatalyst_bulk(formula, refetch=False):
    """
    助触媒の層に使うルチル型酸化物のバルク構造を取得する
    （structure/cocatalyst_bulk/<組成式>_mp.cif。全光触媒で共通）

    Parameters
    ----------
    formula : str
        組成式（'IrO2' または 'RuO2'）
    refetch : bool
        True なら取得済みでも取り直す
    """
    cif = os.path.join(COCATALYST_BULK_DIR, f"{formula}_mp.cif")
    meta = os.path.join(COCATALYST_BULK_DIR, f"{formula}_mp.json")
    if os.path.isfile(cif) and not refetch:
        print(f"[skip] {formula}: {cif} は取得済みです")
        return
    fetch_from_materials_project(formula, cif, meta, RUTILE_SPACEGROUP)


def near_orthogonal_cell(cell, tol_deg):
    """
    同じ体積のセルのうち、3つの角度が最も90度に近いものを探す（単斜晶 BiVO4 用）

    Parameters
    ----------
    cell : array-like
        元のセル（3 x 3、各行が格子ベクトル）
    tol_deg : float
        90度からのずれの許容値 [度]

    Returns
    -------
    best : numpy.array or None
        新しい格子ベクトルを元の格子ベクトルの整数倍（-2〜2）の和で表す 3 x 3 行列
        （行列式は ±1）。短い順に並べた右手系。条件を満たすセルが無ければ None。
        角度のずれが同じなら、格子ベクトルが短いものを選ぶ
    """
    cell = np.array(cell, dtype=float)
    rng = range(-2, 3)
    combos = [(i, j, k) for i in rng for j in rng for k in rng
              if (i, j, k) != (0, 0, 0)]
    # v と -v は同じ向きなので片方だけ残す
    combos = [c for c in combos if c > tuple(-x for x in c)]
    vecs = np.array(combos) @ cell
    lens = np.linalg.norm(vecs, axis=1)
    unit = vecs / lens[:, None]
    cos = unit @ unit.T
    lim = np.sin(np.deg2rad(tol_deg))
    ok = np.abs(cos) < lim
    best, best_key = None, None
    n = len(combos)
    for a in range(n):
        for b in range(a + 1, n):
            if not ok[a, b]:
                continue
            for c in range(b + 1, n):
                if not (ok[a, c] and ok[b, c]):
                    continue
                m = np.array([combos[a], combos[b], combos[c]])
                if abs(round(np.linalg.det(m))) != 1:
                    continue
                dev = float(np.rad2deg(np.arcsin(max(
                    abs(cos[a, b]), abs(cos[a, c]), abs(cos[b, c])))))
                key = (round(dev, 3), round(float(lens[[a, b, c]].sum()), 4))
                if best_key is None or key < best_key:
                    best, best_key = m, key
    if best is None:
        return None
    best = best[np.argsort(np.linalg.norm(best @ cell, axis=1),
                           kind="stable")]
    if np.linalg.det(best) < 0:
        best[2] = -best[2]
    return best


def load_start(path, conf):
    """
    緩和の開始構造を作る（角度をちょうど90度にした対角セルに置き直す）

    Parameters
    ----------
    path : str
        Materials Project から取得した CIF
    conf : dict
        光触媒の設定（eads/substrates.py）。bulk_cell が "orthogonal" なら CIF のセルを
        そのまま使い、"near_orthogonal" なら同じ体積で最も直交に近いセルに取り直す

    Returns
    -------
    atoms : ase.Atoms
        開始構造
    info : dict
        元のセルと、行ったセルの変換の記録
    """
    atoms = read(path)
    mode = conf["bulk_cell"]
    info = {"bulk_cell": mode,
            "cell_mp_abc_ang": atoms.cell.lengths().tolist(),
            "cell_mp_angles_deg": atoms.cell.angles().tolist()}
    if mode == "orthogonal":
        tol = ANGLE_TOL_DEG
    elif mode == "near_orthogonal":
        tol = float(conf.get("bulk_angle_tol_deg", NEAR_ANGLE_TOL_DEG))
        m = near_orthogonal_cell(atoms.cell, tol)
        if m is None:
            raise SystemExit(f"{path}: 角度が90度から {tol} 度以内に収まる"
                             f"同じ体積のセルがありません（セル "
                             f"{atoms.cell.cellpar().round(3).tolist()}）")
        new_cell = m @ np.array(atoms.cell)
        frac = atoms.positions @ np.linalg.inv(new_cell)
        atoms = Atoms(atoms.get_chemical_symbols(),
                      scaled_positions=frac % 1.0, cell=new_cell, pbc=True)
        info["cell_transformation"] = m.tolist()
    else:
        raise SystemExit(f"bulk_cell {mode!r} には対応していません")
    angles = atoms.cell.angles()
    if np.max(np.abs(angles - 90.0)) > tol:
        raise SystemExit(f"{path}: セルが直交していません（{angles}）")
    info["angles_set_to_90_deg"] = angles.tolist()
    return Atoms(atoms.get_chemical_symbols(),
                 scaled_positions=atoms.get_scaled_positions(),
                 cell=np.diag(atoms.cell.lengths()), pbc=True), info


def n_formula_units(atoms, formula):
    """
    構造に含まれる組成式単位の数を数える

    Parameters
    ----------
    atoms : ase.Atoms
        構造
    formula : str
        組成式（例: 'NaTaO3'）

    Returns
    -------
    number_of_formula_units : int
        組成式単位の数
    """
    from ase.formula import Formula
    unit = Formula(formula).count()
    counts = Formula(atoms.get_chemical_formula()).count()
    ratios = {counts.get(e, 0) / n for e, n in unit.items()}
    if len(ratios) != 1 or set(counts) != set(unit):
        raise SystemExit(f"{atoms.get_chemical_formula()} は {formula} "
                         f"の整数倍ではありません")
    return int(round(ratios.pop()))


def relax_bulk(name, task, calcs, force_threshold=UMA_FMAX,
               maximum_steps=MAX_STEPS, redo=False, retry_unconverged=False,
               retry_failed=False):
    """
    光触媒のバルクを UMA で緩和する（格子の3辺の長さと原子位置。角度は90度に固定）

    Parameters
    ----------
    name : str
        光触媒の名前（例: 'NaTaO3'）
    task : str
        UMA のタスク（例: 'oc22'）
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
    row : dict or None
        格子定数などの結果（compare_tasks.csv の1行）。取得済みの CIF が無ければ None
    """
    conf = cfg.get(name)
    bdir = step_dir(name, "bulk")
    mp_cif = os.path.join(bdir, f"{name}_mp.cif")
    mp_meta = os.path.join(bdir, f"{name}_mp.json")
    if not os.path.isfile(mp_cif):
        print(f"[skip] {name}: {mp_cif} がありません")
        return None
    base = os.path.join(bdir, f"{name}_bulk_{task}")
    want = conf.get("mp_spacegroup")
    have = read_json(mp_meta).get("spacegroup_number") \
        if os.path.isfile(mp_meta) else None
    if want is not None and have is not None and have != want:
        raise SystemExit(f"{mp_cif} の空間群は {have} ですが、設定は {want} "
                         f"です。バルク構造を取得し直してください")
    atoms, start_info = load_start(mp_cif, conf)
    lengths0 = atoms.cell.lengths().tolist()
    nfu = n_formula_units(atoms, conf["formula"])
    print(f"\n=== {name} ({atoms.get_chemical_formula()}, {nfu} f.u.), "
          f"タスク {task}: MP の格子定数 {np.round(lengths0, 4).tolist()} A",
          flush=True)
    if "cell_transformation" in start_info:
        print(f"  直交に近いセルに変換: MP のセル "
              f"{np.round(start_info['cell_mp_abc_ang'], 4).tolist()} A, "
              f"{np.round(start_info['cell_mp_angles_deg'], 3).tolist()} "
              f"度 -> 変換行列 {start_info['cell_transformation']}, 角度 "
              f"{np.round(start_info['angles_set_to_90_deg'], 3).tolist()} "
              f"度を90度に設定", flush=True)
    mp = read_json(mp_meta) if os.path.isfile(mp_meta) else {}
    st = relax_with_route(
        atoms, os.path.join(bdir, f"relax_{task}"), calcs,
        {"name": f"{name}/bulk/{task}", "substrate": name,
         "materials_project": {k: v for k, v in mp.items()
                               if k != "candidates"}},
        task=task, fmax_uma=force_threshold, max_steps=maximum_steps,
        cell_mask=ORTHO_MASK, redo=redo,
        retry_unconverged=retry_unconverged,
        retry_failed=retry_failed)
    row = {"substrate": name, "task": task, "status": st["status"],
           "relax_route": st.get("relax_route"),
           "route_reason": st.get("route_reason"),
           "mp_id": mp.get("material_id"),
           "a_mp": lengths0[0], "b_mp": lengths0[1], "c_mp": lengths0[2]}
    if st["status"] == "failed":
        print(f"  [FAILED] {st.get('failure')}")
        return row
    final = read(os.path.join(bdir, f"relax_{task}", "final.traj"))
    final.calc = None
    lengths = final.cell.lengths().tolist()
    vol_pct = 100.0 * (np.prod(lengths) / np.prod(lengths0) - 1.0)
    stress = None
    try:
        probe = final.copy()
        probe.calc = calcs.uma(task)
        import torch
        with torch.no_grad():
            stress = (probe.get_stress() / GPa).tolist()
    except Exception as exc:
        print(f"  [WARNING] 応力を計算できませんでした: {exc}")
    write(base + ".cif", final)
    write(base + ".traj", final)
    write_json(base + ".json", {
        "substrate": name, "task": task, "status": st["status"],
        "relax_route": st.get("relax_route"),
        "route_reason": st.get("route_reason"),
        "energy_eV": st.get("energy_eV"),
        "energy_per_fu_eV": (st["energy_eV"] / nfu
                             if st.get("energy_eV") is not None else None),
        "n_formula_units": nfu,
        "lattice_mp_ang": lengths0, "lattice_ang": lengths,
        "cell_angles_deg": final.cell.angles().tolist(),
        "start_cell": start_info,
        "volume_change_vs_mp_pct": vol_pct,
        "stress_voigt_GPa": stress,
        "fmax_eV_ang": st.get("fmax_eV_ang"), "steps": st.get("steps"),
        "materials_project": row["mp_id"],
        "settings": st.get("settings")})
    print(f"  -> {st['status']} ({st.get('relax_route')}): 格子定数 "
          f"{np.round(lengths, 4).tolist()} A, 体積は MP から {vol_pct:+.2f}%",
          flush=True)
    row.update({"a": lengths[0], "b": lengths[1], "c": lengths[2],
                "volume_change_vs_mp_pct": vol_pct,
                "energy_per_fu_eV": st["energy_eV"] / nfu})
    return row


def save_lattice_comparison(name, rows):
    """
    緩和前後の格子定数を保存して表示する（structure/<光触媒>/bulk/compare_tasks.csv）

    Parameters
    ----------
    name : str
        光触媒の名前
    rows : list of dict
        relax_bulk の結果
    """
    rows = [r for r in rows if r]
    if not rows:
        return
    path = os.path.join(step_dir(name, "bulk"), "compare_tasks.csv")
    write_csv(path, rows, COMPARE_FIELDS)
    print(f"\n{name}: 格子定数の比較 -> {path}")
    for r in rows:
        if "a" in r:
            print(f"  {r['task']:5s} a b c = {r['a']:.4f} {r['b']:.4f} "
                  f"{r['c']:.4f} A（体積は MP {r['mp_id']} から "
                  f"{r['volume_change_vs_mp_pct']:+.2f}%）")


def compare_bulk_with_literature(names, tasks):
    """
    緩和後の格子定数を実験値と比べ、どのタスクが実験値に近いかを表示する

    3辺の長さは小さい順に並べてから比べる（計算と実験で軸の取り方が違うため）。
    実験のセルが計算のセルと違う場合（SrTiO3, SrTaO2N）は、対応するセルに換算した値と比べる。
    実験値は主に室温の値で、計算は熱膨張を含まない。
    結果は structure/bulk_literature_comparison.csv に保存する

    Parameters
    ----------
    names : list of str
        光触媒の名前
    tasks : list of str
        比べる UMA のタスク

    Returns
    -------
    summary : dict
        タスク -> 3辺の長さのずれ（絶対値、%）の全光触媒での平均。比べられた光触媒が無いタスクは含まない
    """
    reference = {r["substrate"]: r for r in read_csv(LATTICE_REFERENCE_CSV)}
    rows = []
    for name in names:
        ref = reference.get(name)
        if ref is None:
            print(f"[skip] {name}: 実験の格子定数が {LATTICE_REFERENCE_CSV} "
                  f"にありません")
            continue
        ref_abc = sorted(float(ref[k]) for k in ("a_ang", "b_ang", "c_ang"))
        ref_vol = float(np.prod(ref_abc)) / int(ref["n_formula_units"])
        for task in tasks:
            path = os.path.join(step_dir(name, "bulk"),
                                f"{name}_bulk_{task}.json")
            if not os.path.isfile(path):
                continue
            result = read_json(path)
            abc = sorted(result["lattice_ang"])
            vol = float(np.prod(abc)) / result["n_formula_units"]
            d = [100.0 * (x / y - 1.0) for x, y in zip(abc, ref_abc)]
            rows.append({
                "substrate": name, "task": task, "status": result["status"],
                "a_ang": abc[0], "b_ang": abc[1], "c_ang": abc[2],
                "a_ref_ang": ref_abc[0], "b_ref_ang": ref_abc[1],
                "c_ref_ang": ref_abc[2], "da_pct": d[0], "db_pct": d[1],
                "dc_pct": d[2],
                "mean_abs_dlength_pct": float(np.mean(np.abs(d))),
                "volume_per_fu_A3": vol, "volume_per_fu_ref_A3": ref_vol,
                "dvolume_pct": 100.0 * (vol / ref_vol - 1.0),
                "reference_temperature": ref["temperature"],
                "reference_source": ref["source"],
                "reference_note": ref["note"]})
    path = os.path.join(paths.STRUCTURE_DIR, "bulk_literature_comparison.csv")
    write_csv(path, rows, LITERATURE_FIELDS)
    print("\n=== 実験の格子定数との比較（3辺を小さい順に並べた長さのずれ [%] と、"
          "組成式あたりの体積のずれ [%]）")
    for r in rows:
        print(f"  {r['substrate']:8s} {r['task']:5s} "
              f"{r['a_ang']:7.4f} {r['b_ang']:7.4f} {r['c_ang']:8.4f} A  "
              f"da {r['da_pct']:+5.2f} db {r['db_pct']:+5.2f} "
              f"dc {r['dc_pct']:+5.2f}  dV {r['dvolume_pct']:+5.2f}  "
              f"[{r['status']}]")
    summary = {}
    for task in tasks:
        sel = [r for r in rows if r["task"] == task]
        if not sel:
            continue
        summary[task] = float(np.mean([r["mean_abs_dlength_pct"]
                                       for r in sel]))
        print(f"  {task}: 光触媒 {len(sel)} 個の平均  長さのずれの絶対値 "
              f"{summary[task]:.2f} %, 体積のずれ "
              f"{np.mean([r['dvolume_pct'] for r in sel]):+.2f} %, "
              f"体積のずれの絶対値 "
              f"{np.mean([abs(r['dvolume_pct']) for r in sel]):.2f} %")
    if len(summary) > 1:
        best = min(summary, key=summary.get)
        print(f"  -> 実験値に最も近いタスク: {best}（長さのずれの絶対値の平均）")
    print(f"保存: {path}")
    return summary
