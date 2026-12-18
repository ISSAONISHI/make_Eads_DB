# -*- coding: utf-8 -*-
# 終端が "auto" の光触媒について、UMA の表面エネルギーから終端を決める

import os
import sys

import numpy as np
from ase.constraints import FixAtoms
from ase.io import write

from . import slab_build
from . import substrates as cfg
from .adsorbates import model_energy
from .calculators import MAX_STEPS, UMA_FMAX, relax_with_route
from .paths import read_json, step_dir, write_json

N_SYM = 7    # 対称なスラブの面の数
EV_A2_TO_J_M2 = 16.02176634    # eV/Å^2 から J/m^2 への換算


def symmetric_slab(bulk, sconf, outer, inner):
    """
    上端と下端が同じ種類の面になる、N_SYM 枚の面の対称なスラブを作る

    中央の面の原子を固定し、周期境界は (True, True, True) にする

    Parameters
    ----------
    bulk : ase.Atoms
        バルク構造
    sconf : dict
        光触媒のスラブの設定（法線、面内の繰り返し、面の種類はそのまま使う）
    outer : str
        上端と下端の面の種類
    inner : str
        その内側の面の種類（もう一方の終端）

    Returns
    -------
    slab : ase.Atoms
        対称なスラブ（化学量論組成ではない）
    info : dict
        面の種類などの情報
    """
    sc = dict(sconf)
    sc.update({"top": outer, "bottom": outer, "n_layers": N_SYM,
               "n_fixed_layers": 0, "allow_nonstoichiometric": True})
    slab, info = slab_build.build_slab(bulk, sc)
    if info["layer_types"][1] != inner:
        raise RuntimeError(f"面の並び {info['layer_types']} が想定と違います")
    mid = [i for i, li in enumerate(info["layer_index"]) if li == N_SYM // 2]
    slab.set_constraint(FixAtoms(indices=mid))
    slab.pbc = True
    return slab, info


def choose_termination(name, bulk_task, calcs, force_threshold=UMA_FMAX,
                       maximum_steps=MAX_STEPS, redo=False):
    """
    2つの相補的な終端 X, Y（例: CaTiO3 (001) の CaO と TiO2）のうち、表面エネルギーの低い方を選ぶ

    緩和済みのバルクから、面の並びが X/Y/X/Y/X/Y/X と Y/X/Y/X/Y/X/Y の対称なスラブを作る
    （それぞれは化学量論組成ではないが、2つ合わせると化学量論組成になる）。
      劈開エネルギー   E_cl = [E_u(X) + E_u(Y) - n_fu E_bulk] / (4 A)
      緩和エネルギー   E_rel(T) = [E_r(T) - E_u(T)] / (2 A)
      表面エネルギー   E_s(T) = E_cl + E_rel(T)
    E_u: 緩和前のスラブのエネルギー、E_r: 緩和後のスラブのエネルギー、n_fu: 2つのスラブに
    含まれる組成式単位の数、E_bulk: バルクの組成式単位あたりのエネルギー、A: 表面の面積
    （表面は4つあり、2つの終端で等分する）。化学ポテンシャルは使わない。
    スラブの中央の面を固定して両方の表面を緩和する。E_s の低い終端をスラブの上端の面、
    もう一方を下端の面にする。

    スラブと緩和の結果は structure/<光触媒>/slab_terminations/<終端>/ に、決定は
    structure/<光触媒>/slab_initial/termination.json に保存する

    Parameters
    ----------
    name : str
        光触媒の名前（例: 'CaTiO3'）
    bulk_task : str
        使うバルクを緩和した UMA のタスク（<光触媒>_bulk_<タスク>.cif と .json を読む）
    calcs : eads.calculators.Calculators
        計算機
    force_threshold : float
        緩和を終える力のしきい値 [eV/Å]
    maximum_steps : int
        緩和の最大ステップ数
    redo : bool
        True なら決定済み（termination.json がある）でも決め直す
    """
    conf = cfg.get(name)
    if conf["termination"] != "auto":
        print(f"[skip] {name}: 終端は {conf['termination']!r} で、"
              f"'auto' ではありません")
        return
    out = slab_build.termination_path(name)
    if os.path.isfile(out) and not redo:
        d = read_json(out)
        print(f"[skip] {name}: 終端は {d['top']} に決定済みです ({out})")
        return
    x, y = conf["termination_candidates"]
    bdir = step_dir(name, "bulk")
    bulk_cif = os.path.join(bdir, f"{name}_bulk_{bulk_task}.cif")
    bulk_json = os.path.join(bdir, f"{name}_bulk_{bulk_task}.json")
    if not os.path.isfile(bulk_json):
        print(f"[skip] {name}: {bulk_json} がありません（先に 01_bulk.py を"
              f"実行してください）")
        return
    e_fu = read_json(bulk_json)["energy_per_fu_eV"]
    bulk = slab_build.load_bulk(bulk_cif)
    wdir = os.path.join(step_dir(name, "bulk"), os.pardir,
                        "slab_terminations")
    wdir = os.path.abspath(wdir)
    res = {}
    b_site = conf["slab"]["anchor_element"]
    n_fu = 0
    for outer, inner in ((x, y), (y, x)):
        slab, info = symmetric_slab(bulk, conf["slab"], outer, inner)
        work = os.path.join(wdir, outer)
        os.makedirs(work, exist_ok=True)
        write(os.path.join(work, "unrelaxed.cif"), slab)
        area = float(np.linalg.norm(np.cross(slab.cell[0], slab.cell[1])))
        n_fu += slab.get_chemical_symbols().count(b_site)
        probe = slab.copy()
        probe.calc = calcs.uma()
        import torch
        with torch.no_grad():
            e_u = model_energy(probe)
        st = relax_with_route(
            slab, work, calcs,
            {"name": f"{name}/termination/{outer}", "substrate": name,
             "outer_planes": outer, "layer_types": info["layer_types"]},
            fmax_uma=force_threshold, max_steps=maximum_steps)
        if st["status"] != "converged":
            sys.exit(f"{name}: 終端 {outer} のスラブは {st['status']} です"
                     f" ({work})。終端を決められません")
        res[outer] = {"E_unrelaxed_eV": e_u, "E_relaxed_eV":
                      st["energy_eV"], "area_A2": area,
                      "relax_route": st.get("relax_route"),
                      "formula": slab.get_chemical_formula()}
        print(f"  {name} 終端 {outer} ({slab.get_chemical_formula()}"
              f"): E_u = {e_u:.4f}, E_r = {st['energy_eV']:.4f} eV",
              flush=True)
    area = res[x]["area_A2"]
    e_cl = (res[x]["E_unrelaxed_eV"] + res[y]["E_unrelaxed_eV"]
            - n_fu * e_fu) / (4.0 * area)
    es = {}
    for t in (x, y):
        e_rel = (res[t]["E_relaxed_eV"] - res[t]["E_unrelaxed_eV"]) \
            / (2.0 * area)
        res[t]["relaxation_J_m2"] = e_rel * EV_A2_TO_J_M2
        es[t] = (e_cl + e_rel) * EV_A2_TO_J_M2
    top = min(es, key=es.get)
    bottom = y if top == x else x
    os.makedirs(os.path.dirname(out), exist_ok=True)
    write_json(out, {
        "substrate": name, "top": top, "bottom": bottom,
        "surface_energy_J_m2": {t: round(v, 4) for t, v in es.items()},
        "cleavage_J_m2": e_cl * EV_A2_TO_J_M2,
        "n_formula_units": n_fu, "bulk_energy_per_fu_eV": e_fu,
        "slabs": res, "n_planes": N_SYM,
        "settings": calcs.settings(),
        "method": "E_s = E_cl + E_rel (symmetric slabs, see 01c)"})
    print(f"{name}: 表面エネルギー "
          + ", ".join(f"{t} {v:.3f} J/m^2" for t, v in es.items())
          + f" -> 上端 {top}, 下端 {bottom} ({out})", flush=True)
