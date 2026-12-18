# -*- coding: utf-8 -*-
# 計算済み（oc22）の吸着構造を別の UMA のタスク（既定 oc20）で計算し直し、吸着エネルギーの違いを調べる道具
# （診断用。05_adsorption_energy.py の結果と DB は変えない）
# 使い方（uma_env）: python tools\compare_tasks.py
#                    python tools\compare_tasks.py --summary-only
#                    python tools\compare_tasks.py --skip NaTaO3_f001_Cr2O3-on-Au:OOH

import argparse
import os
import random
import sys

import numpy as np
from ase.constraints import FixAtoms
from ase.io import read

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eads import calculators  # noqa: E402
from eads import substrates as cfg  # noqa: E402
from eads.adsorbates import (ADSORBATE_ORDER, GAS_REFERENCES,  # noqa: E402
                             BondWindowLeash, adsorption_energy,
                             build_gas_reference, model_energy)
from eads.calculators import (MAX_STEPS, UMA_FMAX, Calculators,  # noqa: E402
                              relax_with_route)
from eads.cocatalyst_build import (CR_COMPOSITES, GRID_OXIDES,  # noqa: E402
                                   METALS, RUTILE)
from eads.paths import (STRUCTURE_DIR, read_csv, read_json,  # noqa: E402
                        step_dir, substrate_dir, write_csv, write_json)
from eads.surface import recorded_constraints  # noqa: E402

# 表面の種類 -> その種類に入る助触媒
KINDS = {"metal": list(METALS),
         "oxide": list(GRID_OXIDES) + list(RUTILE),
         "Cr-modified": list(CR_COMPOSITES)}
# structure/<光触媒>/ads_task/<タスク>/summary.csv の列（表面 x 吸着種が1行）
#   e_ads_oc22_eV          05_adsorption_energy.py の値（best_sites.csv。最安定サイト）
#   e_ads_single_point_eV  oc22 の構造のまま、別のタスクでエネルギーだけ計算した吸着エネルギー
#   e_ads_relaxed_eV       oc22 の構造から出発して、別のタスクで緩和した吸着エネルギー
#   d_single_point_eV, d_relaxed_eV   上の2つから e_ads_oc22_eV を引いた値
#   max_disp_ads_ang       別のタスクでの緩和で吸着種の原子が動いた距離の最大値
#   max_disp_surface_ang   同じく、吸着構造の中の表面の原子が動いた距離の最大値
FIELDS = ["substrate", "kind", "surface", "cocatalyst", "adsorbate", "site",
          "task", "e_ads_oc22_eV", "e_ads_single_point_eV",
          "e_ads_relaxed_eV", "d_single_point_eV", "d_relaxed_eV",
          "status", "relax_route", "steps", "surface_status",
          "max_disp_ads_ang", "max_disp_surface_ang"]


def task_dir(substrate, task):
    """structure/<光触媒>/ads_task/<タスク>/ のパスを返す"""
    return os.path.join(substrate_dir(substrate), "ads_task", task)


def choose_surfaces(substrate, number, seed, kinds):
    """
    種類ごとに、計算する表面を乱数で選ぶ

    候補は、7つの吸着種すべての最安定サイトが best_sites.csv にある表面。
    名前順に並べてから random.Random(seed) で選ぶので、同じ seed なら同じ表面になる

    Parameters
    ----------
    substrate : str
        光触媒の名前
    number : int
        種類ごとに選ぶ表面の数
    seed : int
        乱数の種
    kinds : list of str
        表面の種類（KINDS のキー）

    Returns
    -------
    chosen : list of tuple
        （種類, 表面の名前, 助触媒）
    """
    best = read_csv(os.path.join(step_dir(substrate, "ads"),
                                 "best_sites.csv"))
    have = {}
    for r in best:
        have.setdefault((r["surface"], r["cocatalyst"]), set()).add(
            r["adsorbate"])
    rng = random.Random(seed)
    chosen = []
    for kind in kinds:
        cand = sorted((s, c) for (s, c), a in have.items()
                      if c in KINDS[kind] and a >= set(ADSORBATE_ORDER))
        if len(cand) < number:
            sys.exit(f"{substrate} {kind}: 候補が {len(cand)} 個しかありません")
        for s, c in sorted(rng.sample(cand, number)):
            chosen.append((kind, s, c))
    return chosen


def single_point(atoms, calcs, task):
    """構造を動かさずに、タスク task でのエネルギー [eV] を返す（拘束のエネルギーは含まない）"""
    probe = atoms.copy()
    probe.set_constraint()
    probe.calc = calcs.uma(task)
    with calculators._no_grad(True):
        return float(model_energy(probe))


def gas_energies(substrate, task, calcs, args):
    """
    気相の参照分子（CO2, H2, H2O）をタスク task で緩和し、エネルギーを返す

    Returns
    -------
    energies : dict
        分子の名前 -> エネルギー [eV]
    """
    energies = {}
    for name in GAS_REFERENCES:
        work = os.path.join(task_dir(substrate, task), "gas", name)
        st = relax_with_route(build_gas_reference(name), work, calcs,
                              {"name": f"gas {name}"}, task=task,
                              fmax_uma=args.fmax, max_steps=args.max_steps,
                              redo=args.redo)
        if st["status"] != "converged":
            sys.exit(f"気相の参照分子 {name} が {st['status']} です: {work}")
        energies[name] = float(st["energy_eV"])
        print(f"  気相 {name}: E = {energies[name]:.4f} eV", flush=True)
    return energies


def run_surface(substrate, surface, best, task, calcs, args):
    """
    1つの表面の清浄表面と、7つの吸着種の最安定サイトの吸着構造を、タスク task で計算する

    出発構造は 05_adsorption_energy.py（oc22）の緩和後の構造。拘束は 05_adsorption_energy.py と同じ
    （光触媒の下側の原子の固定、接合部と光触媒の拘束、吸着種の拘束）。それぞれについて、
    構造を動かさないエネルギー（single_point.json）と、緩和後のエネルギー（status.json）を求める
    """
    rows = [r for r in best if r["surface"] == surface]
    first = read_json(os.path.join(
        step_dir(substrate, "ads_initial"), surface, rows[0]["adsorbate"],
        f"{rows[0]['best_site']}.json"))
    source = os.path.join(STRUCTURE_DIR, first["surface_source"])
    surface_cons = recorded_constraints(
        os.path.join(os.path.dirname(source), "status.json"))
    out = os.path.join(task_dir(substrate, task), surface)

    def compute(start_traj, work, constraints, name):
        atoms = read(start_traj)
        atoms.set_constraint(constraints)
        atoms.pbc = True
        os.makedirs(work, exist_ok=True)
        sp_path = os.path.join(work, "single_point.json")
        if not os.path.isfile(sp_path) or args.redo:
            write_json(sp_path, {"task": task, "start": os.path.relpath(
                start_traj, STRUCTURE_DIR),
                "energy_eV": single_point(atoms, calcs, task)})
        return relax_with_route(atoms, work, calcs, {"name": name},
                                task=task, fmax_uma=args.fmax,
                                max_steps=args.max_steps, redo=args.redo)

    st = compute(
        os.path.join(step_dir(substrate, "ads"), surface, "surface",
                     "final.traj"),
        os.path.join(out, "surface"),
        [FixAtoms(indices=sorted(first["fixed_indices"]))]
        + [c.copy() for c in surface_cons if c], f"{surface}/surface")
    print(f"\n=== {surface}: 清浄表面 {st['status']} "
          f"({st.get('relax_route')}) steps={st.get('steps')}", flush=True)
    for r in rows:
        ads, site = r["adsorbate"], r["best_site"]
        if f"{surface}:{ads}" in args.skip:
            print(f"  {ads:5s} {site:16s} [skip] --skip で指定", flush=True)
            continue
        sc = read_json(os.path.join(step_dir(substrate, "ads_initial"),
                                    surface, ads, f"{site}.json"))
        st = compute(
            os.path.join(step_dir(substrate, "ads"), surface, ads, site,
                         "final.traj"),
            os.path.join(out, ads),
            [FixAtoms(indices=sorted(sc["fixed_indices"])),
             BondWindowLeash(sc["leash_pairs"], sc["leash_k"])]
            + [c.copy() for c in surface_cons if c],
            f"{surface}/{ads}/{site}")
        print(f"  {ads:5s} {site:16s} {st['status']:11s} "
              f"({st.get('relax_route')}) steps={st.get('steps')}",
              flush=True)


def summary_rows(substrate, chosen, best, task):
    """計算済みの結果を FIELDS の列にまとめる（表面 x 吸着種が1行）"""
    root = task_dir(substrate, task)
    gas = {}
    for name in GAS_REFERENCES:
        path = os.path.join(root, "gas", name, "status.json")
        if not os.path.isfile(path):
            return []
        gas[name] = float(read_json(path)["energy_eV"])
    rows = []
    for kind, surface, cocatalyst in chosen:
        sdir = os.path.join(root, surface, "surface")
        if not os.path.isfile(os.path.join(sdir, "status.json")):
            continue
        s_st = read_json(os.path.join(sdir, "status.json"))
        s_sp = read_json(os.path.join(sdir, "single_point.json"))["energy_eV"]
        for r in [x for x in best if x["surface"] == surface]:
            ads, site = r["adsorbate"], r["best_site"]
            work = os.path.join(root, surface, ads)
            if not os.path.isfile(os.path.join(work, "status.json")):
                continue
            st = read_json(os.path.join(work, "status.json"))
            if st.get("status") not in ("converged", "unconverged"):
                st = {"status": st.get("status")}
            sp = read_json(os.path.join(work, "single_point.json"))
            e22 = float(r["e_ads_eV"])
            row = {"substrate": substrate, "kind": kind, "surface": surface,
                   "cocatalyst": cocatalyst, "adsorbate": ads, "site": site,
                   "task": task, "e_ads_oc22_eV": f"{e22:.4f}",
                   "status": st.get("status"),
                   "relax_route": st.get("relax_route"),
                   "steps": st.get("steps"),
                   "surface_status": s_st.get("status")}
            e_sp = adsorption_energy(ads, sp["energy_eV"], s_sp, gas)
            row.update({"e_ads_single_point_eV": f"{e_sp:.4f}",
                        "d_single_point_eV": f"{e_sp - e22:.4f}"})
            final = os.path.join(work, "final.traj")
            if st.get("energy_eV") is not None and \
                    s_st.get("energy_eV") is not None and \
                    os.path.isfile(final):
                e_rel = adsorption_energy(ads, float(st["energy_eV"]),
                                          float(s_st["energy_eV"]), gas)
                a0 = read(os.path.join(step_dir(substrate, "ads"), surface,
                                       ads, site, "final.traj"))
                a1 = read(final)
                n = len(a1) - {"CO2": 3, "COOH": 4, "CO": 2, "H": 1, "OH": 2,
                               "O": 1, "OOH": 3}[ads]
                disp = np.linalg.norm(a1.positions - a0.positions, axis=1)
                row.update({
                    "e_ads_relaxed_eV": f"{e_rel:.4f}",
                    "d_relaxed_eV": f"{e_rel - e22:.4f}",
                    "max_disp_ads_ang": f"{disp[n:].max():.3f}",
                    "max_disp_surface_ang": f"{disp[:n].max():.3f}"})
            rows.append(row)
    return rows


def report(rows, task):
    """表面ごとの吸着エネルギーと、種類ごと・吸着種ごとの差の統計を表示する"""
    if not rows:
        print("計算済みの結果がありません")
        return
    print(f"\n=== E_ads [eV]: oc22 / {task}（oc22 の構造のまま） / "
          f"{task}（緩和後）")
    print("  " + " " * 30 + "".join(f"{a:>23s}" for a in ADSORBATE_ORDER))
    for surface in sorted({(r["kind"], r["surface"]) for r in rows}):
        line = f"  {surface[0]:11s} {surface[1]:28s}"
        for ads in ADSORBATE_ORDER:
            r = [x for x in rows if x["surface"] == surface[1]
                 and x["adsorbate"] == ads]
            line += "".join(f"{float(r[0][k]):+7.2f}" if r and r[0].get(k)
                            else "       " for k in
                            ("e_ads_oc22_eV", "e_ads_single_point_eV",
                             "e_ads_relaxed_eV")) + "  "
        print(line)
    for key, label in (("d_relaxed_eV", f"{task}（緩和後） - oc22"),
                       ("d_single_point_eV",
                        f"{task}（oc22 の構造のまま） - oc22")):
        print(f"\n=== 差 {label} [eV]: 平均 / 標準偏差 / 絶対値の平均 / 件数")
        groups = [("all", lambda r: True)] + \
            [(k, lambda r, k=k: r["kind"] == k) for k in KINDS] + \
            [(a, lambda r, a=a: r["adsorbate"] == a) for a in ADSORBATE_ORDER]
        for name, select in groups:
            d = np.array([float(r[key]) for r in rows
                          if select(r) and r.get(key)])
            if len(d):
                print(f"  {name:12s} {d.mean():+7.3f} {d.std():7.3f} "
                      f"{np.abs(d).mean():7.3f} {len(d):4d}")
        print("  種類 x 吸着種の平均:")
        print("  " + " " * 12 + "".join(f"{a:>8s}" for a in ADSORBATE_ORDER))
        for kind in KINDS:
            line = f"  {kind:12s}"
            for ads in ADSORBATE_ORDER:
                d = [float(r[key]) for r in rows if r["kind"] == kind
                     and r["adsorbate"] == ads and r.get(key)]
                line += f"{np.mean(d):+8.2f}" if d else " " * 8
            print(line)
    moved = [r for r in rows if r.get("max_disp_ads_ang")
             and float(r["max_disp_ads_ang"]) > 0.5]
    print(f"\n緩和で吸着種が 0.5 A を超えて動いた構造: {len(moved)} 件")
    for r in moved:
        print(f"  {r['surface']} {r['adsorbate']}: 吸着種 "
              f"{r['max_disp_ads_ang']} A, 表面 {r['max_disp_surface_ang']} A")
    bad = [r for r in rows if r["status"] != "converged"
           or r["surface_status"] != "converged"]
    if bad:
        print("収束していない構造: " + ", ".join(
            f"{r['surface']} {r['adsorbate']} ({r['status']})" for r in bad))


def main():
    """
    表面を選び、別のタスクで吸着エネルギーを計算し、oc22 の値との差をまとめる

    出力: structure/<光触媒>/ads_task/<タスク>/<表面>/<surface または吸着種>/（single_point.json, status.json,
    final.traj）、structure/<光触媒>/ads_task/<タスク>/gas/、structure/<光触媒>/ads_task/<タスク>/summary.csv。
    計算済みの構造は飛ばす（--redo でやり直す）。
    注意: サイトの探索はやり直さない（oc22 の最安定サイトの構造だけを計算する）ので、
    別のタスクでは別のサイトが最安定になる場合は拾えない
    """
    p = argparse.ArgumentParser(
        description="計算済みの吸着構造を別の UMA のタスクで計算し、吸着エネルギーの違いを調べる")
    p.add_argument("--substrate", default="NaTaO3", help="光触媒の名前")
    p.add_argument("--task", default="oc20", help="比べる UMA のタスク")
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS),
                   help="表面の種類")
    p.add_argument("--number", type=int, default=3, help="種類ごとに選ぶ表面の数")
    p.add_argument("--seed", type=int, default=0, help="表面を選ぶ乱数の種")
    p.add_argument("--device", default="cuda", help="計算に使う装置（cuda または cpu）")
    p.add_argument("--fmax", type=float, default=UMA_FMAX, help="緩和を終える力のしきい値 [eV/A]")
    p.add_argument("--max-steps", type=int, default=MAX_STEPS, help="緩和の最大ステップ数")
    p.add_argument("--skip", nargs="+", default=[], metavar="SURFACE:ADSORBATE",
                   help="計算しない構造（例: NaTaO3_f001_Cr2O3-on-Au:OOH）。時間のかかる構造を飛ばすときに使う")
    p.add_argument("--redo", action="store_true", help="計算済みの構造もやり直す")
    p.add_argument("--summary-only", action="store_true", help="計算をせず、まとめの作成と表示だけを行う")
    args = p.parse_args()
    cfg.get(args.substrate)
    best = read_csv(os.path.join(step_dir(args.substrate, "ads"),
                                 "best_sites.csv"))
    chosen = choose_surfaces(args.substrate, args.number, args.seed,
                             args.kinds)
    print(f"{args.substrate}: 選んだ表面（乱数の種 {args.seed}）")
    for kind, surface, _ in chosen:
        print(f"  {kind:11s} {surface}")
    if not args.summary_only:
        calcs = Calculators(device=args.device)
        gas_energies(args.substrate, args.task, calcs, args)
        for _, surface, _ in chosen:
            run_surface(args.substrate, surface, best, args.task, calcs, args)
    rows = summary_rows(args.substrate, chosen, best, args.task)
    path = os.path.join(task_dir(args.substrate, args.task), "summary.csv")
    if rows:
        write_csv(path, rows, FIELDS)
    report(rows, args.task)
    if rows:
        print(f"\n保存: {path}")


if __name__ == "__main__":
    main()
