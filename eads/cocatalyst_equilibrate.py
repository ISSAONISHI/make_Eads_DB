# -*- coding: utf-8 -*-
# 助触媒を載せた表面を MD でならし、よりエネルギーの低い構造を探す

import glob
import os
import shutil
import time

import numpy as np
from ase import units
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from . import substrates as cfg
from .calculators import MAX_STEPS, UMA_FMAX, relax_with_route
from .paths import (is_oxide_surface, read_csv, read_json, sidecar_path,
                    step_dir, write_csv, write_json)
from .surface import recorded_constraints

DEFAULT_TEMPERATURE_K = 298.0       # MD の温度 [K]
DEFAULT_TIMESTEP_FS = 1.0           # MD の時間刻み [fs]
DEFAULT_MD_STEPS = 5000             # MD のステップ数
DEFAULT_SNAPSHOTS = 5               # 緩和の候補として取り出す構造の数
DEFAULT_FRICTION_PER_FS = 0.01      # Langevin 熱浴の摩擦係数 [1/fs]
MD_TRAJ_INTERVAL = 10               # md.traj に保存する間隔（ステップ）
# 金属の表面は、緩和し直した構造よりこの値 [eV] を超えて低いときだけ採用する
# （酸化物の表面は常に採用する）
ADOPT_DE_EV = 0.1
# 表面から離れた分子の判定: 距離が DETACHED_BOND_SCALE x 共有結合半径の和より短い原子どうしをつなぎ、
# スラブとつながらなかった原子のまとまりを「離れた分子」とする
DETACHED_BOND_SCALE = 1.25

MANIFEST_FIELDS = ["name", "cocatalyst", "status", "adopt", "chosen",
                   "chosen_relax_route", "energy_eV",
                   "energy_02b_relaxed_eV", "dE_vs_02b_relaxed_eV",
                   "elapsed_s", "failure"]


def constrained(atoms, fixed, surface_cons):
    """固定原子と拘束を付け、pbc を (True, True, True) にした写しを返す"""
    atoms = atoms.copy()
    atoms.set_constraint([FixAtoms(indices=sorted(fixed))]
                         + [c.copy() for c in surface_cons if c])
    atoms.pbc = True
    return atoms


def detached_fragments(atoms):
    """
    表面から離れた分子（H2, H2O, OH など）を探す

    Parameters
    ----------
    atoms : ase.Atoms
        表面の構造

    Returns
    -------
    fragments : list of str
        スラブ（最も大きいまとまり）とつながっていない分子の化学式。無ければ空。
        金属を含むまとまり（スラブとの距離が長い助触媒の層など）は分子とみなさない
    """
    atoms = atoms.copy()
    atoms.set_constraint()
    atoms.pbc = [True, True, False]
    r = covalent_radii[atoms.numbers]
    bonded = atoms.get_all_distances(mic=True) < \
        DETACHED_BOND_SCALE * (r[:, None] + r[None, :])
    left = set(range(len(atoms)))
    groups = []
    while left:
        todo = [left.pop()]
        group = list(todo)
        while todo:
            new = left & set(np.where(bonded[todo.pop()])[0].tolist())
            left -= new
            todo += new
            group += new
        groups.append(group)
    groups.sort(key=len)
    molecules = [atoms[sorted(g)] for g in groups[:-1]]
    return sorted(m.get_chemical_formula() for m in molecules
                  if set(m.get_chemical_symbols()) <= {"H", "C", "N", "O"})


def run_md(atoms, calc, work, temperature=DEFAULT_TEMPERATURE_K,
           time_step=DEFAULT_TIMESTEP_FS, number_of_steps=DEFAULT_MD_STEPS,
           number_of_snapshots=DEFAULT_SNAPSHOTS,
           friction=DEFAULT_FRICTION_PER_FS, random_seed=0):
    """
    Langevin 熱浴の MD を UMA で実行し、等間隔に構造を取り出す

    初速度は温度 temperature の Maxwell-Boltzmann 分布から決める。
    軌跡は work/md.traj（MD_TRAJ_INTERVAL ステップごと）と md.log に保存する

    Parameters
    ----------
    atoms : ase.Atoms
        開始構造（拘束を付けたもの）
    calc : ase.calculators.calculator.Calculator
        UMA の計算機
    work : str
        保存先のフォルダ
    temperature : float
        温度 [K]
    time_step : float
        時間刻み [fs]
    number_of_steps : int
        ステップ数
    number_of_snapshots : int
        取り出す構造の数
    friction : float
        摩擦係数 [1/fs]
    random_seed : int
        初速度と熱浴の乱数の種

    Returns
    -------
    snaps : dict
        取り出した構造 {'md1000': ase.Atoms, ...}（名前はステップ数）
    """
    import torch
    every = number_of_steps // number_of_snapshots
    atoms.calc = calc
    rng = np.random.default_rng(random_seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature,
                                 rng=rng)
    md = Langevin(atoms, time_step * units.fs,
                  temperature_K=temperature,
                  friction=friction / units.fs, fixcm=False, rng=rng,
                  logfile=os.path.join(work, "md.log"), loginterval=10)
    traj = Trajectory(os.path.join(work, "md.traj"), "w", atoms)
    md.attach(traj.write, interval=MD_TRAJ_INTERVAL)
    snaps = {}
    with torch.no_grad():
        for k in range(1, number_of_snapshots + 1):
            md.run(every)
            snap = atoms.copy()
            snap.calc = None
            snaps[f"md{k * every:04d}"] = snap
            print(f"  MD {k * every} ステップ: T = "
                  f"{atoms.get_temperature():.0f} K", flush=True)
    traj.close()
    atoms.calc = None
    return snaps


def equilibrate(substrate, name, calcs, force_threshold=UMA_FMAX,
                maximum_steps=MAX_STEPS, redo=False,
                temperature=DEFAULT_TEMPERATURE_K,
                time_step=DEFAULT_TIMESTEP_FS,
                number_of_steps=DEFAULT_MD_STEPS,
                number_of_snapshots=DEFAULT_SNAPSHOTS,
                friction=DEFAULT_FRICTION_PER_FS, random_seed=0):
    """
    表面1つを MD でならし、最もエネルギーの低い構造を選ぶ
    （structure/<光触媒>/loaded_md/<名前>/）

    緩和しただけの表面は浅い極小にあることがあり、吸着種を載せると層が組み替わって
    表面だけのエネルギーが大きく下がる。これを避けるため、先に深い極小を探す。
    手順（固定原子と、緩和のときに記録した拘束を最後まで使う）:
    候補 "02b": 緩和済みの構造をもう一度緩和したもの。
    候補 "md1000" など: 緩和済みの構造から始めた MD（run_md）で等間隔に取り出した
    構造を、同じように緩和したもの。
    収束した候補のうちエネルギー（拘束のエネルギーは含めない）が最も低いものを
    新しい表面とし、final.traj（pbc は (True, True, False)）、final.cif、
    status.json に保存する。
    status.json の adopt は、酸化物の表面では常に True、金属の表面では選んだ構造が
    候補 "02b" より ADOPT_DE_EV を超えて低いときだけ True。後の段階は adopt が
    True のときだけこの構造を使う

    Parameters
    ----------
    substrate : str
        光触媒の名前
    name : str
        表面の名前（<スラブ>_<助触媒>）
    calcs : eads.calculators.Calculators
        計算機
    force_threshold : float
        緩和を終える力のしきい値 [eV/Å]
    maximum_steps : int
        緩和の最大ステップ数
    redo : bool
        True なら status.json があっても計算し直す
    temperature, time_step, number_of_steps, number_of_snapshots, friction, random_seed
        MD の条件（run_md を参照）

    Returns
    -------
    s : dict
        結果（status.json の中身）
    """
    init_dir = step_dir(substrate, "loaded_initial")
    loaded_dir = os.path.join(step_dir(substrate, "loaded"), name)
    sidecar = read_json(sidecar_path(init_dir, name))
    work = os.path.join(step_dir(substrate, "loaded_md"), name)
    status_path = os.path.join(work, "status.json")
    if os.path.isfile(status_path) and not redo:
        s = read_json(status_path)
        print(f"[skip] {name}: status={s.get('status')}", flush=True)
        return s
    os.makedirs(work, exist_ok=True)
    st02b = read_json(os.path.join(loaded_dir, "status.json"))
    surface_cons = recorded_constraints(os.path.join(loaded_dir,
                                                     "status.json"))
    fixed = sidecar["fixed_indices"]
    start = read(os.path.join(loaded_dir, "final.traj"))
    print(f"\n=== {name} ({len(start)} 原子): MD {temperature:.0f} K, "
          f"{number_of_steps} x {time_step} fs, 取り出す構造 "
          f"{number_of_snapshots} 個",
          flush=True)
    t0 = time.time()
    try:
        snaps = run_md(constrained(start, fixed, surface_cons),
                       calcs.uma(), work, temperature=temperature,
                       time_step=time_step, number_of_steps=number_of_steps,
                       number_of_snapshots=number_of_snapshots,
                       friction=friction, random_seed=random_seed)
        cands = {"02b": start, **snaps}
        results = {}
        for label, atoms in cands.items():
            jl, tt, lr = surface_cons
            atoms = constrained(atoms, fixed, surface_cons)
            st = relax_with_route(
                atoms, os.path.join(work, label), calcs,
                {"name": f"{name}/{label}"}, fmax_uma=force_threshold,
                max_steps=maximum_steps,
                report=lambda a, jl=jl, tt=tt, lr=lr: {
                    "junction_leash_max_strain_ang":
                        jl.max_strain(a) if jl else None,
                    "substrate_tether_max_strain_ang":
                        tt.max_strain(a) if tt else None,
                    "layer_restraint_max_strain_ang":
                        lr.max_strain(a) if lr else None})
            results[label] = {k: st.get(k) for k in
                              ("status", "relax_route", "route_reason",
                               "energy_eV", "fmax_eV_ang", "steps",
                               "junction_leash_max_strain_ang",
                               "substrate_tether_max_strain_ang",
                               "layer_restraint_max_strain_ang")}
            print(f"  {label:7s} {st['status']:11s} "
                  f"({st.get('relax_route')}) E={st.get('energy_eV')}",
                  flush=True)
    except Exception as exc:
        s = {"name": name, "status": "failed",
             "failure": f"{type(exc).__name__}: {exc}",
             "elapsed_s": float(time.time() - t0)}
        write_json(status_path, s)
        print(f"  [FAILED] {s['failure']}", flush=True)
        return s
    ok = {k: v for k, v in results.items() if v["status"] == "converged"}
    if not ok:
        s = {"name": name, "status": "failed",
             "failure": "no candidate converged", "candidates": results,
             "elapsed_s": float(time.time() - t0)}
        write_json(status_path, s)
        print("  [FAILED] 収束した候補がありません", flush=True)
        return s
    chosen = min(ok, key=lambda k: ok[k]["energy_eV"])
    final = read(os.path.join(work, chosen, "final.traj"))
    final.pbc = [True, True, False]   # 緩和済みの構造と同じ pbc に戻す
    write(os.path.join(work, "final.traj"), final)
    write(os.path.join(work, "final.cif"), final)
    e02b = ok.get("02b", {}).get("energy_eV")
    de = ok[chosen]["energy_eV"] - e02b if e02b is not None else None
    oxide = is_oxide_surface(sidecar, sidecar["symbols"])
    adopt = bool(oxide or (de is not None and de < -ADOPT_DE_EV))
    s = {"name": name, "substrate": substrate,
         "cocatalyst": sidecar["cocatalyst"],
         "status": "converged", "adopt": adopt, "oxide_surface": oxide,
         "chosen": chosen,
         "chosen_relax_route": ok[chosen]["relax_route"],
         "energy_eV": ok[chosen]["energy_eV"],
         "energy_02b_relaxed_eV": e02b, "dE_vs_02b_relaxed_eV": de,
         "candidates": results,
         "settings": {**calcs.settings(),
                      "fmax": force_threshold, "max_steps": maximum_steps,
                      "md": {"thermostat": "Langevin",
                             "temperature_K": temperature,
                             "timestep_fs": time_step,
                             "steps": number_of_steps,
                             "friction_per_fs": friction,
                             "snapshots": number_of_snapshots,
                             "seed": random_seed}},
         # 緩和のときの拘束（層の拘束は、拘束した表面だけ）。吸着の緩和で読む
         "junction_leash": st02b.get("junction_leash"),
         "substrate_tether": st02b.get("substrate_tether"),
         "layer_restraint": st02b.get("layer_restraint"),
         "source": f"loaded/{name}/final.traj",
         "elapsed_s": float(time.time() - t0)}
    write_json(status_path, s)
    print(f"  -> {chosen}: E = {s['energy_eV']:.4f} eV"
          + (f"（緩和し直した構造との差 {de:+.4f} eV）" if de is not None
             else "")
          + f", {s['elapsed_s']:.0f} s"
          + ("" if adopt else " -> 採用しません（後の段階では緩和だけの"
             "構造を使う）"), flush=True)
    return s


def adopt_03b_stripped(substrate, name):
    """
    吸着の計算で見つかった、よりエネルギーの低い表面を採用する

    吸着エネルギーの検査では、吸着構造から吸着種を除いた表面をもう一度緩和している
    （structure/<光触媒>/ads/<名前>/<吸着種>/<サイト>/stripped/。清浄表面と同じ設定、
    同じ拘束）。そのうち最もエネルギーの低いものが、いま使っている表面（採用済みの
    loaded_md の構造、なければ吸着の計算の清浄表面）より ADOPT_DE_EV を超えて低い
    とき、それを新しい loaded_md/<名前> にする（adopt は True）。
    H2 や H2O などが表面から離れた構造（detached_fragments）は、分子が外れた分だけ
    エネルギーが低く見えることがあるので採用しない

    Parameters
    ----------
    substrate : str
        光触媒の名前
    name : str
        表面の名前（<スラブ>_<助触媒>）

    Returns
    -------
    changed : bool
        表面を入れ替えたら True
    """
    ads_dir = os.path.join(step_dir(substrate, "ads"), name)
    found = []
    for p in glob.glob(os.path.join(ads_dir, "*", "*", "stripped",
                                    "status.json")):
        st = read_json(p)
        if st.get("status") == "converged" and st.get("energy_eV") is not None:
            found.append((float(st["energy_eV"]), os.path.dirname(p),
                          st.get("relax_route")))
    if not found:
        print(f"  [03b stripped] {name}: 吸着種を除いて緩和した表面で、"
              f"収束したものがありません",
              flush=True)
        return False
    n_found = len(found)
    detached = []
    d_new = None
    for e_new, d, route in sorted(found):
        gone = detached_fragments(read(os.path.join(d, "final.traj")))
        if not gone:
            d_new = d
            break
        detached.append("/".join(d.split(os.sep)[-3:-1])
                        + "（" + ", ".join(gone) + "）")
    if detached:
        print(f"  [03b stripped] {name}: 分子が表面から離れているので"
              f"採用しません: {'; '.join(detached)}", flush=True)
    if d_new is None:
        print(f"  [03b stripped] {name}: 収束した {n_found} 個すべてで"
              f"分子が離れています -> そのまま", flush=True)
        return False
    work = os.path.join(step_dir(substrate, "loaded_md"), name)
    status_path = os.path.join(work, "status.json")
    s = read_json(status_path) if os.path.isfile(status_path) else {}
    if s.get("status") == "converged" and s.get("adopt", True):
        e_ref, ref = float(s["energy_eV"]), f"02c {s.get('chosen')}"
    else:
        clean = os.path.join(ads_dir, "surface", "status.json")
        if not os.path.isfile(clean):
            return False
        e_ref, ref = float(read_json(clean)["energy_eV"]), \
            "03b clean surface"
    label = "03b-stripped:" + "/".join(d_new.split(os.sep)[-3:-1])
    de = e_new - e_ref
    if de >= -ADOPT_DE_EV:
        print(f"  [03b stripped] {name}: 最も低い {label} は {ref} に対して "
              f"{de:+.3f} eV -> そのまま", flush=True)
        return False
    os.makedirs(work, exist_ok=True)
    final = read(os.path.join(d_new, "final.traj"))
    final.pbc = [True, True, False]   # 緩和済みの構造と同じ pbc に戻す
    write(os.path.join(work, "final.traj"), final)
    write(os.path.join(work, "final.cif"), final)
    st02b = read_json(os.path.join(step_dir(substrate, "loaded"), name,
                                   "status.json"))
    sidecar = read_json(sidecar_path(step_dir(substrate, "loaded_initial"),
                                     name))
    s.setdefault("candidates", {})[label] = {"status": "converged",
                                             "relax_route": route,
                                             "energy_eV": e_new}
    e02b = s.get("energy_02b_relaxed_eV")
    s.update({"name": name, "substrate": substrate,
              "cocatalyst": sidecar["cocatalyst"],
              "status": "converged", "adopt": True, "chosen": label,
              "chosen_relax_route": route, "energy_eV": e_new,
              "dE_vs_02b_relaxed_eV": (e_new - e02b if e02b is not None
                                       else None),
              "replaced": ref, "dE_vs_replaced_eV": de,
              "junction_leash": st02b.get("junction_leash"),
              "substrate_tether": st02b.get("substrate_tether"),
              "layer_restraint": st02b.get("layer_restraint")})
    s.setdefault("source", f"loaded/{name}/final.traj")
    write_json(status_path, s)
    print(f"  [03b stripped] {name}: {label} は {ref} に対して {de:+.3f} eV "
          f"-> 採用", flush=True)
    return True


def rebuild_manifest(substrate, names):
    """結果の一覧（structure/<光触媒>/loaded_md/manifest.csv）を作り直し、そのパスを返す"""
    out_dir = step_dir(substrate, "loaded_md")
    rows = []
    for name in names:
        path = os.path.join(out_dir, name, "status.json")
        if os.path.isfile(path):
            s = read_json(path)
            rows.append({k: s.get(k) for k in MANIFEST_FIELDS})
    path = os.path.join(out_dir, "manifest.csv")
    write_csv(path, rows, MANIFEST_FIELDS)
    return path


def equilibrate_surfaces(substrate, calcs, cocatalysts=None,
                         include_metals=False, use_03b_stripped=False,
                         force_threshold=UMA_FMAX, maximum_steps=MAX_STEPS,
                         redo=False, temperature=DEFAULT_TEMPERATURE_K,
                         time_step=DEFAULT_TIMESTEP_FS,
                         number_of_steps=DEFAULT_MD_STEPS,
                         number_of_snapshots=DEFAULT_SNAPSHOTS,
                         friction=DEFAULT_FRICTION_PER_FS, random_seed=0):
    """
    1つの光触媒について、対象の表面を MD でならし、一覧（manifest.csv）を更新する

    対象は、緩和が収束（converged）した表面のうち酸化物の表面（担持なしと、O を含む
    層すべて）。include_metals が True なら金属の表面も対象にする。
    status.json のある表面は計算しない（redo が True なら MD からやり直す。
    緩和済みの構造を緩和し直した候補 "02b" の結果は残す）

    Parameters
    ----------
    substrate : str
        光触媒の名前
    calcs : eads.calculators.Calculators
        計算機
    cocatalysts : list of str or None
        この助触媒の表面だけを対象にする。None なら絞り込まない
    include_metals : bool
        True なら金属の表面も対象にする
    use_03b_stripped : bool
        True なら各表面について adopt_03b_stripped も実行する
        （吸着の計算のあとで使う）
    force_threshold : float
        緩和を終える力のしきい値 [eV/Å]
    maximum_steps : int
        緩和の最大ステップ数
    redo : bool
        True なら計算済みの表面も計算し直す
    temperature, time_step, number_of_steps, number_of_snapshots, friction, random_seed
        MD の条件（run_md を参照）。number_of_steps は number_of_snapshots の倍数
    """
    if number_of_steps % number_of_snapshots:
        raise SystemExit("MD のステップ数（md_number_of_steps）は、取り出す"
                         "構造の数（md_number_of_snapshots）の倍数にして"
                         "ください")
    cfg.get(substrate)
    mpath = os.path.join(step_dir(substrate, "loaded"), "manifest.csv")
    if not os.path.isfile(mpath):
        print(f"[skip] {substrate}: {mpath} がありません（先に緩和する）")
        return
    init_dir = step_dir(substrate, "loaded_initial")
    names = []
    for r in read_csv(mpath):
        name = r["name"]
        if cocatalysts and r["cocatalyst"] not in cocatalysts:
            continue
        if r["status"] != "converged":
            print(f"[skip] {name}: 緩和の status は {r['status']} です")
            continue
        sc = read_json(sidecar_path(init_dir, name))
        if not include_metals and \
                not is_oxide_surface(sc, sc["symbols"]):
            continue
        names.append(name)
    out_dir = step_dir(substrate, "loaded_md")
    os.makedirs(out_dir, exist_ok=True)
    print(f"{substrate}: 表面 {len(names)} 個: {', '.join(names)}")
    for name in names:
        if redo:
            for f in ("status.json", "md.traj", "md.log"):
                path = os.path.join(out_dir, name, f)
                if os.path.isfile(path):
                    os.remove(path)
            for k in range(1, number_of_snapshots + 1):
                d = os.path.join(
                    out_dir, name,
                    f"md{k * number_of_steps // number_of_snapshots:04d}")
                if os.path.isdir(d):
                    shutil.rmtree(d)
        equilibrate(substrate, name, calcs, force_threshold=force_threshold,
                    maximum_steps=maximum_steps, redo=redo,
                    temperature=temperature, time_step=time_step,
                    number_of_steps=number_of_steps,
                    number_of_snapshots=number_of_snapshots,
                    friction=friction, random_seed=random_seed)
        if use_03b_stripped:
            adopt_03b_stripped(substrate, name)
        rebuild_manifest(substrate, names)
    print(f"\n一覧: {rebuild_manifest(substrate, names)}")


def md_state(substrate):
    """
    表面ごとに、いま採用している構造の記録を返す（表面が差し替えられたかどうかの判定に使う）

    Parameters
    ----------
    substrate : str
        光触媒の名前

    Returns
    -------
    state : dict
        表面の名前 -> (chosen, energy_eV, adopt)。loaded_md/<表面>/status.json の値
    """
    d = step_dir(substrate, "loaded_md")
    out = {}
    if os.path.isdir(d):
        for name in os.listdir(d):
            st = os.path.join(d, name, "status.json")
            if os.path.isfile(st):
                s = read_json(st)
                out[name] = (s.get("chosen"), s.get("energy_eV"),
                             s.get("adopt"))
    return out
