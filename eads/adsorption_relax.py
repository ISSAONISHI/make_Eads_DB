# -*- coding: utf-8 -*-
# 清浄表面・気相の参照分子・吸着構造の緩和と、吸着エネルギーの集計

import os
import shutil
import sys

import numpy as np
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.geometry import find_mic
from ase.io import read

from . import paths
from . import substrates as cfg
from .adsorbates import (ADSORBATE_ORDER, ADSORBATE_REACTION, GAS_REFERENCES,
                         BondWindowLeash, adsorption_energy,
                         build_gas_reference)
from .calculators import MAX_STEPS, UMA_FMAX, relax_with_route
from .paths import read_csv, read_json, step_dir, write_csv, write_json
from .relax import fingerprint
from .surface import ACROSS_VACUUM, recorded_constraints, z_image_text

BOND_SCALE = 1.2            # 結合とみなす距離 = BOND_SCALE x 共有結合半径の和
RECONSTRUCTION_ANG = 1.0    # 表面の再構成とみなす原子の移動量 [Å]
RECON_DE_TOL_EV = 0.1       # エネルギーの検査の許容値 [eV]（stripped_check）
SITE_TYPES = ["top", "bridge", "hollow"]

CANDIDATE_FIELDS = [
    "name", "substrate", "surface", "slab", "cocatalyst", "adsorbate",
    "reaction", "site", "site_type", "site_set", "site_atoms",
    "multiplicity", "leash_reachable", "status", "relax_route",
    "route_reason", "reacted", "reaction_detail", "recon_check",
    "recon_dE_eV", "steps", "fmax_eV_ang", "e_combined_eV", "e_surface_eV",
    "e_ads_eV", "leash_max_strain_ang", "anchor_site_dist_ang",
    "min_ads_surface_dist_ang", "surface_max_disp_ang",
    "surface_disp_gt_0p5", "site_changed", "final_site_atoms",
    "elapsed_s", "failure",
]
BEST_FIELDS = [
    "substrate", "surface", "slab", "cocatalyst", "adsorbate", "reaction",
    "best_site", "site_type", "site_atoms", "multiplicity",
    "leash_reachable", "relax_route", "route_reason", "surface_relax_route",
    "e_ads_eV", "e_combined_eV", "e_surface_eV", "n_candidates",
    "n_converged", "n_reacted", "recon_check", "recon_dE_eV",
    "leash_max_strain_ang", "anchor_site_dist_ang",
    "surface_max_disp_ang", "surface_disp_gt_0p5", "site_changed",
    "final_site_atoms",
]


def relax(atoms, work, calcs, info, leash=None, surface_cons=None,
          force_threshold=UMA_FMAX, maximum_steps=MAX_STEPS, redo=False,
          retry_unconverged=False, retry_failed=False):
    """
    構造を緩和し、拘束のひずみを status.json に記録する

    UMA で緩和する（必要なら MACE を経由する。eads/calculators.py の
    relax_with_route）。記録されるエネルギーに拘束のエネルギーは含まれない

    Parameters
    ----------
    atoms : ase.Atoms
        緩和する構造（拘束は設定済み）
    work : str
        計算のフォルダ
    calcs : eads.calculators.Calculators
        計算機
    info : dict
        status.json に書き込む情報（name など）
    leash : eads.adsorbates.BondWindowLeash or None
        吸着種の拘束。与えると最大のひずみを記録する
    surface_cons : tuple or None
        表面の拘束（接合の拘束, 光触媒の拘束, 層の拘束）。与えるとそれぞれの最大のひずみを記録する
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
    status : dict
        緩和の結果（status.json の内容）
    """
    def report(final):
        out = {}
        if leash is not None:
            out["leash_max_strain_ang"] = leash.max_strain(final)
        if surface_cons is not None:
            junction, tether, layer = surface_cons
            out["junction_leash_max_strain_ang"] = \
                junction.max_strain(final) if junction else None
            out["substrate_tether_max_strain_ang"] = \
                tether.max_strain(final) if tether else None
            if layer is not None:
                out["layer_restraint_max_strain_ang"] = \
                    layer.max_strain(final)
        return out
    return relax_with_route(atoms, work, calcs, info, fmax_uma=force_threshold,
                            max_steps=maximum_steps, redo=redo,
                            retry_unconverged=retry_unconverged,
                            retry_failed=retry_failed, report=report)


def gas_references(calcs, force_threshold=UMA_FMAX, maximum_steps=MAX_STEPS,
                   redo=False, retry_unconverged=False, retry_failed=False):
    """
    気相の参照分子（CO2, H2, H2O）を緩和し、エネルギーを保存する

    structure/gas/<分子>/ で1回だけ計算し、全光触媒で共通に使う
    （structure/gas/gas_references.json）。分子は 14 Å の箱に入れ、周期境界なしで計算する

    Parameters
    ----------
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
    energies : dict
        分子の名前 -> エネルギー [eV]
    """
    os.makedirs(paths.GAS_DIR, exist_ok=True)
    energies = {}
    for name in GAS_REFERENCES:
        work = os.path.join(paths.GAS_DIR, name)
        s = relax(build_gas_reference(name), work, calcs, {"name": name},
                  force_threshold=force_threshold,
                  maximum_steps=maximum_steps, redo=redo,
                  retry_unconverged=retry_unconverged,
                  retry_failed=retry_failed)
        print(f"  気相 {name}: {s['status']} ({s.get('relax_route')}), "
              f"E={s.get('energy_eV')}", flush=True)
        if s["status"] != "converged":
            sys.exit(f"気相の参照分子 {name} が {s['status']} です。{work} "
                     f"を確認してください")
        energies[name] = s["energy_eV"]
    write_json(os.path.join(paths.GAS_DIR, "gas_references.json"), energies)
    return energies


def set_gas_references(fixed_energies=None):
    """
    吸着エネルギーの計算に使う気相の参照エネルギーを決めて保存する

    値が指定された分子はその値（文献の DFT の値）を使い、指定の無い分子は UMA で計算した値
    （structure/gas/<分子>/status.json）を使う。oc22 のタスクは気相分子を学習していないので、
    UMA で計算した気相分子のエネルギーは DFT の値から大きくずれる（H2 で 0.64 eV、H2O で 1.42 eV）。
    使う値は structure/gas/gas_references.json に、出どころは structure/gas/gas_reference_sources.json に保存する

    Parameters
    ----------
    fixed_energies : dict or None
        分子の名前（"CO2", "H2", "H2O"）-> エネルギー [eV]。値が None の分子と、書かれていない分子は UMA の値を使う

    Returns
    -------
    energies : dict
        分子の名前 -> 使うエネルギー [eV]
    """
    fixed_energies = fixed_energies or {}
    unknown = set(fixed_energies) - set(GAS_REFERENCES)
    if unknown:
        sys.exit(f"気相の参照分子ではありません: {sorted(unknown)}"
                 f"（指定できるのは {GAS_REFERENCES}）")
    energies, sources = {}, {}
    for name in GAS_REFERENCES:
        path = os.path.join(paths.GAS_DIR, name, "status.json")
        uma = read_json(path).get("energy_eV") if os.path.isfile(path) \
            else None
        fixed = fixed_energies.get(name)
        if fixed is None and uma is None:
            sys.exit(f"気相の参照分子 {name} のエネルギーがありません。"
                     f"05_adsorption_energy.py で計算するか、settings.py の "
                     f"gas_reference_energies に値を書いてください")
        energies[name] = float(uma if fixed is None else fixed)
        sources[name] = {"energy_eV": energies[name],
                         "source": "uma" if fixed is None else "fixed",
                         "uma_energy_eV": uma}
        print(f"  気相 {name}: E = {energies[name]:.4f} eV "
              + ("（UMA で計算した値）" if fixed is None else
                 "（指定された値" + ("" if uma is None else
                                 f"。UMA の値は {uma:.4f} eV") + "）"),
              flush=True)
    os.makedirs(paths.GAS_DIR, exist_ok=True)
    write_json(os.path.join(paths.GAS_DIR, "gas_references.json"), energies)
    write_json(os.path.join(paths.GAS_DIR, "gas_reference_sources.json"),
               sources)
    return energies


def surface_constraints(surface_dir, no_junction_leash=False,
                        no_substrate_tether=False):
    """
    表面の緩和（03_cocatalyst.py）で使った拘束を、その status.json から作り直す

    Parameters
    ----------
    surface_dir : str
        表面の構造があるフォルダ（status.json を含む）
    no_junction_leash : bool
        True なら接合の拘束を使わない（検証用）
    no_substrate_tether : bool
        True なら光触媒の拘束を使わない（検証用）

    Returns
    -------
    surface_cons : tuple
        （接合の拘束, 光触媒の拘束, 層の拘束）。無いものは None
    """
    return recorded_constraints(os.path.join(surface_dir, "status.json"),
                                no_junction_leash, no_substrate_tether)


def _finished(status_path):
    """status.json があり、計算の途中（running）でなければ True を返す"""
    if not os.path.isfile(status_path):
        return False
    try:
        return read_json(status_path).get("status") != "running"
    except Exception:
        return False


def stale_surfaces(substrate, surfaces, manifest):
    """
    計算が必要な表面を選ぶ（清浄表面が未計算か古い表面と、終わっていない吸着構造がある表面）

    清浄表面が、吸着構造の作成（04_adsorption_sites.py）がいま使っている構造とは別の構造から
    計算されていた場合は、その表面の古い結果のフォルダを削除する

    Parameters
    ----------
    substrate : str
        光触媒の名前
    surfaces : list of str
        調べる表面の名前
    manifest : list of dict
        吸着構造の一覧（ads_initial/manifest.csv）

    Returns
    -------
    out : list of str
        計算が必要な表面の名前
    """
    in_dir = step_dir(substrate, "ads_initial")
    out_dir = step_dir(substrate, "ads")
    out = []
    for surface in surfaces:
        rows = [r for r in manifest if r["surface"] == surface]
        if not rows:
            continue
        sc = read_json(os.path.join(in_dir, surface, rows[0]["adsorbate"],
                                    f"{rows[0]['site']}.json"))
        src_rel = sc["surface_source"]
        fp = fingerprint(os.path.join(paths.STRUCTURE_DIR, src_rel))
        st_path = os.path.join(out_dir, surface, "surface", "status.json")
        if os.path.isfile(st_path):
            st = read_json(st_path)
            if st.get("source") == src_rel and \
                    st.get("source_fingerprint", fp) == fp:
                if all(_finished(os.path.join(out_dir, surface,
                                              r["adsorbate"], r["site"],
                                              "status.json"))
                       for r in rows):
                    continue
                print(f"[unfinished] {surface}: 続きから計算します",
                      flush=True)
                out.append(surface)
                continue
            old = os.path.join(out_dir, surface)
            print(f"[stale] {surface}: {st.get('source')} から計算されて"
                  f"いますが、現在の表面は {src_rel} です。{old} を削除します",
                  flush=True)
            shutil.rmtree(old)
        out.append(surface)
    return out


def surface_atoms_obj(source, fixed, surface_cons):
    """表面の構造を読み込み、固定する原子と表面の拘束を設定して返す"""
    atoms = read(source)
    atoms.set_constraint([FixAtoms(indices=sorted(fixed))]
                         + [c.copy() for c in surface_cons if c])
    atoms.pbc = True
    return atoms


def run_surface(substrate, surface, cands, calcs, skip_unreachable=False,
                no_junction_leash=False, no_substrate_tether=False,
                force_threshold=UMA_FMAX, maximum_steps=MAX_STEPS, redo=False,
                retry_unconverged=False, retry_failed=False):
    """
    1つの表面について、清浄表面と吸着構造を緩和する（structure/<光触媒>/ads/<表面>/）

    清浄表面は吸着構造の作成に使った表面から始め、底の原子の固定と、表面の緩和で使った拘束
    （接合の拘束・光触媒の拘束）をかける。吸着構造にはさらに吸着種の拘束（吸着種と吸着サイトの
    原子の距離 1.0〜2.0 Å、分子内の結合長）をかける。周期境界は3方向とも有効。
    清浄表面が収束しなければ、その表面の吸着構造は計算しない

    Parameters
    ----------
    substrate : str
        光触媒の名前
    surface : str
        表面の名前
    cands : list of dict
        吸着構造（'traj': 初期構造のファイル, 'sidecar': その情報）
    calcs : eads.calculators.Calculators
        計算機
    skip_unreachable : bool
        True なら、吸着種の拘束を初期構造で満たせないサイト（leash_reachable が False）を計算しない
    no_junction_leash : bool
        True なら接合の拘束を使わない（検証用）
    no_substrate_tether : bool
        True なら光触媒の拘束を使わない（検証用）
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
    """
    out_dir = step_dir(substrate, "ads")
    first = cands[0]["sidecar"]
    work = os.path.join(out_dir, surface, "surface")
    source = os.path.join(paths.STRUCTURE_DIR, first["surface_source"])
    fp = fingerprint(source)
    old_path = os.path.join(work, "status.json")
    if os.path.isfile(old_path):
        old = read_json(old_path)
        if old.get("source") != first["surface_source"] or \
                old.get("source_fingerprint", fp) != fp:
            sys.exit(f"{work} は、現在の吸着構造が使っている表面 "
                     f"({first['surface_source']}) とは別の表面 "
                     f"({old.get('source')}) から計算されています。"
                     f"{os.path.join(out_dir, surface)} を削除してから実行し"
                     f"直してください（または settings.py の "
                     f"adsorption_energy_stale_only を True にしてください）")
    surface_cons = surface_constraints(os.path.dirname(source),
                                       no_junction_leash, no_substrate_tether)
    atoms = surface_atoms_obj(source, first["fixed_indices"], surface_cons)
    s = relax(atoms, work, calcs,
              {"name": f"{surface}/surface", "surface": surface,
               "source": first["surface_source"],
               "source_fingerprint": fp},
              surface_cons=surface_cons, force_threshold=force_threshold,
              maximum_steps=maximum_steps, redo=redo,
              retry_unconverged=retry_unconverged, retry_failed=retry_failed)
    print(f"\n=== {surface}: 清浄表面 {s['status']} "
          f"({s.get('relax_route')}), E={s.get('energy_eV')}", flush=True)
    if s["status"] != "converged":
        print(f"  [skip] {surface} への吸着: 清浄表面が収束していません",
              flush=True)
        return
    for c in cands:
        sc = c["sidecar"]
        if skip_unreachable and not sc["leash_reachable"]:
            continue
        work = os.path.join(out_dir, surface, sc["adsorbate"], sc["site"])
        atoms = read(c["traj"])
        if atoms.get_chemical_symbols() != sc["symbols"]:
            raise RuntimeError(f"{c['traj']}: 元素の並びが json の記録と"
                               f"違います")
        leash = BondWindowLeash(sc["leash_pairs"], sc["leash_k"])
        atoms.set_constraint([FixAtoms(indices=sorted(sc["fixed_indices"])),
                              leash]
                             + [k.copy() for k in surface_cons if k])
        atoms.pbc = True
        r = relax(atoms, work, calcs, {"name": sc["name"]},
                  leash=leash, surface_cons=surface_cons,
                  force_threshold=force_threshold,
                  maximum_steps=maximum_steps, redo=redo,
                  retry_unconverged=retry_unconverged,
                  retry_failed=retry_failed)
        print(f"  {sc['adsorbate']:5s} {sc['site']:16s} {r['status']:11s} "
              f"({r.get('relax_route')}) steps={r.get('steps')} "
              f"E={r.get('energy_eV')}", flush=True)
        if r["status"] == "failed":
            print(f"    [FAILED] {r.get('failure')}", flush=True)


def anchor_geometry(final_traj, sc):
    """
    緩和後の吸着種と表面の距離を返す

    Parameters
    ----------
    final_traj : str
        緩和後の吸着構造
    sc : dict
        吸着構造の情報（ads_initial の json）

    Returns
    -------
    d_site : list of float
        吸着種の結合原子と、吸着サイトの各原子との距離 [Å]
    d_min : float
        吸着種の原子と表面の原子の最短距離 [Å]
    """
    atoms = read(final_traj)
    a = sc["anchor_index"]
    n = sc["n_surface"]
    d_site = [float(atoms.get_distance(i, a, mic=True))
              for i in sc["site_atoms"]]
    d_min = min(float(atoms.get_distances(i, list(range(n)), mic=True).min())
                for i in range(n, len(atoms)))
    return d_site, d_min


def reaction_check(final_traj, clean_traj, sc):
    """
    緩和後の構造から、吸着種が表面と反応したか・表面が再構成したかを調べる

    結合の判定は、距離が BOND_SCALE (1.2) x 共有結合半径の和より短いこと。
    - 吸着種の原子が表面の O か H と結合していれば反応とする
      （吸着種 H の結合原子が表面の O と結合している場合は除く）
    - ある原子が、z 方向の周期像の別の原子から 6 Å（UMA のグラフのカットオフ）より近い場合も
      反応とする（原子が真空を通り抜けてスラブの底面に付いた構造。"contact across the vacuum"）
    - 固定していない表面の原子（H 以外）が清浄表面から RECONSTRUCTION_ANG (1.0 Å) より
      大きく動いていれば moved に記録する。この場合に反応とするかどうかは、
      エネルギーの検査（check_reconstructions）で決める

    Parameters
    ----------
    final_traj : str
        緩和後の吸着構造
    clean_traj : str
        緩和後の清浄表面
    sc : dict
        吸着構造の情報（ads_initial の json）

    Returns
    -------
    bond : str
        結合と真空越しの接触の一覧（無ければ空文字）
    moved : str
        大きく動いた表面の原子の説明（無ければ空文字）
    """
    atoms = read(final_traj)
    clean = read(clean_traj)
    n = sc["n_surface"]
    sym = atoms.get_chemical_symbols()
    bonds = []
    for i in range(n, len(atoms)):
        d = atoms.get_distances(i, list(range(n)), mic=True)
        for j in np.where(d < BOND_SCALE * (covalent_radii[atoms.numbers[i]]
                                            + covalent_radii[atoms.numbers[
                                                :n]]))[0]:
            if sym[j] not in ("O", "H"):
                continue
            if sc["adsorbate"] == "H" and i == sc["anchor_index"] \
                    and sym[j] == "O":
                continue
            bonds.append(f"{sym[i]}{i}-{sym[j]}{j} {d[j]:.2f} A")
    across = z_image_text(atoms)
    if across:
        bonds.append(f"{ACROSS_VACUUM}: {across}")
    free = np.ones(n, dtype=bool)
    free[sc["fixed_indices"]] = False
    disp, _ = find_mic(atoms.positions[:n] - clean.positions, atoms.cell,
                       atoms.pbc)
    # H は除く: OH 基が向きを変えるだけで H は約 1 Å 動く（反応ではない）。
    # 吸着種に H を取られた場合は、上の結合の判定で見つかる
    heavy = np.array([x != "H" for x in sym[:n]])
    moved = np.where(free & heavy & (np.linalg.norm(disp, axis=1)
                                     > RECONSTRUCTION_ANG))[0]
    moved_txt = ""
    if len(moved):
        k = moved[np.argmax(np.linalg.norm(disp[moved], axis=1))]
        moved_txt = (f"{len(moved)} surface non-H atom(s) moved > "
                     f"{RECONSTRUCTION_ANG} A (max {sym[k]}{k} "
                     f"{np.linalg.norm(disp[k]):.2f} A)")
    return "; ".join(bonds), moved_txt


def quality_flags(final_traj, clean_traj, sc):
    """
    緩和後の構造の品質の印を返す（最安定サイトの選択には使わない）

    Parameters
    ----------
    final_traj : str
        緩和後の吸着構造
    clean_traj : str
        緩和後の清浄表面
    sc : dict
        吸着構造の情報（ads_initial の json）

    Returns
    -------
    flags : dict
        surface_max_disp_ang : 固定していない表面の原子（全元素）の、清浄表面からの最大の移動量 [Å]
        surface_disp_gt_0p5 : それが 0.5 Å を超えるか。0.5 Å は CatBench (Moon et al.,
            Cell Rep. Phys. Sci. 6, 102968 (2025), Table 4) の、非物理的な緩和とみなす移動量の
            しきい値（CatBench では DFT で緩和した構造から始めた場合に使われている）
        final_site_atoms : 緩和後に吸着種の結合原子と結合している表面の原子
            （BOND_SCALE x 共有結合半径の和）
        site_changed : final_site_atoms が初期構造の吸着サイトの原子を全部は含まない
            （吸着種がサイトを離れた）なら True。CatBench の吸着種の移動の判定
            （DFT で緩和した構造からの結合長の変化 20 %）は、初期構造が配置の推定にすぎないので使わない
    """
    atoms = read(final_traj)
    clean = read(clean_traj)
    n = sc["n_surface"]
    free = np.ones(n, dtype=bool)
    free[sc["fixed_indices"]] = False
    disp, _ = find_mic(atoms.positions[:n] - clean.positions, atoms.cell,
                       atoms.pbc)
    dmax = float(np.linalg.norm(disp, axis=1)[free].max())
    a = sc["anchor_index"]
    d = atoms.get_distances(a, list(range(n)), mic=True)
    lim = BOND_SCALE * (covalent_radii[atoms.numbers[a]]
                        + covalent_radii[atoms.numbers[:n]])
    bonded = [int(j) for j in np.where(d < lim)[0]]
    sym = atoms.get_chemical_symbols()
    return {"surface_max_disp_ang": f"{dmax:.3f}",
            "surface_disp_gt_0p5": dmax > 0.5,
            "site_changed": not set(sc["site_atoms"]) <= set(bonded),
            "final_site_atoms": " ".join(f"{sym[j]}@{j}" for j in bonded)}


def stripped_check(site_dir, e_clean):
    """
    エネルギーの検査の結果を読む（<site_dir>/stripped）

    吸着種を取り除いた表面を緩和し直したエネルギーが、清浄表面より RECON_DE_TOL_EV (0.1 eV)
    を超えて低ければ不合格（表面がより安定な別の構造に再構成している）

    Parameters
    ----------
    site_dir : str
        吸着構造の計算のフォルダ
    e_clean : float or None
        清浄表面のエネルギー [eV]

    Returns
    -------
    verdict : str
        'passed'（合格）/ 'rejected'（不合格）/ 'not checked'（未検査）
    de : float or None
        E(吸着種を除いて緩和した表面) - E(清浄表面) [eV]
    """
    path = os.path.join(site_dir, "stripped", "status.json")
    if not os.path.isfile(path):
        return "not checked", None
    st = read_json(path)
    if st.get("status") != "converged" or e_clean is None:
        return "not checked", None
    de = float(st["energy_eV"]) - float(e_clean)
    return ("passed" if de >= -RECON_DE_TOL_EV else "rejected"), de


def candidate_rows(substrate):
    """
    計算済みの吸着構造の一覧（candidates.csv の行）を作る

    吸着エネルギー（計算水素電極の参照。ゼロ点エネルギー・エントロピー・-eU の項は含まない）:
    E_ads = E(表面 + 吸着種) - E(表面) - E_ref(CO2, H2, H2O)

    Parameters
    ----------
    substrate : str
        光触媒の名前

    Returns
    -------
    rows : list of dict
        candidates.csv の行
    meta : list of dict
        各行について、エネルギーの検査（check_reconstructions）に必要な情報
    """
    in_dir = step_dir(substrate, "ads_initial")
    out_dir = step_dir(substrate, "ads")
    gas_path = os.path.join(paths.GAS_DIR, "gas_references.json")
    gas = read_json(gas_path) if os.path.isfile(gas_path) else None
    rows, meta = [], []
    for c in read_csv(os.path.join(in_dir, "manifest.csv")):
        surface, ads, site = c["surface"], c["adsorbate"], c["site"]
        site_dir = os.path.join(out_dir, surface, ads, site)
        st_path = os.path.join(site_dir, "status.json")
        surf_path = os.path.join(out_dir, surface, "surface", "status.json")
        if not os.path.isfile(st_path) or not os.path.isfile(surf_path):
            continue
        st = read_json(st_path)
        sc = read_json(os.path.join(in_dir, surface, ads, f"{site}.json"))
        surf = read_json(surf_path)
        row = {k: c.get(k) for k in CANDIDATE_FIELDS if k in c}
        row.update({"substrate": substrate,
                    "reaction": ADSORBATE_REACTION[ads],
                    "status": st["status"],
                    "relax_route": st.get("relax_route"),
                    "route_reason": st.get("route_reason"),
                    "steps": st.get("steps"),
                    "fmax_eV_ang": st.get("fmax_eV_ang"),
                    "e_combined_eV": st.get("energy_eV"),
                    "e_surface_eV": surf.get("energy_eV"),
                    "leash_max_strain_ang": st.get("leash_max_strain_ang"),
                    "elapsed_s": st.get("elapsed_s"),
                    "failure": st.get("failure")})
        bond = moved = ""
        if st["status"] in ("converged", "unconverged"):
            final_traj = os.path.join(site_dir, "final.traj")
            d_site, d_min = anchor_geometry(final_traj, sc)
            bond, moved = reaction_check(
                final_traj, os.path.join(out_dir, surface, "surface",
                                         "final.traj"), sc)
            verdict, de = ("", None)
            if moved:
                verdict, de = stripped_check(site_dir, surf.get("energy_eV"))
            row["recon_check"] = verdict
            row["recon_dE_eV"] = de
            row["reacted"] = bool(bond) or (bool(moved)
                                            and verdict != "passed")
            row["reaction_detail"] = "; ".join(
                x for x in (bond, moved and f"{moved} [energy test: "
                            f"{verdict}" + (f", dE {de:+.3f} eV" if de
                                            is not None else "") + "]")
                if x)
            row["anchor_site_dist_ang"] = " ".join(f"{d:.3f}" for d in d_site)
            row["min_ads_surface_dist_ang"] = f"{d_min:.3f}"
            row.update(quality_flags(
                final_traj, os.path.join(out_dir, surface, "surface",
                                         "final.traj"), sc))
        if gas and st.get("energy_eV") is not None and \
                surf.get("status") == "converged":
            row["e_ads_eV"] = adsorption_energy(ads, st["energy_eV"],
                                                surf["energy_eV"], gas)
        rows.append(row)
        meta.append({"site_dir": site_dir, "sidecar": sc, "bond": bond,
                     "moved": moved})
    return rows, meta


def check_reconstructions(substrate, calcs, no_junction_leash=False,
                          no_substrate_tether=False, maximum_steps=MAX_STEPS,
                          redo=False, retry_unconverged=False,
                          retry_failed=False):
    """
    表面の原子が大きく動いた吸着構造に、エネルギーの検査を行う（最安定サイトの決定に必要な分だけ）

    検査: 緩和後の吸着構造から吸着種を取り除いた表面を、清浄表面と同じ設定で緩和し直す
    （<サイト>/stripped/。力のしきい値は UMA の既定値）。判定は stripped_check。
    表面 x 吸着種ごとに、収束していて吸着種と表面の O / H との結合が無い候補を E_ads の低い順に調べ、
    表面の原子が動いていない候補か、検査に合格した候補が見つかれば、それが最安定サイトなので
    そこで終える

    Parameters
    ----------
    substrate : str
        光触媒の名前
    calcs : eads.calculators.Calculators
        計算機
    no_junction_leash : bool
        True なら接合の拘束を使わない（検証用）
    no_substrate_tether : bool
        True なら光触媒の拘束を使わない（検証用）
    maximum_steps : int
        緩和の最大ステップ数
    redo : bool
        True なら以前の結果を無視して計算し直す
    retry_unconverged : bool
        True なら未収束の構造を続きから計算する
    retry_failed : bool
        True なら失敗した構造を計算し直す
    """
    rows, meta = candidate_rows(substrate)
    groups = {}
    for r, m in zip(rows, meta):
        if r["status"] == "converged" and r.get("e_ads_eV") is not None \
                and not m["bond"]:
            groups.setdefault((r["surface"], r["adsorbate"]), []).append(
                (r, m))
    n_run = 0
    cons_cache = {}
    for (surface, ads), cands in sorted(groups.items()):
        for r, m in sorted(cands, key=lambda x: x[0]["e_ads_eV"]):
            if not m["moved"] or r["recon_check"] == "passed":
                break
            if r["recon_check"] == "rejected":
                continue
            sc = m["sidecar"]
            src_dir = os.path.dirname(os.path.join(paths.STRUCTURE_DIR,
                                                   sc["surface_source"]))
            if src_dir not in cons_cache:
                cons_cache[src_dir] = surface_constraints(
                    src_dir, no_junction_leash, no_substrate_tether)
            surface_cons = cons_cache[src_dir]
            part = read(os.path.join(m["site_dir"], "final.traj"))
            part = part[:sc["n_surface"]]
            part.set_constraint([FixAtoms(indices=sorted(
                sc["fixed_indices"]))] + [c.copy() for c in surface_cons
                                          if c])
            part.pbc = True
            relax(part, os.path.join(m["site_dir"], "stripped"), calcs,
                  {"name": f"{sc['name']}/stripped",
                   "source": f"{sc['name']}/final.traj"},
                  surface_cons=surface_cons, force_threshold=UMA_FMAX,
                  maximum_steps=maximum_steps, redo=redo,
                  retry_unconverged=retry_unconverged,
                  retry_failed=retry_failed)
            n_run += 1
            verdict, de = stripped_check(m["site_dir"], r["e_surface_eV"])
            print(f"  [energy test] {sc['name']}: {verdict}"
                  + (f", dE {de:+.3f} eV" if de is not None else ""),
                  flush=True)
            if verdict == "passed":
                break
    print(f"エネルギーの検査: 表面の緩和 {n_run} 件", flush=True)


def summarize(substrate):
    """
    吸着エネルギーをまとめる（structure/<光触媒>/ads/ の candidates.csv と best_sites.csv）

    candidates.csv は計算済みの吸着構造の全部。best_sites.csv は表面 x 吸着種ごとの最安定サイトで、
    収束していて反応していない候補のうち E_ads が最も低いもの

    Parameters
    ----------
    substrate : str
        光触媒の名前
    """
    out_dir = step_dir(substrate, "ads")
    rows, _ = candidate_rows(substrate)
    write_csv(os.path.join(out_dir, "candidates.csv"), rows,
              CANDIDATE_FIELDS)
    best = []
    groups = {}
    for r in rows:
        groups.setdefault((r["surface"], r["adsorbate"]), []).append(r)
    for (surface, ads), rs in groups.items():
        ok = [r for r in rs if r["status"] == "converged"
              and not r.get("reacted") and r.get("e_ads_eV") is not None]
        if not ok:
            continue
        b = min(ok, key=lambda r: r["e_ads_eV"])
        surf = read_json(os.path.join(out_dir, surface, "surface",
                                      "status.json"))
        best.append({"substrate": substrate, "surface": surface,
                     "slab": b["slab"], "cocatalyst": b["cocatalyst"],
                     "adsorbate": ads, "reaction": b["reaction"],
                     "best_site": b["site"], "site_type": b["site_type"],
                     "site_atoms": b["site_atoms"],
                     "multiplicity": b.get("multiplicity"),
                     "leash_reachable": b.get("leash_reachable"),
                     "relax_route": b.get("relax_route"),
                     "route_reason": b.get("route_reason"),
                     "surface_relax_route": surf.get("relax_route"),
                     "e_ads_eV": b["e_ads_eV"],
                     "e_combined_eV": b["e_combined_eV"],
                     "e_surface_eV": b["e_surface_eV"],
                     "n_candidates": len(rs),
                     "n_converged": sum(r["status"] == "converged"
                                        for r in rs),
                     "n_reacted": sum(bool(r.get("reacted")) for r in rs),
                     "recon_check": b.get("recon_check"),
                     "recon_dE_eV": b.get("recon_dE_eV"),
                     "leash_max_strain_ang": b["leash_max_strain_ang"],
                     "anchor_site_dist_ang": b["anchor_site_dist_ang"],
                     "surface_max_disp_ang": b.get("surface_max_disp_ang"),
                     "surface_disp_gt_0p5": b.get("surface_disp_gt_0p5"),
                     "site_changed": b.get("site_changed"),
                     "final_site_atoms": b.get("final_site_atoms")})
    order = {a: i for i, a in enumerate(ADSORBATE_ORDER)}
    best.sort(key=lambda r: (r["surface"], order[r["adsorbate"]]))
    path = os.path.join(out_dir, "best_sites.csv")
    write_csv(path, best, BEST_FIELDS)
    print(f"\n{substrate}: 吸着構造 {len(rows)} 件 -> "
          f"{os.path.join(out_dir, 'candidates.csv')}; 表面 x 吸着種 "
          f"{len(groups)} 組のうち {len(best)} 組 -> {path}")


def run_substrate(sub, calcs, surfaces=None, adsorbates=ADSORBATE_ORDER,
                  site_types=SITE_TYPES, stale_only=False, summary_only=False,
                  check_only=False, only_retry=False, skip_unreachable=False,
                  no_junction_leash=False, no_substrate_tether=False,
                  force_threshold=UMA_FMAX, maximum_steps=MAX_STEPS,
                  redo=False, retry_unconverged=False, retry_failed=False):
    """
    1つの光触媒について、吸着構造を緩和し、吸着エネルギーをまとめる

    表面ごとに清浄表面と吸着構造を緩和し（run_surface）、エネルギーの検査
    （check_reconstructions）のあと、candidates.csv と best_sites.csv を書く（summarize）。
    計算済みの構造は飛ばし、途中で止まった構造は続きから計算する

    Parameters
    ----------
    sub : str
        光触媒の名前
    calcs : eads.calculators.Calculators or None
        計算機（summary_only が True のときは使わないので None でよい）
    surfaces : list of str or None
        計算する表面の名前。None なら吸着構造の一覧（ads_initial/manifest.csv）の全部
    adsorbates : list of str
        計算する吸着種
    site_types : list of str
        計算する吸着サイトの種類（'top', 'bridge', 'hollow'）
    stale_only : bool
        True なら、清浄表面が未計算か古い表面（古い結果は削除する）と、終わっていない吸着構造が
        ある表面だけを計算する
    summary_only : bool
        True なら計算をせず、candidates.csv と best_sites.csv だけを作り直す
    check_only : bool
        True なら吸着構造を緩和せず、エネルギーの検査と集計だけを行う
    only_retry : bool
        True なら、retry_unconverged / retry_failed で指定した状態の構造だけを計算する
    skip_unreachable : bool
        True なら、吸着種の拘束を初期構造で満たせないサイトを計算しない
    no_junction_leash : bool
        True なら接合の拘束を使わない（検証用）
    no_substrate_tether : bool
        True なら光触媒の拘束を使わない（検証用）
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
    """
    cfg.get(sub)
    relax_options = {"maximum_steps": maximum_steps, "redo": redo,
                     "retry_unconverged": retry_unconverged,
                     "retry_failed": retry_failed}
    in_dir = step_dir(sub, "ads_initial")
    mpath = os.path.join(in_dir, "manifest.csv")
    if not os.path.isfile(mpath):
        print(f"[skip] {sub}: {mpath} がありません"
              f"（先に 04_adsorption_sites.py を実行してください）")
        return
    os.makedirs(step_dir(sub, "ads"), exist_ok=True)
    if summary_only:
        summarize(sub)
        return
    manifest = read_csv(mpath)
    all_surfaces = sorted({r["surface"] for r in manifest})
    surfaces = surfaces or all_surfaces
    unknown = [s for s in surfaces if s not in all_surfaces]
    if unknown:
        sys.exit(f"{sub} の吸着構造の一覧（manifest.csv）に無い表面です: "
                 f"{unknown}")
    if check_only:
        check_reconstructions(sub, calcs, no_junction_leash,
                              no_substrate_tether, **relax_options)
        summarize(sub)
        return
    if stale_only:
        surfaces = stale_surfaces(sub, surfaces, manifest)
        print(f"計算が必要な表面 {len(surfaces)} 個: "
              f"{', '.join(surfaces) or '-'}", flush=True)
    retry = ({"unconverged"} if retry_unconverged else set()) | \
        ({"failed"} if retry_failed else set())
    if only_retry and not retry:
        sys.exit("adsorption_energy_only_retry を使うには、settings.py の "
                 "retry_unconverged か retry_failed を True にしてください")
    work = {}
    out_dir = step_dir(sub, "ads")
    for r in manifest:
        if r["surface"] not in surfaces or r["adsorbate"] not in \
                adsorbates or r["site_type"] not in site_types:
            continue
        if only_retry:
            st = os.path.join(out_dir, r["surface"], r["adsorbate"],
                              r["site"], "status.json")
            if not (os.path.isfile(st)
                    and read_json(st).get("status") in retry):
                continue
        base = os.path.join(in_dir, r["surface"], r["adsorbate"], r["site"])
        work.setdefault(r["surface"], []).append(
            {"traj": base + ".traj", "sidecar": read_json(base + ".json")})
    n = sum(len(v) for v in work.values())
    print(f"{sub}: 吸着構造 {n} 件（表面 {len(work)} 個）"
          + (f"、状態 {sorted(retry)}" if only_retry else ""),
          flush=True)
    for surface in surfaces:
        if surface in work:
            run_surface(sub, surface, work[surface], calcs, skip_unreachable,
                        no_junction_leash, no_substrate_tether,
                        force_threshold=force_threshold, **relax_options)
            if not (only_retry or stale_only):
                summarize(sub)
    check_reconstructions(sub, calcs, no_junction_leash, no_substrate_tether,
                          **relax_options)
    summarize(sub)
