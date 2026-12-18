# -*- coding: utf-8 -*-
# 採用された吸着構造を、吸着種の拘束（leash）の一部または全部を外してもう一度緩和する道具
# （診断用。05_adsorption_energy.py の結果と DB は変えない）
# 使い方（uma_env）: python tools\release_adsorbate.py --substrates NaTaO3 --cocatalysts Fe Pt Au
#                    python tools\release_adsorbate.py --all --cocatalysts all
#                    python tools\release_adsorbate.py --all --cocatalysts all --adsorbates CO2 COOH CO
#                    python tools\release_adsorbate.py --all --cocatalysts all --summary-only

import argparse
import os
import sys
import time

import numpy as np
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.io import read

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eads import substrates as cfg  # noqa: E402
from eads.adsorbates import (ADSORBATE_INTRA_BONDS,  # noqa: E402
                             ADSORBATE_ORDER, BondWindowLeash,
                             adsorption_energy, build_adsorbate)
from eads.calculators import (MAX_STEPS, UMA_FMAX, Calculators,  # noqa: E402
                              relax_with_route)
from eads.paths import (DB_DIR, GAS_DIR, STRUCTURE_DIR, read_csv,  # noqa: E402
                        read_json, step_dir, substrate_dir, write_csv)
from eads.surface import recorded_constraints, z_image_text  # noqa: E402

BOND_SCALE = 1.2  # 距離が共有結合半径の和のこの倍数より小さければ結合とみなす（O-O では 1.58 Å）
# 吸着種の leash の外し方
#   oo     吸着種の2つの O の間の窓だけを外す（結合原子とサイトの間の窓、吸着種の中のほかの窓は残す）。OOH で使う
#   intra  吸着種の中の結合の窓（ADSORBATE_INTRA_BONDS）をすべて外す（結合原子とサイトの間の窓は残す）。OOH 以外で使う
#   all    吸着種の leash をすべて外す
VARIANTS = ("oo", "intra", "all")


def variants_for(adsorbate):
    """吸着種に使う外し方を返す（OOH は oo と all、ほかは intra と all）"""
    return ("oo", "all") if adsorbate == "OOH" else ("intra", "all")



# structure/<光触媒>/ads_release/summary.csv の列（1回の緩和が1行）
#   d_OO_start / d_OO_final   吸着種の2つの O の距離（緩和の前 / 後）
#   oo_bonded_final           d_OO_final が BOND_SCALE x 共有結合半径の和より小さいか
#   d_OH_final                吸着種の H と O の距離のうち最も短いもの
#   leash_strain_start        出発構造での、05_adsorption_energy.py の吸着種の leash のひずみ
#   dE_release_eV             E(緩和後) - E(出発構造。05_adsorption_energy.py が記録した値)
#   e_ads_start_eV / e_ads_final_eV   緩和の前 / 後の吸着エネルギー
#   e_ads_O_plus_OH_eV        同じ表面の E_ads(O) + E_ads(OH)（最安定サイト。別々に吸着した O と OH は OOH と同じ基準になる）。OOH のみ
#   d_intra_start / d_intra_final   吸着種の中の結合（ADSORBATE_INTRA_BONDS）の距離（緩和の前 / 後）
#   intact_final              吸着種の中の結合がすべて BOND_SCALE x 共有結合半径の和より短いか
#   broken_final              切れた吸着種の中の結合
#   bonds_final               吸着種の原子と表面の原子の結合（1.2 x）
#   across_vacuum             真空をまたいだ接触（eads/surface.py）
FIELDS = ["substrate", "surface", "cocatalyst", "adsorbate", "site",
          "variant", "status", "relax_route", "steps", "fmax_eV_ang",
          "d_OO_start", "d_OO_final", "oo_bonded_final", "d_OH_final",
          "d_intra_start", "d_intra_final", "intact_final", "broken_final",
          "leash_strain_start", "leash_strain_kept_final", "dE_release_eV",
          "e_ads_start_eV", "e_ads_final_eV", "e_ads_O_plus_OH_eV",
          "bonds_final", "across_vacuum", "elapsed_s", "failure"]
# db/ooh_release.csv の列（全光触媒、1表面が1行）
#   ooh_class   "kept": どちらの外し方でも O-O が結合したまま, "split": どちらでも O-O が切れた,
#               "depends": 外し方によって違う（どちらかが無い、または収束していないときは空）
CLASS_FIELDS = ["substrate", "surface", "cocatalyst", "site", "ooh_class",
                "d_OO_start", "leash_strain_start", "d_OO_oo", "d_OO_all",
                "e_ads_start_eV", "e_ads_oo_eV", "e_ads_all_eV",
                "e_ads_O_plus_OH_eV"]
# db/<吸着種>_release.csv の列（OOH 以外。全光触媒、1表面が1行）
#   release_class  "kept": どちらの外し方でも吸着種の中の結合がすべて残った, "split": どちらでも切れた,
#                  "depends": 外し方によって違う（どちらかが無い、または収束していないときは空）
RELEASE_CLASS_FIELDS = ["substrate", "surface", "cocatalyst", "adsorbate",
                        "site", "release_class", "d_intra_start",
                        "leash_strain_start", "d_intra_intra", "d_intra_all",
                        "broken_intra", "broken_all", "e_ads_start_eV",
                        "e_ads_intra_eV", "e_ads_all_eV"]


def release_dir(substrate):
    """structure/<光触媒>/ads_release/ のパスを返す"""
    return os.path.join(substrate_dir(substrate), "ads_release")


def ads_oxygens(atoms, n_surface):
    """吸着種の O 原子の番号を返す"""
    return [i for i in range(n_surface, len(atoms))
            if atoms.symbols[i] == "O"]


def kept_pairs(sidecar, variant, symbols):
    """
    吸着構造の情報ファイル（04_adsorption_sites.py が作る）の leash の組のうち、外し方 variant で残すものを返す

    Parameters
    ----------
    sidecar : dict
        吸着構造の情報ファイルの内容
    variant : str
        外し方（"oo", "intra", "all"）
    symbols : list of str
        全原子の元素記号

    Returns
    -------
    pairs : list of tuple
        残す組 (i, j, 下限, 上限)
    """
    n = sidecar["n_surface"]
    if variant == "all":
        return []
    out = []
    for (i, j, lo, hi) in sidecar["leash_pairs"]:
        both_ads = i >= n and j >= n
        if both_ads and variant == "intra":
            continue
        if both_ads and symbols[i] == "O" and symbols[j] == "O":
            continue
        out.append((i, j, lo, hi))
    return out


def geometry(atoms, n_surface):
    """
    吸着種の形を返す

    Returns
    -------
    d_oo : float or None
        吸着種の2つの O の距離 [Å]（O が2つでなければ None）
    d_oh : float or None
        吸着種の H と O の距離のうち最も短いもの [Å]
    bonds : str
        吸着種の原子と表面の原子の結合の一覧
    """
    o = ads_oxygens(atoms, n_surface)
    h = [i for i in range(n_surface, len(atoms)) if atoms.symbols[i] == "H"]
    d_oo = float(atoms.get_distance(o[0], o[1], mic=True)) \
        if len(o) == 2 else None
    d_oh = min(float(atoms.get_distance(i, j, mic=True))
               for i in h for j in o) if h and o else None
    sym = atoms.get_chemical_symbols()
    bonds = []
    for i in range(n_surface, len(atoms)):
        d = atoms.get_distances(i, list(range(n_surface)), mic=True)
        lim = BOND_SCALE * (covalent_radii[atoms.numbers[i]]
                            + covalent_radii[atoms.numbers[:n_surface]])
        for j in np.where(d < lim)[0]:
            bonds.append(f"{sym[i]}{i}-{sym[j]}{j} {d[j]:.2f}")
    return d_oo, d_oh, "; ".join(bonds)


def intra_bonds(atoms, n_surface, adsorbate):
    """
    吸着種の中の結合（ADSORBATE_INTRA_BONDS）の距離と、切れたかどうかを返す

    Returns
    -------
    text : str
        "C0-O1 1.234; ..."（番号は吸着種の中の番号）
    intact : bool or None
        すべての結合が BOND_SCALE x 共有結合半径の和より短ければ True（結合が無い吸着種は None）
    broken : str
        切れた結合（"C0-O2 2.10; ..."）
    """
    pairs = ADSORBATE_INTRA_BONDS[adsorbate]
    if not pairs:
        return "", None, ""
    sym = build_adsorbate(adsorbate)[0].get_chemical_symbols()
    if atoms.get_chemical_symbols()[n_surface:] != sym:
        raise RuntimeError(f"吸着種の原子の並びが {adsorbate} と違います")
    texts, broken = [], []
    for (i, j, _, _) in pairs:
        d = float(atoms.get_distance(n_surface + i, n_surface + j, mic=True))
        lim = BOND_SCALE * (covalent_radii[atoms.numbers[n_surface + i]]
                            + covalent_radii[atoms.numbers[n_surface + j]])
        t = f"{sym[i]}{i}-{sym[j]}{j} {d:.3f}"
        texts.append(t)
        if d >= lim:
            broken.append(t)
    return "; ".join(texts), not broken, "; ".join(broken)


def fmt(x, nd=3):
    """数値を小数 nd 桁の文字列にする（None は空文字）"""
    return "" if x is None else f"{x:.{nd}f}"


def targets(substrate, args, adsorbate):
    """
    計算する表面を選ぶ

    Returns
    -------
    rows : list of dict
        指定された表面の、--adsorbate の最安定サイトの行（best_sites.csv）
    best : list of dict
        best_sites.csv の全行
    """
    path = os.path.join(step_dir(substrate, "ads"), "best_sites.csv")
    if not os.path.isfile(path):
        print(f"[skip] {substrate}: {path} がありません")
        return [], []
    best = read_csv(path)
    rows = [r for r in best if r["adsorbate"] == adsorbate]
    if args.surfaces:
        want = set(args.surfaces)
        rows = [r for r in rows if r["surface"] in want]
        missing = want - {r["surface"] for r in rows}
    elif "all" in args.cocatalysts:
        missing = set()
    else:
        want = set(args.cocatalysts)
        rows = [r for r in rows if r["cocatalyst"] in want]
        missing = want - {r["cocatalyst"] for r in rows}
    if missing:
        print(f"[missing] {substrate}: best_sites.csv に {adsorbate} の"
              f"最安定サイトがありません: {sorted(missing)}")
    return rows, best


def run_one(substrate, row, variant, calcs, args, adsorbate):
    """
    1つの表面の最安定サイトの吸着構造を、leash を外して緩和する

    出発構造は 05_adsorption_energy.py の final.traj。計算機、最適化の方法、力のしきい値、ステップ数、緩和の手順は
    05_adsorption_energy.py と同じ（calculators.relax_with_route）。拘束は FixAtoms（光触媒の下側の原子面）、
    表面の緩和で使った接合部の leash・光触媒の tether・記録された層の拘束で、05_adsorption_energy.py と同じ。
    吸着種の leash だけを variant に従って変える。記録するエネルギーには leash / tether の項を含めない

    Returns
    -------
    status : dict
        status.json の内容
    """
    surface, site, ads = row["surface"], row["best_site"], adsorbate
    sc = read_json(os.path.join(step_dir(substrate, "ads_initial"), surface,
                                ads, f"{site}.json"))
    start_dir = os.path.join(step_dir(substrate, "ads"), surface, ads, site)
    atoms = read(os.path.join(start_dir, "final.traj"))
    if atoms.get_chemical_symbols() != sc["symbols"]:
        raise RuntimeError(f"{start_dir}: 元素記号が情報ファイルと違います")
    source = os.path.join(STRUCTURE_DIR, sc["surface_source"])
    surface_cons = recorded_constraints(
        os.path.join(os.path.dirname(source), "status.json"))
    pairs = kept_pairs(sc, variant, sc["symbols"])
    cons = [FixAtoms(indices=sorted(sc["fixed_indices"]))]
    leash = BondWindowLeash(pairs, sc["leash_k"]) if pairs else None
    if leash is not None:
        cons.append(leash)
    cons += [c.copy() for c in surface_cons if c]
    atoms.set_constraint(cons)
    atoms.pbc = True
    work = os.path.join(release_dir(substrate), surface, ads, site, variant)

    def report(final):
        return {"leash_strain_kept_final":
                leash.max_strain(final) if leash is not None else None}
    return relax_with_route(
        atoms, work, calcs,
        {"name": f"{surface}/{ads}/{site}/{variant}", "variant": variant,
         "start": os.path.relpath(os.path.join(start_dir, "final.traj"),
                                  STRUCTURE_DIR),
         "kept_leash_pairs": [list(p) for p in pairs]},
        fmax_uma=args.fmax, max_steps=args.max_steps, redo=args.redo,
        report=report)


def summary_row(substrate, row, best, variant, adsorbate):
    """1回の緩和の結果を summary.csv の1行（FIELDS の列）にまとめる。まだ計算していなければ None"""
    surface, site, ads = row["surface"], row["best_site"], adsorbate
    work = os.path.join(release_dir(substrate), surface, ads, site, variant)
    st_path = os.path.join(work, "status.json")
    if not os.path.isfile(st_path):
        return None
    st = read_json(st_path)
    sc = read_json(os.path.join(step_dir(substrate, "ads_initial"), surface,
                                ads, f"{site}.json"))
    n = sc["n_surface"]
    start_dir = os.path.join(step_dir(substrate, "ads"), surface, ads, site)
    start = read(os.path.join(start_dir, "final.traj"))
    start_st = read_json(os.path.join(start_dir, "status.json"))
    d0, _, _ = geometry(start, n)
    intra0, _, _ = intra_bonds(start, n, ads)
    out = {"substrate": substrate, "surface": surface,
           "cocatalyst": row["cocatalyst"], "adsorbate": ads, "site": site,
           "variant": variant, "status": st.get("status"),
           "relax_route": st.get("relax_route"), "steps": st.get("steps"),
           "fmax_eV_ang": fmt(st.get("fmax_eV_ang"), 5),
           "d_OO_start": fmt(d0), "d_intra_start": intra0,
           "leash_strain_start": fmt(start_st.get("leash_max_strain_ang")),
           "leash_strain_kept_final":
               fmt(st.get("leash_strain_kept_final")),
           "e_ads_start_eV": fmt(float(row["e_ads_eV"])),
           "elapsed_s": fmt(st.get("elapsed_s"), 1),
           "failure": st.get("failure")}
    if ads == "OOH":
        parts = {r["adsorbate"]: float(r["e_ads_eV"]) for r in best
                 if r["surface"] == surface and r["adsorbate"] in ("O", "OH")}
        if len(parts) == 2:
            out["e_ads_O_plus_OH_eV"] = fmt(parts["O"] + parts["OH"])
    final_path = os.path.join(work, "final.traj")
    if st.get("status") in ("converged", "unconverged") and \
            os.path.isfile(final_path) and st.get("energy_eV") is not None:
        final = read(final_path)
        d1, d_oh, bonds = geometry(final, n)
        intra1, intact, broken = intra_bonds(final, n, ads)
        e_surf = read_json(os.path.join(step_dir(substrate, "ads"), surface,
                                        "surface", "status.json"))["energy_eV"]
        gas = read_json(os.path.join(GAS_DIR, "gas_references.json"))
        out.update({
            "d_OO_final": fmt(d1), "d_OH_final": fmt(d_oh),
            "d_intra_final": intra1,
            "intact_final": "" if intact is None else intact,
            "broken_final": broken,
            "oo_bonded_final": "" if d1 is None else
                d1 < BOND_SCALE * 2 * covalent_radii[8],
            "dE_release_eV": fmt(float(st["energy_eV"])
                                 - float(start_st["energy_eV"])),
            "e_ads_final_eV": fmt(adsorption_energy(
                ads, float(st["energy_eV"]), float(e_surf), gas)),
            "bonds_final": bonds,
            "across_vacuum": z_image_text(final)})
    return out


def print_table(rows):
    """緩和の結果の表を表示する"""
    print("\nsurface / variant: O-O start -> final (A), E_ads start -> "
          "final (eV), E_ads(O) + E_ads(OH)")
    for r in rows:
        bonded = {True: "O-O bonded", False: "O-O broken", "": ""}[
            r.get("oo_bonded_final", "")]
        print(f"  {r['surface']:28s} {r['variant']:4s} {r['status']:11s} "
              f"{r.get('d_OO_start', ''):>6s} -> "
              f"{r.get('d_OO_final', ''):>6s}  {bonded:10s}  "
              f"E_ads {r.get('e_ads_start_eV', ''):>7s} -> "
              f"{r.get('e_ads_final_eV', ''):>7s}  "
              f"O+OH {r.get('e_ads_O_plus_OH_eV', ''):>7s}"
              + (f"  [{r['across_vacuum']}]" if r.get("across_vacuum")
                 else ""))


def classify(substrates):
    """各光触媒の summary.csv から、OOH の O-O 結合が残ったかどうかの分類（db/ooh_release.csv）を作る"""
    out = []
    for sub in substrates:
        path = os.path.join(release_dir(sub), "summary.csv")
        if not os.path.isfile(path):
            continue
        runs = {}
        for r in read_csv(path):
            if r["adsorbate"] == "OOH":
                runs.setdefault(r["surface"], {})[r["variant"]] = r
        for surface, v in runs.items():
            any_run = next(iter(v.values()))
            row = {"substrate": sub, "surface": surface,
                   "cocatalyst": any_run["cocatalyst"],
                   "site": any_run["site"],
                   "d_OO_start": any_run["d_OO_start"],
                   "leash_strain_start": any_run["leash_strain_start"],
                   "e_ads_start_eV": any_run["e_ads_start_eV"],
                   "e_ads_O_plus_OH_eV": any_run["e_ads_O_plus_OH_eV"],
                   "ooh_class": ""}
            state = []
            for name in variants_for("OOH"):
                r = v.get(name)
                if r is None:
                    continue
                row[f"d_OO_{name}"] = r["d_OO_final"]
                row[f"e_ads_{name}_eV"] = r["e_ads_final_eV"]
                if r["status"] == "converged" and \
                        r["oo_bonded_final"] in ("True", "False"):
                    state.append(r["oo_bonded_final"] == "True")
            if len(state) == len(variants_for("OOH")):
                row["ooh_class"] = "kept" if all(state) else \
                    "split" if not any(state) else "depends"
            out.append(row)
    if not out:
        return
    os.makedirs(DB_DIR, exist_ok=True)
    path = os.path.join(DB_DIR, "ooh_release.csv")
    write_csv(path, out, CLASS_FIELDS)
    count = {}
    for r in out:
        count[r["ooh_class"] or "incomplete"] = \
            count.get(r["ooh_class"] or "incomplete", 0) + 1
    print(f"\nleash を外した後の OOH、{len(out)} 表面: "
          + ", ".join(f"{k} {n}" for k, n in sorted(count.items())))
    print(f"保存: {path}")


def classify_other(substrates, adsorbate):
    """各光触媒の summary.csv から、OOH 以外の吸着種の中の結合が残ったかどうかの分類（db/<吸着種>_release.csv）を作る"""
    out = []
    names = variants_for(adsorbate)
    for sub in substrates:
        path = os.path.join(release_dir(sub), "summary.csv")
        if not os.path.isfile(path):
            continue
        runs = {}
        for r in read_csv(path):
            if r["adsorbate"] == adsorbate:
                runs.setdefault(r["surface"], {})[r["variant"]] = r
        for surface, v in runs.items():
            any_run = next(iter(v.values()))
            row = {"substrate": sub, "surface": surface,
                   "cocatalyst": any_run["cocatalyst"],
                   "adsorbate": adsorbate, "site": any_run["site"],
                   "d_intra_start": any_run.get("d_intra_start", ""),
                   "leash_strain_start": any_run["leash_strain_start"],
                   "e_ads_start_eV": any_run["e_ads_start_eV"],
                   "release_class": ""}
            state = []
            for name in names:
                r = v.get(name)
                if r is None:
                    continue
                row[f"d_intra_{name}"] = r.get("d_intra_final", "")
                row[f"broken_{name}"] = r.get("broken_final", "")
                row[f"e_ads_{name}_eV"] = r["e_ads_final_eV"]
                if r["status"] == "converged" and \
                        r.get("intact_final") in ("True", "False"):
                    state.append(r["intact_final"] == "True")
            if len(state) == len(names):
                row["release_class"] = "kept" if all(state) else \
                    "split" if not any(state) else "depends"
            out.append(row)
    if not out:
        return
    os.makedirs(DB_DIR, exist_ok=True)
    path = os.path.join(DB_DIR, f"{adsorbate.lower()}_release.csv")
    write_csv(path, out, RELEASE_CLASS_FIELDS)
    count = {}
    for r in out:
        k = r["release_class"] or "incomplete"
        count[k] = count.get(k, 0) + 1
    print(f"\nleash を外した後の {adsorbate}、{len(out)} 表面: "
          + ", ".join(f"{k} {n}" for k, n in sorted(count.items())))
    print(f"保存: {path}")


def main():
    """
    指定された表面の吸着構造を leash を外して緩和し、結果をまとめる

    調べること: 金属や Cr 修飾の表面の多くで、吸着した OOH の O-O 距離が 05_adsorption_energy.py の窓
    （1.26-1.54 Å、k 20 eV/Å^2）の上限を超えて終わる（leash が構造を支えている）。leash を外すと OOH は O + OH に分かれるか。
    出力: structure/<光触媒>/ads_release/<表面>/<吸着種>/<サイト>/<外し方>/（status.json, final.traj, final.cif,
    段階のフォルダ）と structure/<光触媒>/ads_release/summary.csv。OOH のときは db/ooh_release.csv も作る。
    計算済みの緩和は飛ばす（--redo でやり直す）ので、途中で止まった計算はそのまま実行し直せばよい。
    入力のファイルが無い表面は、その旨を表示して飛ばす
    """
    p = argparse.ArgumentParser(
        description="採用された吸着構造を、吸着種の leash を外して緩和する（診断用）")
    target = p.add_mutually_exclusive_group()
    target.add_argument("--all", action="store_true",
                        help="eads/substrates.py の設定がそろった光触媒すべて")
    target.add_argument("--substrates", "--substrate", nargs="+",
                        default=["NaTaO3"], help="光触媒の名前")
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--cocatalysts", nargs="+", default=["Fe", "Pt", "Au"],
                     help='助触媒の名前。"all" で全表面'
                          '（助触媒なしの表面も含む）')
    sel.add_argument("--surfaces", nargs="+", default=None,
                     help="--cocatalysts の代わりに、表面の名前"
                          "（<slab>_<cocatalyst>）で指定する")
    p.add_argument("--adsorbates", "--adsorbate", nargs="+", default=["OOH"],
                   choices=ADSORBATE_ORDER, help="吸着種（既定: OOH）")
    p.add_argument("--release", nargs="+", default=None, choices=VARIANTS,
                   help="leash の外し方（oo: O-O の窓だけ, intra: 吸着種の中の窓すべて, "
                        "all: すべて）。既定は OOH なら oo all、ほかは intra all")
    p.add_argument("--device", default="cuda", help="計算に使う装置（cuda または cpu）")
    p.add_argument("--fmax", type=float, default=UMA_FMAX, help="緩和を終える力のしきい値 [eV/A]")
    p.add_argument("--max-steps", type=int, default=MAX_STEPS, help="緩和の最大ステップ数")
    p.add_argument("--redo", action="store_true", help="計算済みの緩和もやり直す")
    p.add_argument("--summary-only", action="store_true",
                   help="緩和をせず、まとめの作成と表示だけを"
                        "行う")
    args = p.parse_args()
    substrates = cfg.ready_in_order() if args.all else args.substrates
    calcs = None if args.summary_only else Calculators(device=args.device)
    t0 = time.time()
    n_run = 0
    for ads in args.adsorbates:
        n_run += run_adsorbate(substrates, ads, calcs, args)
    if calcs is not None:
        dt = time.time() - t0
        print(f"\n{n_run} 件の緩和を {dt / 60:.1f} 分で処理しました")
    for ads in args.adsorbates:
        if ads == "OOH":
            classify(cfg.ready_in_order())
        elif ADSORBATE_INTRA_BONDS[ads]:
            classify_other(cfg.ready_in_order(), ads)


def run_adsorbate(substrates, ads, calcs, args):
    """
    1つの吸着種について、指定された表面の緩和を行い、光触媒ごとの summary.csv のその吸着種の行を作り直す

    Returns
    -------
    n_run : int
        処理した緩和の数
    """
    release = args.release or list(variants_for(ads))
    n_run = 0
    for sub in substrates:
        cfg.get(sub)
        rows, best = targets(sub, args, ads)
        if calcs is not None:
            print(f"=== {sub} {ads}: {len(rows)} 表面 x "
                  f"{len(release)} 通りの外し方", flush=True)
            for row in rows:
                for variant in release:
                    try:
                        s = run_one(sub, row, variant, calcs, args, ads)
                    except (FileNotFoundError, RuntimeError) as exc:
                        print(f"  [skip] {row['surface']} {variant}: "
                              f"{type(exc).__name__}: {exc}", flush=True)
                        continue
                    n_run += 1
                    print(f"  {row['surface']:28s} {ads:4s} {variant:5s} "
                          f"{s['status']:11s} ({s.get('relax_route')}) "
                          f"steps={s.get('steps')} "
                          f"E={s.get('energy_eV')}", flush=True)
                    if s["status"] == "failed":
                        print(f"    [FAILED] {s.get('failure')}", flush=True)
        if not best:
            continue
        # この吸着種について、ads_release の下にある全部の緩和の結果をまとめる
        out = []
        for row in [r for r in best if r["adsorbate"] == ads]:
            for variant in VARIANTS:
                try:
                    r = summary_row(sub, row, best, variant, ads)
                except (FileNotFoundError, RuntimeError) as exc:
                    print(f"  [skip] {row['surface']} {variant} のまとめ: "
                          f"{exc}", flush=True)
                    continue
                if r is not None:
                    out.append(r)
        if not out:
            print(f"{ads}: 計算済みの緩和がありません:", release_dir(sub))
            continue
        path = os.path.join(release_dir(sub), "summary.csv")
        old = [r for r in read_csv(path) if r["adsorbate"] != ads] \
            if os.path.isfile(path) else []
        write_csv(path, old + out, FIELDS)
        if len(out) <= 12:
            print_table(out)
        print(f"保存: {path} ({ads} {len(out)} 件)")
    return n_run


if __name__ == "__main__":
    main()
