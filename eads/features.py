# -*- coding: utf-8 -*-
# 特徴量（表面ごとのエネルギー障壁の記述子と NEB の結果）の計算

import csv
import os
import sys

from . import paths

ADS = ["CO2", "COOH", "CO", "H", "OH", "O", "OOH"]
NEB_REACTIONS = ["OH_formation", "H2O_formation", "O2_dissociation"]
# OER の4段階の合計 [eV]: 2 H2O -> O2 + 2 H2 の自由エネルギー（4 x 1.23 eV）。
# O2 のエネルギーを計算する代わりに使う値（Rossmeisl et al. 2007, Man et al. 2011）
OER_TOTAL_EV = 4.92

FIELDS = (["substrate", "facet", "termination", "slab", "surface",
           "cocatalyst", "cocatalyst_type"]
          + [f"E_{a}" for a in ADS] + [f"src_{a}" for a in ADS]
          + ["n_own", "n_filled", "n_reacted", "n_missing",
             "OER_dE1", "OER_dE2", "OER_dE3", "OER_dE4", "OER_dEmax",
             "OER_step", "OER_dEmax4", "OER_step4",
             "CO2RR_dE1", "CO2RR_dE2", "CO2RR_dEmax", "CO2RR_step",
             "HER_absE", "dE_COOH_H", "dE_CO_H",
             "layer_collapsed", "layer_restrained"]
          + [f"{p}_{r}" for r in NEB_REACTIONS
             for p in ("Ea", "Ea_rev", "dE", "neb")]
          + ["rxn_O_H_to_OH", "rxn_OH_H_to_H2O", "rxn_OOH_to_O_OH",
             "rxn_COOH_to_CO_OH", "rxn_CO2_to_CO_O"]
          + [f"{p}_{a}" for a in ADS
             for p in ("site", "bond", "cn", "site_changed")]
          + ["OOH_class", "layer_strain_max_pct", "fragmented",
             "layer_crossings", "layer_n_oo_bonds", "layer_n_detached",
             "surface_source", "surface_chosen", "surface_dE_vs_relaxed_eV"])
# OOH の H と O が結合しているとみなす距離の上限 [Å]（1.2 x 共有結合半径の和）
OH_BOND_LIMIT_ANG = 1.2 * (0.66 + 0.31)


def barrier_descriptors(e, oer_total=OER_TOTAL_EV):
    """
    吸着エネルギーからエネルギー障壁の記述子（反応の各段階のエネルギー差と、その最大値）を計算する

    E_X は吸着種 X の吸着エネルギー [eV]（基準は CO2 / H2 / H2O の電子エネルギー。
    ゼロ点エネルギー・エントロピー・電位の項は含まない）。
    必要な吸着エネルギーが1つでも無い記述子は計算しない

    OER（H2O -> *OH -> *O -> *OOH -> O2。Rossmeisl et al., J. Electroanal. Chem. 607, 83 (2007);
    Man et al., ChemCatChem 3, 1159 (2011)）:
        OER_dE1 = E_OH
        OER_dE2 = E_O - E_OH
        OER_dE3 = E_OOH - E_O
        OER_dE4 = oer_total - E_OOH
        OER_dEmax  = max(dE1, dE2, dE3)        OER_step  : 最大となる段階の番号（1〜3）
        OER_dEmax4 = max(dE1, dE2, dE3, dE4)   OER_step4 : 最大となる段階の番号（1〜4）
        dE4 は自由エネルギー（oer_total）と電子エネルギー（E_OOH）を混ぜた近似なので、
        dE4 を含む最大値は別の列（OER_dEmax4）にしている
    CO2RR（CO2 -> *COOH -> *CO）:
        CO2RR_dE1 = E_COOH - E_CO2
        CO2RR_dE2 = E_CO - E_COOH
        CO2RR_dEmax = max(dE1, dE2)            CO2RR_step : 最大となる段階の番号（1〜2）
    HER（Norskov et al., J. Electrochem. Soc. 152, J23 (2005)）:
        HER_absE = |E_H|
    CO2 還元と水素発生の競合（Bagger et al., ChemPhysChem 18, 3266 (2017)）:
        dE_COOH_H = E_COOH - E_H
        dE_CO_H   = E_CO - E_H

    Parameters
    ----------
    e : dict
        {吸着種の名前: 吸着エネルギー [eV]（無ければ None）}
    oer_total : float
        OER の4段階の合計 [eV]（OER_dE4 の計算に使う）

    Returns
    -------
    out : dict
        {記述子の名前: 値}
    """
    out = {}

    def have(*names):
        return all(e.get(n) is not None for n in names)

    if have("OH", "O", "OOH"):
        steps = [e["OH"], e["O"] - e["OH"], e["OOH"] - e["O"],
                 oer_total - e["OOH"]]
        out.update({f"OER_dE{i + 1}": v for i, v in enumerate(steps)})
        out["OER_dEmax"] = max(steps[:3])
        out["OER_step"] = steps[:3].index(out["OER_dEmax"]) + 1
        out["OER_dEmax4"] = max(steps)
        out["OER_step4"] = steps.index(out["OER_dEmax4"]) + 1
    if have("CO2", "COOH", "CO"):
        steps = [e["COOH"] - e["CO2"], e["CO"] - e["COOH"]]
        out.update({"CO2RR_dE1": steps[0], "CO2RR_dE2": steps[1],
                    "CO2RR_dEmax": max(steps)})
        out["CO2RR_step"] = steps.index(out["CO2RR_dEmax"]) + 1
    if have("H"):
        out["HER_absE"] = abs(e["H"])
    if have("COOH", "H"):
        out["dE_COOH_H"] = e["COOH"] - e["H"]
    if have("CO", "H"):
        out["dE_CO_H"] = e["CO"] - e["H"]
    return out


def read_rows(path):
    """CSV を読み込み、行（dict）のリストを返す"""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_adsorption_energies(photocatalysts=None, db=None):
    """
    吸着エネルギーの DB を読み込む

    Parameters
    ----------
    photocatalysts : list of str or None
        対象の光触媒。None または空なら DB にある全部
    db : str or None
        吸着エネルギーの DB（CSV）。None なら db/adsorption_energy_db.csv

    Returns
    -------
    db_rows : list of dict
        DB の行（表面 x 吸着種ごとに1行）
    """
    db = paths.DB_CSV if db is None else db
    if not os.path.isfile(db):
        sys.exit(f"{db} がありません（先に 05_adsorption_energy.py を実行してください）")
    db_rows = read_rows(db)
    if photocatalysts:
        db_rows = [r for r in db_rows if r["substrate"] in photocatalysts]
    return db_rows


def substrates_in(rows):
    """行のリストに含まれる光触媒の名前を、名前順に並べて返す"""
    return sorted({r["substrate"] for r in rows})


def neb_results(substrates):
    """
    NEB の結果（structure/<光触媒>/neb/summary.csv）を読み込む。ファイルが無い光触媒は飛ばす

    Parameters
    ----------
    substrates : list of str
        光触媒の名前

    Returns
    -------
    out : dict
        {(光触媒, 表面, 反応): summary.csv の行}
    """
    out = {}
    for sub in substrates:
        path = os.path.join(paths.STRUCTURE_DIR, sub, "neb", "summary.csv")
        if os.path.isfile(path):
            for r in read_rows(path):
                out[(sub, r["surface"], r["reaction"])] = r
    return out


def reaction_energies(e):
    """
    吸着エネルギーから、表面での素反応の反応エネルギー [eV] を計算する

    各吸着種が別々のスラブの最安定サイトにあるとした値（共吸着の相互作用は含まない）。
    気相の参照エネルギーは式の中で打ち消し合う（左辺と右辺の参照が同じ）:
        rxn_O_H_to_OH      O* + H* -> OH* + *       E_OH - E_O - E_H
        rxn_OH_H_to_H2O    OH* + H* -> H2O(g) + 2*  -E_OH - E_H
        rxn_OOH_to_O_OH    OOH* + * -> O* + OH*     E_O + E_OH - E_OOH
        rxn_COOH_to_CO_OH  COOH* + * -> CO* + OH*   E_CO + E_OH - E_COOH
        rxn_CO2_to_CO_O    CO2* + * -> CO* + O*     E_CO + E_O - E_CO2
    負なら右向きに発熱。rxn_OOH_to_O_OH が大きく負の表面では、OOH は O と OH に分かれやすい

    Parameters
    ----------
    e : dict
        吸着種 -> 吸着エネルギー [eV]（無い吸着種は None）

    Returns
    -------
    out : dict
        計算できた反応エネルギー
    """
    def have(*names):
        return all(e.get(n) is not None for n in names)

    out = {}
    if have("OH", "O", "H"):
        out["rxn_O_H_to_OH"] = e["OH"] - e["O"] - e["H"]
    if have("OH", "H"):
        out["rxn_OH_H_to_H2O"] = -e["OH"] - e["H"]
    if have("O", "OH", "OOH"):
        out["rxn_OOH_to_O_OH"] = e["O"] + e["OH"] - e["OOH"]
    if have("CO", "OH", "COOH"):
        out["rxn_COOH_to_CO_OH"] = e["CO"] + e["OH"] - e["COOH"]
    if have("CO", "O", "CO2"):
        out["rxn_CO2_to_CO_O"] = e["CO"] + e["O"] - e["CO2"]
    return out


def structure_features(substrates):
    """
    計算済みの構造の記録から、表面ごとの特徴量を読み込む（新しい計算はしない）

    読み込むもの（無いファイルは飛ばす）:
        structure/<光触媒>/ads/best_sites.csv       最安定サイトの吸着の形
        structure/<光触媒>/loaded_md/<表面>/status.json   吸着に使った表面の選ばれ方
        structure/<光触媒>/ads_release/summary.csv  OOH の拘束を外して緩和した結果（tools/release_adsorbate.py）
    1表面の内容:
        site_<吸着種>          最安定サイトの種類（top / bridge / hollow）
        bond_<吸着種>          緩和後に吸着種の結合原子と結合している表面の原子の元素と数（例 "Cr1Rh2"。結合が無ければ空）
        cn_<吸着種>            その原子の数
        site_changed_<吸着種>  吸着種が初期のサイトを離れたか
        surface_chosen           吸着に使った表面の出どころ（02b: 緩和しただけ, md####: MD の途中の構造,
                                 03b-stripped:...: 吸着の計算の途中で見つかった構造）
        surface_dE_vs_relaxed_eV 吸着に使った表面と、緩和しただけの表面のエネルギーの差 [eV]
                                 （大きく負なら、助触媒の層が緩和だけでは落ち着かず、大きく組み替わっている）
        OOH_class   拘束を外した OOH の行き先:
                    kept       O-O 結合も O-H 結合も保たれる
                    h_transfer O-O 結合は保たれるが、H が吸着種から離れる（表面の O に移る）
                    split      O-O 結合が切れる（O と OH に分かれる）
                    depends    拘束の外し方によって結果が違う

    Parameters
    ----------
    substrates : list of str
        光触媒の名前

    Returns
    -------
    out : dict
        {(光触媒, 表面): 特徴量}
    """
    out = {}
    for sub in substrates:
        path = os.path.join(paths.STRUCTURE_DIR, sub, "ads", "best_sites.csv")
        if os.path.isfile(path):
            for r in read_rows(path):
                f = out.setdefault((sub, r["surface"]), {})
                a = r["adsorbate"]
                count = {}
                for item in r.get("final_site_atoms", "").split():
                    element = item.split("@")[0]
                    count[element] = count.get(element, 0) + 1
                f.update({f"site_{a}": r.get("site_type", ""),
                          f"bond_{a}": "".join(f"{k}{count[k]}"
                                               for k in sorted(count)),
                          f"cn_{a}": sum(count.values()),
                          f"site_changed_{a}": r.get("site_changed", "")})
        md_dir = os.path.join(paths.STRUCTURE_DIR, sub, "loaded_md")
        if os.path.isdir(md_dir):
            for name in sorted(os.listdir(md_dir)):
                st_path = os.path.join(md_dir, name, "status.json")
                if not os.path.isfile(st_path):
                    continue
                st = paths.read_json(st_path)
                if st.get("status") != "converged":
                    continue
                f = out.setdefault((sub, name), {})
                if st.get("adopt", True):
                    f["surface_chosen"] = st.get("chosen", "")
                    if st.get("dE_vs_02b_relaxed_eV") is not None:
                        f["surface_dE_vs_relaxed_eV"] = \
                            st["dE_vs_02b_relaxed_eV"]
                else:
                    f.update({"surface_chosen": "02b",
                              "surface_dE_vs_relaxed_eV": 0.0})
        path = os.path.join(paths.STRUCTURE_DIR, sub, "ads_release",
                            "summary.csv")
        if os.path.isfile(path):
            runs = {}
            for r in read_rows(path):
                if r["adsorbate"] == "OOH" and r["status"] == "converged" \
                        and r.get("oo_bonded_final") in ("True", "False"):
                    runs.setdefault(r["surface"], []).append(r)
            for surface, rs in runs.items():
                if len(rs) < 2:
                    continue
                bonded = [r["oo_bonded_final"] == "True" for r in rs]
                if not any(bonded):
                    cls = "split"
                elif not all(bonded):
                    cls = "depends"
                elif any(r.get("d_OH_final") and float(r["d_OH_final"])
                         > OH_BOND_LIMIT_ANG for r in rs):
                    cls = "h_transfer"
                else:
                    cls = "kept"
                out.setdefault((sub, surface), {})["OOH_class"] = cls
    return out


def build(db_rows, neb, oer_total=OER_TOTAL_EV, structure=None):
    """
    表面（光触媒 x 助触媒）ごとに1行の表を作る

    1行の内容:
        substrate, facet, termination, slab, surface, cocatalyst, cocatalyst_type
        E_<吸着種>   吸着エネルギー [eV]（DB の E_ads_eV。吸着種は CO2, COOH, CO, H, OH, O, OOH）
        src_<吸着種> その値の出所（DB の src: own / filled:<金属> / reacted / missing）
        n_own, n_filled, n_reacted, n_missing   7つの src の内訳の数
        エネルギー障壁の記述子（barrier_descriptors を参照）
        素反応の反応エネルギー（reaction_energies を参照）
        吸着の形・吸着に使った表面・OOH の行き先（structure_features を参照）
        layer_collapsed, layer_restrained, layer_strain_max_pct, fragmented, layer_crossings,
        layer_n_oo_bonds, layer_n_detached, surface_source   DB の同じ名前の列
        NEB の結果（計算済みの反応のみ）。反応 R = OH_formation（O* + H* -> OH*）,
        H2O_formation（OH* + H* -> H2O*）, O2_dissociation（O2* -> 2 O*）ごとに
            Ea_<R>      正反応の障壁 [eV]（最も高いイメージ - 始状態）
            Ea_rev_<R>  逆反応の障壁 [eV]（最も高いイメージ - 終状態）
            dE_<R>      反応エネルギー [eV]（終状態 - 始状態）
            neb_<R>     NEB の status（converged / unconverged / no_barrier / 実行しなかった理由）

    Parameters
    ----------
    db_rows : list of dict
        吸着エネルギーの DB の行
    neb : dict
        neb_results の結果
    oer_total : float
        OER の4段階の合計 [eV]
    structure : dict or None
        structure_features の結果（None なら構造の特徴量の列は空）

    Returns
    -------
    rows : list of dict
        表面ごとの行（DB に現れる順）。計算できなかった列はキーが無い
    """
    structure = structure or {}
    order, grouped = [], {}
    for r in db_rows:
        key = (r["substrate"], r["surface"])
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(r)
    rows = []
    for key in order:
        rs = grouped[key]
        first = rs[0]
        coc = first["cocatalyst"]
        surface = first["surface"]
        slab = surface[:-len(coc) - 1] if surface.endswith("_" + coc) \
            else surface
        row = {k: first.get(k, "") for k in
               ("substrate", "facet", "termination", "surface", "cocatalyst",
                "cocatalyst_type", "layer_collapsed", "layer_restrained",
                "layer_strain_max_pct", "fragmented", "layer_crossings",
                "layer_n_oo_bonds", "layer_n_detached", "surface_source")}
        row["slab"] = slab
        e = {}
        for r in rs:
            a = r["adsorbate"]
            e[a] = float(r["E_ads_eV"]) if r.get("E_ads_eV") not in (
                None, "") else None
            row[f"E_{a}"] = "" if e[a] is None else e[a]
            row[f"src_{a}"] = r.get("src", "")
        srcs = [row.get(f"src_{a}", "missing") for a in ADS]
        row["n_own"] = sum(s == "own" for s in srcs)
        row["n_filled"] = sum(s.startswith("filled") for s in srcs)
        row["n_reacted"] = sum(s == "reacted" for s in srcs)
        row["n_missing"] = sum(s in ("missing", "") for s in srcs)
        row.update(barrier_descriptors(e, oer_total))
        row.update(reaction_energies(e))
        row.update(structure.get((first["substrate"], surface), {}))
        for reac in NEB_REACTIONS:
            n = neb.get((first["substrate"], surface, reac))
            if n:
                row.update({f"Ea_{reac}": n.get("Ea_forward_eV", ""),
                            f"Ea_rev_{reac}": n.get("Ea_reverse_eV", ""),
                            f"dE_{reac}": n.get("dE_eV", ""),
                            f"neb_{reac}": n.get("status", "")})
        rows.append(row)
    return rows


def save_descriptor_db(rows, out=None, oer_total=OER_TOTAL_EV):
    """
    表面ごとの表を保存し、光触媒ごとの件数を表示する

    Parameters
    ----------
    rows : list of dict
        build の結果
    out : str or None
        保存先（CSV）。None なら db/descriptor_db.csv
    oer_total : float
        build に渡した OER の4段階の合計 [eV]（表示に使う）
    """
    out = os.path.join(paths.DB_DIR, "descriptor_db.csv") if out is None \
        else out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for sub in substrates_in(rows):
        rs = [r for r in rows if r["substrate"] == sub]
        n_oer = sum("OER_dEmax" in r for r in rs)
        n_co2 = sum("CO2RR_dEmax" in r for r in rs)
        n_neb = sum(any(r.get(f"neb_{x}") for x in NEB_REACTIONS)
                    for r in rs)
        print(f"{sub}: {len(rs)} 表面（OER の記述子 {n_oer}, CO2RR "
              f"{n_co2}, NEB の結果あり {n_neb}）")
    print(f"{len(rows)} 行 -> {out}（OER_dE4 = {oer_total} eV - E_OOH）")
