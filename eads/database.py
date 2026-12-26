# -*- coding: utf-8 -*-
# 吸着エネルギーのデータベース（db/adsorption_energy_db.csv）の出力

import os

import numpy as np
from ase.data import covalent_radii
from ase.io import read

from . import layers
from . import paths
from . import substrates as cfg
from .adsorbates import ADSORBATE_ORDER, ADSORBATE_REACTION
from .calculators import UMA_MODEL, UMA_TASK
from .paths import read_csv, read_json, sidecar_path, step_dir, write_csv
from .surface import ACROSS_VACUUM, z_image_text

FRAG_SCALE = 1.25    # 金属の層がつながっているとみなす距離 = FRAG_SCALE x 2 x 共有結合半径

# DB の列
# E_ads_eV: 吸着エネルギー（計算水素電極の参照。ゼロ点エネルギー・エントロピー・-eU の項は含まない）
# src: 値の出どころ（substrate_rows の説明を参照）
# best_site, site_type, site_atoms, multiplicity: 使った値の吸着サイト
# relax_route / surface_relax_route: 吸着構造 / 清浄表面の緩和の経路（uma / mace->uma）
# surface_source: 吸着に使った表面（"loaded": 緩和しただけの表面, "loaded_md": MD で平衡化した表面）
# model, task: UMA のモデルとタスク。site_mode: 吸着サイトの選び方（most_exposed / all）
# converged: 値は収束した緩和のもの。reacted: src が "reacted" のときだけ True
# reaction_detail: 使った値の反応の理由（src が "reacted" のとき）
# recon_check: 使った値のエネルギーの検査の結果。leash_reachable: 吸着種の拘束を初期構造で満たせたか
# layer_strain_max_pct: 助触媒の層の面内ひずみの絶対値の最大 [%]
# fragmented: 金属の単原子層が面内で1つにつながっていなければ True（金属以外の層は空欄）
# surface_disp_gt_0p5, site_changed: 吸着構造の品質の印（eads/adsorption_relax.py の quality_flags）
# n_candidates, n_converged, n_reacted: その表面 x 吸着種の候補の数
# layer_crossings: 層を重ねた Cr 修飾の助触媒で、隣の部分の平均の高さを越えた原子の数
# layer_n_oo_bonds: 層の O を含む O-O 結合の数。layer_n_detached: どこにも結合していない層の O / H の集まりの数
# layer_collapsed: 上の3つのどれかがある。layer_restrained: 層の拘束（old/restrain_surfaces.py）をかけて計算した表面
#   （layer_... の5列は吸着に使った表面について調べる。助触媒なしの表面は空欄）
# across_vacuum: 吸着に使った表面で、z 方向の周期像の原子に 6 Å より近い原子（例 "O163 - image of Ba3 3.05 A"）。
#   原子が真空を通り抜けてスラブの底面に付いている。その表面の吸着構造はすべて src が "reacted" になる。無ければ空欄
# gas_reference: 吸着エネルギーの計算に使った気相の参照エネルギー [eV] と出どころ
#   （"fixed": settings.py の gas_reference_energies に書いた値, "uma": UMA で計算した値）
FIELDS = [
    "substrate", "facet", "termination", "bulk_mp_id", "bulk_task",
    "surface", "cocatalyst", "cocatalyst_type", "adsorbate", "reaction",
    "E_ads_eV", "src", "best_site", "site_type", "site_atoms",
    "multiplicity", "relax_route", "surface_relax_route", "surface_source",
    "model", "task", "site_mode", "converged", "reacted",
    "reaction_detail", "recon_check",
    "leash_reachable", "layer_strain_max_pct", "fragmented",
    "surface_disp_gt_0p5", "site_changed", "n_candidates", "n_converged",
    "n_reacted", "layer_crossings", "layer_n_oo_bonds", "layer_n_detached",
    "layer_collapsed", "layer_restrained", "across_vacuum",
    "gas_reference",
]


def fragmented(atoms, idx):
    """
    指定した原子が1つのつながった網目を作っていなければ True を返す

    隣り合うとみなす条件は、距離（周期像を含む最短距離）が
    FRAG_SCALE x 共有結合半径の和より短いこと

    Parameters
    ----------
    atoms : ase.Atoms
        構造
    idx : list of int
        調べる原子の番号

    Returns
    -------
    is_fragmented : bool
        ばらばらに分かれていれば True
    """
    if len(idx) < 2:
        return False
    d = atoms.get_all_distances(mic=True)[np.ix_(idx, idx)]
    r = covalent_radii[atoms.numbers[idx]]
    adj = d < FRAG_SCALE * (r[:, None] + r[None, :])
    seen, stack = {0}, [0]
    while stack:
        i = stack.pop()
        for j in np.where(adj[i])[0]:
            if int(j) not in seen:
                seen.add(int(j))
                stack.append(int(j))
    return len(seen) < len(idx)


def metal_layer_indices(sc):
    """
    金属の単原子層の原子の番号を返す（金属の助触媒と、Cr 修飾の助触媒の金属 M の層。無ければ None）

    Parameters
    ----------
    sc : dict
        助触媒を載せた表面の情報（loaded_initial の json）

    Returns
    -------
    indices : list of int or None
        金属の層の原子の番号
    """
    layer = sc.get("layer") or {}
    ns = sc["n_slab"]
    if sc.get("cocatalyst_type") == "metal":
        return sc["layer_indices"]
    if sc.get("cocatalyst_type") == "Cr-modified":
        if "n_middle" in layer:          # Cr2O3 の層 / M / 殻
            i0 = ns + layer["n_lower"]
            return list(range(i0, i0 + layer["n_middle"]))
        return list(range(ns, ns + layer["n_lower"]))   # M / 殻
    return None


def gas_reference_text():
    """気相の参照エネルギーと出どころを DB の gas_reference の列の文字列にする（記録が無ければ空文字）"""
    path = os.path.join(paths.GAS_DIR, "gas_reference_sources.json")
    if not os.path.isfile(path):
        return ""
    sources = read_json(path)
    return "; ".join(f"{name} {v['energy_eV']:.4f} ({v['source']})"
                     for name, v in sorted(sources.items()))


def reacted_fallback(cands):
    """
    収束した候補がすべて反応していた表面 x 吸着種の値を選ぶ（src "reacted"）

    反応した候補のうち、理由が結合だけ（表面の原子が 1 Å より大きく動いていない）のものから
    E_ads が最も低いものを選ぶ。無ければ反応した候補の全部から選ぶ。
    真空越しの接触（contact across the vacuum）がある候補は、ほかに候補が無いときだけ使う

    Parameters
    ----------
    cands : list of dict
        その表面 x 吸着種の候補（candidates.csv の行）

    Returns
    -------
    result : tuple or None
        （選んだ候補, 候補の数, 収束した候補の数, 反応した候補の数）。使える候補が無ければ None
    """
    rs = [c for c in cands if c.get("status") == "converged"
          and c.get("reacted") == "True" and c.get("e_ads_eV")]
    if not rs:
        return None
    inside = [c for c in rs if ACROSS_VACUUM not in c.get(
        "reaction_detail", "")]
    bond_only = [c for c in (inside or rs) if "moved >" not in c.get(
        "reaction_detail", "")]
    pick = min(bond_only or inside or rs,
               key=lambda c: float(c["e_ads_eV"]))
    return pick, len(cands), sum(c.get("status") == "converged"
                                 for c in cands), len(rs)


def substrate_rows(sub):
    """
    1つの光触媒の DB の行を作る（ファイルを読むだけで、計算はしない）

    助触媒を載せた表面（loaded_initial/manifest.csv）x 吸着種（7種）ごとに1行。
    値が無い組み合わせも行に含める。列 src は値の出どころ:
    - "own" : その表面の最安定サイトの値（ads/best_sites.csv）
    - "filled:<M>" : Cr 修飾の M で使えるサイトが無いとき、同じ光触媒の M 単独の値
    - "reacted" : 収束した候補がすべて反応していたとき（例: CO2 が表面の O と結合して炭酸塩になる）、
      反応した候補から選んだ値（reacted_fallback）
    - "missing" : 値なし

    Parameters
    ----------
    sub : str
        光触媒の名前

    Returns
    -------
    rows : list of dict
        DB の行（一覧か best_sites.csv が無ければ空）
    """
    conf = cfg.get(sub)
    gas_text = gas_reference_text()
    init_dir = step_dir(sub, "loaded_initial")
    ads_dir = step_dir(sub, "ads")
    mpath = os.path.join(init_dir, "manifest.csv")
    bpath = os.path.join(ads_dir, "best_sites.csv")
    if not os.path.isfile(mpath) or not os.path.isfile(bpath):
        print(f"[skip] {sub}: 助触媒を載せた表面の一覧（manifest.csv）か、"
              f"吸着エネルギーのまとめ（best_sites.csv）がありません")
        return []
    best = {(r["surface"], r["adsorbate"]): r for r in read_csv(bpath)}
    cpath = os.path.join(ads_dir, "candidates.csv")
    cands = {}
    if os.path.isfile(cpath):
        for c in read_csv(cpath):
            cands.setdefault((c["surface"], c["adsorbate"]), []).append(c)
    meta_path = os.path.join(step_dir(sub, "bulk"), f"{sub}_mp.json")
    mp_id = read_json(meta_path).get("material_id") \
        if os.path.isfile(meta_path) else ""
    rows = []
    for m in read_csv(mpath):
        name = m["name"]
        sc = read_json(sidecar_path(init_dir, name))
        layer = sc.get("layer") or {}
        # 旧モデルの Cr 修飾金属（M の上だけにサイトを作った）なら M。今の殻で覆う構造では None
        metal = layer.get("metal") if layer.get("site_elements") else None
        # 吸着に使った表面（どれか1つの吸着構造の json から読む）
        src_rel, site_mode, frag = "", "", ""
        adir = os.path.join(step_dir(sub, "ads_initial"), name)
        if os.path.isfile(os.path.join(adir, "sites.json")):
            site_mode = read_json(os.path.join(adir, "sites.json")).get(
                "site_mode", "all")
            for a in ADSORBATE_ORDER:
                d = os.path.join(adir, a)
                js = sorted(f for f in os.listdir(d) if f.endswith(".json")) \
                    if os.path.isdir(d) else []
                if js:
                    src_rel = read_json(os.path.join(d, js[0]))[
                        "surface_source"]
                    break
        mi = metal_layer_indices(sc)
        used = read(os.path.join(paths.STRUCTURE_DIR, src_rel)) \
            if src_rel else None
        if mi and used is not None:
            frag = fragmented(used, mi)
        integ = {"across_vacuum": z_image_text(used)
                 if used is not None else ""}
        if used is not None and sc.get("layer_indices"):
            f = layers.integrity(used, sc)
            integ.update({
                "layer_crossings": f["n_crossings"],
                "layer_n_oo_bonds": f["n_oo_bonds"],
                "layer_n_detached": f["n_detached"],
                "layer_collapsed": f["collapsed"],
                "layer_restrained": layers.is_restrained(sub, name)})
        surf_st = os.path.join(ads_dir, name, "surface", "status.json")
        surf_route = read_json(surf_st).get("relax_route") \
            if os.path.isfile(surf_st) else ""
        for ads in ADSORBATE_ORDER:
            b, src = best.get((name, ads)), "own"
            if b is None and metal:
                b = best.get((f"{sc['slab']}_{metal}", ads))
                src = f"filled:{metal}"
            fb = None
            if b is None:
                fb = reacted_fallback(cands.get((name, ads), []))
                src = "reacted" if fb else "missing"
            row = {"substrate": sub, "facet": conf["facet"],
                   "termination": conf["termination"],
                   "bulk_mp_id": mp_id, "bulk_task": cfg.BULK_TASK,
                   "surface": name, "cocatalyst": m["cocatalyst"],
                   "cocatalyst_type": m.get("cocatalyst_type"),
                   "adsorbate": ads, "reaction": ADSORBATE_REACTION[ads],
                   "src": src, "surface_relax_route": surf_route,
                   "surface_source": ("loaded_md" if "/loaded_md/" in src_rel
                                      else "loaded" if src_rel else ""),
                   "model": UMA_MODEL, "task": UMA_TASK,
                   "gas_reference": gas_text,
                   "site_mode": site_mode,
                   "layer_strain_max_pct": m.get("layer_strain_max_pct"),
                   "fragmented": frag, **integ}
            if b is not None:
                row.update({"E_ads_eV": b["e_ads_eV"],
                            "best_site": b["best_site"],
                            "site_type": b["site_type"],
                            "site_atoms": b["site_atoms"],
                            "multiplicity": b.get("multiplicity"),
                            "relax_route": b.get("relax_route"),
                            "converged": True, "reacted": False,
                            "recon_check": b.get("recon_check") or
                            "not needed",
                            "leash_reachable": b.get("leash_reachable"),
                            "surface_disp_gt_0p5":
                                b.get("surface_disp_gt_0p5"),
                            "site_changed": b.get("site_changed"),
                            "n_candidates": b.get("n_candidates"),
                            "n_converged": b.get("n_converged"),
                            "n_reacted": b.get("n_reacted")})
            elif fb is not None:
                c, n_c, n_conv, n_r = fb
                row.update({"E_ads_eV": c["e_ads_eV"],
                            "best_site": c["site"],
                            "site_type": c["site_type"],
                            "site_atoms": c["site_atoms"],
                            "multiplicity": c.get("multiplicity"),
                            "relax_route": c.get("relax_route"),
                            "converged": True, "reacted": True,
                            "reaction_detail": c.get("reaction_detail"),
                            "recon_check": c.get("recon_check") or
                            "not needed",
                            "leash_reachable": c.get("leash_reachable"),
                            "surface_disp_gt_0p5":
                                c.get("surface_disp_gt_0p5"),
                            "site_changed": c.get("site_changed"),
                            "n_candidates": n_c, "n_converged": n_conv,
                            "n_reacted": n_r})
            rows.append(row)
    return rows


def build_database(photocatalysts=None, out=None):
    """
    吸着エネルギーの DB を CSV に出力する

    光触媒 -> 助触媒を載せた表面（一覧の順）-> 吸着種 の順に並べる

    Parameters
    ----------
    photocatalysts : list of str or None
        DB に入れる光触媒。None なら設定済みの全光触媒（eads/substrates.py の ORDER の順）
    out : str or None
        出力先の CSV。None なら db/adsorption_energy_db.csv

    Returns
    -------
    rows : list of dict
        DB の行
    """
    if out is None:
        out = paths.DB_CSV
    subs = photocatalysts or cfg.ready_in_order()
    rows = []
    for sub in subs:
        r = substrate_rows(sub)
        n_own = sum(x["src"] == "own" for x in r)
        n_fill = sum(x["src"].startswith("filled") for x in r)
        n_reac = sum(x["src"] == "reacted" for x in r)
        n_miss = sum(x["src"] == "missing" for x in r)
        if r:
            print(f"{sub}: {len(r)} 行（own {n_own}, filled {n_fill}, "
                  f"reacted {n_reac}, missing {n_miss}）")
        rows += r
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    write_csv(out, rows, FIELDS)
    print(f"{len(rows)} 行 -> {out}")
    return rows
