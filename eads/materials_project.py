# -*- coding: utf-8 -*-
# Materials Project からバルク構造を取得する（mp-api と pymatgen が必要）

import os
import sys

from .paths import write_json


def resolve_api_key(api_key):
    """
    Materials Project の API キーを決める

    Parameters
    ----------
    api_key : str or None
        API キー。None のときは環境変数 MP_API_KEY を使う

    Returns
    -------
    key : str
        API キー（どのファイルにも書き出さない）
    """
    key = api_key or os.environ.get("MP_API_KEY")
    if not key:
        raise SystemExit("Materials Project の API キーがありません。環境変数 "
                         "MP_API_KEY を設定してください")
    return key


def fetch_selected(formula, api_key, cif_path, meta_path,
                   spacegroup_number=None):
    """
    組成式に一致する登録構造のうち、energy above hull が最も低いものを保存する

    Parameters
    ----------
    formula : str
        組成式（例: 'NaTaO3'）
    api_key : str or None
        API キー。None のときは環境変数 MP_API_KEY を使う
    cif_path : str
        構造の保存先（慣用標準セルの CIF）
    meta_path : str
        候補の一覧と選んだ構造の情報の保存先（JSON）
    spacegroup_number : int or None
        空間群番号。指定するとその空間群の中で最も低いものを選ぶ
        （例: アナターゼ TiO2 は 141）

    Returns
    -------
    meta : dict
        選んだ構造の情報
    """
    from mp_api.client import MPRester
    from pymatgen.io.cif import CifWriter
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    with MPRester(resolve_api_key(api_key)) as mpr:
        docs = mpr.materials.summary.search(
            formula=formula,
            fields=["material_id", "structure", "energy_above_hull"])
        try:
            db_version = mpr.db_version
        except Exception:
            db_version = None
    if not docs:
        raise SystemExit(f"Materials Project に {formula} の登録がありません")
    docs = sorted(docs, key=lambda d: d.energy_above_hull)
    candidates = []
    for d in docs:
        sga = SpacegroupAnalyzer(d.structure)
        candidates.append({
            "material_id": str(d.material_id),
            "energy_above_hull_eV_atom": float(d.energy_above_hull),
            "spacegroup_symbol": sga.get_space_group_symbol(),
            "spacegroup_number": int(sga.get_space_group_number()),
            "crystal_system": sga.get_crystal_system(),
            "n_sites": len(d.structure)})
        print(f"  {candidates[-1]}")
    pick = [i for i, c in enumerate(candidates)
            if spacegroup_number is None
            or c["spacegroup_number"] == spacegroup_number]
    if not pick:
        raise SystemExit(f"Materials Project に空間群 {spacegroup_number} の "
                         f"{formula} がありません")
    k = pick[0]
    conv = SpacegroupAnalyzer(docs[k].structure) \
        .get_conventional_standard_structure()
    os.makedirs(os.path.dirname(os.path.abspath(cif_path)), exist_ok=True)
    CifWriter(conv).write_file(cif_path)
    lat = conv.lattice
    meta = {**candidates[k], "formula": formula,
            "database_version": db_version,
            "selection": ("lowest energy above hull" if spacegroup_number
                          is None else
                          f"lowest energy above hull with space group "
                          f"{spacegroup_number}"),
            "saved_cell": "conventional standard",
            "lattice_abc_ang": [float(lat.a), float(lat.b), float(lat.c)],
            "lattice_angles_deg": [float(lat.alpha), float(lat.beta),
                                   float(lat.gamma)],
            "candidates": candidates}
    write_json(meta_path, meta)
    print(f"{meta['material_id']} を選択（{meta['spacegroup_symbol']}, "
          f"{meta['crystal_system']}, E_above_hull = "
          f"{meta['energy_above_hull_eV_atom']:.4f} eV/atom, 候補 "
          f"{len(candidates)} 件）-> {cif_path}")
    return meta


if __name__ == "__main__":
    # eads/bulk.py が mace_env で実行するときの入口:
    # python -m eads.materials_project <組成式> <CIF> <JSON> <空間群番号 or None>
    formula, cif_path, meta_path, spacegroup = sys.argv[1:5]
    fetch_selected(formula, None, cif_path, meta_path,
                   spacegroup_number=None if spacegroup == "None"
                   else int(spacegroup))
