# -*- coding: utf-8 -*-
# 光触媒ごとの構造の設定（バルク、面、スラブ、終端）

# SUBSTRATES: 設定がそろった光触媒。PENDING: バルクは取得できるが、スラブの作り方がまだ決まっていない光触媒
# 各光触媒のキー
#   formula            Materials Project で検索する組成式
#   mp_spacegroup      None: energy above hull が最も低い登録を使う（選ばれた登録は
#                      structure/<光触媒>/bulk/<光触媒>_mp.json に記録される）。
#                      空間群番号: その空間群の中から選ぶ（最も低くない多形に使う。例: アナターゼ）
#   bulk_cell          "orthogonal": バルクのセルの角度がすべて90度であること（立方・正方・直方）。
#                      格子の3辺の長さと原子位置を緩和する（FrechetCellFilter, mask [T, T, T, F, F, F]）
#                      "near_orthogonal": 同じ体積で最も直交に近いセルを取り、その角度（90度から
#                      bulk_angle_tol_deg 以内。既定 1.5）を90度にしてから "orthogonal" と同じに扱う
#                      （単斜晶の BiVO4）
#   facet              面の名前（ペロブスカイトは擬立方の指数）
#   facet_source       面を選んだ根拠の文献
#   slab               スラブの作り方
#     normal_axis        慣用セルのどの軸を表面の法線にするか: "longest"（Pnma ペロブスカイトの (001):
#                        約 2 a_pc の長い軸）、"shortest"、または 0 / 1 / 2
#     inplane_repeat     面内の2つの軸の繰り返し数（法線の軸から循環する順）
#     planes_per_period  法線方向のバルクの1周期に含まれる原子面の数
#     anchor_element     理想的な原子面の位置を、この元素の最も低い原子に合わせる（例: Ta）
#     plane_tol_frac     |z - 理想的な原子面| / 面間隔 の上限
#     layer_types        原子面の種類の名前 -> 元素の比
#     top, bottom        最上面（露出する終端）と最下面の原子面の種類
#     n_layers           原子面の数
#     n_fixed_layers     固定する下側の原子面の数（FixAtoms）
#     vacuum_total_ang   z 方向の真空の厚さの合計 [Å]（上下に半分ずつ）
#   termination        露出する終端の名前。"auto" のときは termination_candidates の中から
#                      UMA の表面エネルギーで選び（02_slab.py）、スラブの top / bottom はその結果で決まる
#   termination_source 終端を選んだ根拠
SUBSTRATES = {
    "NaTaO3": {
        "formula": "NaTaO3",
        "mp_spacegroup": None,
        "bulk_cell": "orthogonal",
        "facet": "001",
        "facet_source": "Zhao & Selloni (2019) Phys. Rev. Materials 3, "
                        "015801",
        "slab": {
            "normal_axis": "longest",
            "inplane_repeat": [2, 2],
            "planes_per_period": 4,
            "anchor_element": "Ta",
            "plane_tol_frac": 0.35,
            "layer_types": {"NaO": {"Na": 1, "O": 1},
                            "TaO2": {"Ta": 1, "O": 2}},
            "top": "NaO",
            "bottom": "TaO2",
            "n_layers": 6,
            "n_fixed_layers": 2,
            "vacuum_total_ang": 15.0,
        },
        "termination": "NaO",
        "termination_source": "previous 01a (NaO top / TaO2 bottom); polar "
                              "surface, the cation-exchange reconstruction "
                              "of Zhao & Selloni (2019) is not treated",
    },
}


def _perovskite_001(a_site, b_site, anion_b, normal_axis, ppp, inplane, top,
                    bottom):
    """
    （擬立方）ペロブスカイト (001) のスラブの設定を作る

    A サイトの面は "<A>O"（A:O = 1:1）、B サイトの面は "<B><陰イオン>" という名前にする
    """
    b_name = b_site + "".join(f"{e}{n if n > 1 else ''}"
                              for e, n in anion_b.items())
    return {
        "normal_axis": normal_axis,
        "inplane_repeat": inplane,
        "planes_per_period": ppp,
        "anchor_element": b_site,
        "plane_tol_frac": 0.35,
        "layer_types": {f"{a_site}O": {a_site: 1, "O": 1},
                        b_name: {b_site: 1, **anion_b}},
        "top": top, "bottom": bottom,
        "n_layers": 6, "n_fixed_layers": 2, "vacuum_total_ang": 15.0,
    }


# ペロブスカイト。Materials Project で選ばれる登録の慣用セルの軸と原子面から決めた設定:
#   SrTiO3  mp-4651 I4/mcm: c 軸（7.85 Å = 2 a_pc）が (001)_pc の法線、SrO / TiO2
#   CaTiO3  mp-4019 Pnma: c 軸（7.64 Å）が法線、CaO / TiO2。終端は 02_slab.py が表面エネルギーで選ぶ
#   BaTiO3  mp-5777 Amm2（E_hull が最も低い登録）: 最も短い c 軸（3.98 Å = a_pc）が法線、BaO / TiO2
#   KTaO3   mp-3614 Pm-3m: どの軸でも同じ（2 を使う）。5原子のセル、面内は 3 x 3
#   CaTaO2N mp-556340 Pmc2_1（Materials Project に Pnma の登録が無い。E_hull 0.083 eV/atom）:
#           c 軸（7.86 Å = 2 a_pc）が法線 = b が長い Pnma の設定での (010)（Yue et al. 2026）、CaO / TaON
#   SrTaO2N mp-2583419 Ama2（40原子、a, b, c ~ 2 a_pc）: a 軸（0）が法線
#           （原子面が SrO / TaON になる唯一の軸）。面内は 1 x 1（8.2 x 8.1 Å）
SUBSTRATES.update({
    "SrTiO3": {
        "formula": "SrTiO3", "mp_spacegroup": None, "bulk_cell": "orthogonal",
        "facet": "001", "facet_source": "Padilla & Vanderbilt (1998)",
        "slab": _perovskite_001("Sr", "Ti", {"O": 2}, "longest", 4, [2, 2],
                                "TiO2", "SrO"),
        "termination": "TiO2",
        "termination_source": "specification table 3-2 (Padilla & "
                              "Vanderbilt 1998)"},
    "CaTiO3": {
        "formula": "CaTiO3", "mp_spacegroup": None, "bulk_cell": "orthogonal",
        "facet": "001", "facet_source": "Eglitis & Vanderbilt (2008)",
        "slab": _perovskite_001("Ca", "Ti", {"O": 2}, "longest", 4, [2, 2],
                                None, None),
        "termination": "auto",
        "termination_candidates": ["CaO", "TiO2"],
        "termination_source": "01c: UMA surface energies (Eglitis & "
                              "Vanderbilt 2008: CaO and TiO2 close)"},
    "BaTiO3": {
        "formula": "BaTiO3", "mp_spacegroup": None, "bulk_cell": "orthogonal",
        "facet": "001", "facet_source": "Eglitis & Vanderbilt (2007)",
        "slab": _perovskite_001("Ba", "Ti", {"O": 2}, "shortest", 2, [2, 2],
                                "TiO2", "BaO"),
        "termination": "TiO2",
        "termination_source": "specification table 3-2 (Eglitis & "
                              "Vanderbilt 2007)"},
    "KTaO3": {
        "formula": "KTaO3", "mp_spacegroup": None, "bulk_cell": "orthogonal",
        "facet": "001", "facet_source": "Zhao & Selloni (2019)",
        "slab": _perovskite_001("K", "Ta", {"O": 2}, 2, 2, [3, 3],
                                "KO", "TaO2"),
        "termination": "KO",
        "termination_source": "specification table 3-2 (Zhao & Selloni "
                              "2019; Wang et al. 2018)"},
    "CaTaO2N": {
        "formula": "CaTaO2N", "mp_spacegroup": None,
        "bulk_cell": "orthogonal",
        "facet": "010", "facet_source": "Yue et al. (2026), Pnma setting",
        "slab": _perovskite_001("Ca", "Ta", {"O": 1, "N": 1}, "longest", 4,
                                [2, 2], "TaON", "CaO"),
        "termination": "TaON",
        "termination_source": "specification table 3-2 (Yue et al. 2026)"},
    "SrTaO2N": {
        "formula": "SrTaO2N", "mp_spacegroup": None,
        "bulk_cell": "orthogonal",
        "facet": "001", "facet_source": "Ouhbi & Aschauer (2018)",
        "slab": _perovskite_001("Sr", "Ta", {"O": 1, "N": 1}, 0, 4, [1, 1],
                                "TaON", "SrO"),
        "termination": "TaON",
        "termination_source": "specification table 3-2 (Ouhbi & Aschauer "
                              "2018)"},
})

# TiO2 アナターゼ (101): mp-390（I4_1/amd。TiO2 の登録の中で E_hull も最も低い）。
# 慣用セルの ase.build.surface (1, 0, 1) は 10.33 x 3.78 Å の長方形のセルで、Ti4O8 の単位
# （O2 / Ti4O4 の帯 / O2。単位の中の原子は 0.73 Å 以内、単位の間は 1.18 Å、周期 3.52 Å）が
# 積み重なっている。1.0 Å より大きいすき間で分けた単位は化学量論組成で、最上部は2配位の O になる。
# 面内は 1 x 3（10.3 x 11.3 Å）、4単位（約 12.9 Å）、下の2単位を固定
SUBSTRATES["TiO2"] = {
    "formula": "TiO2", "mp_spacegroup": 141, "bulk_cell": "orthogonal",
    "facet": "101", "facet_source": "Lazzeri et al. (2001) PRB 63, 155409",
    "slab": {"mode": "miller", "miller": [1, 0, 1], "inplane_repeat": [1, 3],
             "unit_gap_ang": 1.0,
             "layer_types": {"TiO2": {"Ti": 1, "O": 2}},
             "top": "TiO2", "bottom": "TiO2",
             "n_layers": 4, "n_fixed_layers": 2, "vacuum_total_ang": 15.0},
    "termination": "stoichiometric",
    "termination_source": "specification table 3-2 (Lazzeri et al. 2001)"}

# BiVO4: 単斜晶のクリノビスバナイト（C2/c, 15。Materials Project で最も低い登録は正方晶の
# シーライト I4_1/a, mp-23044）。直交に近い I2/b 型のセル（約 5.2 x 5.1 x 11.7 Å）で計算する
# （bulk_cell "near_orthogonal": 単斜晶の角度（実験値 90.4 度）は90度にして緩和しない）。
# 半局所的な DFT では単斜晶の構造が正方晶のほうへ緩和する（Kweon & Hwang (2012) Phys. Rev. B
# 86, 165209; Liu et al. (2022) Chem. Mater. 34, 5334）。UMA (oc22) でそうなるかどうかは
# 01_bulk.py の結果から分かる。
# 面: 長い軸に垂直な面（I2/b 型のセルでは "001"。C2/c と I2/a の設定では長い軸は b で、
# この面は (010)）。光で生じた電子が集まる面（Li et al. (2013) Nat. Commun. 4, 1432 の {010}。
# その {010} がこの面であることは、軸の取り方の通常の解釈によるもので、論文では確認していない）。
# 長い軸の方向には、1周期に BiVO4 の層が4つ積み重なっている（Bi と V が同じ面にあり、
# VO4 四面体の O がその上下の約 0.9 Å にある。層の間隔は約 2.9 Å）。層と層の間で切れば
# V-O 結合は切れず、どの層も化学量論組成なので、終端は1通り。
# 面内は 2 x 2（約 10.4 x 10.2 Å）、4層（約 10.5 Å）、下の2層を固定: 96 原子。
# この相の低指数の化学量論的な表面の DFT 計算: Zhao, Li & Zou (2011) RSC Adv. 1, 874
SUBSTRATES["BiVO4"] = {
    "formula": "BiVO4", "mp_spacegroup": 15,
    "bulk_cell": "near_orthogonal",
    "facet": "001",
    "facet_source": "Li et al. (2013) Nat. Commun. 4, 1432 ({010} in the "
                    "setting with the long axis b)",
    "slab": {"normal_axis": "longest", "inplane_repeat": [2, 2],
             "planes_per_period": 4, "anchor_element": "V",
             "plane_tol_frac": 0.40,
             "layer_types": {"BiVO4": {"Bi": 1, "V": 1, "O": 4}},
             "top": "BiVO4", "bottom": "BiVO4",
             "n_layers": 4, "n_fixed_layers": 2, "vacuum_total_ang": 15.0},
    "termination": "stoichiometric",
    "termination_source": "cut between two BiVO4 layers (no V-O bond "
                          "broken); decided 2026-12-07"}

# バルクは 01_bulk.py で取得できるが、スラブの作り方がまだ決まっていない光触媒（現在は無い）
PENDING = {}

# 計算する順番
ORDER = ["NaTaO3", "SrTiO3", "CaTiO3", "BaTiO3", "KTaO3", "TiO2",
         "CaTaO2N", "SrTaO2N", "BiVO4"]

# 吸着サイトの選び方（04_adsorption_sites.py）: "most_exposed"（サイトの集合・種類・元素ごとに
# 最も露出したサイトだけに絞る）または "all"
SITE_MODE = "most_exposed"

# バルクの緩和に使う UMA のタスク: oc22（パイプライン全体で oc22 を使う）。
# NaTaO3 のバルクでの比較: oc22 は a b c = 5.5323 5.5839 7.8694 Å、omat は 5.5308 5.5827 7.8695 Å。
# スラブは <光触媒>_bulk_oc22.cif から作る
BULK_TASK = "oc22"
BULK_TASKS_COMPARED = ("oc22", "omat")


def get(substrate):
    """設定がそろった光触媒の設定を返す（準備中・未登録のときは終了する）"""
    if substrate in PENDING:
        raise SystemExit(f"光触媒 {substrate!r} は準備中です（01_bulk.py でバルクを"
                         f"取得できるだけで、スラブの設定がまだありません）")
    if substrate not in SUBSTRATES:
        raise SystemExit(f"光触媒 {substrate!r} の設定がありません。"
                         f"eads/substrates.py にあるもの: {list(SUBSTRATES)}")
    return SUBSTRATES[substrate]


def get_any(substrate):
    """光触媒の設定を返す（準備中のものも含む。バルクの取得に使う）"""
    if substrate in SUBSTRATES:
        return SUBSTRATES[substrate]
    if substrate in PENDING:
        return PENDING[substrate]
    raise SystemExit(f"光触媒 {substrate!r} の設定がありません")


def ready_in_order():
    """設定がそろった光触媒の名前を、計算する順番で返す"""
    return [s for s in ORDER if s in SUBSTRATES]
