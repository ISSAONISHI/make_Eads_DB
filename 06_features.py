# -*- coding: utf-8 -*-
# 吸着エネルギーの DB から、表面ごとの特徴量（エネルギー障壁の記述子と NEB の結果）の表 db/descriptor_db.csv を作る
# 実行環境: どれでもよい（ファイルを読むだけで、UMA は使わない）

from eads.features import (build, neb_results, read_adsorption_energies, save_descriptor_db, structure_features,
                           substrates_in)
from settings import photocatalysts

# 吸着エネルギーの DB（db/adsorption_energy_db.csv。表面 x 吸着種ごとに1行）から、対象の光触媒の行を読み込む
adsorption_rows = read_adsorption_energies(photocatalysts)

# NEB の結果（structure/<光触媒>/neb/summary.csv。07_neb.py の出力）を、あるものだけ読み込む
neb = neb_results(substrates_in(adsorption_rows))

# 計算済みの構造の記録から、吸着の形・吸着に使った表面・OOH の行き先を読み込む（新しい計算はしない）
structure = structure_features(substrates_in(adsorption_rows))

# 表面（光触媒 x 助触媒）ごとに1行にまとめる。計算する内容（式は eads/features.py の barrier_descriptors）:
#   E_<吸着種>, src_<吸着種>       7つの吸着種（CO2, COOH, CO, H, OH, O, OOH）の吸着エネルギー [eV] とその出所
#   OER_dE1〜dE4, OER_dEmax(4)     OER の各段階のエネルギー差 E_OH, E_O - E_OH, E_OOH - E_O, 4.92 - E_OOH とその最大値
#   CO2RR_dE1, dE2, CO2RR_dEmax    CO2 還元の各段階のエネルギー差 E_COOH - E_CO2, E_CO - E_COOH とその最大値
#   HER_absE                       |E_H|
#   dE_COOH_H, dE_CO_H             E_COOH - E_H, E_CO - E_H
#   Ea_<反応>, Ea_rev_<反応>, dE_<反応>, neb_<反応>   NEB の正反応・逆反応の障壁、反応エネルギー、status
#   rxn_<反応>                     素反応の反応エネルギー（式は eads/features.py の reaction_energies）:
#                                  O* + H* -> OH*, OH* + H* -> H2O(g), OOH* -> O* + OH*, COOH* -> CO* + OH*, CO2* -> CO* + O*
#   site_, bond_, cn_<吸着種>      最安定サイトの種類、結合している表面の原子の元素と数
#   OOH_class                      拘束を外した OOH の行き先（kept / h_transfer / split / depends）
#   surface_chosen, surface_dE_vs_relaxed_eV, layer_...   吸着に使った表面の出どころと、助触媒の層の崩れ
descriptor_rows = build(adsorption_rows, neb, structure=structure)

# 表を保存する
save_descriptor_db(descriptor_rows)
