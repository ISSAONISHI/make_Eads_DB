# -*- coding: utf-8 -*-
# 吸着構造を UMA で緩和して吸着エネルギーを計算し、データベース（db/adsorption_energy_db.csv）を出力する
# 実行環境: uma_env
# 光触媒を絞って並列に動かすとき: python 05_adsorption_energy.py NaTaO3 SrTiO3
#   （光触媒の名前を並べると、その光触媒だけを計算する。DB の CSV は同時に書き込まないよう作らないので、
#   全部終わったら python 05_adsorption_energy.py を名前なしで実行し直して DB を作る。計算済みの表面は飛ばされる）
import sys

from eads.adsorption_relax import gas_references, run_substrate, set_gas_references
from eads.adsorption_sites import build_adsorption_structures
from eads.calculators import Calculators
from eads.cocatalyst_equilibrate import equilibrate_surfaces, md_state
from eads.database import build_database
from settings import (photocatalysts, adsorbates, surfaces, site_mode, site_types, site_symmetry_tolerance, device,
                      force_threshold, maximum_relaxation_steps, redo_calculation, retry_unconverged, retry_failed,
                      md_temperature, md_time_step, md_number_of_steps, md_number_of_snapshots, md_friction,
                      md_random_seed, adsorption_energy_stale_only, adsorption_energy_summary_only,
                      adsorption_energy_check_only, adsorption_energy_only_retry,
                      adsorption_energy_skip_unreachable, maximum_surface_update_loops, gas_reference_energies)

calculators = None
if not adsorption_energy_summary_only:
    # UMA の計算機を準備する
    calculators = Calculators(device=device)

    # 気相の参照分子（CO2, H2, H2O）を緩和する（全光触媒で共通）
    gas_references(calculators, force_threshold=force_threshold, maximum_steps=maximum_relaxation_steps,
                   redo=redo_calculation, retry_unconverged=retry_unconverged, retry_failed=retry_failed)

# 吸着エネルギーの計算に使う気相の参照エネルギーを決める（settings.py に値を書いた分子はその値、ほかは UMA の値）
set_gas_references(gas_reference_energies)

# コマンドで光触媒の名前を指定したときは、その光触媒だけを計算する
selected = sys.argv[1:] or photocatalysts
unknown = [name for name in selected if name not in photocatalysts]
if unknown:
    raise SystemExit(f'settings.py の photocatalysts に無い光触媒です: {unknown}')
write_database = not sys.argv[1:]

for photocatalyst in selected:
    # 清浄表面と吸着構造を緩和し、吸着エネルギーと最安定サイトをまとめる（candidates.csv, best_sites.csv）
    run_substrate(photocatalyst, calculators, surfaces=surfaces, adsorbates=adsorbates, site_types=site_types,
                  stale_only=adsorption_energy_stale_only, summary_only=adsorption_energy_summary_only,
                  check_only=adsorption_energy_check_only, only_retry=adsorption_energy_only_retry,
                  skip_unreachable=adsorption_energy_skip_unreachable, force_threshold=force_threshold,
                  maximum_steps=maximum_relaxation_steps, redo=redo_calculation,
                  retry_unconverged=retry_unconverged, retry_failed=retry_failed)

    # 吸着計算の途中で、吸着種を外して緩和した表面が今の表面より 0.1 eV を超えて低かった場合は、その表面に差し替えて、
    # 吸着構造の作成と吸着エネルギーの計算をやり直す（差し替えが無くなるまで繰り返す。集計だけ・検査だけのときは行わない）
    if not (adsorption_energy_summary_only or adsorption_energy_check_only):
        for loop_number in range(1, maximum_surface_update_loops + 1):
            surfaces_before = md_state(photocatalyst)
            equilibrate_surfaces(photocatalyst, calculators, include_metals=True, use_03b_stripped=True,
                                 force_threshold=force_threshold, maximum_steps=maximum_relaxation_steps,
                                 redo=redo_calculation, temperature=md_temperature, time_step=md_time_step,
                                 number_of_steps=md_number_of_steps, number_of_snapshots=md_number_of_snapshots,
                                 friction=md_friction, random_seed=md_random_seed)
            surfaces_after = md_state(photocatalyst)
            changed_surfaces = sorted(name for name in surfaces_after
                                      if surfaces_after[name] != surfaces_before.get(name))
            if not changed_surfaces:
                print(f'##### {photocatalyst}: 差し替えられた表面はありません（{loop_number} 回目）', flush=True)
                break
            print(f'##### {photocatalyst}: 差し替えた表面（{loop_number} 回目）: {", ".join(changed_surfaces)}', flush=True)

            # 差し替えた表面の吸着構造を作り直す
            build_adsorption_structures(photocatalyst, adsorbates=adsorbates, surfaces=surfaces, site_mode=site_mode,
                                        site_types=site_types, symprec=site_symmetry_tolerance, changed_only=True)

            # 差し替えた表面の吸着エネルギーを計算し直す
            run_substrate(photocatalyst, calculators, surfaces=surfaces, adsorbates=adsorbates, site_types=site_types,
                          stale_only=True, skip_unreachable=adsorption_energy_skip_unreachable,
                          force_threshold=force_threshold, maximum_steps=maximum_relaxation_steps,
                          redo=redo_calculation, retry_unconverged=retry_unconverged, retry_failed=retry_failed)
        else:
            print(f'##### {photocatalyst}: {maximum_surface_update_loops} 回繰り返しても表面の差し替えが続いています。'
                  f'structure/{photocatalyst}/loaded_md/manifest.csv を確認してください', flush=True)

    # ここまでに計算できた吸着エネルギーをデータベースの CSV に出力する（光触媒が1つ終わるたびに更新する）
    if write_database:
        build_database(photocatalysts)

if not write_database:
    print(f'##### {", ".join(selected)} の計算が終わりました。DB の CSV は作っていません。'
          f'並列に動かした計算が全部終わったら、python 05_adsorption_energy.py を名前なしで実行してください', flush=True)
