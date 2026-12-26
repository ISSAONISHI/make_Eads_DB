# -*- coding: utf-8 -*-
# 表面反応（O* + H* -> OH*, OH* + H* -> H2O*, O2* -> 2 O*）のエネルギー障壁を NEB 法と UMA で計算する
# 実行環境: uma_env（両端の構造の緩和で MACE が必要になったときは、自動で mace_env が使われる）
# 保留中: 始状態の選び方によって障壁が大きく変わることが分かり（eads/neb_reactions.py の SEPARATED_SELECTION の説明）、
#         結果はまだ特徴量として採用していない

from eads.calculators import Calculators
from eads.neb_reactions import (check_neb_settings, loaded_surface, run_reaction, summarize_loaded_surfaces,
                                summarize_validation, surface_name, validation_surface)
from settings import (device, force_threshold, maximum_relaxation_steps, redo_calculation, neb_validation,
                      neb_photocatalysts, neb_surfaces, neb_validation_metals, neb_reactions, neb_uma_task,
                      neb_number_of_neighbour_sites, neb_minimum_site_distance, neb_maximum_site_distance,
                      neb_number_of_images, neb_spring_constant, neb_force_threshold, neb_force_threshold_stage1,
                      neb_maximum_steps_stage1, neb_maximum_steps, neb_summary_only)

# 設定を確かめる（担持表面で使える UMA のタスクは oc22 だけ）
check_neb_settings(neb_uma_task, neb_validation, neb_reactions)

# UMA の計算機を準備する
if not neb_summary_only:
    calculators = Calculators(device=device, uma_task=neb_uma_task)

if neb_validation:
    # ----- 検証: 清浄な金属 fcc(111) 表面 -----
    if not neb_summary_only:
        for metal in neb_validation_metals:
            # バルクの格子定数を緩和し、3 x 3・4層のスラブを作って緩和する
            surface, reason = validation_surface(metal, calculators, force_threshold=force_threshold,
                                                 maximum_steps=maximum_relaxation_steps, redo=redo_calculation)
            if surface is None:
                print(f'[skip] {metal}(111): {reason}', flush=True)
                continue

            for reaction in neb_reactions:
                # 反応の両端の構造を作って緩和し、NEB で障壁を計算する
                run_reaction(surface, reaction, calculators,
                             number_of_neighbour_sites=neb_number_of_neighbour_sites,
                             minimum_site_distance=neb_minimum_site_distance,
                             maximum_site_distance=neb_maximum_site_distance,
                             number_of_images=neb_number_of_images, spring_constant=neb_spring_constant,
                             neb_force_threshold=neb_force_threshold,
                             neb_force_threshold_stage1=neb_force_threshold_stage1,
                             neb_maximum_steps_stage1=neb_maximum_steps_stage1, neb_maximum_steps=neb_maximum_steps,
                             force_threshold=force_threshold, maximum_steps=maximum_relaxation_steps,
                             redo=redo_calculation)

    # 結果を文献の値と並べてまとめる（structure/neb_validation/summary.csv）
    summarize_validation()

else:
    # ----- 光触媒に助触媒を載せた表面 -----
    for photocatalyst in neb_photocatalysts:
        if not neb_summary_only:
            for wanted_surface in neb_surfaces:
                # 助触媒の名前（または表面の名前）から表面を探す
                name, cocatalyst = surface_name(photocatalyst, wanted_surface)
                if name is None:
                    print(f'[skip] {wanted_surface}: {photocatalyst} の表面ではありません', flush=True)
                    continue

                # 吸着エネルギーの計算結果から、拘束と最安定サイトの吸着構造を読み込む
                surface, reason = loaded_surface(photocatalyst, name, cocatalyst)
                if surface is None:
                    print(f'[skip] {name}: {reason}', flush=True)
                    continue

                for reaction in neb_reactions:
                    # 反応の両端の構造を作って緩和し、NEB で障壁を計算する
                    run_reaction(surface, reaction, calculators,
                                 number_of_neighbour_sites=neb_number_of_neighbour_sites,
                                 minimum_site_distance=neb_minimum_site_distance,
                                 maximum_site_distance=neb_maximum_site_distance,
                                 number_of_images=neb_number_of_images, spring_constant=neb_spring_constant,
                                 neb_force_threshold=neb_force_threshold,
                                 neb_force_threshold_stage1=neb_force_threshold_stage1,
                                 neb_maximum_steps_stage1=neb_maximum_steps_stage1,
                                 neb_maximum_steps=neb_maximum_steps,
                                 force_threshold=force_threshold, maximum_steps=maximum_relaxation_steps,
                                 redo=redo_calculation)

        # 結果をまとめる（structure/<光触媒>/neb/summary.csv。06_features.py が読む）
        summarize_loaded_surfaces(photocatalyst)
