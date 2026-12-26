# -*- coding: utf-8 -*-
# 光触媒のスラブに助触媒を載せて UMA で緩和し、MD で表面をならす
# 実行環境: uma_env（先に 02_slab.py を実行しておく）

from eads.calculators import Calculators
from eads.cocatalyst_build import METALS, build_substrate
from eads.cocatalyst_equilibrate import equilibrate_surfaces
from eads.cocatalyst_relax import relax_loaded_slabs
from settings import (photocatalysts, cocatalysts, device, force_threshold, maximum_relaxation_steps,
                      redo_calculation, retry_unconverged, retry_failed, clean_failed, rebuild_loaded_slabs,
                      update_loaded_slabs, md_temperature, md_time_step, md_number_of_steps,
                      md_number_of_snapshots, md_friction, md_random_seed)

# UMA の計算機を準備する
calculators = Calculators(device=device)

for photocatalyst in photocatalysts:
    # 緩和済みのスラブに助触媒の層を載せた初期構造を作る
    build_substrate(photocatalyst, cocatalysts=cocatalysts, overwrite=rebuild_loaded_slabs,
                    update=update_loaded_slabs)

    # 助触媒を載せたスラブを緩和する（光触媒の下側の面の原子は固定）
    relax_loaded_slabs(photocatalyst, calculators, force_threshold=force_threshold,
                       maximum_steps=maximum_relaxation_steps, redo=redo_calculation,
                       retry_unconverged=retry_unconverged, retry_failed=retry_failed, clean_failed=clean_failed)

    # 酸化物の表面（担持なしと、O を含む助触媒）を MD でならし、最もエネルギーの低い構造を選ぶ
    equilibrate_surfaces(photocatalyst, calculators, force_threshold=force_threshold,
                         maximum_steps=maximum_relaxation_steps, redo=redo_calculation,
                         temperature=md_temperature, time_step=md_time_step, number_of_steps=md_number_of_steps,
                         number_of_snapshots=md_number_of_snapshots, friction=md_friction,
                         random_seed=md_random_seed)

    # 金属の表面も同じ手順にかける（緩和だけの構造より 0.1 eV を超えて低いときだけ採用する）
    equilibrate_surfaces(photocatalyst, calculators, cocatalysts=METALS, include_metals=True,
                         force_threshold=force_threshold, maximum_steps=maximum_relaxation_steps,
                         redo=redo_calculation, temperature=md_temperature, time_step=md_time_step,
                         number_of_steps=md_number_of_steps, number_of_snapshots=md_number_of_snapshots,
                         friction=md_friction, random_seed=md_random_seed)
