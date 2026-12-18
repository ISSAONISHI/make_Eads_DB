# -*- coding: utf-8 -*-
# 緩和済みのバルクから光触媒のスラブを作り、UMA で緩和する
# 実行環境: uma_env（先に 01_bulk.py を実行しておく）

from eads import substrates
from eads.calculators import Calculators
from eads.slab_build import build_and_save_slab
from eads.slab_relax import relax_slabs
from eads.slab_termination import choose_termination
from settings import (photocatalysts, device, force_threshold, maximum_relaxation_steps, redo_calculation,
                      retry_unconverged, retry_failed, clean_failed, bulk_uma_task, redo_termination, rebuild_slab)

# UMA の計算機を準備する
calculators = Calculators(device=device)

for photocatalyst in photocatalysts:
    # 終端が 'auto' の光触媒は、2つの終端の表面エネルギーを比べて終端を決める
    if substrates.get(photocatalyst)['termination'] == 'auto':
        choose_termination(photocatalyst, bulk_uma_task, calculators, force_threshold=force_threshold,
                           maximum_steps=maximum_relaxation_steps, redo=redo_termination)

    # 緩和済みのバルクからスラブを切り出す
    build_and_save_slab(photocatalyst, bulk_uma_task, overwrite=rebuild_slab)

    # スラブを緩和する（下側の面の原子は固定）
    relax_slabs(photocatalyst, calculators, force_threshold=force_threshold, maximum_steps=maximum_relaxation_steps,
                redo=redo_calculation, retry_unconverged=retry_unconverged, retry_failed=retry_failed,
                clean_failed=clean_failed)
