# -*- coding: utf-8 -*-
# バルク構造を Materials Project から取得し、光触媒のバルクを UMA で緩和する
# 実行環境: uma_env（取得には環境変数 MP_API_KEY が必要）

from eads.bulk import fetch_cocatalyst_bulk, fetch_photocatalyst_bulk, relax_bulk, save_lattice_comparison
from eads.calculators import Calculators
from settings import (photocatalysts, device, force_threshold, maximum_relaxation_steps, redo_calculation,
                      retry_unconverged, retry_failed, bulk_uma_task, refetch_bulk)

# 助触媒の層に使うルチル型酸化物のバルク構造を取得する
for formula in ['IrO2', 'RuO2']:
    fetch_cocatalyst_bulk(formula, refetch=refetch_bulk)

# 光触媒のバルク構造を取得する
for photocatalyst in photocatalysts:
    fetch_photocatalyst_bulk(photocatalyst, refetch=refetch_bulk)

# UMA の計算機を準備する
calculators = Calculators(device=device)

for photocatalyst in photocatalysts:
    # 格子の3辺の長さと原子位置を緩和する（格子の角度は90度に固定）
    result = relax_bulk(photocatalyst, bulk_uma_task, calculators, force_threshold=force_threshold,
                        maximum_steps=maximum_relaxation_steps, redo=redo_calculation,
                        retry_unconverged=retry_unconverged, retry_failed=retry_failed)

    # 緩和前後の格子定数を保存する
    save_lattice_comparison(photocatalyst, [result])
