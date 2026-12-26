# -*- coding: utf-8 -*-
# バルク構造を Materials Project から取得し、光触媒のバルクを UMA で緩和する
# 実行環境: uma_env（取得には環境変数 MP_API_KEY が必要）

from eads.bulk import (compare_bulk_with_literature, fetch_cocatalyst_bulk, fetch_photocatalyst_bulk, relax_bulk,
                       save_lattice_comparison)
from eads.calculators import Calculators
from settings import (photocatalysts, device, force_threshold, maximum_relaxation_steps, redo_calculation,
                      retry_unconverged, retry_failed, bulk_uma_tasks_to_compare, refetch_bulk)

# 助触媒の層に使うルチル型酸化物のバルク構造を取得する
for formula in ['IrO2', 'RuO2']:
    fetch_cocatalyst_bulk(formula, refetch=refetch_bulk)

# 光触媒のバルク構造を取得する
for photocatalyst in photocatalysts:
    fetch_photocatalyst_bulk(photocatalyst, refetch=refetch_bulk)

# UMA の計算機を準備する
calculators = Calculators(device=device)

for photocatalyst in photocatalysts:
    # 取得した構造から出発して、比べるタスクそれぞれで格子の3辺の長さと原子位置を緩和する（格子の角度は90度に固定）
    results = []
    for uma_task in bulk_uma_tasks_to_compare:
        result = relax_bulk(photocatalyst, uma_task, calculators, force_threshold=force_threshold,
                            maximum_steps=maximum_relaxation_steps, redo=redo_calculation,
                            retry_unconverged=retry_unconverged, retry_failed=retry_failed)
        results.append(result)

    # 緩和前後の格子定数を保存する
    save_lattice_comparison(photocatalyst, results)

# 緩和後の格子定数を実験値と比べ、どのタスクが近いかを表示する
# （この結果を見て、スラブの作成に使うタスクを settings.py の bulk_uma_task に書く）
compare_bulk_with_literature(photocatalysts, bulk_uma_tasks_to_compare)
