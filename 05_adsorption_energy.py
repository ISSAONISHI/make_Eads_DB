# -*- coding: utf-8 -*-
# 吸着構造を UMA で緩和して吸着エネルギーを計算し、データベース（db/adsorption_energy_db.csv）を出力する
# 実行環境: uma_env

from eads.adsorption_relax import gas_references, run_substrate
from eads.calculators import Calculators
from eads.database import build_database
from settings import (photocatalysts, adsorbates, surfaces, site_types, device, force_threshold,
                      maximum_relaxation_steps, redo_calculation, retry_unconverged, retry_failed,
                      adsorption_energy_stale_only, adsorption_energy_summary_only, adsorption_energy_check_only,
                      adsorption_energy_only_retry, adsorption_energy_skip_unreachable)

calculators = None
if not adsorption_energy_summary_only:
    # UMA の計算機を準備する
    calculators = Calculators(device=device)

    # 気相の参照分子（CO2, H2, H2O）を緩和する（全光触媒で共通）
    gas_references(calculators, force_threshold=force_threshold, maximum_steps=maximum_relaxation_steps,
                   redo=redo_calculation, retry_unconverged=retry_unconverged, retry_failed=retry_failed)

for photocatalyst in photocatalysts:
    # 清浄表面と吸着構造を緩和し、吸着エネルギーと最安定サイトをまとめる（candidates.csv, best_sites.csv）
    run_substrate(photocatalyst, calculators, surfaces=surfaces, adsorbates=adsorbates, site_types=site_types,
                  stale_only=adsorption_energy_stale_only, summary_only=adsorption_energy_summary_only,
                  check_only=adsorption_energy_check_only, only_retry=adsorption_energy_only_retry,
                  skip_unreachable=adsorption_energy_skip_unreachable, force_threshold=force_threshold,
                  maximum_steps=maximum_relaxation_steps, redo=redo_calculation,
                  retry_unconverged=retry_unconverged, retry_failed=retry_failed)

# 全光触媒の吸着エネルギーをデータベースの CSV に出力する
build_database(photocatalysts)
