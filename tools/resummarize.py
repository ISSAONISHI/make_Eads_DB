# -*- coding: utf-8 -*-
# 計算をやり直さずに、吸着エネルギーの集計と2つの DB（吸着エネルギー、特徴量）を作り直す道具
# （settings.py の gas_reference_energies を変えたときなどに使う。UMA は使わない）
# 使い方: python tools\resummarize.py

import os
import subprocess
import sys

# True: 作り直した結果をリポジトリ（data-share ブランチ）に送る
upload_results = True

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eads.adsorption_relax import run_substrate, set_gas_references  # noqa: E402
from eads.database import build_database  # noqa: E402
from eads.features import (build, neb_results, read_adsorption_energies, save_descriptor_db,  # noqa: E402
                           structure_features, substrates_in)
from settings import photocatalysts, adsorbates, surfaces, site_types, gas_reference_energies  # noqa: E402

# 吸着エネルギーの計算に使う気相の参照エネルギーを決める（settings.py に値を書いた分子はその値、ほかは UMA の値）
set_gas_references(gas_reference_energies)

for photocatalyst in photocatalysts:
    # 計算済みの結果から、吸着エネルギーと最安定サイトをまとめ直す（candidates.csv, best_sites.csv）
    run_substrate(photocatalyst, None, surfaces=surfaces, adsorbates=adsorbates, site_types=site_types,
                  summary_only=True)

# 吸着エネルギーの DB（db/adsorption_energy_db.csv）を作り直す
build_database(photocatalysts)

# 特徴量の DB（db/descriptor_db.csv）を作り直す
adsorption_rows = read_adsorption_energies(photocatalysts)
descriptor_rows = build(adsorption_rows, neb_results(substrates_in(adsorption_rows)),
                        structure=structure_features(substrates_in(adsorption_rows)))
save_descriptor_db(descriptor_rows)

# 作り直した DB・集計・気相の参照エネルギーをリポジトリ（data-share ブランチ）に送る
if upload_results:
    repository_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, os.path.join(repository_directory, 'tools', 'share.py'), '--db',
                    '--summary', *photocatalysts, '--paths', 'structure/gas/gas_references.json',
                    'structure/gas/gas_reference_sources.json'], cwd=repository_directory)
