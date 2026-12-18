# -*- coding: utf-8 -*-
# 表面の吸着サイトを列挙し、各サイトに吸着種を置いた初期構造を作る（エネルギー計算はしない）
# 実行環境: uma_env（03_cocatalyst.py の結果が必要）

from eads.adsorption_sites import build_adsorption_structures
from settings import (photocatalysts, adsorbates, surfaces, site_mode, site_types, site_symmetry_tolerance,
                      adsorption_sites_changed_only, adsorption_sites_overwrite, adsorption_sites_add,
                      adsorption_sites_allow_unconverged)

for photocatalyst in photocatalysts:
    # 対象の表面ごとにサイトを列挙して吸着構造を保存し、吸着構造の一覧（manifest.csv）を作り直す
    build_adsorption_structures(photocatalyst, adsorbates=adsorbates, surfaces=surfaces, site_mode=site_mode,
                                site_types=site_types, symprec=site_symmetry_tolerance,
                                allow_unconverged=adsorption_sites_allow_unconverged,
                                changed_only=adsorption_sites_changed_only,
                                overwrite=adsorption_sites_overwrite, add_sites=adsorption_sites_add)
