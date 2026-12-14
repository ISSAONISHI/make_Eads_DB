# -*- coding: utf-8 -*-
# 計算の設定。このファイルの値を書き換えてから、番号順にスクリプトを実行する

# ----- 共通 -----
# 計算する光触媒（構造の設定は eads/substrates.py）
photocatalysts = ['NaTaO3', 'SrTiO3', 'CaTiO3', 'BaTiO3', 'KTaO3', 'TiO2', 'CaTaO2N', 'SrTaO2N', 'BiVO4']
# 担持する助触媒（'None' は担持なし）
cocatalysts = ['None',
               'Fe', 'Co', 'Ni', 'Cu', 'Ru', 'Rh', 'Pd', 'Ag', 'Os', 'Ir', 'Pt', 'Au',
               'CoOx', 'MnOx', 'FeOOH', 'NiO', 'Cu2O', 'Cr2O3', 'IrOx', 'RuO2',
               'CrOx-on-Rh', 'Cr2O3-on-Rh', 'Rh-on-Cr2O3',
               'CrOx-on-Au', 'Cr2O3-on-Au', 'Au-on-Cr2O3',
               'CrOx-on-Ag', 'Cr2O3-on-Ag', 'Ag-on-Cr2O3']
# 吸着種
adsorbates = ['CO2', 'COOH', 'CO', 'H', 'OH', 'O', 'OOH']

# 計算に使う装置（'cuda': GPU, 'cpu': CPU）
device = 'cuda'
# 構造緩和を終える力のしきい値 [eV/Å]（UMA）
force_threshold = 0.002
# 構造緩和の最大ステップ数
maximum_relaxation_steps = 3000

# 計算済みの構造をもう一度計算するかどうか
redo_calculation = False  # True: 以前の結果（status.json）を無視して計算し直す
retry_unconverged = False  # True: 未収束（unconverged）の構造だけ続きから計算する
retry_failed = False  # True: 失敗（failed）の構造だけ計算し直す
clean_failed = False  # True: 失敗・未収束の構造のフォルダを消して最初から計算する

# ----- 01_bulk.py -----
# バルクの緩和に使う UMA のタスク
bulk_uma_task = 'oc22'
# True: 取得済みのバルク構造があっても Materials Project から取り直す
refetch_bulk = False

# ----- 02_slab.py -----
# True: 終端が決定済み（termination.json がある）でも、表面エネルギーから終端を決め直す（終端が 'auto' の光触媒のみ）
redo_termination = False
# True: 作成済みのスラブがあっても作り直す
rebuild_slab = False

# ----- 03_cocatalyst.py -----
# 助触媒を載せた初期構造を作り直すかどうか
rebuild_loaded_slabs = False  # True: 作成済みの初期構造があっても、全部作り直す
update_loaded_slabs = False  # True: cocatalysts に書いた助触媒の初期構造だけ作り直す（ほかの助触媒の構造は残す）
# 表面をならす分子動力学（MD）計算の条件
md_temperature = 298.0  # 温度 [K]
md_time_step = 1.0  # 時間刻み [fs]
md_number_of_steps = 5000  # ステップ数（md_number_of_snapshots の倍数にする）
md_number_of_snapshots = 5  # MD の途中から等間隔に取り出して緩和する構造の数
md_friction = 0.01  # Langevin 熱浴の摩擦係数 [1/fs]
md_random_seed = 0  # 初速度と熱浴に使う乱数の種

# ----- 04_adsorption_sites.py -----
# 計算する表面の名前の一覧（例: ['NaTaO3_f001_Pt']）。None なら全部
surfaces = None
# 吸着種を置くサイトの選び方
# 'most_exposed': サイトの組・種類・元素が同じサイトのうち、最も露出したサイトだけ, 'all': 対称性で区別されるすべてのサイト
site_mode = 'most_exposed'
# 使うサイトの種類（'top': 原子の真上, 'bridge': 2原子の間, 'hollow': 3原子の間）
site_types = ['top', 'bridge', 'hollow']
# 対称性で同じサイトとみなす位置のずれの許容値 [Å]
site_symmetry_tolerance = 0.1
# 作成済みの表面の吸着構造を作り直すかどうか
adsorption_sites_changed_only = True  # True: 元にした表面の構造または site_mode が変わった表面だけ作り直す
adsorption_sites_overwrite = False  # True: 作成済みの表面も作り直す（adsorption_sites_changed_only が False のとき）
adsorption_sites_add = False  # True: 作成済みの表面のフォルダを残し、adsorbates のうちまだ無い構造だけを足す
# True: 助触媒を載せた表面の緩和が未収束（unconverged）の表面にも吸着種を置く
adsorption_sites_allow_unconverged = False

# ----- 05_adsorption_energy.py -----
# 計算する表面を絞るかどうか
# True: 清浄表面が未計算か、元にした表面の構造が変わった表面（古い結果は削除する）と、計算が終わっていない表面だけを計算する
adsorption_energy_stale_only = True
# True: 計算をせず、吸着エネルギーの集計（candidates.csv, best_sites.csv）と DB の出力だけをやり直す
adsorption_energy_summary_only = False
# True: 吸着構造の緩和をせず、表面の再構成の検査（エネルギーの検査）と集計だけを行う
adsorption_energy_check_only = False
# True: retry_unconverged / retry_failed を True にした状態（未収束・失敗）の吸着構造だけを計算する
adsorption_energy_only_retry = False
# True: 吸着種の拘束を初期構造で満たせないサイト（吸着構造の leash_reachable が False）を計算しない
adsorption_energy_skip_unreachable = False

# ----- 06_features.py -----
# (06 準備中)

# ----- 07_neb.py -----
# (07 準備中)
