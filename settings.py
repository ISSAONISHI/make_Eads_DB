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
# バルクを緩和して実験の格子定数と比べる UMA のタスク（それぞれ Materials Project の構造から出発して緩和する）
bulk_uma_tasks_to_compare = ['oc20', 'oc22']
# 採用するタスク（02_slab.py は、このタスクで緩和したバルクからスラブを作る。01_bulk.py の比較を見て決める）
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
# 気相の参照分子のエネルギー [eV]。値を書いた分子はその値を使い、None の分子は UMA で計算した値を使う
# （oc22 は気相分子を学習していないので、UMA で計算すると H2 が 0.64 eV、H2O が 1.42 eV、CO2 が 0.42 eV ずれる）
#   H2, H2O: OC22（oc22 のタスクの学習データ）と同じ計算条件の DFT（PBE）の値。
#            Tran et al. (2023) ACS Catal. 13, 3066 の Supporting Information Table S9 の
#            H: -3.386 eV = E(H2) / 2 と O: -7.459 eV = E(H2O) - E(H2) から求めた
#   CO2:     同じ表に CO2 の値は無いので、表の C: -7.332 eV = E(CO) - E(O) と、PBE での水性ガスシフト反応
#            CO + H2O -> CO2 + H2 の反応エネルギー -0.723 eV から求めた:
#            E(CO2) = E(CO) + [E(H2O) - E(H2)] - 0.723 = -14.791 - 7.459 - 0.723
#            反応エネルギーの出典: Kitchin, Modeling Materials Using Density Functional Theory の
#            "Water gas shift example"（VASP, PBE, カットオフ 350 eV。OC22 は 500 eV なので、数十 meV の違いはありうる）
gas_reference_energies = {'H2': -6.772, 'H2O': -14.231, 'CO2': -22.973}
# 吸着計算の途中でより安定な表面が見つかったときに、表面を差し替えて計算し直す回数の上限
maximum_surface_update_loops = 3

# ----- 06_features.py -----
# この段階だけの設定は無い（対象は共通の photocatalysts。NEB の結果は 07_neb.py を実行済みの表面だけ入る）

# ----- 07_neb.py -----
# 計算する対象の切り替え
# False: 光触媒に助触媒を載せた表面（04, 05 の結果が必要）, True: 検証用の清浄な金属 fcc(111) 表面（文献の DFT の値と比べる）
neb_validation = False
# 計算する光触媒（neb_validation = False のとき）
neb_photocatalysts = ['NaTaO3']
# 計算する表面（neb_validation = False のとき）。助触媒の名前または表面の名前で指定する
neb_surfaces = ['Rh', 'CrOx-on-Rh', 'Cr2O3-on-Rh', 'Rh-on-Cr2O3',
                'Au', 'CrOx-on-Au', 'Cr2O3-on-Au', 'Au-on-Cr2O3',
                'Ag', 'CrOx-on-Ag', 'Cr2O3-on-Ag', 'Ag-on-Cr2O3']
# 検証に使う fcc 金属（neb_validation = True のとき）
neb_validation_metals = ['Pt', 'Rh']
# 計算する反応
# 'OH_formation': O* + H* -> OH*, 'H2O_formation': OH* + H* -> H2O*, 'O2_dissociation': O2* -> 2 O*
neb_reactions = ['OH_formation', 'H2O_formation', 'O2_dissociation']
# NEB に使う UMA のタスク（タスクは未定。担持表面は oc22 で計算済みなので、oc22 以外は検証のときだけ使える）
neb_uma_task = 'oc22'
# 2つ目の原子（H または O）を置くサイトの選び方: 先に置いた吸着種からの面内距離が範囲内のサイトを、近い順に試す
neb_number_of_neighbour_sites = 4  # 試すサイトの数
neb_minimum_site_distance = 1.5  # 面内距離の下限 [Å]
neb_maximum_site_distance = 3.6  # 面内距離の上限 [Å]
# NEB の条件（両端の構造の緩和には共通の force_threshold と maximum_relaxation_steps を使う）
neb_number_of_images = 7  # 両端の間に置くイメージの数
neb_spring_constant = 0.1  # ばね定数 [eV/Å^2]
neb_force_threshold = 0.05  # NEB を終える力のしきい値 [eV/Å]
neb_force_threshold_stage1 = 0.2  # 第1段階（climbing image なし）を終える力のしきい値 [eV/Å]
neb_maximum_steps_stage1 = 300  # 第1段階の最大ステップ数
neb_maximum_steps = 1000  # 第2段階（climbing image あり）の最大ステップ数。未収束の NEB はこの値を増やすと続きから計算する
# True: 計算をせず、結果のまとめ（summary.csv）だけを作り直す
neb_summary_only = False

# ----- このファイルを書き換えずに設定を変える方法 -----
# 同じフォルダに settings_local.py を作り、変えたい変数だけを書くと、上の値より優先される
# （例: neb_validation = True）。settings_local.py は git で管理しないので、git pull でコードを更新しても
# 消えず、更新の妨げにもならない。元に戻すときは settings_local.py の行を消すか、ファイルごと削除する
try:
    from settings_local import *  # noqa: F401,F403
except ImportError:
    pass
