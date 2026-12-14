# make_Eads_DB

助触媒を担持した光触媒表面の吸着エネルギーのデータベースを、機械学習ポテンシャル（UMA）で作るコード。

## 使い方

1. `settings.py` の値を書き換える（計算する光触媒・助触媒・吸着種、収束条件など）。
2. 番号順にスクリプトを実行する（`uma_env`）。

```
python 01_bulk.py                バルクの取得（Materials Project）と緩和
python 02_slab.py                スラブの作成と緩和
python 03_cocatalyst.py          助触媒の担持、緩和、MD による表面のならし
python 04_adsorption_sites.py    吸着サイトの列挙と吸着構造の作成
python 05_adsorption_energy.py   吸着構造の緩和、吸着エネルギーの計算、DB の出力
python 06_features.py            特徴量（エネルギー障壁の記述子）の表の出力
python 07_neb.py                 表面反応のエネルギー障壁（NEB）
```

`python run_all.py` は 01〜06 を順番に実行する。計算済みの構造は skip されるので、途中で止めても同じコマンドで続きから実行できる。

Materials Project からの取得には、環境変数 `MP_API_KEY` に API キーを設定しておく（キーはファイルに書かない）。

## フォルダ

| 場所 | 内容 |
|---|---|
| `settings.py` | 計算の設定 |
| `01_bulk.py` 〜 `07_neb.py` | 計算の手順（上から下へ読める） |
| `eads/` | 手順から呼び出す関数。光触媒ごとの結晶面・終端などの設定は `eads/substrates.py` |
| `tools/` | 図の作成、検証、計算結果の共有 |
| `old/` | 今の流れでは使わない道具（保管用） |
| `env/` | 計算環境（`uma_env`, `mace_env`）の作り方 |
| `structure/` | 計算の入出力（git では管理しない） |
| `db/` | 出力されるデータベース（`adsorption_energy_db.csv`, `descriptor_db.csv`） |

## 計算環境

- `uma_env`: UMA（fairchem-core）。すべてのスクリプトはこの環境で実行する。
- `mace_env`: MACE と mp-api。UMA の緩和が収束しない構造の前緩和と、Materials Project からの取得のときに、スクリプトが自動で呼び出す。
