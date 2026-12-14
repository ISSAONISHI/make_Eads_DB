# -*- coding: utf-8 -*-
# フォルダの場所と、JSON / CSV の読み書き（全段階で共通）

import csv
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # リポジトリの最上位
STRUCTURE_DIR = os.path.join(BASE_DIR, "structure")  # 各段階の入出力（git の管理外）
CONFIG_DIR = os.path.join(BASE_DIR, "config")
DB_DIR = os.path.join(BASE_DIR, "db")
DB_CSV = os.path.join(DB_DIR, "adsorption_energy_db.csv")  # 吸着エネルギーのデータベース（05_adsorption_energy.py）

COCATALYST_BULK_DIR = os.path.join(STRUCTURE_DIR, "cocatalyst_bulk")  # ルチル型酸化物（IrO2, RuO2）のバルク。全光触媒で共通
GAS_DIR = os.path.join(STRUCTURE_DIR, "gas")  # 気体の基準（CO2, H2, H2O）。全光触媒で共通

# 段階の名前 -> structure/<光触媒>/ の下のフォルダ名
#   bulk            01_bulk.py: Materials Project の登録構造と緩和後のバルク
#   slab_initial    02_slab.py: 緩和後のバルクから切り出したスラブ
#   slab            02_slab.py: 緩和後のスラブ（終端の比較も含む）
#   loaded_initial  03_cocatalyst.py: 助触媒を載せたスラブ
#   loaded          03_cocatalyst.py: 緩和後の助触媒担持スラブ
#   loaded_md       03_cocatalyst.py: MD で平衡化し直した酸化物表面
#   ads_initial     04_adsorption_sites.py: 各サイトに吸着種を置いた構造
#   ads             05_adsorption_energy.py: 緩和の結果と吸着エネルギー
# このほか structure/<光触媒>/neb/（07_neb.py: NEB の両端・バンド・障壁）、
# structure/neb_validation/（07_neb.py の検証用の fcc(111) スラブ）、
# db/descriptor_db.csv（06_features.py: 表面ごとに1行の特徴量と NEB の障壁）がある
STEP_DIRS = {
    "bulk": "bulk",
    "slab_initial": "slab_initial",
    "slab": "slab",
    "loaded_initial": "loaded_initial",
    "loaded": "loaded",
    "loaded_md": "loaded_md",
    "ads_initial": "ads_initial",
    "ads": "ads",
}


def substrate_dir(substrate):
    """structure/<光触媒>/ のパスを返す"""
    return os.path.join(STRUCTURE_DIR, substrate)


def step_dir(substrate, step):
    """
    structure/<光触媒>/<段階のフォルダ>/ のパスを返す

    Parameters
    ----------
    substrate : str
        光触媒の名前
    step : str
        段階の名前（STEP_DIRS のキー）

    Returns
    -------
    path : str
        フォルダのパス
    """
    if step not in STEP_DIRS:
        raise ValueError(f"unknown step {step!r}; valid: {list(STEP_DIRS)}")
    return os.path.join(substrate_dir(substrate), STEP_DIRS[step])


def sidecar_path(directory, name):
    """構造に付ける情報ファイル <directory>/<name>.json のパスを返す"""
    return os.path.join(directory, f"{name}.json")


def write_json(path, data):
    """data を JSON ファイルに書き出す"""
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def read_json(path):
    """JSON ファイルを読み込む"""
    with open(path) as f:
        return json.load(f)


def write_csv(path, rows, fieldnames):
    """
    辞書のリストを CSV ファイルに書き出す

    Parameters
    ----------
    path : str
        保存先
    rows : list of dict
        1行分の辞書のリスト
    fieldnames : list of str
        列名（この順に書き出す）
    """
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_csv(path):
    """CSV ファイルを、1行ごとの辞書のリストとして読み込む"""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def is_oxide_surface(sidecar, symbols):
    """
    酸化物の表面かどうかを返す

    助触媒なし（cocatalyst が "None"）の光触媒表面か、O を含む助触媒層
    （格子に合わせた酸化物、ルチル型の層、Cr で修飾した金属）のとき True

    Parameters
    ----------
    sidecar : dict
        助触媒担持スラブの情報ファイル（03_cocatalyst.py が作る）の内容
    symbols : list of str
        全原子の元素記号

    Returns
    -------
    is_oxide : bool
        酸化物の表面なら True
    """
    layer = sidecar.get("layer_indices") or []
    return sidecar.get("cocatalyst") == "None" or not layer or \
        any(symbols[i] == "O" for i in layer)
