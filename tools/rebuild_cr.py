# -*- coding: utf-8 -*-
# Cr 修飾金属の表面（CrOx-on-M, Cr2O3-on-M, M-on-Cr2O3）だけを、M を殻で覆いきった構造で作り直す道具
# 今の作り方（eads/cocatalyst_build.py の CR_MODEL_VERSION）より古い構造の結果は
# structure/<光触媒>/ の下の archive_cr_cluster/（Cr4 クラスターの構造）または
# archive_cr_shell_v1/（O をすべて上に置いた殻の構造）に移してから、
# 初期構造の作成 -> 緩和 -> MD による平衡化 を 03_cocatalyst.py と同じ条件で行う。
# このあと 04_adsorption_sites.py と 05_adsorption_energy.py をそのまま実行すれば、
# 作り直した表面だけ吸着エネルギーが計算される（ほかの表面は計算済みなので飛ばされる）
# 使い方（uma_env）: python tools\rebuild_cr.py
#                    python tools\rebuild_cr.py --substrates NaTaO3 SrTiO3
#                    python tools\rebuild_cr.py --archive-only
#                    python tools\rebuild_cr.py --substrates NaTaO3 SrTaO2N --no-md   （試しに緩和だけ）

import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eads.cocatalyst_build import (CR_COMPOSITES, CR_MODEL_VERSION,  # noqa: E402
                                   build_substrate)
from eads.paths import (read_csv, read_json, sidecar_path,  # noqa: E402
                        step_dir, substrate_dir, write_csv)
import settings  # noqa: E402

# 表面ごとのフォルダを移す段階（structure/<光触媒>/<段階>/<表面>/）
SURFACE_STEPS = ["loaded", "loaded_md", "ads_initial", "ads", "ads_release",
                 "neb"]
# 表面ごとの行を移す集計表（structure/<光触媒>/ からのパス）。surface の列で判定する
SUMMARIES = [os.path.join("ads_release", "summary.csv"),
             os.path.join("neb", "summary.csv")]


def archive_name(sidecar):
    """
    Cr 修飾金属の表面の情報ファイルから、古い構造の結果の移し先のフォルダの名前を返す

    Returns
    -------
    name : str or None
        "archive_cr_cluster"（Cr4 クラスターの構造）, "archive_cr_shell_v<版>"（今より古い殻の構造）,
        今の作り方の構造なら None
    """
    layer = (sidecar or {}).get("layer") or {}
    if "shell" not in layer:
        return "archive_cr_cluster"
    version = layer.get("model_version", 1)
    if version != CR_MODEL_VERSION:
        return f"archive_cr_shell_v{version}"
    return None


def cr_names(substrate):
    """
    Cr 修飾金属の表面の名前と、古い構造なら結果の移し先を返す

    Returns
    -------
    names : list of (str, str or None)
        (表面の名前, 移し先のフォルダの名前。今の作り方の構造なら None)
    """
    in_dir = step_dir(substrate, "loaded_initial")
    mpath = os.path.join(in_dir, "manifest.csv")
    if not os.path.isfile(mpath):
        return []
    out = []
    for r in read_csv(mpath):
        if r["cocatalyst"] not in CR_COMPOSITES:
            continue
        sc = sidecar_path(in_dir, r["name"])
        out.append((r["name"],
                    archive_name(read_json(sc) if os.path.isfile(sc) else None)))
    return out


def move(src, dst):
    """src を dst に移す（dst が既にあれば、名前の末尾に番号を付ける）"""
    base, k = dst, 1
    while os.path.exists(dst):
        dst = f"{base}.{k}"
        k += 1
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)


def archive(substrate, names, arc_name):
    """
    古い Cr 修飾金属の表面の結果を structure/<光触媒>/<arc_name>/ に移す

    移すもの: 初期構造（loaded_initial/<表面>.traj / .cif / .json）、
    SURFACE_STEPS の各段階の <表面>/ フォルダ、SUMMARIES の集計表のその表面の行
    （移した行は <arc_name>/ の下の同じ名前の csv に足す）
    """
    root = substrate_dir(substrate)
    arc = os.path.join(root, arc_name)
    in_dir = step_dir(substrate, "loaded_initial")
    n = 0
    for name in names:
        for ext in (".traj", ".cif", ".json"):
            f = os.path.join(in_dir, name + ext)
            if os.path.isfile(f):
                move(f, os.path.join(arc, "loaded_initial", name + ext))
                n += 1
        for step in SURFACE_STEPS:
            d = os.path.join(root, step, name)
            if os.path.isdir(d):
                move(d, os.path.join(arc, step, name))
                n += 1
    for rel in SUMMARIES:
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            continue
        rows = read_csv(path)
        if not rows:
            continue
        fields = list(rows[0].keys())
        keep = [r for r in rows if r.get("surface") not in names]
        moved = [r for r in rows if r.get("surface") in names]
        if not moved:
            continue
        old_path = os.path.join(arc, rel)
        old = read_csv(old_path) if os.path.isfile(old_path) else []
        os.makedirs(os.path.dirname(old_path), exist_ok=True)
        write_csv(old_path, old + moved, fields)
        write_csv(path, keep, fields)
        n += 1
        print(f"  {rel}: {len(moved)} 行を {old_path} に移しました")
    print(f"{substrate}: 古い結果 {n} 件を {arc} に移しました")


def main():
    """
    Cr 修飾金属の表面だけを殻で覆いきった構造で作り直し、緩和と MD による平衡化まで行う

    条件（力のしきい値、最大ステップ数、MD の条件、device、retry の設定）は settings.py の値。
    光触媒は既定で settings.py の photocatalysts すべて
    """
    p = argparse.ArgumentParser(description="Cr 修飾金属の表面だけを殻で覆いきった構造で作り直す")
    p.add_argument("--substrates", nargs="+", default=settings.photocatalysts,
                   help="光触媒（既定: settings.py の photocatalysts）")
    p.add_argument("--archive-only", action="store_true",
                   help="古い結果を移して初期構造を作るだけで、緩和・MD はしない")
    p.add_argument("--no-md", action="store_true",
                   help="緩和までで止め、MD による平衡化はしない（試しに構造を確かめるとき）")
    args = p.parse_args()
    cr = list(CR_COMPOSITES)

    for sub in args.substrates:
        print(f"\n=== {sub}: Cr 修飾金属の表面を作り直す")
        found = cr_names(sub)
        old = [n for n, arc in found if arc]
        for arc in sorted({a for _, a in found if a}):
            archive(sub, [n for n, a in found if a == arc], arc)
        if found and not old:
            print(f"{sub}: 今の作り方（版 {CR_MODEL_VERSION}）で作成済みです（古い結果の移動はしません）")
        # 古い構造を移したとき、または Cr 修飾金属の構造がまだ無いときだけ、初期構造を作る
        # （作り直し済みなら作らない。作ると緩和済みの結果と初期構造が食い違うため）
        if old or not found:
            build_substrate(sub, cocatalysts=cr, update=True)
    if args.archive_only:
        return

    from eads.calculators import Calculators
    from eads.cocatalyst_equilibrate import equilibrate_surfaces, \
        rebuild_manifest
    from eads.cocatalyst_relax import relax_loaded_slabs
    calcs = Calculators(device=settings.device)
    for sub in args.substrates:
        print(f"\n=== {sub}: 緩和", flush=True)
        relax_loaded_slabs(sub, calcs, cocatalysts=cr,
                           force_threshold=settings.force_threshold,
                           maximum_steps=settings.maximum_relaxation_steps,
                           redo=settings.redo_calculation,
                           retry_unconverged=settings.retry_unconverged,
                           retry_failed=settings.retry_failed,
                           clean_failed=settings.clean_failed)
        if args.no_md:
            continue
        print(f"\n=== {sub}: MD による平衡化", flush=True)
        equilibrate_surfaces(sub, calcs, cocatalysts=cr,
                             force_threshold=settings.force_threshold,
                             maximum_steps=settings.maximum_relaxation_steps,
                             redo=settings.redo_calculation,
                             temperature=settings.md_temperature,
                             time_step=settings.md_time_step,
                             number_of_steps=settings.md_number_of_steps,
                             number_of_snapshots=settings.md_number_of_snapshots,
                             friction=settings.md_friction,
                             random_seed=settings.md_random_seed)
        # 平衡化の一覧を、Cr 以外の表面も含めて作り直す
        all_names = [r["name"] for r in read_csv(os.path.join(
            step_dir(sub, "loaded"), "manifest.csv"))]
        rebuild_manifest(sub, all_names)


if __name__ == "__main__":
    main()
