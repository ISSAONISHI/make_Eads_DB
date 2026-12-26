# -*- coding: utf-8 -*-
# 分子（H2, H2O, OH など）が離れた Cr 修飾金属の表面を、離れていない構造に戻し、計算し直す準備をする道具
# （エネルギー計算はしない）。古い結果は消さずに structure/<光触媒>/archive_detached/ に移す
# 使い方: python tools\fix_detached.py                   調べて表示するだけ（何も変えない）
#         python tools\fix_detached.py --apply           表面を戻し、その表面の吸着の結果と、失敗した吸着構造を移す
#         python tools\fix_detached.py --stale-release   吸着の結果より古い release の結果を移す（05 の後に実行する）
# --apply の後に 04_adsorption_sites.py と 05_adsorption_energy.py を実行すると、移した分だけが計算される

import argparse
import glob
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ase.io import read, write  # noqa: E402
from eads import substrates as cfg  # noqa: E402
from eads.cocatalyst_build import CR_COMPOSITES  # noqa: E402
from eads.cocatalyst_equilibrate import detached_fragments  # noqa: E402
from eads.paths import (read_json, step_dir, substrate_dir,  # noqa: E402
                        write_json)

ARCHIVE = "archive_detached"


def archive(substrate, path, copy=False):
    """path を structure/<光触媒>/archive_detached/ の下の同じ相対パスに移す（copy が True なら写す）"""
    rel = os.path.relpath(path, substrate_dir(substrate))
    base = dst = os.path.join(substrate_dir(substrate), ARCHIVE, rel)
    k = 1
    while os.path.exists(dst):
        dst = f"{base}.{k}"
        k += 1
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if copy:
        shutil.copy2(path, dst)
    else:
        shutil.move(path, dst)


def clean_candidate(work, status):
    """
    MD の候補（02b, md1000 など）のうち、分子が離れていない、最もエネルギーの低い構造を返す

    Returns
    -------
    best : (float, str) or None
        （エネルギー, 候補の名前）。無ければ None
    notes : list of str
        使えない候補とその理由
    """
    found, notes = [], []
    for label, c in status.get("candidates", {}).items():
        traj = os.path.join(work, label, "final.traj")
        st = os.path.join(work, label, "status.json")
        if ":" in label or c.get("status") != "converged":
            continue
        if not (os.path.isfile(traj) and os.path.isfile(st)):
            notes.append(f"{label}: ファイルがありません")
            continue
        if abs(float(read_json(st)["energy_eV"])
               - float(c["energy_eV"])) > 1e-6:
            notes.append(f"{label}: 記録とエネルギーが違います")
            continue
        gone = detached_fragments(read(traj))
        if gone:
            notes.append(f"{label}: {', '.join(gone)} が離れています")
            continue
        found.append((float(c["energy_eV"]), label))
    return (min(found) if found else None), notes


def revert(substrate, name, status, label):
    """表面 name を候補 label の構造に戻し、元の構造と、その表面の吸着・release の結果を移す"""
    work = os.path.join(step_dir(substrate, "loaded_md"), name)
    for f in ("final.traj", "final.cif", "status.json"):
        archive(substrate, os.path.join(work, f), copy=True)
    for d in (os.path.join(step_dir(substrate, "ads"), name),
              os.path.join(substrate_dir(substrate), "ads_release", name)):
        if os.path.isdir(d):
            archive(substrate, d)
    final = read(os.path.join(work, label, "final.traj"))
    final.pbc = [True, True, False]
    write(os.path.join(work, "final.traj"), final)
    write(os.path.join(work, "final.cif"), final)
    c = status["candidates"][label]
    e02b = status.get("energy_02b_relaxed_eV")
    before = status["chosen"]
    for k in ("replaced", "dE_vs_replaced_eV"):
        status.pop(k, None)
    status.update({"chosen": label, "energy_eV": c["energy_eV"],
                   "chosen_relax_route": c.get("relax_route"),
                   "adopt": True, "reverted_from": before,
                   "dE_vs_02b_relaxed_eV":
                       c["energy_eV"] - e02b if e02b is not None else None})
    write_json(os.path.join(work, "status.json"), status)


def main():
    """指定された処理を、光触媒ごとに行う"""
    p = argparse.ArgumentParser(description="分子が離れた Cr 修飾金属の表面を戻し、計算し直す準備をする")
    p.add_argument("--substrates", nargs="+", default=cfg.ORDER, help="光触媒の名前（既定: 全部）")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true", help="実際に戻す（付けなければ表示だけ）")
    g.add_argument("--stale-release", action="store_true", help="吸着の結果より古い release の結果を移す")
    args = p.parse_args()
    if args.stale_release:
        n = 0
        for sub in args.substrates:
            for st in glob.glob(os.path.join(substrate_dir(sub), "ads_release",
                                             "*", "*", "*", "*", "status.json")):
                run = os.path.dirname(st)
                parts = run.split(os.sep)[-4:-1]
                start = os.path.join(step_dir(sub, "ads"), *parts, "final.traj")
                if not os.path.isfile(start) or \
                        os.path.getmtime(start) > os.path.getmtime(st):
                    archive(sub, run)
                    n += 1
                    print("移しました:", "/".join(parts), os.path.basename(run))
        print(f"古い release の結果 {n} 件を移しました")
        return
    n_surface = n_none = n_failed = 0
    for sub in args.substrates:
        for st in sorted(glob.glob(os.path.join(step_dir(sub, "loaded_md"),
                                                "*", "status.json"))):
            work = os.path.dirname(st)
            name = os.path.basename(work)
            s = read_json(st)
            if s.get("cocatalyst") not in CR_COMPOSITES or \
                    s.get("status") != "converged":
                continue
            gone = detached_fragments(read(os.path.join(work, "final.traj")))
            if not gone:
                continue
            best, notes = clean_candidate(work, s)
            print(f"{name}: 今の構造 {s['chosen']}（{', '.join(gone)} が離れている）")
            for note in notes:
                print(f"    {note}")
            if best is None:
                n_none += 1
                print("    -> 戻せる構造がありません（そのまま）")
                continue
            n_surface += 1
            print(f"    -> {best[1]}（今の構造より "
                  f"{best[0] - float(s['energy_eV']):+.3f} eV）")
            if args.apply:
                revert(sub, name, s, best[1])
        for st in sorted(glob.glob(os.path.join(step_dir(sub, "ads"), "*", "*",
                                                "*", "status.json"))):
            site = os.path.dirname(st)
            if site.split(os.sep)[-2] != "surface" and \
                    read_json(st).get("status") == "failed":
                n_failed += 1
                print("失敗:", "/".join(site.split(os.sep)[-3:]))
                if args.apply:
                    archive(sub, site)
    print(f"\n戻す表面 {n_surface} 個、戻せない表面 {n_none} 個、失敗した吸着構造 {n_failed} 件"
          + ("（移しました）" if args.apply else "（表示だけ。--apply で実行）"))


if __name__ == "__main__":
    main()
