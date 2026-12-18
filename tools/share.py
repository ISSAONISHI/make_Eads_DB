# -*- coding: utf-8 -*-
# 計算結果の小さいファイル（CIF, JSON, CSV, ログ）を、リポジトリの data-share ブランチに push して共有する道具
# 使い方: python tools\share.py --db
#         python tools\share.py --summary NaTaO3
#         python tools\share.py --structures NaTaO3 SrTiO3 --dry-run
#         python tools\share.py --release all

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eads import substrates as cfg  # noqa: E402

BRANCH = "data-share"  # 共有先のブランチ（コードは入れない）
# --structures で共有しない計算途中のファイル（BFGS の軌跡とヘシアン、MD の軌跡、ログ、MACE の入力、NEB の途中経過）
STRUCTURES_EXCLUDED = {"relax.traj", "relax_bfgs.json", "relax.log",
                       "md.traj", "md.log", "worker.log", "input.traj",
                       "input.json", "band.traj"}


def structure_files(subs):
    """
    --structures で共有するファイルの一覧を返す

    structure/<光触媒>/ の下の全ファイル（初期構造・緩和後の構造の traj / cif、status.json、情報ファイル、CSV、
    neb/ の NEB の結果）から STRUCTURES_EXCLUDED を除いたものと、structure/gas/, structure/cocatalyst_bulk/,
    structure/neb_validation/（07_neb.py の検証）

    Parameters
    ----------
    subs : list of str
        光触媒の名前

    Returns
    -------
    files : list of str
        ファイルのパス
    """
    roots = [os.path.join(ROOT, "structure", s) for s in subs]
    roots += [os.path.join(ROOT, "structure", "gas"),
              os.path.join(ROOT, "structure", "cocatalyst_bulk"),
              os.path.join(ROOT, "structure", "neb_validation")]
    out = []
    for r in roots:
        for d, _, names in os.walk(r):
            out += [os.path.join(d, n) for n in names
                    if n not in STRUCTURES_EXCLUDED]
    return out


def git(args, cwd, check=True, capture=False):
    """フォルダ cwd で git コマンドを実行する（check が True なら、失敗したときに終了する）"""
    r = subprocess.run(["git"] + args, cwd=cwd, text=True,
                       capture_output=capture)
    if check and r.returncode:
        msg = (r.stderr or "").strip() if capture else ""
        raise SystemExit(f"git {' '.join(args)} failed (exit "
                         f"{r.returncode}) {msg}")
    return r


def collect(args):
    """コマンドラインの指定（--bulk, --summary, --db, --structures, --release, --paths）に当たるファイルの一覧を返す"""
    pats = []
    subs = []
    for group in (args.bulk, args.summary):
        if group:
            subs += cfg.ORDER if "all" in group else group
    if args.bulk:
        for s in (cfg.ORDER if "all" in args.bulk else args.bulk):
            pats += [f"structure/{s}/bulk/*.cif", f"structure/{s}/bulk/*.json",
                     f"structure/{s}/bulk/*.csv"]
    if args.summary:
        for s in (cfg.ORDER if "all" in args.summary else args.summary):
            pats += [f"structure/{s}/*/manifest.csv",
                     f"structure/{s}/ads/candidates.csv",
                     f"structure/{s}/ads/best_sites.csv",
                     f"structure/{s}/bulk/compare_tasks.csv",
                     f"structure/run_logs/{s}_*.log"]
        # run_all.py のログ（スクリプトごと。光触媒ごとには分かれていない）
        pats += ["structure/run_logs/0*.log"]
    if args.db:
        pats += ["db/*.csv", "structure/run_logs/all_*.log"]
    if args.release:
        # tools/release_adsorbate.py の結果（<表面>/<吸着種>/<サイト>/<外し方>/ の緩和後の構造と status、集計）
        for s in (cfg.ORDER if "all" in args.release else args.release):
            pats += [f"structure/{s}/ads_release/summary.csv",
                     f"structure/{s}/ads_release/*/*/*/*/final.cif",
                     f"structure/{s}/ads_release/*/*/*/*/status.json"]
    files = []
    if args.structures:
        files += structure_files(cfg.ORDER if "all" in args.structures
                                 else args.structures)
    for p in pats:
        files += glob.glob(os.path.join(ROOT, p))
    for p in args.paths or []:
        hits = glob.glob(os.path.join(ROOT, p))
        if not hits:
            print(f"[missing] {p}")
        files += hits
    return sorted({os.path.abspath(f) for f in files if os.path.isfile(f)})


def main():
    """
    指定されたファイルを data-share ブランチに push する

    一時フォルダに data-share ブランチを clone し（最初の1回はコードの無い新しいブランチを作る）、ファイルを
    このフォルダと同じ相対パスに複写して、commit と push を行う。作業中のフォルダ（コード、structure/、
    実行中の計算）には触れない（pull も checkout もしない）。--max-mb（既定 5 MB）より大きいファイルは除く。
    commit にはこの計算機の git の利用者名を使う。--dry-run のときは、ファイルの数と大きさを表示するだけで push しない
    """
    p = argparse.ArgumentParser(description="計算結果の小さいファイルを data-share ブランチに push する")
    p.add_argument("--bulk", nargs="+", metavar="SUBSTRATE",
                   help="バルクのフォルダ（Materials Project の登録構造、緩和後のバルク）。'all' で全光触媒")
    p.add_argument("--summary", nargs="+", metavar="SUBSTRATE",
                   help="manifest.csv, candidates.csv, best_sites.csv と実行ログ")
    p.add_argument("--db", action="store_true",
                   help="db/*.csv と structure/run_logs/all_*.log")
    p.add_argument("--release", nargs="+", metavar="SUBSTRATE",
                   help="tools/release_adsorbate.py の結果（拘束を外して緩和した構造の final.cif と status.json、"
                        "summary.csv）。'all' で全光触媒")
    p.add_argument("--paths", nargs="+",
                   help="ファイルまたは glob のパターン（リポジトリの最上位からの相対パス）")
    p.add_argument("--structures", nargs="+", metavar="SUBSTRATE",
                   help="指定した光触媒の構造・status・CSV のすべてのファイル"
                        "（計算途中のファイル STRUCTURES_EXCLUDED は除く）。'all' で全光触媒")
    p.add_argument("--dry-run", action="store_true",
                   help="ファイルの数と大きさを表示するだけで、push しない")
    p.add_argument("--max-mb", type=float, default=5.0, help="これより大きいファイル [MB] は共有しない")
    p.add_argument("--message", default=None, help="commit の文")
    args = p.parse_args()
    files = collect(args)
    keep = []
    for f in files:
        mb = os.path.getsize(f) / 1e6
        if mb > args.max_mb:
            print(f"[too large, skipped] {os.path.relpath(f, ROOT)} "
                  f"({mb:.1f} MB)")
        else:
            keep.append(f)
    if not keep:
        sys.exit("nothing to share")
    total = sum(os.path.getsize(f) for f in keep) / 1e6
    print(f"{len(keep)} file(s), {total:.1f} MB in total")
    if args.dry_run:
        return
    url = git(["remote", "get-url", "origin"], ROOT,
              capture=True).stdout.strip()
    exists = git(["ls-remote", "--heads", "origin", BRANCH], ROOT,
                 capture=True).stdout.strip() != ""
    tmp = tempfile.mkdtemp(prefix="eads_share_")
    try:
        if exists:
            git(["clone", "--quiet", "--depth", "1", "--branch", BRANCH,
                 "--single-branch", url, tmp], ROOT)
        else:
            # 最初の1回: 履歴もコードも無い新しいブランチを作る
            git(["init", "--quiet", tmp], ROOT)
            git(["remote", "add", "origin", url], tmp)
            git(["checkout", "--quiet", "--orphan", BRANCH], tmp)
            with open(os.path.join(tmp, "README.md"), "w") as f:
                f.write("Result files shared with tools/share.py (no code; "
                        "the code is on the working branch).\n")
        for f in keep:
            rel = os.path.relpath(f, ROOT)
            dst = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(f, dst)
        git(["add", "-A"], tmp)
        if git(["diff", "--cached", "--quiet"], tmp, check=False).returncode \
                == 0:
            print("no change since the last share")
            return
        msg = args.message or f"share: {len(keep)} file(s)"
        git(["commit", "--quiet", "-m", msg], tmp)
        git(["push", "--quiet", "origin", f"HEAD:{BRANCH}"], tmp)
        print(f"pushed {len(keep)} file(s) to branch {BRANCH}"
              + (":" if len(keep) <= 50 else " (list not printed)"))
        if len(keep) <= 50:
            for f in keep:
                print(f"  {os.path.relpath(f, ROOT)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
