# -*- coding: utf-8 -*-
"""
tools/share.py -- push small result files (CIF, JSON, CSV, logs) to the
"data-share" branch of the repository, so that they can be read without
sending them by hand.

  python tools\\share.py --bulk SrTiO3 CaTiO3 BaTiO3
  python tools\\share.py --bulk all
  python tools\\share.py --summary NaTaO3        (manifests, candidates,
                                                 best_sites, run logs)
  python tools\\share.py --paths structure/NaTaO3/loaded/NaTaO3_f001_NiO/final.cif
  python tools\\share.py --db
  python tools\\share.py --structures NaTaO3 SrTiO3 --dry-run   (count only)
  python tools\\share.py --structures NaTaO3 SrTiO3

How: the files are copied into a temporary clone of the data-share branch
(created on the first use, with no code in it) under the same relative
paths as in this folder, committed and pushed. This working folder (code,
structure/, the running calculation) is not touched: no pull, no
checkout. Files larger than --max-mb (default 5 MB) are skipped (e.g.
trajectories); the git identity of this computer is used for the commit.

--structures (added 2026-12-01): every file under structure/<substrate>/
(initial, relaxed and final structures as .traj / .cif, status.json,
sidecar .json, every CSV) except the per-step working files
STRUCTURES_EXCLUDED (BFGS trajectories and Hessians, MD trajectories,
logs, MACE inputs, NEB checkpoints), plus structure/gas/,
structure/cocatalyst_bulk/ and structure/neb_validation/ (05 --validate).
The 05 results of a substrate (structure/<substrate>/neb/: end points,
final bands neb.traj, path.csv, summary.csv) are part of its folder.
With --dry-run nothing is pushed: only the number and size of the files.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "config"))
import substrates as cfg  # noqa: E402

BRANCH = "data-share"
STRUCTURES_EXCLUDED = {"relax.traj", "relax_bfgs.json", "relax.log",
                       "md.traj", "md.log", "worker.log", "input.traj",
                       "input.json", "band.traj"}


def structure_files(subs):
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
    r = subprocess.run(["git"] + args, cwd=cwd, text=True,
                       capture_output=capture)
    if check and r.returncode:
        msg = (r.stderr or "").strip() if capture else ""
        raise SystemExit(f"git {' '.join(args)} failed (exit "
                         f"{r.returncode}) {msg}")
    return r


def collect(args):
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
    if args.db:
        pats += ["db/*.csv", "structure/run_logs/all_*.log"]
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
    p = argparse.ArgumentParser(description="Push small result files to "
                                            "the data-share branch")
    p.add_argument("--bulk", nargs="+", metavar="SUBSTRATE",
                   help="bulk folders (MP entry, relaxed bulk); 'all' for "
                        "every substrate")
    p.add_argument("--summary", nargs="+", metavar="SUBSTRATE",
                   help="manifests, candidates, best sites and run logs")
    p.add_argument("--db", action="store_true",
                   help="db/*.csv and the run_all logs")
    p.add_argument("--paths", nargs="+",
                   help="files or glob patterns relative to this folder")
    p.add_argument("--structures", nargs="+", metavar="SUBSTRATE",
                   help="every structure / status / CSV file of these "
                        "substrates (see the module docstring); 'all'")
    p.add_argument("--dry-run", action="store_true",
                   help="only count the files and their size")
    p.add_argument("--max-mb", type=float, default=5.0)
    p.add_argument("--message", default=None)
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
            # first use: a new branch with no history and no code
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
