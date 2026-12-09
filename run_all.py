# -*- coding: utf-8 -*-
"""
run_all.py -- run the whole pipeline unattended, substrate by substrate
in config ORDER (NaTaO3 -> SrTiO3 -> ...), every step resumable.

Run in uma_env, in the repository folder (00a / 00c run in mace_env by
themselves through `conda run`; the Materials Project key must be in the
MP_API_KEY environment variable when a bulk still has to be fetched):
  python run_all.py
  python run_all.py --substrates NaTaO3
  python run_all.py --fetch-pending      (00a for every substrate, also the
                                          pending ones, then stop)

Steps per substrate (each a separate process; a finished structure is
skipped and an interrupted one resumes, so the whole command can simply be
started again after a stop):
  00c  rutile cocatalyst bulks (once, mace_env)
  00a  substrate bulk from the Materials Project (mace_env); also when
       the saved entry has another space group than config mp_spacegroup
  00b  bulk relaxation
  01c  termination from UMA surface energies (termination "auto" only)
  01a  slab
  01b  slab relaxation              02a  cocatalyst layers
  02b  loaded-slab relaxation
  02c  oxide surfaces (MD), then 02c --include-metals for the metals
  03a  --changed-only (site mode of config SITE_MODE)
  03b  --stale-only
  loop (at most --max-loops times): 02c --include-metals
       --use-03b-stripped (adopts a surface relaxed by the 03b energy
       test when it is more than 0.1 eV below the surface in use), then,
       if a surface changed, 03a --changed-only and 03b --stale-only;
       stops when no surface changes
  04   database CSV (every ready substrate)
  06   descriptor database CSV (energy barrier descriptors from 04; the
       NEB barriers of 05 where they exist. 05 itself is not part of this
       run: start 05_neb_barriers.py by hand)
A step that fails (non-zero exit) stops this substrate; the run goes on
with the next one and lists the failures at the end. The output of every
step is also written to structure/run_logs/<substrate>_<step>.log.
Pending substrates (config PENDING: slab not set yet) are skipped.
"""

import argparse
import datetime
import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import substrates as cfg  # noqa: E402
from common import (COCATALYST_BULK_DIR, STRUCTURE_DIR, read_json,  # noqa: E402
                    step_dir)

METALS = ["Fe", "Co", "Ni", "Cu", "Ru", "Rh", "Pd", "Ag", "Os", "Ir", "Pt",
          "Au"]
LOG_DIR = os.path.join(STRUCTURE_DIR, "run_logs")


def mace_python():
    conda = os.environ.get("CONDA_EXE") or "conda"
    return [conda, "run", "-n", "mace_env", "--no-capture-output", "python"]


def run(label, cmd, log_name):
    """Run `cmd`, echo and log its output; returns the exit code."""
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"{log_name}.log")
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n##### {stamp} {label}: {' '.join(cmd)}", flush=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n##### {stamp} {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        proc.wait()
        log.write(f"##### exit {proc.returncode}\n")
    if proc.returncode:
        print(f"##### {label} FAILED (exit {proc.returncode}); log: "
              f"{log_path}", flush=True)
    return proc.returncode


def py(script):
    return [sys.executable, os.path.join(ROOT, script)]


def md_state(sub):
    """{surface: (chosen, energy)} of the 02c results (to see whether
    --use-03b-stripped changed a surface)."""
    d = step_dir(sub, "loaded_md")
    out = {}
    if os.path.isdir(d):
        for name in os.listdir(d):
            st = os.path.join(d, name, "status.json")
            if os.path.isfile(st):
                s = read_json(st)
                out[name] = (s.get("chosen"), s.get("energy_eV"),
                             s.get("adopt"))
    return out


def need_key(path, refetch=False):
    if (refetch or not os.path.isfile(path)) and \
            not os.environ.get("MP_API_KEY"):
        sys.exit(f"{path} has to be fetched from the Materials Project: set "
                 f"MP_API_KEY first (set MP_API_KEY=<key> in the Anaconda "
                 f"Prompt)")


def other_spacegroup(sub):
    """True if the saved bulk entry has another space group than config
    mp_spacegroup asks for (00a then fetches the right one)."""
    want = cfg.get(sub).get("mp_spacegroup")
    meta = os.path.join(step_dir(sub, "bulk"), f"{sub}_mp.json")
    return want is not None and os.path.isfile(meta) and \
        read_json(meta).get("spacegroup_number") != want


def run_substrate(sub, args):
    s = ["--substrates", sub]
    bulk_cif = os.path.join(step_dir(sub, "bulk"), f"{sub}_mp.cif")
    refetch = other_spacegroup(sub)
    if not os.path.isfile(bulk_cif) or refetch:
        need_key(bulk_cif, refetch)
        if run("00a", mace_python() + [os.path.join(ROOT, "00a_fetch_bulk.py")]
               + s, f"{sub}_00a"):
            return "00a"
    steps = [("00b", py("00b_relax_bulk.py") + s)]
    if cfg.get(sub)["termination"] == "auto":
        steps.append(("01c", py("01c_compare_terminations.py") + s))
    steps += [
        ("01a", py("01a_build_slabs.py") + s),
        ("01b", py("01b_relax_slabs.py") + s),
        ("02a", py("02a_build_loaded_slabs.py") + s),
        ("02b", py("02b_relax_loaded.py") + s),
        ("02c", py("02c_equilibrate_oxides.py") + s),
        ("02c-metals", py("02c_equilibrate_oxides.py") + s
         + ["--include-metals", "--cocatalysts"] + METALS),
        ("03a", py("03a_build_adsorption_structures.py") + s
         + ["--changed-only"]),
        ("03b", py("03b_relax_adsorption.py") + s + ["--stale-only"]),
    ]
    for label, cmd in steps:
        if run(f"{sub} {label}", cmd, f"{sub}_{label}"):
            return label
    for k in range(1, args.max_loops + 1):
        before = md_state(sub)
        if run(f"{sub} 02c-stripped (loop {k})",
               py("02c_equilibrate_oxides.py") + s
               + ["--include-metals", "--use-03b-stripped"],
               f"{sub}_02c-stripped"):
            return "02c-stripped"
        after = md_state(sub)
        changed = sorted(n for n in after if after[n] != before.get(n))
        if not changed:
            print(f"##### {sub}: no surface changed by the 03b energy test "
                  f"(loop {k})", flush=True)
            break
        print(f"##### {sub}: surfaces changed (loop {k}): "
              f"{', '.join(changed)}", flush=True)
        for label, cmd in (
                ("03a", py("03a_build_adsorption_structures.py") + s
                 + ["--changed-only"]),
                ("03b", py("03b_relax_adsorption.py") + s
                 + ["--stale-only"])):
            if run(f"{sub} {label} (loop {k})", cmd, f"{sub}_{label}"):
                return label
    else:
        print(f"##### {sub}: still changing after {args.max_loops} loops; "
              f"check structure/{sub}/loaded_md/manifest.csv", flush=True)
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description="Run the whole pipeline")
    p.add_argument("--substrates", nargs="+", default=None,
                   help="default: every ready substrate in config ORDER")
    p.add_argument("--max-loops", type=int, default=3,
                   help="rounds of 02c --use-03b-stripped / 03a / 03b")
    p.add_argument("--fetch-pending", action="store_true",
                   help="only fetch every substrate bulk (00a --all, also "
                        "the pending substrates) and stop")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    if importlib.util.find_spec("fairchem") is None and not args.fetch_pending:
        sys.exit("run_all.py must be started in uma_env (conda activate "
                 "uma_env)")
    if args.fetch_pending:
        if not os.environ.get("MP_API_KEY"):
            sys.exit("set MP_API_KEY first")
        sys.exit(run("00a --all", mace_python()
                     + [os.path.join(ROOT, "00a_fetch_bulk.py"), "--all"],
                     "all_00a"))
    for formula in ("IrO2", "RuO2"):
        cif = os.path.join(COCATALYST_BULK_DIR, f"{formula}_mp.cif")
        if not os.path.isfile(cif):
            need_key(cif)
            if run("00c", mace_python()
                   + [os.path.join(ROOT, "00c_fetch_cocatalyst_bulk.py")],
                   "all_00c"):
                sys.exit("00c failed")
            break
    subs = args.substrates or cfg.ready_in_order()
    pending = [x for x in cfg.ORDER if x in cfg.PENDING]
    if pending and not args.substrates:
        print(f"pending (skipped until their slab is set): "
              f"{', '.join(pending)}")
    failures = {}
    for sub in subs:
        cfg.get(sub)
        failed = run_substrate(sub, args)
        if failed:
            failures[sub] = failed
        if not run("04", py("04_build_db_csv.py"), "all_04"):
            run("06", py("06_build_descriptor_db.py"), "all_06")
    print("\n##### run_all finished")
    for sub in subs:
        print(f"  {sub}: {'FAILED at ' + failures[sub] if sub in failures else 'done'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
