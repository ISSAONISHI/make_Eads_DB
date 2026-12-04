# -*- coding: utf-8 -*-
"""
tools/auto_share.py -- upload the results of a substrate to the data-share
branch by itself when run_all.py has finished it (added 2026-12-04). Start
it in a second console next to the running pipeline and leave it; it uses
no GPU and only reads the results (any environment in which tools/share.py
runs).

  python tools\\auto_share.py
  python tools\\auto_share.py --interval 5
  python tools\\auto_share.py --include-finished     (also upload what is
                                                     finished already)
  python tools\\auto_share.py --once                 (one check, then stop)

When a substrate counts as finished
-----------------------------------
run_all.py runs 04 right after the last step of every substrate, and 04
rewrites db/adsorption_energy_db.csv. A substrate is finished when
  - it has rows in that CSV, and
  - no file under structure/<substrate>/ is newer than the CSV, and
  - both held at two checks in a row (so a pipeline that was restarted and
    is about to continue the substrate is not mistaken for a finished one).
Then
  python tools/share.py --structures <substrate> --summary <substrate> --db
is run (structures, manifests, the run logs of the substrate and the
database). If the upload fails (e.g. no network) it is tried again at the
next check.

What is uploaded when
---------------------
  first start: the substrates that are finished already are taken as
    uploaded (by hand) and only remembered, unless --include-finished.
  later: every substrate that becomes finished; and a substrate whose
    files changed after its upload (e.g. surfaces recomputed with the layer
    restraint) is uploaded again once it is finished again.
  State: structure/run_logs/auto_share_state.json (delete it to start
  over). The script stops by itself when every ready substrate of
  config/substrates.py is finished and uploaded (--forever: keep
  watching); Ctrl+C stops it at any time without harm.
"""

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE if os.path.isfile(os.path.join(HERE, "run_all.py")) \
    else os.path.dirname(HERE)
STRUCTURE_DIR = os.path.join(ROOT, "structure")
DB_CSV = os.path.join(ROOT, "db", "adsorption_energy_db.csv")
STATE = os.path.join(STRUCTURE_DIR, "run_logs", "auto_share_state.json")
SHARE = os.path.join(ROOT, "tools", "share.py")


def log(text):
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {text}", flush=True)


def ready_substrates():
    """Ready substrates in config ORDER, or None if the config cannot be
    read."""
    sys.path.insert(0, os.path.join(ROOT, "config"))
    try:
        import substrates as cfg
        return list(cfg.ready_in_order())
    except Exception:
        return None


def db_substrates():
    if not os.path.isfile(DB_CSV):
        return []
    try:
        with open(DB_CSV, newline="", encoding="utf-8") as f:
            seen = []
            for r in csv.DictReader(f):
                if r.get("substrate") and r["substrate"] not in seen:
                    seen.append(r["substrate"])
            return seen
    except Exception:
        return []            # 04 is writing it right now: next check


def newest_mtime(substrate):
    """Modification time of the newest file under structure/<substrate>."""
    newest = 0.0
    for d, _, names in os.walk(os.path.join(STRUCTURE_DIR, substrate)):
        for n in names:
            try:
                newest = max(newest, os.path.getmtime(os.path.join(d, n)))
            except OSError:
                pass             # removed while walking (03b --stale-only)
    return newest


def finished_now():
    """{substrate: newest file time} of the substrates that look finished
    at this moment."""
    if not os.path.isfile(DB_CSV):
        return {}
    t_db = os.path.getmtime(DB_CSV)
    out = {}
    for sub in db_substrates():
        t = newest_mtime(sub)
        if t and t <= t_db:
            out[sub] = t
    return out


def read_state():
    if os.path.isfile(STATE):
        try:
            with open(STATE) as f:
                return json.load(f)
        except Exception:
            pass
    return None


def write_state(state):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    with open(STATE, "w") as f:
        json.dump(state, f, indent=2)


def upload(substrate):
    cmd = [sys.executable, SHARE, "--structures", substrate, "--summary",
           substrate, "--db"]
    log(f"uploading {substrate}: {' '.join(cmd[1:])}")
    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace")
    for line in proc.stdout.strip().splitlines()[-5:]:
        print(f"    {line}", flush=True)
    if proc.returncode:
        log(f"upload of {substrate} FAILED (exit {proc.returncode}); it "
            f"is tried again at the next check")
    return proc.returncode == 0


def main():
    p = argparse.ArgumentParser(description="Upload finished substrates")
    p.add_argument("--interval", type=float, default=10.0,
                   help="minutes between two checks (default 10)")
    p.add_argument("--include-finished", action="store_true",
                   help="first start: also upload the substrates that are "
                        "finished already")
    p.add_argument("--once", action="store_true",
                   help="one check (uploads what is due), then stop")
    p.add_argument("--forever", action="store_true",
                   help="do not stop when every ready substrate is "
                        "uploaded")
    args = p.parse_args()
    if not os.path.isfile(SHARE):
        sys.exit(f"{SHARE} not found: put this script in the repository "
                 f"folder (next to run_all.py) or in its tools folder")
    ready = ready_substrates()
    state = read_state()
    first = finished_now()
    if state is None:
        state = {"uploaded": {}}
        if not args.include_finished:
            state["uploaded"] = dict(first)
            log("first start: taken as uploaded already: "
                + (", ".join(first) or "-")
                + " (use --include-finished to upload them too)")
        write_state(state)
    log(f"watching {DB_CSV} every {args.interval:g} min; ready substrates: "
        f"{', '.join(ready) if ready else 'unknown'}; Ctrl+C to stop")
    previous = {} if not args.once else first
    try:
        while True:
            now = finished_now()
            for sub, t in now.items():
                done = state["uploaded"].get(sub)
                if done is not None and t <= done:
                    continue                 # uploaded, nothing new
                if previous.get(sub) != t:
                    log(f"{sub} looks finished; confirming at the next "
                        f"check")
                    continue
                if upload(sub):
                    state["uploaded"][sub] = t
                    write_state(state)
            previous = now
            running = [s for s in (ready or []) if s not in now]
            if args.once:
                break
            if ready and not running and not args.forever and all(
                    state["uploaded"].get(s, -1) >= now[s] for s in ready):
                log("every ready substrate is finished and uploaded; "
                    "stopping")
                break
            time.sleep(args.interval * 60.0)
    except KeyboardInterrupt:
        log("stopped")


if __name__ == "__main__":
    main()
