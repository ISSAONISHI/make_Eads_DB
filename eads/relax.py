# -*- coding: utf-8 -*-
"""
relax.py -- resumable BFGS that resets its Hessian when it stalls (02b,
03b).

ASE's BFGS skips the Hessian update when the step is below 1e-7 A
(ase/optimize/bfgs.py). Once the Hessian estimate has gone bad (e.g. at
the kink of a leash window) the steps can stay that small and the
optimizer never moves again; in 02b three structures kept the same energy
and fmax for 10000 steps and converged within 150 steps after the saved
Hessian was deleted. Here, if no atom moves more than STALL_DISP_ANG
between a step and the step STALL_STEPS earlier, the saved Hessian
(restart file) is deleted and BFGS continues from the current positions
with a fresh Hessian, at most MAX_HESSIAN_RESETS times per run.
A restart file that cannot be read (e.g. the run was stopped while BFGS
was writing it) is deleted, and BFGS starts with a fresh Hessian.

ASE's BFGS writes the restart file (the 3N x 3N Hessian as JSON, about
6 MB for 186 atoms) after every step. Here it is written only every
HESS_SAVE_EVERY steps and when the run ends (to a temporary file, then
renamed), which does not change the optimization itself; a run stopped
in between resumes from the trajectory's last positions with the Hessian
saved up to HESS_SAVE_EVERY steps earlier.
"""

import hashlib
import os

import numpy as np
from ase.io import read
from ase.io.jsonio import read_json, write_json
from ase.io.trajectory import Trajectory
from ase.optimize import BFGS

STALL_STEPS = 20
STALL_DISP_ANG = 1e-6
MAX_HESSIAN_RESETS = 10
HESS_SAVE_EVERY = 50


def fingerprint(path):
    """Short hash of the atomic positions of a structure file (detects a
    surface rebuilt under the same path, e.g. by 02c)."""
    pos = np.round(read(path).positions, 5)
    return hashlib.sha1(pos.tobytes()).hexdigest()[:16]


class _Stalled(Exception):
    pass


def _save_hessian(opt, hess_path):
    """Write the BFGS state in the layout BFGS.read() expects."""
    state = getattr(opt, "state", None)
    hessian = state.hessian if state is not None else getattr(opt, "H", None)
    if hessian is None or opt.pos0 is None:
        return
    tmp = hess_path + ".tmp"
    with open(tmp, "w") as fd:
        write_json(fd, (hessian, opt.pos0, opt.forces0, opt.maxstep))
    os.replace(tmp, hess_path)


def _drop_unreadable(hess_path, log_path):
    if not os.path.isfile(hess_path):
        return
    try:
        with open(hess_path) as fd:
            read_json(fd)
    except Exception:
        os.remove(hess_path)
        with open(log_path, "a") as log:
            log.write(f"# {hess_path} could not be read; removed, "
                      f"fresh Hessian\n")


def run_bfgs(atoms, traj_path, hess_path, log_path, fmax, max_steps,
             append):
    """BFGS on `atoms` (calculator and constraints already set) for at most
    max_steps steps in total; the trajectory is appended to traj_path if
    `append`, the Hessian is kept in hess_path (restart file) and the log
    in log_path. Returns (steps, hessian_resets)."""
    steps = resets = 0
    _drop_unreadable(hess_path, log_path)
    while True:
        history = []

        def watch():
            history.append(atoms.get_positions())
            if len(history) > STALL_STEPS:
                history.pop(0)
                if np.abs(history[-1] - history[0]).max() < STALL_DISP_ANG:
                    raise _Stalled

        traj = Trajectory(traj_path, "a" if append else "w", atoms)
        with open(log_path, "a") as log:
            try:
                opt = BFGS(atoms, restart=hess_path, logfile=log)
                opt.dump = lambda data: None   # not after every step
                opt.attach(traj.write, interval=1)
                opt.attach(watch, interval=1)
                opt.attach(_save_hessian, interval=HESS_SAVE_EVERY,
                           opt=opt, hess_path=hess_path)
                opt.run(fmax=fmax, steps=max_steps - steps)
                _save_hessian(opt, hess_path)
                return steps + opt.get_number_of_steps(), resets
            except _Stalled:
                steps += opt.get_number_of_steps()
                stop = resets >= MAX_HESSIAN_RESETS or steps >= max_steps
                log.write(f"# stalled: no atom moved more than "
                          f"{STALL_DISP_ANG:g} A in {STALL_STEPS} steps"
                          f"{'' if stop else '; Hessian reset'}\n")
                if stop:
                    return steps, resets
            finally:
                traj.close()
        resets += 1
        if os.path.isfile(hess_path):
            os.remove(hess_path)
        append = True
