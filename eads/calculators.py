# -*- coding: utf-8 -*-
"""
calculators.py -- the UMA and MACE calculators of the pipeline and the
relaxation with the MACE fallback route (specification 3.5). Every step
that relaxes structures (00, 01b, 02b, 02c, 03b) uses relax_with_route.

UMA (standard route)
--------------------
  pretrained_mlip.get_predict_unit("uma-s-1p2", inference_settings="batch"),
  FAIRChemCalculator(task_name="oc22"); relaxations inside torch.no_grad()
  (as the previous 03b). BFGS (module/relax.py), fmax 0.002 eV/A, at most
  3000 steps. A different task can be asked for (e.g. "omat" for the bulk
  comparison of open question 9); the task is recorded.
MACE (fallback route)
---------------------
  mace_mp(model="medium-mpa-0", default_dtype="float64"), BFGS
  (module/relax.py), fmax 0.0005 eV/A, at most 3000 steps. Not inside
  torch.no_grad(): MACE computes the forces by automatic differentiation.
  Loaded only when a structure needs it.
  fairchem-core 2.23.0 needs e3nn>=0.5 and mace-torch 0.3.16 needs
  e3nn==0.4.4, so MACE cannot be installed in uma_env. When mace cannot be
  imported (mace_mode "auto" in uma_env, or "subprocess"), the MACE stage
  runs in mace_env as a separate process: `conda run -n mace_env python
  module/mace_worker.py <stage folder>` (conda from the CONDA_EXE
  environment variable, else "conda"). The stage folder gets input.traj
  (start structure, FixAtoms) and input.json (all constraints: FixAtoms,
  leashes, tether; fmax, steps, cell mask, MACE settings); the worker
  writes the same files as an in-process stage.
Route (relax_with_route)
------------------------
  The constraints of the structure (FixAtoms, leashes, tether) are kept in
  every stage, so MACE sees the same ones as UMA.
  (a) The largest force of the start structure, evaluated with UMA (forces
      after the constraints, as the convergence criterion), is above
      INITIAL_FMAX_THRESHOLD (100 eV/A): MACE pre-relaxation of the start
      structure, then UMA from the MACE result. reason "initial_fmax".
  (b) Otherwise UMA from the start structure. If it ends "unconverged"
      (3000 steps reached, or stopped after the last Hessian reset of
      module/relax.py): MACE pre-relaxation of the START structure (not of
      the UMA result), then UMA again from the MACE result. reason
      "unconverged".
  If the UMA run after MACE is not converged either, the structure is
  "unconverged" (route "mace->uma"). An exception in any stage makes it
  "failed" (no fallback).
  Recorded energies are UMA energies of the last UMA stage, without any
  constraint (leash / tether) energy.
Files (in `work`)
-----------------
  uma/            first UMA run (relax.traj, relax_bfgs.json, relax.log,
                  final.traj, status.json)
  mace/           MACE pre-relaxation (route "mace->uma" only)
  uma_after_mace/ UMA run after MACE (route "mace->uma" only)
  final.traj, final.cif, status.json   result of the last UMA stage;
                  status.json: status, relax_route ("uma" | "mace->uma"),
                  route_reason (None | "initial_fmax" | "unconverged"),
                  initial_fmax_eV_ang, every stage's status, settings.
  Finished stages are skipped and interrupted ones resume from the last
  trajectory frame. With a cell filter (bulk) a resumed stage starts with a
  fresh Hessian, because the filter's reference cell changes on restart.
"""

import os
import time

import numpy as np
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.io.trajectory import Trajectory

from .adsorbates import model_energy
from .paths import read_json, write_json
from .relax import run_bfgs

UMA_MODEL = "uma-s-1p2"
UMA_TASK = "oc22"
# "batch": no torch.compile and unmerged MOLE (fairchem-core 2.23.0). The
# "default" settings compile the model, which needs Triton (not available on
# Windows), and are meant for a fixed composition; here every structure has
# a different composition. (Same reason as the previous 03b.)
UMA_INFERENCE_SETTINGS = "batch"
UMA_FMAX = 0.002
MACE_MODEL = "medium-mpa-0"
MACE_DTYPE = "float64"
MACE_FMAX = 0.0005
MAX_STEPS = 3000
INITIAL_FMAX_THRESHOLD = 100.0
MACE_ENV = "mace_env"
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "mace_worker.py")

FINAL = ("converged", "unconverged", "failed")
STAGE_UMA = "uma"
STAGE_MACE = "mace"
STAGE_UMA_AFTER_MACE = "uma_after_mace"


class Calculators:
    """UMA and MACE calculators, created on first use."""

    def __init__(self, device="cuda", uma_model=UMA_MODEL, uma_task=UMA_TASK,
                 mace_model=MACE_MODEL, mace_dtype=MACE_DTYPE,
                 mace_mode="auto", mace_env=MACE_ENV, mace_command=None,
                 require_uma=True):
        """mace_mode: "auto" (in-process if mace can be imported, else
        subprocess), "inprocess" or "subprocess"; mace_env: conda
        environment of the subprocess; mace_command: full command list
        replacing `conda run -n <mace_env> --no-capture-output python`.
        require_uma: stop at once (before any structure is touched) if
        fairchem cannot be imported, i.e. the script was started outside
        uma_env."""
        import importlib.util
        if require_uma and importlib.util.find_spec("fairchem") is None:
            raise SystemExit(
                "fairchem (UMA) cannot be imported in this environment: run "
                "this script in uma_env (conda activate uma_env). Nothing "
                "was computed or written.")
        self.device = device
        self.uma_model = uma_model
        self.uma_task = uma_task
        self.mace_model = mace_model
        self.mace_dtype = mace_dtype
        if mace_mode not in ("auto", "inprocess", "subprocess"):
            raise ValueError(f"mace_mode {mace_mode!r}")
        if mace_mode == "auto":
            mace_mode =("inprocess" if importlib.util.find_spec("mace")
                         else "subprocess")
        self.mace_mode = mace_mode
        self.mace_env = mace_env
        self.mace_command = mace_command
        self._predictor = None
        self._uma = {}
        self._mace = None

    def uma(self, task=None):
        task = task or self.uma_task
        if task not in self._uma:
            from fairchem.core import FAIRChemCalculator, pretrained_mlip
            if self._predictor is None:
                self._predictor = pretrained_mlip.get_predict_unit(
                    self.uma_model, inference_settings=UMA_INFERENCE_SETTINGS,
                    device=self.device)
            self._uma[task] = FAIRChemCalculator(self._predictor,
                                                 task_name=task)
        return self._uma[task]

    def mace(self):
        if self._mace is None:
            from mace.calculators import mace_mp
            self._mace = mace_mp(model=self.mace_model, device=self.device,
                                 default_dtype=self.mace_dtype)
        return self._mace

    def settings(self, task=None):
        return {"uma": {"model": self.uma_model,
                        "task": task or self.uma_task,
                        "inference_settings": UMA_INFERENCE_SETTINGS},
                "mace": {"model": self.mace_model, "dtype": self.mace_dtype,
                         "mode": self.mace_mode,
                         "env": (self.mace_env if self.mace_mode ==
                                 "subprocess" else None)},
                "device": self.device}

    def subprocess_command(self):
        if self.mace_command:
            return list(self.mace_command)
        conda = os.environ.get("CONDA_EXE") or "conda"
        return [conda, "run", "-n", self.mace_env, "--no-capture-output",
                "python"]

    def run_mace_stage(self, atoms, work, fmax, max_steps, *, cell_mask,
                       retry, label):
        """MACE stage in-process or in mace_env (see the module
        docstring)."""
        if self.mace_mode == "inprocess":
            return run_stage(atoms, work, self.mace(), fmax, max_steps,
                             no_grad=False, cell_mask=cell_mask,
                             retry=retry, label=label)
        return run_stage_subprocess(atoms, work, self, fmax, max_steps,
                                    cell_mask=cell_mask, retry=retry,
                                    label=label)


def _optimizable(atoms, cell_mask):
    """The object BFGS works on: the atoms, or a FrechetCellFilter on them
    (atoms + cell, `cell_mask` as in the previous 00)."""
    if cell_mask is None:
        return atoms
    from ase.filters import FrechetCellFilter
    return FrechetCellFilter(atoms, mask=cell_mask)


def _max_force(obj):
    """Largest force (constraints applied; with a cell filter the cell
    forces too), the quantity BFGS compares with fmax."""
    return float(np.max(np.linalg.norm(obj.get_forces(), axis=1)))


def _last_frame(path):
    if not os.path.isfile(path):
        return None
    try:
        with Trajectory(path) as traj:
            n = len(traj)
            return (traj[-1], n) if n else None
    except Exception:
        return None


def _no_grad(enabled):
    import contextlib
    if not enabled:
        return contextlib.nullcontext()
    import torch
    return torch.no_grad()


def run_stage(atoms, work, calc, fmax, max_steps, *, no_grad, cell_mask=None,
              retry=(), label=""):
    """One resumable BFGS relaxation of `atoms` (constraints set) in `work`.
    A stage whose status.json is final is returned as it is, unless its
    status is in `retry` (then it continues from its last frame). `atoms`
    ends at the relaxed (or last) structure. Returns the stage status."""
    os.makedirs(work, exist_ok=True)
    status_path = os.path.join(work, "status.json")
    old = read_json(status_path) if os.path.isfile(status_path) else {}
    if old.get("status") in FINAL and old["status"] not in retry:
        final = os.path.join(work, "final.traj")
        if os.path.isfile(final):
            _set_structure(atoms, read(final), cell_mask is not None)
        return old

    traj_path = os.path.join(work, "relax.traj")
    hess_path = os.path.join(work, "relax_bfgs.json")
    log_path = os.path.join(work, "relax.log")
    previous = _last_frame(traj_path)
    steps_before = 0
    if previous is not None:
        last, n_frames = previous
        _set_structure(atoms, last, cell_mask is not None)
        steps_before = n_frames - 1
        if cell_mask is not None and os.path.isfile(hess_path):
            os.remove(hess_path)
            with open(log_path, "a") as log:
                log.write("# resumed with a cell filter: fresh Hessian\n")
    status = {"stage": label, "status": "running", "failure": None,
              "fmax_target": fmax, "max_steps_per_run": max_steps,
              "cell_mask": cell_mask, "pbc": [bool(p) for p in atoms.pbc]}
    write_json(status_path, status)
    t0 = time.time()
    try:
        atoms.calc = calc
        obj = _optimizable(atoms, cell_mask)
        with _no_grad(no_grad):
            steps, resets = run_bfgs(obj, traj_path, hess_path, log_path,
                                     fmax, max_steps,
                                     append=previous is not None)
            fmax_now = _max_force(obj)
            energy = model_energy(atoms)
    except Exception as exc:
        status.update({"status": "failed",
                       "failure": f"{type(exc).__name__}: {exc}",
                       "elapsed_s": float(time.time() - t0)})
        write_json(status_path, status)
        return status
    status.update({
        "status": "converged" if fmax_now < fmax else "unconverged",
        "steps": int(steps_before + steps), "hessian_resets": int(resets),
        "energy_eV": energy, "fmax_eV_ang": fmax_now,
        "elapsed_s": float(time.time() - t0)})
    atoms.calc = None
    _write_final(atoms, work)
    write_json(status_path, status)
    return status


def _set_structure(atoms, frame, with_cell):
    if with_cell:
        atoms.set_cell(frame.get_cell(), scale_atoms=False)
    atoms.set_positions(frame.get_positions(), apply_constraint=False)


def _write_final(atoms, work):
    out = atoms.copy()
    out.calc = None
    out.set_constraint([c for c in atoms.constraints
                        if isinstance(c, FixAtoms)])
    write(os.path.join(work, "final.traj"), out)
    write(os.path.join(work, "final.cif"), out)


def serialize_constraints(atoms):
    """JSON-ready list of the constraints of `atoms` (FixAtoms,
    BondWindowLeash, ZWindowTether, LayerRestraint)."""
    from .adsorbates import BondWindowLeash, LayerRestraint, ZWindowTether
    out = []
    for c in atoms.constraints:
        if isinstance(c, FixAtoms):
            out.append({"type": "FixAtoms",
                        "indices": [int(i) for i in c.get_indices()]})
        elif isinstance(c, BondWindowLeash):
            out.append({"type": "BondWindowLeash",
                        "pairs": [list(p) for p in c.pairs], "k": c.k})
        elif isinstance(c, ZWindowTether):
            out.append({"type": "ZWindowTether",
                        "entries": [list(e) for e in c.entries], "k": c.k})
        elif isinstance(c, LayerRestraint):
            out.append({"type": "LayerRestraint", **c.to_spec()})
        else:
            raise TypeError(f"cannot pass constraint {type(c).__name__} to "
                            f"the MACE subprocess")
    return out


def restore_constraints(atoms, spec):
    from .adsorbates import BondWindowLeash, LayerRestraint, ZWindowTether
    cons = []
    for c in spec:
        if c["type"] == "FixAtoms":
            cons.append(FixAtoms(indices=c["indices"]))
        elif c["type"] == "BondWindowLeash":
            cons.append(BondWindowLeash(c["pairs"], c["k"]))
        elif c["type"] == "ZWindowTether":
            cons.append(ZWindowTether(c["entries"], c["k"]))
        elif c["type"] == "LayerRestraint":
            cons.append(LayerRestraint.from_spec(c))
        else:
            raise ValueError(f"unknown constraint {c['type']!r}")
    atoms.set_constraint(cons)


def run_stage_subprocess(atoms, work, calcs, fmax, max_steps, *, cell_mask,
                         retry, label):
    """run_stage with MACE in mace_env (module/mace_worker.py). Returns
    the stage status; `atoms` ends at the stage's final structure."""
    import subprocess
    os.makedirs(work, exist_ok=True)
    status_path = os.path.join(work, "status.json")
    old = read_json(status_path) if os.path.isfile(status_path) else {}
    if not (old.get("status") in FINAL and old["status"] not in retry):
        start = atoms.copy()
        start.calc = None
        start.set_constraint([c for c in atoms.constraints
                              if isinstance(c, FixAtoms)])
        write(os.path.join(work, "input.traj"), start)
        write_json(os.path.join(work, "input.json"), {
            "constraints": serialize_constraints(atoms),
            "fmax": fmax, "max_steps": max_steps, "cell_mask": cell_mask,
            "retry": sorted(retry), "label": label,
            "mace": {"model": calcs.mace_model, "dtype": calcs.mace_dtype,
                     "device": calcs.device}})
        cmd = calcs.subprocess_command() + [WORKER, os.path.abspath(work)]
        with open(os.path.join(work, "worker.log"), "a") as log:
            log.write("# " + " ".join(cmd) + "\n")
            log.flush()
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode != 0 and not os.path.isfile(status_path):
            status = {"stage": label, "status": "failed",
                      "failure": f"MACE subprocess exited with "
                                 f"{proc.returncode} (see worker.log)"}
            write_json(status_path, status)
            return status
    status = read_json(status_path)
    if status.get("status") == "running":
        status.update({"status": "failed",
                       "failure": "MACE subprocess ended while running "
                                  "(see worker.log)"})
        write_json(status_path, status)
        return status
    final = os.path.join(work, "final.traj")
    if status.get("status") in ("converged", "unconverged") and \
            os.path.isfile(final):
        _set_structure(atoms, read(final), cell_mask is not None)
    return status


def relax_with_route(atoms, work, calcs, info=None, *, task=None,
                     fmax_uma=UMA_FMAX, fmax_mace=MACE_FMAX,
                     max_steps=MAX_STEPS,
                     initial_fmax_threshold=INITIAL_FMAX_THRESHOLD,
                     cell_mask=None, redo=False, retry_unconverged=False,
                     retry_failed=False, report=None):
    """Relax `atoms` (constraints set) in `work` by the route of the module
    docstring. `calcs`: Calculators; `task`: UMA task (default
    calcs.uma_task); `info`: extra fields for status.json; `report`:
    optional function(atoms) -> dict of extra fields computed on the final
    structure (e.g. leash strains). Without `redo`, a finished structure is
    returned as it is unless --retry-unconverged / --retry-failed applies;
    a retry continues the last stage from its last frame. Returns the
    status dict; `atoms` ends at the final structure."""
    os.makedirs(work, exist_ok=True)
    status_path = os.path.join(work, "status.json")
    top = read_json(status_path) if os.path.isfile(status_path) else {}
    retry = ({"unconverged"} if retry_unconverged else set()) | \
        ({"failed"} if retry_failed else set())
    if top.get("status") in FINAL and not redo and \
            top["status"] not in retry:
        return top
    stage_retry = retry if top.get("status") in retry else set()

    task = task or calcs.uma_task
    start = atoms.copy()
    top = {**(info or {}), **{k: top[k] for k in
                              ("initial_fmax_eV_ang", "relax_route",
                               "route_reason", "stages") if k in top}}
    top.update({"status": "running", "failure": None,
                "settings": {**calcs.settings(task),
                             "fmax_uma": fmax_uma, "fmax_mace": fmax_mace,
                             "max_steps_per_run": max_steps,
                             "initial_fmax_threshold": initial_fmax_threshold,
                             "cell_mask": cell_mask}})
    t0 = time.time()

    def finish(status, final_stage, extra=None):
        top.update(extra or {})
        top["status"] = status
        top["elapsed_s"] = float(time.time() - t0)
        if final_stage is not None:
            st = final_stage
            top.update({k: st.get(k) for k in
                        ("energy_eV", "fmax_eV_ang", "steps",
                         "hessian_resets")})
            if status != "failed":
                _write_final(atoms, work)
                if report is not None:
                    top.update(report(atoms))
        write_json(status_path, top)
        return top

    if "initial_fmax_eV_ang" not in top:
        try:
            atoms.calc = calcs.uma(task)
            with _no_grad(True):
                top["initial_fmax_eV_ang"] = _max_force(
                    _optimizable(atoms, cell_mask))
            atoms.calc = None
        except Exception as exc:
            return finish("failed", None,
                          {"failure": f"initial UMA evaluation: "
                                      f"{type(exc).__name__}: {exc}"})
    write_json(status_path, top)

    stages = top.setdefault("stages", {})
    if top.get("relax_route") != "mace->uma":
        if top["initial_fmax_eV_ang"] > initial_fmax_threshold:
            top.update({"relax_route": "mace->uma",
                        "route_reason": "initial_fmax"})
        else:
            s = run_stage(atoms, os.path.join(work, STAGE_UMA),
                          calcs.uma(task), fmax_uma, max_steps,
                          no_grad=True, cell_mask=cell_mask,
                          retry=stage_retry, label=STAGE_UMA)
            stages[STAGE_UMA] = _brief(s)
            if s["status"] == "failed":
                return finish("failed", s, {"relax_route": "uma",
                                            "route_reason": None,
                                            "failure": s["failure"]})
            if s["status"] == "converged":
                return finish("converged", s, {"relax_route": "uma",
                                               "route_reason": None})
            top.update({"relax_route": "mace->uma",
                        "route_reason": "unconverged"})
        write_json(status_path, top)

    # MACE pre-relaxation of the start structure, then UMA again
    mace_atoms = start.copy()
    s = calcs.run_mace_stage(
        mace_atoms, os.path.join(work, STAGE_MACE), fmax_mace, max_steps,
        cell_mask=cell_mask,
        retry=stage_retry if stage_retry & {"failed"} else (),
        label=STAGE_MACE)
    stages[STAGE_MACE] = _brief(s)
    if s["status"] == "failed":
        return finish("failed", s, {"failure": f"MACE: {s['failure']}"})
    write_json(status_path, top)
    atoms.set_cell(mace_atoms.get_cell(), scale_atoms=False)
    atoms.set_positions(mace_atoms.get_positions(), apply_constraint=False)
    s = run_stage(atoms, os.path.join(work, STAGE_UMA_AFTER_MACE),
                  calcs.uma(task), fmax_uma, max_steps, no_grad=True,
                  cell_mask=cell_mask, retry=stage_retry,
                  label=STAGE_UMA_AFTER_MACE)
    stages[STAGE_UMA_AFTER_MACE] = _brief(s)
    if s["status"] == "failed":
        return finish("failed", s, {"failure": s["failure"]})
    return finish(s["status"], s)


def _brief(stage_status):
    return {k: stage_status.get(k) for k in
            ("status", "steps", "hessian_resets", "energy_eV", "fmax_eV_ang",
             "elapsed_s", "failure")}
