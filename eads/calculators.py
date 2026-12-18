# -*- coding: utf-8 -*-
# UMA と MACE の計算機、および MACE の前緩和を挟む構造緩和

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
# "batch": torch.compile を使わず、MOLE を merge しない設定（fairchem-core 2.23.0）。
# "default" はモデルをコンパイルするので Triton（Windows では使えない）が必要で、
# 組成が一定の計算向け。ここでは構造ごとに組成が違う
UMA_INFERENCE_SETTINGS = "batch"
UMA_FMAX = 0.002  # UMA の緩和を終える力のしきい値 [eV/Å]
MACE_MODEL = "medium-mpa-0"
MACE_DTYPE = "float64"
MACE_FMAX = 0.0005  # MACE の緩和を終える力のしきい値 [eV/Å]
MAX_STEPS = 3000  # 1段階あたりの最大ステップ数
INITIAL_FMAX_THRESHOLD = 100.0  # 最初の構造の最大の力がこれを超えたら MACE の前緩和から始める [eV/Å]
MACE_ENV = "mace_env"  # MACE を別プロセスで実行する conda 環境
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "mace_worker.py")

FINAL = ("converged", "unconverged", "failed")  # 終了状態
# 段階のフォルダ名
STAGE_UMA = "uma"
STAGE_MACE = "mace"
STAGE_UMA_AFTER_MACE = "uma_after_mace"


class Calculators:
    """
    UMA と MACE の計算機（最初に使うときに作る）

    UMA は pretrained_mlip.get_predict_unit と FAIRChemCalculator、
    MACE は mace_mp で作る。MACE は必要になった構造が出てから読み込む。
    fairchem-core 2.23.0 は e3nn>=0.5、mace-torch 0.3.16 は e3nn==0.4.4 を必要とし、
    MACE は uma_env に入れられない。mace を import できないときは、MACE の段階を
    mace_env の別プロセス（eads/mace_worker.py）で実行する
    """

    def __init__(self, device="cuda", uma_model=UMA_MODEL, uma_task=UMA_TASK,
                 mace_model=MACE_MODEL, mace_dtype=MACE_DTYPE,
                 mace_mode="auto", mace_env=MACE_ENV, mace_command=None,
                 require_uma=True):
        """
        Parameters
        ----------
        device : str
            計算に使う装置（'cuda' または 'cpu'）
        uma_model : str
            UMA のモデル名
        uma_task : str
            UMA のタスク（既定値。計算ごとに別のタスクも指定できる）
        mace_model : str
            MACE のモデル名
        mace_dtype : str
            MACE の浮動小数点の型
        mace_mode : str
            'auto'（mace を import できれば同じプロセス、できなければ別プロセス）、
            'inprocess'（同じプロセス）、'subprocess'（別プロセス）
        mace_env : str
            別プロセスで使う conda 環境の名前
        mace_command : list of str or None
            `conda run -n <mace_env> --no-capture-output python` の代わりに使うコマンド
        require_uma : bool
            True なら、fairchem を import できないとき（uma_env の外で実行したとき）
            構造に触れる前に終了する
        """
        import importlib.util
        if require_uma and importlib.util.find_spec("fairchem") is None:
            raise SystemExit(
                "この環境では fairchem (UMA) を import できません。uma_env で"
                "実行してください (conda activate uma_env)。計算も書き込みも"
                "行っていません")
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
        """
        UMA の計算機を返す

        Parameters
        ----------
        task : str or None
            UMA のタスク。None なら既定値（uma_task）

        Returns
        -------
        calculator : FAIRChemCalculator
            タスクごとに1つだけ作り、使い回す
        """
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
        """MACE の計算機を返す（1つだけ作り、使い回す）"""
        if self._mace is None:
            from mace.calculators import mace_mp
            self._mace = mace_mp(model=self.mace_model, device=self.device,
                                 default_dtype=self.mace_dtype)
        return self._mace

    def settings(self, task=None):
        """status.json に記録する計算機の設定を返す"""
        return {"uma": {"model": self.uma_model,
                        "task": task or self.uma_task,
                        "inference_settings": UMA_INFERENCE_SETTINGS},
                "mace": {"model": self.mace_model, "dtype": self.mace_dtype,
                         "mode": self.mace_mode,
                         "env": (self.mace_env if self.mace_mode ==
                                 "subprocess" else None)},
                "device": self.device}

    def subprocess_command(self):
        """MACE の段階を別プロセスで実行するコマンドの前半を返す（conda は環境変数 CONDA_EXE、無ければ "conda"）"""
        if self.mace_command:
            return list(self.mace_command)
        conda = os.environ.get("CONDA_EXE") or "conda"
        return [conda, "run", "-n", self.mace_env, "--no-capture-output",
                "python"]

    def run_mace_stage(self, atoms, work, fmax, max_steps, *, cell_mask,
                       retry, label):
        """
        MACE の緩和を1段階実行する（同じプロセス、または mace_env の別プロセス）

        引数と戻り値は run_stage / run_stage_subprocess と同じ
        """
        if self.mace_mode == "inprocess":
            return run_stage(atoms, work, self.mace(), fmax, max_steps,
                             no_grad=False, cell_mask=cell_mask,
                             retry=retry, label=label)
        return run_stage_subprocess(atoms, work, self, fmax, max_steps,
                                    cell_mask=cell_mask, retry=retry,
                                    label=label)


def _optimizable(atoms, cell_mask):
    """
    BFGS が動かす対象を返す

    cell_mask が None なら原子だけ、指定があれば FrechetCellFilter（原子とセル）
    """
    if cell_mask is None:
        return atoms
    from ase.filters import FrechetCellFilter
    return FrechetCellFilter(atoms, mask=cell_mask)


def _max_force(obj):
    """
    最大の力を返す（BFGS が fmax と比べる量）

    拘束を適用した後の力。セルのフィルターがあるときはセルにかかる力も含む
    """
    return float(np.max(np.linalg.norm(obj.get_forces(), axis=1)))


def _last_frame(path):
    """trajectory の最後の構造とフレーム数を返す（ファイルが無い・空・読めないときは None）"""
    if not os.path.isfile(path):
        return None
    try:
        with Trajectory(path) as traj:
            n = len(traj)
            return (traj[-1], n) if n else None
    except Exception:
        return None


def _no_grad(enabled):
    """enabled が True なら torch.no_grad()、False なら何もしないコンテキストを返す"""
    import contextlib
    if not enabled:
        return contextlib.nullcontext()
    import torch
    return torch.no_grad()


def run_stage(atoms, work, calc, fmax, max_steps, *, no_grad, cell_mask=None,
              retry=(), label=""):
    """
    BFGS による構造緩和を1段階実行する（途中から再開できる）

    status.json が終了状態（converged / unconverged / failed）の段階は計算せずに
    その内容を返す。ただし状態が retry に含まれるときは、trajectory の最後の構造から続ける。
    セルのフィルターがあるときの再開は、フィルターの基準のセルが変わるので
    ヘシアンを作り直す

    Parameters
    ----------
    atoms : ase.Atoms
        緩和する構造（拘束は設定済み）。緩和後（または最後）の構造に書き換わる
    work : str
        この段階のフォルダ（relax.traj, relax_bfgs.json, relax.log, final.traj,
        final.cif, status.json を置く）
    calc : ase の計算機
        UMA または MACE
    fmax : float
        緩和を終える力のしきい値 [eV/Å]
    max_steps : int
        最大ステップ数
    no_grad : bool
        True なら torch.no_grad() の中で計算する（UMA）。MACE は自動微分で力を
        求めるので False
    cell_mask : list of bool or None
        セルも緩和するときの FrechetCellFilter の mask。None なら原子だけ
    retry : set of str
        続きから計算し直す状態（'unconverged', 'failed'）
    label : str
        段階の名前（status.json に記録する）

    Returns
    -------
    status : dict
        この段階の status.json の内容
    """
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
    """frame の原子位置（with_cell が True ならセルも）を atoms に写す"""
    if with_cell:
        atoms.set_cell(frame.get_cell(), scale_atoms=False)
    atoms.set_positions(frame.get_positions(), apply_constraint=False)


def _write_final(atoms, work):
    """final.traj と final.cif を保存する（拘束は FixAtoms だけを残す）"""
    out = atoms.copy()
    out.calc = None
    out.set_constraint([c for c in atoms.constraints
                        if isinstance(c, FixAtoms)])
    write(os.path.join(work, "final.traj"), out)
    write(os.path.join(work, "final.cif"), out)


def serialize_constraints(atoms):
    """
    atoms の拘束を JSON に書ける形のリストにする

    対象は FixAtoms, BondWindowLeash, ZWindowTether, LayerRestraint
    """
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
    """serialize_constraints で作ったリスト spec から拘束を作り、atoms に設定する"""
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
    """
    MACE の緩和を mace_env の別プロセス（eads/mace_worker.py）で1段階実行する

    段階のフォルダに input.traj（最初の構造と FixAtoms）と input.json（すべての拘束、
    fmax、ステップ数、cell_mask、MACE の設定）を書き、
    `conda run -n mace_env python eads/mace_worker.py <段階のフォルダ>` を実行する。
    別プロセスは run_stage と同じファイルを書く

    Parameters
    ----------
    atoms : ase.Atoms
        緩和する構造（拘束は設定済み）。この段階の最後の構造に書き換わる
    work : str
        この段階のフォルダ
    calcs : Calculators
        MACE の設定と実行コマンドを持つ
    fmax, max_steps, cell_mask, retry, label
        run_stage と同じ

    Returns
    -------
    status : dict
        この段階の status.json の内容
    """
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
    """
    構造を UMA で緩和する。必要なら MACE の前緩和を挟む

    構造の拘束（FixAtoms, leash, tether）はどの段階でも同じものを使う。
    (a) 最初の構造の最大の力（UMA、拘束を適用した後）が initial_fmax_threshold を
        超えるとき: 最初の構造を MACE で前緩和し、その結果から UMA で緩和する
        （route_reason 'initial_fmax'）
    (b) それ以外: 最初の構造から UMA で緩和する。未収束（最大ステップ数に達した、
        または最後のヘシアンの作り直しの後で止まった）なら、UMA の結果ではなく
        最初の構造を MACE で前緩和し、その結果からもう一度 UMA で緩和する
        （route_reason 'unconverged'）
    MACE の後の UMA も未収束なら 'unconverged'（relax_route 'mace->uma'）。
    どの段階でも例外が起きたら 'failed'（別の経路は試さない）。
    記録するエネルギーは最後の UMA の段階の UMA のエネルギーで、拘束（leash / tether）の
    エネルギーは含まない。
    work に作るもの: uma/（最初の UMA）、mace/（MACE の前緩和）、
    uma_after_mace/（MACE の後の UMA）、final.traj, final.cif, status.json（最後の UMA の
    段階の結果。status, relax_route, route_reason, initial_fmax_eV_ang, 各段階の状態、設定）。
    終わった段階は飛ばし、中断した段階は trajectory の最後の構造から再開する

    Parameters
    ----------
    atoms : ase.Atoms
        緩和する構造（拘束は設定済み）。最後の構造に書き換わる
    work : str
        結果を置くフォルダ
    calcs : Calculators
        UMA と MACE の計算機
    info : dict or None
        status.json に追加で記録する項目
    task : str or None
        UMA のタスク。None なら calcs.uma_task
    fmax_uma : float
        UMA の緩和を終える力のしきい値 [eV/Å]
    fmax_mace : float
        MACE の緩和を終える力のしきい値 [eV/Å]
    max_steps : int
        1段階あたりの最大ステップ数
    initial_fmax_threshold : float
        最初の構造の最大の力がこれを超えたら MACE の前緩和から始める [eV/Å]
    cell_mask : list of bool or None
        セルも緩和するときの FrechetCellFilter の mask（バルク）。None なら原子だけ
    redo : bool
        True なら終わった構造も計算し直す
    retry_unconverged : bool
        True なら未収束の構造を、最後の段階の最後の構造から続ける
    retry_failed : bool
        True なら失敗した構造を、最後の段階の最後の構造から続ける
    report : function or None
        最後の構造から追加の項目を計算する関数（atoms を受け取り dict を返す。
        例: leash のひずみ）

    Returns
    -------
    status : dict
        status.json の内容
    """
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

    # 最初の構造を MACE で前緩和し、その結果から UMA でもう一度緩和する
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
    """段階の status のうち、全体の status.json に記録する項目だけを取り出す"""
    return {k: stage_status.get(k) for k in
            ("status", "steps", "hessian_resets", "energy_eV", "fmax_eV_ang",
             "elapsed_s", "failure")}
