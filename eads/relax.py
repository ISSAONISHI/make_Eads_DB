# -*- coding: utf-8 -*-
# 途中から再開でき、進まなくなったらヘシアンを作り直す BFGS

import hashlib
import os

import numpy as np
from ase.io import read
from ase.io.jsonio import read_json, write_json
from ase.io.trajectory import Trajectory
from ase.optimize import BFGS

STALL_STEPS = 20  # このステップ数だけ前の位置と比べる
STALL_DISP_ANG = 1e-6  # どの原子もこれより動いていなければ「進まない」とみなす [Å]
MAX_HESSIAN_RESETS = 10  # 1回の実行でヘシアンを作り直す回数の上限
HESS_SAVE_EVERY = 50  # ヘシアンを保存する間隔 [ステップ]


def fingerprint(path):
    """
    構造ファイルの原子位置から短いハッシュ値を作る

    同じパスの表面が作り直されたこと（例: 03_cocatalyst.py の MD による平衡化）を検出するのに使う
    """
    pos = np.round(read(path).positions, 5)
    return hashlib.sha1(pos.tobytes()).hexdigest()[:16]


class _Stalled(Exception):
    """原子が動かなくなったことを run_bfgs の中で知らせる例外"""
    pass


def _save_hessian(opt, hess_path):
    """BFGS の状態（ヘシアンなど）を、BFGS.read() が読める形で保存する（一時ファイルに書いてから名前を変える）"""
    state = getattr(opt, "state", None)
    hessian = state.hessian if state is not None else getattr(opt, "H", None)
    if hessian is None or opt.pos0 is None:
        return
    tmp = hess_path + ".tmp"
    with open(tmp, "w") as fd:
        write_json(fd, (hessian, opt.pos0, opt.forces0, opt.maxstep))
    os.replace(tmp, hess_path)


def _drop_unreadable(hess_path, log_path):
    """読めない再開ファイル（書き込みの途中で止まったものなど）を消し、relax.log に記録する"""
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
    """
    BFGS で構造緩和する（進まなくなったらヘシアンを作り直す）

    ASE の BFGS は、ステップが 1e-7 Å より小さいとヘシアンを更新しない
    （ase/optimize/bfgs.py）。ヘシアンの推定が悪くなると（例: leash の窓の端の折れ目）
    ステップが小さいままになり、構造が動かなくなる。そこで、STALL_STEPS ステップ前と
    比べてどの原子も STALL_DISP_ANG より動いていなければ、保存したヘシアン
    （再開ファイル）を消し、今の位置から新しいヘシアンで続ける
    （1回の実行で MAX_HESSIAN_RESETS 回まで）。
    読めない再開ファイルは消して、新しいヘシアンで始める。
    ASE の BFGS は再開ファイル（3N x 3N のヘシアンの JSON）を毎ステップ書くが、
    ここでは HESS_SAVE_EVERY ステップごとと終了時だけ書く（最適化の中身は変わらない）。
    途中で止めた計算は、trajectory の最後の位置と、最大 HESS_SAVE_EVERY ステップ前の
    ヘシアンから再開する

    Parameters
    ----------
    atoms : ase.Atoms または ase のフィルター
        緩和する対象（計算機と拘束は設定済み）
    traj_path : str
        trajectory の保存先
    hess_path : str
        ヘシアンの保存先（再開ファイル）
    log_path : str
        ログの保存先
    fmax : float
        緩和を終える力のしきい値 [eV/Å]
    max_steps : int
        最大ステップ数（作り直しをまたいだ合計）
    append : bool
        True なら trajectory に追記する（再開のとき）

    Returns
    -------
    steps : int
        実行したステップ数
    resets : int
        ヘシアンを作り直した回数
    """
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
                opt.dump = lambda data: None   # 毎ステップは保存しない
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
