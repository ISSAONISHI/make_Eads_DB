# -*- coding: utf-8 -*-
# MACE の緩和を mace_env で1段階実行する（eads/calculators.py の run_stage_subprocess から呼ばれる）
# 実行: python eads/mace_worker.py <段階のフォルダ>（手で実行するのはデバッグのときだけ）

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ase.io import read  # noqa: E402

from eads.calculators import restore_constraints, run_stage  # noqa: E402
from eads.paths import read_json  # noqa: E402


def make_mace(settings):
    """
    MACE の計算機を作る

    Parameters
    ----------
    settings : dict
        input.json の "mace"（model, dtype, device）

    Returns
    -------
    calculator : ase の計算機
        MACE の計算機
    """
    if os.environ.get("EADS_DB_TEST_CALCULATOR") == "emt":
        # 確認用: MACE が無くても別プロセスの経路を確かめられるようにする
        from ase.calculators.emt import EMT
        return EMT()
    import torch
    from mace.calculators import mace_mp
    device = settings["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda requested but not available in mace_env")
    return mace_mp(model=settings["model"], device=device,
                   default_dtype=settings["dtype"])


def main():
    """
    段階のフォルダの input.traj（最初の構造）と input.json（拘束、fmax、ステップ数、
    cell_mask、MACE の設定）を読み、MACE で緩和する

    torch.no_grad() の外で calculators.run_stage を実行し、relax.traj, relax_bfgs.json,
    relax.log, final.traj, final.cif, status.json を同じフォルダに書く。
    画面への出力は呼び出し側が worker.log に記録する
    """
    if len(sys.argv) != 2:
        sys.exit("usage: python mace_worker.py <stage folder>")
    work = sys.argv[1]
    inp = read_json(os.path.join(work, "input.json"))
    atoms = read(os.path.join(work, "input.traj"))
    restore_constraints(atoms, inp["constraints"])
    status = run_stage(atoms, work, make_mace(inp["mace"]), inp["fmax"],
                       inp["max_steps"], no_grad=False,
                       cell_mask=inp["cell_mask"],
                       retry=set(inp["retry"]), label=inp["label"])
    print(f"MACE stage {work}: {status['status']}", flush=True)


if __name__ == "__main__":
    main()
