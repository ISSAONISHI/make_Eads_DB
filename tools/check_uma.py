# -*- coding: utf-8 -*-
# この uma_env で、データベースに使う UMA のモデルとタスク（uma-s-1p2, oc22）を実行できるかを確かめる道具
# 使い方（uma_env。facebook/UMA は申請が必要なモデルなので、先に hf auth login を行う）:
#         python tools\check_uma.py
#         python tools\check_uma.py --model uma-s-1p2 --task oc22 --device cuda

import argparse
import time

import numpy as np


def parse_args():
    """コマンドラインの引数を読む"""
    p = argparse.ArgumentParser(description="UMA のモデルとタスクの確認")
    p.add_argument("--model", default="uma-s-1p2")
    p.add_argument("--task", default="oc22")
    p.add_argument("--inference-settings", default="batch")
    p.add_argument("--device", default="cuda")
    p.add_argument("--repeat", type=int, default=5,
                   help="計算時間を測るときの計算の回数")
    return p.parse_args()


def task_properties(predictor, task):
    """
    1つのタスク（データセット）が予測する物性の一覧を返す

    fairchem は、学習していない物性を微分で求めて足すことがある（例: stress のデータが無いタスクの stress。
    auto_add_default_untrained_tasks）。そのような物性は 'untrained' とする

    Returns
    -------
    properties : list of tuple
        (タスクの名前, 物性, 'trained' または 'untrained')
    """
    out = []
    for t in predictor.dataset_to_tasks[task]:
        untrained = bool(getattr(t, "inference_only", False))
        out.append((t.name, t.property,
                    "untrained" if untrained else "trained"))
    return out


def main():
    """
    UMA のモデルを読み込み、小さな構造で計算できることを確かめる（structure/ には何も書かない）

    表示する内容
    1. torch / fairchem-core の版と CUDA の装置
    2. モデルが持つタスクの一覧と、--task のタスクが予測する物性（学習済みかどうか）。
       oc22 の stress が学習済みかどうかは、バルクのセルの緩和に関わる
    3. 小さな酸化物スラブ MgO(100)（立方の岩塩型セル a = 4.21 Å から作る確認用の構造。4 セルの厚さ = 8 原子層、
       面内 2 x 2、Mg64O64、真空は片側 7.5 Å、周期境界は3方向とも True で、05_adsorption_energy.py のスラブと同じ）の
       エネルギー、最大の力、stress（得られる場合）、1回の計算時間、CUDA の capability、GPU メモリの最大使用量
       （計算機どうしの比較用）
    4. 気体の基準 H2O（14 Å の箱、周期境界なし。05_adsorption_energy.py と同じ）のエネルギーと最大の力
    """
    args = parse_args()
    from importlib.metadata import version
    import torch
    from ase.build import bulk, surface
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    print(f"torch {torch.__version__}, CUDA available "
          f"{torch.cuda.is_available()}"
          + (f", {torch.cuda.get_device_name(0)}"
             if torch.cuda.is_available() else ""))
    print(f"fairchem-core {version('fairchem-core')}")

    predictor = pretrained_mlip.get_predict_unit(
        args.model, inference_settings=args.inference_settings,
        device=args.device)
    tasks = list(predictor.dataset_to_tasks.keys())
    print(f"\n{args.model}: tasks {tasks}")
    if args.task not in tasks:
        raise SystemExit(f"タスク {args.task!r} は {args.model} にありません")
    print(f"{args.task}:")
    for name, prop, kind in task_properties(predictor, args.task):
        print(f"  {name:20s} {prop:10s} {kind}")
    calc = FAIRChemCalculator(predictor, task_name=args.task)
    print(f"calculator implemented_properties: "
          f"{list(calc.implemented_properties)}")

    mgo = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    slab = surface(mgo, (1, 0, 0), 4, vacuum=7.5).repeat((2, 2, 1))
    slab.pbc = True
    slab.calc = calc
    with torch.no_grad():
        e = float(slab.get_potential_energy())
        f = slab.get_forces()
        t0 = time.perf_counter()
        for _ in range(args.repeat):
            slab.positions += np.random.default_rng(0).normal(
                0.0, 1e-3, slab.positions.shape)
            slab.get_forces()
        dt = (time.perf_counter() - t0) / args.repeat
        try:
            stress = slab.get_stress()
            stress_txt = np.round(stress, 6).tolist()
        except Exception as exc:
            stress_txt = f"not available ({type(exc).__name__})"
    print(f"\nMgO(100) slab {slab.get_chemical_formula()} ({len(slab)} "
          f"atoms), cell {np.round(slab.cell.lengths(), 3).tolist()} A:")
    print(f"  E = {e:.6f} eV, max |F| = "
          f"{np.max(np.linalg.norm(f, axis=1)):.6f} eV/A, "
          f"{dt:.3f} s per evaluation")
    print(f"  stress (eV/A^3, Voigt) = {stress_txt}")
    if torch.cuda.is_available():
        print(f"  CUDA capability {torch.cuda.get_device_capability(0)}, "
              f"peak GPU memory "
              f"{torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GiB")

    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    from eads.adsorbates import build_gas_reference
    h2o = build_gas_reference("H2O")
    h2o.calc = calc
    with torch.no_grad():
        e = float(h2o.get_potential_energy())
        f = h2o.get_forces()
    print(f"\nH2O (pbc {h2o.pbc.tolist()}): E = {e:.6f} eV, max |F| = "
          f"{np.max(np.linalg.norm(f, axis=1)):.6f} eV/A")


if __name__ == "__main__":
    main()
