# -*- coding: utf-8 -*-
"""
tools/check_uma.py -- can this uma_env run the UMA model and task of the
database (uma-s-1p2, oc22)? Step 3 of the specification.

Run in uma_env after `hf auth login` (facebook/UMA is a gated model):
  python tools\\check_uma.py
  python tools\\check_uma.py --model uma-s-1p2 --task oc22 --device cuda

Prints
------
  1. torch / fairchem-core versions, CUDA device.
  2. the tasks (datasets) of the checkpoint and, for --task, every property
     it predicts and whether that property was trained ("trained") or is
     added by fairchem as an untrained derivative ("untrained"; e.g. stress
     of a task without stress data, auto_add_default_untrained_tasks).
     Whether oc22 has a trained stress matters for the bulk cell
     relaxation (open question 9 of the specification).
  3. a small oxide slab, MgO(100) from the cubic rocksalt cell (a = 4.21 A,
     test structure only), 4 cells thick (8 atomic layers), 2 x 2 in
     plane, Mg64O64, 7.5 A vacuum per side, pbc (True, True, True) as the
     slabs in 03b:
     energy, largest force, stress (if available), time per evaluation,
     CUDA capability and peak GPU memory (to compare calculation PCs).
  4. the gas reference H2O in a 14 A box, pbc (False, False, False), as
     in 03b: energy and largest force.
Nothing is written to structure/.
"""

import argparse
import time

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="UMA model / task check")
    p.add_argument("--model", default="uma-s-1p2")
    p.add_argument("--task", default="oc22")
    p.add_argument("--inference-settings", default="batch")
    p.add_argument("--device", default="cuda")
    p.add_argument("--repeat", type=int, default=5,
                   help="evaluations for the timing")
    return p.parse_args()


def task_properties(predictor, task):
    """[(task name, property, 'trained' | 'untrained')] of a dataset."""
    out = []
    for t in predictor.dataset_to_tasks[task]:
        untrained = bool(getattr(t, "inference_only", False))
        out.append((t.name, t.property,
                    "untrained" if untrained else "trained"))
    return out


def main():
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
        raise SystemExit(f"task {args.task!r} is not in {args.model}")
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
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "module"))
    from adsorbates import build_gas_reference
    h2o = build_gas_reference("H2O")
    h2o.calc = calc
    with torch.no_grad():
        e = float(h2o.get_potential_energy())
        f = h2o.get_forces()
    print(f"\nH2O (pbc {h2o.pbc.tolist()}): E = {e:.6f} eV, max |F| = "
          f"{np.max(np.linalg.norm(f, axis=1)):.6f} eV/A")


if __name__ == "__main__":
    main()
