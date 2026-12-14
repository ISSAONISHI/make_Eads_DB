# -*- coding: utf-8 -*-
"""
mace_worker.py -- the MACE stage of calculators.relax_with_route, run in
mace_env when MACE cannot be imported in the calling environment (uma_env).

  python module/mace_worker.py <stage folder>

Reads <stage folder>/input.traj (start structure) and input.json
(constraints, fmax, steps, cell mask, MACE settings), relaxes with MACE
(calculators.run_stage, not inside torch.no_grad) and writes relax.traj,
relax_bfgs.json, relax.log, final.traj, final.cif and status.json to the
same folder. Started by calculators.run_stage_subprocess; not meant to be
run by hand except for debugging.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ase.io import read  # noqa: E402

from eads.calculators import restore_constraints, run_stage  # noqa: E402
from eads.paths import read_json  # noqa: E402


def make_mace(settings):
    if os.environ.get("EADS_DB_TEST_CALCULATOR") == "emt":
        # test hook only: lets the subprocess path be checked without MACE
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
