# -*- coding: utf-8 -*-
"""
00c_fetch_cocatalyst_bulk.py -- fetch the bulks of the rutile cocatalyst
layers (IrOx = IrO2, RuO2) from the Materials Project; shared by all
substrates. Replaces the previous fetch_iro2_mp.py.

Run once in mace_env (mp-api and pymatgen installed):
  python 00c_fetch_cocatalyst_bulk.py --api-key <your key>

Selection: the entry with the lowest energy above hull among the entries
of space group 136 (P4_2/mnm, rutile), chosen automatically (the previous
fetch_iro2_mp.py took the lowest entry overall and 02a stopped if it was
not rutile). Every entry and the selection are recorded.

Output (structure/cocatalyst_bulk/): IrO2_mp.cif / .json,
RuO2_mp.cif / .json. An existing CIF is kept unless --refetch.
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
from common import COCATALYST_BULK_DIR  # noqa: E402

RUTILE_SPACEGROUP = 136
RUTILE_BULKS = ["IrO2", "RuO2"]


def bulk_paths(formula):
    return (os.path.join(COCATALYST_BULK_DIR, f"{formula}_mp.cif"),
            os.path.join(COCATALYST_BULK_DIR, f"{formula}_mp.json"))


def main(argv=None):
    p = argparse.ArgumentParser(description="Fetch IrO2 / RuO2 from the MP")
    p.add_argument("--api-key", default=None,
                   help="Materials Project API key (default: MP_API_KEY)")
    p.add_argument("--refetch", action="store_true")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    from mp_fetch import fetch_selected
    for formula in RUTILE_BULKS:
        cif, meta = bulk_paths(formula)
        if os.path.isfile(cif) and not args.refetch:
            print(f"[skip] {formula}: {cif} exists (--refetch to query "
                  f"again)")
            continue
        print(f"\n=== {formula}", flush=True)
        fetch_selected(formula, args.api_key, cif, meta,
                       spacegroup_number=RUTILE_SPACEGROUP)


if __name__ == "__main__":
    main()
