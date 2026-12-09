# -*- coding: utf-8 -*-
"""
00a_fetch_bulk.py -- fetch the bulk structure of each substrate from the
Materials Project; the MP entry is chosen automatically.

Run in mace_env (mp-api and pymatgen installed):
  python 00a_fetch_bulk.py --substrates NaTaO3 --api-key <your key>
  python 00a_fetch_bulk.py --all

Selection (config/substrates.py, mp_spacegroup)
-----------------------------------------------
  None: the entry with the lowest energy above hull among all entries of
  materials.summary.search(formula=...); a space-group number: the lowest
  among the entries of that space group. Every entry (material_id, energy
  above hull, space group, crystal system) and the selection are written
  to the metadata; the chosen entry is saved as its conventional standard
  cell.
  The API key comes from --api-key or, if not given, from MP_API_KEY; it is
  never written to any file.

Output (structure/<substrate>/bulk/)
------------------------------------
  <substrate>_mp.cif, <substrate>_mp.json
  An existing CIF is kept (no query) unless --refetch, or unless config
  mp_spacegroup asks for another space group than the saved entry has.
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import substrates as cfg  # noqa: E402
from common import read_json, step_dir  # noqa: E402


def mp_paths(substrate):
    d = step_dir(substrate, "bulk")
    return (os.path.join(d, f"{substrate}_mp.cif"),
            os.path.join(d, f"{substrate}_mp.json"))


def main(argv=None):
    p = argparse.ArgumentParser(description="Fetch substrate bulks from MP")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true",
                        help="every substrate in config ORDER (ready and "
                             "pending)")
    target.add_argument("--substrates", nargs="+")
    p.add_argument("--api-key", default=None,
                   help="Materials Project API key (default: MP_API_KEY)")
    p.add_argument("--refetch", action="store_true")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    from mp_fetch import fetch_selected
    names = list(cfg.ORDER) if args.all else args.substrates
    for name in names:
        conf = cfg.get_any(name)
        cif, meta = mp_paths(name)
        if os.path.isfile(cif) and not args.refetch:
            want = conf["mp_spacegroup"]
            have = read_json(meta).get("spacegroup_number") \
                if os.path.isfile(meta) else None
            if want is None or have == want:
                print(f"[skip] {name}: {cif} exists (--refetch to query "
                      f"again)")
                continue
            print(f"[refetch] {name}: the saved entry has space group "
                  f"{have}, config asks for {want}")
        print(f"\n=== {name} ({conf['formula']})", flush=True)
        fetch_selected(conf["formula"], args.api_key, cif, meta,
                       spacegroup_number=conf["mp_spacegroup"])


if __name__ == "__main__":
    main()
