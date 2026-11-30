# -*- coding: utf-8 -*-
"""
surface.py -- the 02b junction leash and substrate tether as recorded in a
status.json (02b writes them, 02c copies them), rebuilt for 02c and 03b so
that every step applies identical constraints.

ASE/numpy only.
"""

from adsorbates import BondWindowLeash, ZWindowTether
from common import read_json


def recorded_constraints(status_path, no_junction_leash=False,
                         no_substrate_tether=False):
    """(junction leash, substrate tether) of <status_path> (keys
    "junction_leash" {pairs, k} and "substrate_tether" {entries, k}); None
    where switched off or empty."""
    st = read_json(status_path)
    junction = tether = None
    if not no_junction_leash:
        if "junction_leash" not in st:
            raise SystemExit(f"{status_path}: no junction_leash; run 02b "
                             f"first")
        jl = st["junction_leash"]
        if jl["pairs"]:
            junction = BondWindowLeash(jl["pairs"], jl["k"])
    if not no_substrate_tether:
        if "substrate_tether" not in st:
            raise SystemExit(f"{status_path}: no substrate_tether; run 02b "
                             f"first")
        tt = st["substrate_tether"]
        if tt["entries"]:
            tether = ZWindowTether(tt["entries"], tt["k"])
    return junction, tether
