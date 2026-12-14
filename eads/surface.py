# -*- coding: utf-8 -*-
"""
surface.py -- the 02b junction leash, substrate tether and (for the
restrained surfaces, added 2026-12-03) layer restraint as recorded in a
status.json (02b writes them, 02c copies them), rebuilt for 02c and 03b so
that every step applies identical constraints; and the check for a contact
across the vacuum (z_image_contact).

ASE/numpy only.
"""

import numpy as np
from ase.geometry import find_mic

from .adsorbates import BondWindowLeash, LayerRestraint, ZWindowTether
from .paths import read_json

# UMA graph cutoff: atoms farther apart do not interact (03b docstring)
Z_IMAGE_CUTOFF_ANG = 6.0
ACROSS_VACUUM = "contact across the vacuum"   # reason text of 03b / 04


def z_image_contact(atoms, cutoff=Z_IMAGE_CUTOFF_ANG):
    """Contact across the vacuum (added 2026-12-04): the closest pair of an
    atom i and the periodic image of an atom j along the third cell vector
    (in-plane minimum image), if closer than `cutoff`; else None. Returns
    (distance, i, j). The relaxations use pbc in all three directions, so
    an atom that left the surface through the vacuum (e.g. O2 released by
    an oxide layer) ends up at the bottom face of the slab; such a
    structure is not a model of the surface any more. Normal slabs keep
    more than 10 A between the top atoms and the image of the bottom."""
    pos = atoms.positions
    c = np.array(atoms.cell[2])
    # image of j shifted by +c against atom i: only pairs whose separation
    # along c can be below the cutoff
    proj = pos @ (c / np.linalg.norm(c))
    dz = (proj[None, :] + np.linalg.norm(c)) - proj[:, None]   # [i, j]
    ii, jj = np.where(np.abs(dz) < cutoff)
    if len(ii) == 0:
        return None
    vec = pos[jj] + c - pos[ii]
    _, d = find_mic(vec, atoms.cell, [True, True, False])
    k = int(np.argmin(d))
    if d[k] >= cutoff:
        return None
    return float(d[k]), int(ii[k]), int(jj[k])


def z_image_text(atoms, cutoff=Z_IMAGE_CUTOFF_ANG):
    """'' or e.g. 'O163 - image of Ba3 3.05 A' (z_image_contact)."""
    hit = z_image_contact(atoms, cutoff)
    if hit is None:
        return ""
    d, i, j = hit
    sym = atoms.get_chemical_symbols()
    return f"{sym[i]}{i} - image of {sym[j]}{j} {d:.2f} A"


def recorded_constraints(status_path, no_junction_leash=False,
                         no_substrate_tether=False):
    """(junction leash, substrate tether, layer restraint) of <status_path>
    (keys "junction_leash" {pairs, k}, "substrate_tether" {entries, k} and,
    optional, "layer_restraint" (module/layers.py restraint_spec)); None
    where switched off, empty or absent."""
    st = read_json(status_path)
    junction = tether = layer = None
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
    if st.get("layer_restraint"):
        layer = LayerRestraint.from_spec(st["layer_restraint"])
    return junction, tether, layer
