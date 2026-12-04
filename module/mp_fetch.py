# -*- coding: utf-8 -*-
"""
mp_fetch.py -- fetch the lowest-energy-above-hull entry of a formula from
the Materials Project (used by 00 for NaTaO3 and fetch_iro2_mp.py for IrO2).

Needs mp-api and pymatgen (imported only when called). The API key comes
from --api-key or, if not given, from the MP_API_KEY environment variable;
it is never written to any output file.
"""

import os

from common import write_json


def resolve_api_key(api_key):
    key = api_key or os.environ.get("MP_API_KEY")
    if not key:
        raise SystemExit("No Materials Project API key: pass --api-key <key> "
                         "(or set MP_API_KEY)")
    return key


def fetch_lowest(formula, api_key, cif_path, meta_path):
    """Every entry of `formula` is listed (energy above hull, space group
    from pymatgen's SpacegroupAnalyzer); the lowest one is written to
    cif_path as its conventional standard cell, the list and the selection
    to meta_path. Returns the metadata dict."""
    from mp_api.client import MPRester
    from pymatgen.io.cif import CifWriter
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    with MPRester(resolve_api_key(api_key)) as mpr:
        docs = mpr.materials.summary.search(
            formula=formula,
            fields=["material_id", "structure", "energy_above_hull"])
        try:
            db_version = mpr.db_version
        except Exception:
            db_version = None
    if not docs:
        raise SystemExit(f"no {formula} entries found on the Materials "
                         f"Project")
    docs = sorted(docs, key=lambda d: d.energy_above_hull)
    candidates = []
    for d in docs:
        sga = SpacegroupAnalyzer(d.structure)
        candidates.append({
            "material_id": str(d.material_id),
            "energy_above_hull_eV_atom": float(d.energy_above_hull),
            "spacegroup_symbol": sga.get_space_group_symbol(),
            "spacegroup_number": int(sga.get_space_group_number()),
            "n_sites": len(d.structure)})
        print(f"  {candidates[-1]}")
    conv = SpacegroupAnalyzer(docs[0].structure) \
        .get_conventional_standard_structure()
    os.makedirs(os.path.dirname(os.path.abspath(cif_path)), exist_ok=True)
    CifWriter(conv).write_file(cif_path)
    meta = {**candidates[0], "formula": formula,
            "database_version": db_version,
            "saved_cell": "conventional standard",
            "candidates": candidates}
    write_json(meta_path, meta)
    print(f"Selected {meta['material_id']} ({meta['spacegroup_symbol']}, "
          f"E_above_hull = {meta['energy_above_hull_eV_atom']:.4f} eV/atom, "
          f"{len(candidates)} entries) -> {cif_path}")
    return meta


def fetch_selected(formula, api_key, cif_path, meta_path,
                   spacegroup_number=None):
    """As fetch_lowest, with an optional restriction: if
    `spacegroup_number` is given, the entry with the lowest energy above
    hull among the entries of that space group is selected (e.g. anatase,
    I4_1/amd = 141, whose polymorph is not the lowest of TiO2). The
    metadata also records the selection rule, the crystal system and the
    lattice of the saved conventional standard cell. Returns the metadata
    dict."""
    from mp_api.client import MPRester
    from pymatgen.io.cif import CifWriter
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    with MPRester(resolve_api_key(api_key)) as mpr:
        docs = mpr.materials.summary.search(
            formula=formula,
            fields=["material_id", "structure", "energy_above_hull"])
        try:
            db_version = mpr.db_version
        except Exception:
            db_version = None
    if not docs:
        raise SystemExit(f"no {formula} entries found on the Materials "
                         f"Project")
    docs = sorted(docs, key=lambda d: d.energy_above_hull)
    candidates = []
    for d in docs:
        sga = SpacegroupAnalyzer(d.structure)
        candidates.append({
            "material_id": str(d.material_id),
            "energy_above_hull_eV_atom": float(d.energy_above_hull),
            "spacegroup_symbol": sga.get_space_group_symbol(),
            "spacegroup_number": int(sga.get_space_group_number()),
            "crystal_system": sga.get_crystal_system(),
            "n_sites": len(d.structure)})
        print(f"  {candidates[-1]}")
    pick = [i for i, c in enumerate(candidates)
            if spacegroup_number is None
            or c["spacegroup_number"] == spacegroup_number]
    if not pick:
        raise SystemExit(f"no {formula} entry with space group "
                         f"{spacegroup_number} on the Materials Project")
    k = pick[0]
    conv = SpacegroupAnalyzer(docs[k].structure) \
        .get_conventional_standard_structure()
    os.makedirs(os.path.dirname(os.path.abspath(cif_path)), exist_ok=True)
    CifWriter(conv).write_file(cif_path)
    lat = conv.lattice
    meta = {**candidates[k], "formula": formula,
            "database_version": db_version,
            "selection": ("lowest energy above hull" if spacegroup_number
                          is None else
                          f"lowest energy above hull with space group "
                          f"{spacegroup_number}"),
            "saved_cell": "conventional standard",
            "lattice_abc_ang": [float(lat.a), float(lat.b), float(lat.c)],
            "lattice_angles_deg": [float(lat.alpha), float(lat.beta),
                                   float(lat.gamma)],
            "candidates": candidates}
    write_json(meta_path, meta)
    print(f"Selected {meta['material_id']} ({meta['spacegroup_symbol']}, "
          f"{meta['crystal_system']}, E_above_hull = "
          f"{meta['energy_above_hull_eV_atom']:.4f} eV/atom; "
          f"{meta['selection']}; {len(candidates)} entries) -> {cif_path}")
    return meta
