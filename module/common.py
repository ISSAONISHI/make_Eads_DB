# -*- coding: utf-8 -*-
"""
common.py -- paths and small helpers shared by all steps of the database
pipeline.

ASE-only (no MACE/fairchem import).

Layout (repository root = BASE_DIR)
-----------------------------------
  structure/                     inputs and outputs of every step (ignored by
                                 git), one sub-folder per substrate:
    <substrate>/bulk/            00: Materials Project entry, relaxed bulk
    <substrate>/slab_initial/    01a: slab built from the relaxed bulk
    <substrate>/slab/            01b: relaxed slab (01c: terminations)
    <substrate>/loaded_initial/  02a: cocatalyst-loaded slabs
    <substrate>/loaded/          02b: relaxed loaded slabs
    <substrate>/loaded_md/       02c: oxide surfaces re-equilibrated (MD)
    <substrate>/ads_initial/     03a: adsorbate on every site
    <substrate>/ads/             03b: relaxations, adsorption energies
    <substrate>/neb/             05: NEB end points, bands, barriers
    neb_validation/              05 --validate: clean fcc(111) slabs
    cocatalyst_bulk/             bulk entries for the rutile layers (IrO2,
                                 RuO2), shared by all substrates
    gas/                         gas references (CO2, H2, H2O), shared by
                                 all substrates
  db/adsorption_energy_db.csv    04: the database (tracked by git)
  db/descriptor_db.csv           06: one row per surface, energy barrier
                                 descriptors and NEB barriers
"""

import csv
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRUCTURE_DIR = os.path.join(BASE_DIR, "structure")
CONFIG_DIR = os.path.join(BASE_DIR, "config")
DB_DIR = os.path.join(BASE_DIR, "db")
DB_CSV = os.path.join(DB_DIR, "adsorption_energy_db.csv")

COCATALYST_BULK_DIR = os.path.join(STRUCTURE_DIR, "cocatalyst_bulk")
GAS_DIR = os.path.join(STRUCTURE_DIR, "gas")

# step -> sub-folder of structure/<substrate>/
STEP_DIRS = {
    "bulk": "bulk",
    "slab_initial": "slab_initial",
    "slab": "slab",
    "loaded_initial": "loaded_initial",
    "loaded": "loaded",
    "loaded_md": "loaded_md",
    "ads_initial": "ads_initial",
    "ads": "ads",
}


def substrate_dir(substrate):
    """structure/<substrate>/"""
    return os.path.join(STRUCTURE_DIR, substrate)


def step_dir(substrate, step):
    """structure/<substrate>/<step folder>/"""
    if step not in STEP_DIRS:
        raise ValueError(f"unknown step {step!r}; valid: {list(STEP_DIRS)}")
    return os.path.join(substrate_dir(substrate), STEP_DIRS[step])


def sidecar_path(directory, name):
    return os.path.join(directory, f"{name}.json")


def write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def is_oxide_surface(sidecar, symbols):
    """Bare substrate (cocatalyst "None"), or a cocatalyst layer that
    contains O (grid oxides, rutile layers, Cr-modified metals).
    `sidecar`: 02a sidecar."""
    layer = sidecar.get("layer_indices") or []
    return sidecar.get("cocatalyst") == "None" or not layer or \
        any(symbols[i] == "O" for i in layer)
