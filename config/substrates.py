# -*- coding: utf-8 -*-
"""
substrates.py -- per-substrate settings (specification 3.1, 3.2).

Only NaTaO3 is set so far (specification 3.9: NaTaO3 first); the other
eight substrates are added after the NaTaO3 run.

Keys
----
  formula            Materials Project formula (00a)
  mp_spacegroup      None: the entry with the lowest energy above hull is
                     used (chosen automatically, recorded in
                     structure/<substrate>/bulk/<substrate>_mp.json); a
                     space-group number restricts the choice to that space
                     group (for polymorphs that are not the lowest, e.g.
                     anatase)
  bulk_cell          "orthogonal": the bulk cell must have 90 degree angles
                     (cubic / tetragonal / orthorhombic); 00b relaxes the
                     three lattice lengths and the atoms (FrechetCellFilter,
                     mask [T, T, T, F, F, F], as the previous 00)
  facet              facet label (pseudo-cubic for the perovskites)
  facet_source       reference for the facet
  slab               slab construction of 01a:
    normal_axis        which conventional bulk axis is the surface normal:
                       "longest" (Pnma perovskite (001): the long axis
                       ~2 a_pc, as the previous 01a), or 0 / 1 / 2
    inplane_repeat     repeats of the two in-plane axes (in the order they
                       follow the normal axis cyclically)
    planes_per_period  atomic planes per bulk period along the normal
    anchor_element     ideal planes are anchored on the lowest atom of this
                       element (previous 01a: Ta)
    plane_tol_frac     largest |z - ideal plane| / plane spacing
    layer_types        name -> element ratio of each plane type
    top, bottom        plane types of the top (exposed termination) and
                       bottom planes
    n_layers           number of planes
    n_fixed_layers     bottom planes fixed (FixAtoms)
    vacuum_total_ang   vacuum in total along z (half per side)
  termination        name of the exposed termination
  termination_source reference / reason for the termination
"""

SUBSTRATES = {
    "NaTaO3": {
        "formula": "NaTaO3",
        "mp_spacegroup": None,
        "bulk_cell": "orthogonal",
        "facet": "001",
        "facet_source": "Zhao & Selloni (2019) Phys. Rev. Materials 3, "
                        "015801",
        "slab": {
            "normal_axis": "longest",
            "inplane_repeat": [2, 2],
            "planes_per_period": 4,
            "anchor_element": "Ta",
            "plane_tol_frac": 0.35,
            "layer_types": {"NaO": {"Na": 1, "O": 1},
                            "TaO2": {"Ta": 1, "O": 2}},
            "top": "NaO",
            "bottom": "TaO2",
            "n_layers": 6,
            "n_fixed_layers": 2,
            "vacuum_total_ang": 15.0,
        },
        "termination": "NaO",
        "termination_source": "previous 01a (NaO top / TaO2 bottom); polar "
                              "surface, the cation-exchange reconstruction "
                              "of Zhao & Selloni (2019) is not treated",
    },
}

# bulk relaxation task of open question 9: None until decided (NaTaO3 is
# relaxed with both oc22 and omat by 00b and compared); 01a then needs
# --bulk-task.
BULK_TASK = None
BULK_TASKS_COMPARED = ("oc22", "omat")


def get(substrate):
    if substrate not in SUBSTRATES:
        raise SystemExit(f"unknown substrate {substrate!r}; set in "
                         f"config/substrates.py: {list(SUBSTRATES)}")
    return SUBSTRATES[substrate]
