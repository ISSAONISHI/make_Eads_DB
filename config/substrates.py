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

# Substrates whose bulk is fetched by 00a but whose slab construction is not
# set yet (specification table 3-1; added to SUBSTRATES once the MP entry
# chosen by 00a has been checked). Same keys as SUBSTRATES where known.
PENDING = {
    "SrTiO3": {"formula": "SrTiO3", "mp_spacegroup": None,
               "facet": "001", "termination": "TiO2",
               "termination_source": "specification table 3-2 (Padilla & "
                                     "Vanderbilt 1998)"},
    "CaTiO3": {"formula": "CaTiO3", "mp_spacegroup": None,
               "facet": "001", "termination": None,
               "termination_source": "UMA surface energies (01c); "
                                     "Eglitis & Vanderbilt (2008) close"},
    "BaTiO3": {"formula": "BaTiO3", "mp_spacegroup": None,
               "facet": "001", "termination": "TiO2",
               "termination_source": "specification table 3-2 (Eglitis & "
                                     "Vanderbilt 2007)"},
    "KTaO3": {"formula": "KTaO3", "mp_spacegroup": None,
              "facet": "001", "termination": "KO",
              "termination_source": "specification table 3-2 (Zhao & "
                                    "Selloni 2019; Wang et al. 2018)"},
    # anatase (I4_1/amd, 141): the lowest TiO2 entry of the MP is not
    # anatase (specification table 3-1)
    "TiO2": {"formula": "TiO2", "mp_spacegroup": 141,
             "facet": "101", "termination": "stoichiometric",
             "termination_source": "specification table 3-2 (Lazzeri et "
                                   "al. 2001)"},
    "CaTaO2N": {"formula": "CaTaO2N", "mp_spacegroup": None,
                "facet": "010", "termination": "TaON",
                "termination_source": "specification table 3-2 (Yue et al. "
                                      "2026)"},
    "SrTaO2N": {"formula": "SrTaO2N", "mp_spacegroup": None,
                "facet": "001", "termination": "TaON",
                "termination_source": "specification table 3-2 (Ouhbi & "
                                      "Aschauer 2018)"},
    "BiVO4": {"formula": "BiVO4", "mp_spacegroup": None,
              "facet": "001", "termination": None,
              "termination_source": "UMA surface energies (01c)"},
}

# order of the calculation (specification 3.9; decided 2026-11-30)
ORDER = ["NaTaO3", "SrTiO3", "CaTiO3", "BaTiO3", "KTaO3", "TiO2",
         "CaTaO2N", "SrTaO2N", "BiVO4"]

# 03a sites (decided 2026-11-30): "most_exposed" (the previous narrowing:
# the most exposed site per site set / type / elements) or "all"
SITE_MODE = "most_exposed"

# bulk relaxation task of open question 9: oc22 (decided 2026-11-30 after
# the NaTaO3 comparison of 00b: oc22 a b c = 5.5323 5.5839 7.8694 A, omat
# 5.5308 5.5827 7.8695 A; the whole pipeline stays on oc22). 00b relaxes
# with BULK_TASK only, 01a uses <substrate>_bulk_oc22.cif by default.
# None would make 00b relax with every task of BULK_TASKS_COMPARED and 01a
# require --bulk-task.
BULK_TASK = "oc22"
BULK_TASKS_COMPARED = ("oc22", "omat")


def get(substrate):
    if substrate in PENDING:
        raise SystemExit(f"substrate {substrate!r} is pending (only 00a "
                         f"can fetch its bulk; its slab is not set yet)")
    if substrate not in SUBSTRATES:
        raise SystemExit(f"unknown substrate {substrate!r}; set in "
                         f"config/substrates.py: {list(SUBSTRATES)}")
    return SUBSTRATES[substrate]


def get_any(substrate):
    """Settings of a ready or pending substrate (00a)."""
    if substrate in SUBSTRATES:
        return SUBSTRATES[substrate]
    if substrate in PENDING:
        return PENDING[substrate]
    raise SystemExit(f"unknown substrate {substrate!r}")


def ready_in_order():
    """Substrates with a complete setting, in the calculation order."""
    return [s for s in ORDER if s in SUBSTRATES]
