# -*- coding: utf-8 -*-
"""
substrates.py -- per-substrate settings (specification 3.1, 3.2).

SUBSTRATES: substrates with a complete setting; PENDING: substrates whose
bulk 00a can fetch but whose slab construction is not implemented yet.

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
                     mask [T, T, T, F, F, F], as the previous 00).
                     "near_orthogonal": 00b first takes the cell of the
                     same volume closest to orthogonal and sets its angles
                     (within bulk_angle_tol_deg, default 1.5, of 90) to 90
                     (monoclinic BiVO4), then as "orthogonal"
  facet              facet label (pseudo-cubic for the perovskites)
  facet_source       reference for the facet
  slab               slab construction of 01a:
    normal_axis        which conventional bulk axis is the surface normal:
                       "longest" (Pnma perovskite (001): the long axis
                       ~2 a_pc, as the previous 01a), "shortest", or
                       0 / 1 / 2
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
  termination        name of the exposed termination, or "auto": chosen by
                     01c among termination_candidates (UMA surface
                     energies); the slab's top / bottom then come from 01c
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


def _perovskite_001(a_site, b_site, anion_b, normal_axis, ppp, inplane, top,
                    bottom):
    """Slab settings of a (pseudo-cubic) perovskite (001): A-site planes
    "<A>O" (A:O = 1:1) and B-site planes "<B><anions>"."""
    b_name = b_site + "".join(f"{e}{n if n > 1 else ''}"
                              for e, n in anion_b.items())
    return {
        "normal_axis": normal_axis,
        "inplane_repeat": inplane,
        "planes_per_period": ppp,
        "anchor_element": b_site,
        "plane_tol_frac": 0.35,
        "layer_types": {f"{a_site}O": {a_site: 1, "O": 1},
                        b_name: {b_site: 1, **anion_b}},
        "top": top, "bottom": bottom,
        "n_layers": 6, "n_fixed_layers": 2, "vacuum_total_ang": 15.0,
    }


# Added 2026-11-30 after checking the MP entries chosen by 00a (axes and
# planes of the conventional cells; decisions of the same day):
#   SrTiO3  mp-4651 I4/mcm: c (7.85 A = 2 a_pc) normal to (001)_pc, SrO/TiO2
#   CaTiO3  mp-4019 Pnma:   c (7.64 A) normal, CaO/TiO2; termination by 01c
#   BaTiO3  mp-5777 Amm2 (lowest E_hull, kept): c (3.98 A = a_pc), the
#           shortest axis, normal; BaO/TiO2
#   KTaO3   mp-3614 Pm-3m: any axis (2), 5-atom cell, 3 x 3 in plane
#   CaTaO2N mp-556340 Pmc2_1 (no Pnma entry on the MP; E_hull 0.083
#           eV/atom): c (7.86 A = 2 a_pc) normal = (010) of the Pnma setting
#           with b long (Yue et al. 2026); CaO/TaON
#   SrTaO2N mp-2583419 Ama2 (40 atoms, a, b, c ~ 2 a_pc): a (axis 0) normal,
#           the only axis whose planes are SrO / TaON; 1 x 1 in plane
#           (8.2 x 8.1 A, decided)
SUBSTRATES.update({
    "SrTiO3": {
        "formula": "SrTiO3", "mp_spacegroup": None, "bulk_cell": "orthogonal",
        "facet": "001", "facet_source": "Padilla & Vanderbilt (1998)",
        "slab": _perovskite_001("Sr", "Ti", {"O": 2}, "longest", 4, [2, 2],
                                "TiO2", "SrO"),
        "termination": "TiO2",
        "termination_source": "specification table 3-2 (Padilla & "
                              "Vanderbilt 1998)"},
    "CaTiO3": {
        "formula": "CaTiO3", "mp_spacegroup": None, "bulk_cell": "orthogonal",
        "facet": "001", "facet_source": "Eglitis & Vanderbilt (2008)",
        "slab": _perovskite_001("Ca", "Ti", {"O": 2}, "longest", 4, [2, 2],
                                None, None),
        "termination": "auto",
        "termination_candidates": ["CaO", "TiO2"],
        "termination_source": "01c: UMA surface energies (Eglitis & "
                              "Vanderbilt 2008: CaO and TiO2 close)"},
    "BaTiO3": {
        "formula": "BaTiO3", "mp_spacegroup": None, "bulk_cell": "orthogonal",
        "facet": "001", "facet_source": "Eglitis & Vanderbilt (2007)",
        "slab": _perovskite_001("Ba", "Ti", {"O": 2}, "shortest", 2, [2, 2],
                                "TiO2", "BaO"),
        "termination": "TiO2",
        "termination_source": "specification table 3-2 (Eglitis & "
                              "Vanderbilt 2007)"},
    "KTaO3": {
        "formula": "KTaO3", "mp_spacegroup": None, "bulk_cell": "orthogonal",
        "facet": "001", "facet_source": "Zhao & Selloni (2019)",
        "slab": _perovskite_001("K", "Ta", {"O": 2}, 2, 2, [3, 3],
                                "KO", "TaO2"),
        "termination": "KO",
        "termination_source": "specification table 3-2 (Zhao & Selloni "
                              "2019; Wang et al. 2018)"},
    "CaTaO2N": {
        "formula": "CaTaO2N", "mp_spacegroup": None,
        "bulk_cell": "orthogonal",
        "facet": "010", "facet_source": "Yue et al. (2026), Pnma setting",
        "slab": _perovskite_001("Ca", "Ta", {"O": 1, "N": 1}, "longest", 4,
                                [2, 2], "TaON", "CaO"),
        "termination": "TaON",
        "termination_source": "specification table 3-2 (Yue et al. 2026)"},
    "SrTaO2N": {
        "formula": "SrTaO2N", "mp_spacegroup": None,
        "bulk_cell": "orthogonal",
        "facet": "001", "facet_source": "Ouhbi & Aschauer (2018)",
        "slab": _perovskite_001("Sr", "Ta", {"O": 1, "N": 1}, 0, 4, [1, 1],
                                "TaON", "SrO"),
        "termination": "TaON",
        "termination_source": "specification table 3-2 (Ouhbi & Aschauer "
                              "2018)"},
})

# TiO2 anatase (101) (added 2026-12-01): mp-390 (I4_1/amd, the lowest TiO2
# entry anyway). ase.build.surface (1, 0, 1) of the conventional cell gives
# a 10.33 x 3.78 A rectangular cell stacked in Ti4O8 units (O2 / Ti4O4 band
# / O2, atoms within 0.73 A; units 1.18 A apart, period 3.52 A), so units
# split at gaps > 1.0 A are stoichiometric and end with the two-fold O on
# top. 1 x 3 in plane (10.3 x 11.3 A), 4 units (~12.9 A), 2 fixed.
SUBSTRATES["TiO2"] = {
    "formula": "TiO2", "mp_spacegroup": 141, "bulk_cell": "orthogonal",
    "facet": "101", "facet_source": "Lazzeri et al. (2001) PRB 63, 155409",
    "slab": {"mode": "miller", "miller": [1, 0, 1], "inplane_repeat": [1, 3],
             "unit_gap_ang": 1.0,
             "layer_types": {"TiO2": {"Ti": 1, "O": 2}},
             "top": "TiO2", "bottom": "TiO2",
             "n_layers": 4, "n_fixed_layers": 2, "vacuum_total_ang": 15.0},
    "termination": "stoichiometric",
    "termination_source": "specification table 3-2 (Lazzeri et al. 2001)"}

# BiVO4 (set 2026-12-07): monoclinic clinobisvanite (C2/c, 15; decided
# 2026-11-30; the lowest Materials Project entry is the tetragonal
# scheelite I4_1/a, mp-23044), computed on its near-orthogonal I2/b-type
# cell (about 5.2 x 5.1 x 11.7 A; bulk_cell "near_orthogonal": the
# monoclinic angle, 90.4 degrees in experiment, is set to 90 and not
# relaxed; decided 2026-12-07). Semilocal DFT relaxes the monoclinic
# structure towards the tetragonal one (Kweon & Hwang (2012) Phys. Rev. B
# 86, 165209; Liu et al. (2022) Chem. Mater. 34, 5334); whether UMA oc22
# does is seen from the 00b result.
# Facet: normal to the long axis ("001" in the I2/b-type cell; the long
# axis is b in the C2/c and I2/a settings, where this facet is (010)), the
# facet on which photogenerated electrons accumulate (Li et al. (2013)
# Nat. Commun. 4, 1432, {010}; that their {010} is this facet is the
# usual reading of their setting and was not checked in the paper).
# Along the long axis the structure is a stack of four BiVO4 layers per
# period (Bi and V in one plane, the O of the VO4 tetrahedra about 0.9 A
# above and below it; spacing about 2.9 A), so a cut between two layers
# breaks no V-O bond and every layer is stoichiometric: one termination.
# 2 x 2 in plane (about 10.4 x 10.2 A), 4 layers (about 10.5 A), 2 fixed:
# 96 atoms. Low-index stoichiometric surfaces of this phase by DFT: Zhao,
# Li & Zou (2011) RSC Adv. 1, 874.
SUBSTRATES["BiVO4"] = {
    "formula": "BiVO4", "mp_spacegroup": 15,
    "bulk_cell": "near_orthogonal",
    "facet": "001",
    "facet_source": "Li et al. (2013) Nat. Commun. 4, 1432 ({010} in the "
                    "setting with the long axis b)",
    "slab": {"normal_axis": "longest", "inplane_repeat": [2, 2],
             "planes_per_period": 4, "anchor_element": "V",
             "plane_tol_frac": 0.40,
             "layer_types": {"BiVO4": {"Bi": 1, "V": 1, "O": 4}},
             "top": "BiVO4", "bottom": "BiVO4",
             "n_layers": 4, "n_fixed_layers": 2, "vacuum_total_ang": 15.0},
    "termination": "stoichiometric",
    "termination_source": "cut between two BiVO4 layers (no V-O bond "
                          "broken); decided 2026-12-07"}

# Substrates whose bulk is fetched by 00a but whose slab construction is not
# implemented yet (none at present).
PENDING = {}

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
