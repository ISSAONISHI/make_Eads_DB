# -*- coding: utf-8 -*-
"""
adsorbates.py -- adsorbate geometries, adsorbate leash, gas references and
the CHE-referenced adsorption energy, shared by 03a, 03b and 05.

ASE/numpy only (no GPAW, MACE or fairchem import).

Taken over from the previous pipeline (GPAW_calc, module/adsorbates.py):
the seven intermediates and their bond lengths, the initial magnetic
moments, the leash (BondWindowLeash, k = 20 eV/A^2, with the matching
energy term), the intramolecular bond windows, the gas references and the
reaction references of adsorption_energy(). Changes:
  - *CO2 is now built with an O-C-O angle of 120 degrees. The previous
    builder tilted each C=O by (180 - 120) / 2 = 30 degrees off the
    surface normal, which gave an O-C-O angle of 60 degrees.
  - the anchor-site leash can act on several site atoms (bridge: 2,
    hollow: 3), each pair with the same window (adsorption_leash_pairs).
  - BondWindowLeash has no todict() (see the comment in the class).
  - ZWindowTether (new): keeps substrate atoms within a z window around
    their 02a height (02b and 03b).
  - *OOH and *COOH are bent at the O-H (O-O-H 104, C-O-H 108 degrees);
    the previous builders made them linear at the H.
"""

import numpy as np
from ase import Atoms
from ase.geometry import find_mic

# Reference bond lengths (A) and angle (degrees), as in the previous module.
R_CO_DOUBLE = 1.20
R_CO_SINGLE = 1.35
R_CO_TRIPLE = 1.13
R_OH = 0.97
R_OO_PEROXIDE = 1.40
ANGLE_DEG = 120.0
DEG2RAD = np.pi / 180.0
# Bent X-O-H of *OOH and *COOH (the previous builders put H on the line of
# the O-O / C-O bond, 180 degrees): gas-phase H-O-O of HO2, about 104 deg
# (microwave structure, Beers and Howard, 1975), and H-O-C of HOCO,
# 107-108 deg for both the cis and trans conformers (theoretical gas-phase
# structures); 108 is used.
ANGLE_HOO_DEG = 104.0
ANGLE_HOC_DEG = 108.0


def _bent_h(o, x, angle_deg, away_from):
    """H bonded to `o` (R_OH) with the angle x-o-H = angle_deg, in the x-z
    plane; of the two such positions the one farther from `away_from`."""
    u = (x - o) / np.linalg.norm(x - o)
    a = angle_deg * DEG2RAD
    cands = []
    for sign in (1.0, -1.0):
        # rotate u by +-a about y (the molecule lies in the x-z plane)
        c, s = np.cos(sign * a), np.sin(sign * a)
        d = np.array([c * u[0] + s * u[2], 0.0, -s * u[0] + c * u[2]])
        cands.append(o + R_OH * d)
    return max(cands, key=lambda h: np.linalg.norm(h - away_from))


# Each builder returns (Atoms, anchor_idx, magmoms): the free fragment with
# the anchor atom (the one that binds to the surface) at the origin and the
# rest of the molecule towards +z, the anchor index and the initial
# magnetic moments (closed shell 0; COOH, OH, OOH, H doublet 1 on one atom;
# O triplet 2).

def _co2():
    # O-C-O angle ANGLE_DEG: each C=O is tilted ANGLE_DEG / 2 off +z.
    c = np.array([0.0, 0.0, 0.0])
    half = ANGLE_DEG / 2.0 * DEG2RAD
    o1 = c + R_CO_DOUBLE * np.array([np.sin(half), 0.0, np.cos(half)])
    o2 = c + R_CO_DOUBLE * np.array([-np.sin(half), 0.0, np.cos(half)])
    return Atoms("CO2", positions=[c, o1, o2]), 0, [0.0, 0.0, 0.0]


def _co():
    c = np.array([0.0, 0.0, 0.0])
    o = c + np.array([0.0, 0.0, R_CO_TRIPLE])
    return Atoms("CO", positions=[c, o]), 0, [0.0, 0.0]


def _h():
    return Atoms("H", positions=[[0.0, 0.0, 0.0]]), 0, [1.0]


def _o():
    return Atoms("O", positions=[[0.0, 0.0, 0.0]]), 0, [2.0]


def _oh():
    o = np.array([0.0, 0.0, 0.0])
    h = o + np.array([0.0, 0.0, R_OH]) + np.array([0.3, 0.0, 0.0])
    return Atoms("OH", positions=[o, h]), 0, [1.0, 0.0]


def _ooh():
    o1 = np.array([0.0, 0.0, 0.0])
    tilt = (180.0 - ANGLE_DEG) * DEG2RAD
    o2 = o1 + R_OO_PEROXIDE * np.array([np.sin(tilt), 0.0, np.cos(tilt)])
    # O-O-H = ANGLE_HOO_DEG, H on the side away from the surface (larger z)
    h = _bent_h(o2, o1, ANGLE_HOO_DEG, o1 - np.array([0.0, 0.0, 10.0]))
    return Atoms("OOH", positions=[o1, o2, h]), 0, [1.0, 0.0, 0.0]


def _cooh():
    c = np.array([0.0, 0.0, 0.0])
    tilt1 = (180.0 - ANGLE_DEG) * DEG2RAD
    o_double = c + R_CO_DOUBLE * np.array([np.sin(tilt1), 0.0, np.cos(tilt1)])
    o_single = c + R_CO_SINGLE * np.array([-np.sin(tilt1), 0.0, np.cos(tilt1)])
    # C-O-H = ANGLE_HOC_DEG, H on the side away from the surface (larger
    # z; cis to C=O). The trans position would put H at the height of the
    # anchor C, about 1.8 A above the surface atoms.
    h = _bent_h(o_single, c, ANGLE_HOC_DEG, c - np.array([0.0, 0.0, 10.0]))
    return (Atoms("CO2H", positions=[c, o_double, o_single, h]), 0,
            [1.0, 0.0, 0.0, 0.0])


ADSORBATE_BUILDERS = {"CO2": _co2, "COOH": _cooh, "CO": _co, "H": _h,
                      "OH": _oh, "O": _o, "OOH": _ooh}
ADSORBATE_ORDER = ["CO2", "COOH", "CO", "H", "OH", "O", "OOH"]
ADSORBATE_REACTION = {"CO2": "CO2RR", "COOH": "CO2RR", "CO": "CO2RR",
                      "H": "HER", "OH": "OER", "O": "OER", "OOH": "OER"}
# Open-shell as isolated fragments (initial magmom != 0 above).
RADICAL_ADSORBATES = {"COOH", "H", "OH", "O", "OOH"}


def build_adsorbate(name):
    """(Atoms, anchor_idx, magmoms) of the named intermediate."""
    if name not in ADSORBATE_BUILDERS:
        raise ValueError(f"unknown adsorbate {name!r}; valid: "
                         f"{ADSORBATE_ORDER}")
    return ADSORBATE_BUILDERS[name]()


# --------------------------------------------------------------------------
# leash (previous module, unchanged force law and energy term)
# --------------------------------------------------------------------------

D_ADS_LOW = 1.0     # A, anchor <-> each site atom
D_ADS_HIGH = 2.0    # A
BOND_TOL_FRAC = 0.10
ADS_LEASH_K_EV_ANG2 = 20.0


def _window(target, frac=BOND_TOL_FRAC):
    return (target * (1.0 - frac), target * (1.0 + frac))


# (local_i, local_j, low, high) with indices into build_adsorbate(name).
ADSORBATE_INTRA_BONDS = {
    "CO2": [(0, 1, *_window(R_CO_DOUBLE)), (0, 2, *_window(R_CO_DOUBLE))],
    "COOH": [(0, 1, *_window(R_CO_DOUBLE)), (0, 2, *_window(R_CO_SINGLE)),
             (2, 3, *_window(R_OH))],
    "CO": [(0, 1, 1.1, 1.2)],
    "H": [],
    "OH": [(0, 1, 0.97, 0.99)],
    "O": [],
    "OOH": [(0, 1, *_window(R_OO_PEROXIDE)), (1, 2, *_window(R_OH))],
}


class BondWindowLeash:
    """Two-sided harmonic leash: for each (i, j, low, high) pair a force
    k * (d - edge) acts only while the minimum-image distance d is outside
    [low, high], with the matching energy 0.5 * k * (d - edge)^2. Recorded
    energies must exclude this term (model_energy)."""

    def __init__(self, pairs, k=ADS_LEASH_K_EV_ANG2):
        self.pairs = [(int(i), int(j), float(lo), float(hi))
                      for (i, j, lo, hi) in pairs]
        self.k = float(k)

    def get_removed_dof(self, atoms):
        return 0

    def adjust_positions(self, atoms, newpositions):
        pass

    def adjust_momenta(self, atoms, momenta):
        pass

    def _mic(self, atoms):
        pos = atoms.get_positions()
        vecs = np.array([pos[j] - pos[i] for (i, j, _, _) in self.pairs])
        return find_mic(vecs, atoms.get_cell(), atoms.get_pbc())

    @staticmethod
    def _excess(d, lo, hi):
        if d > hi:
            return d - hi
        if d < lo:
            return d - lo
        return 0.0

    def adjust_forces(self, atoms, forces):
        if not self.pairs:
            return
        vecs, lengths = self._mic(atoms)
        for (i, j, lo, hi), v, d in zip(self.pairs, vecs, lengths):
            delta = self._excess(d, lo, hi)
            if delta == 0.0 or d < 1e-9:
                continue
            f = self.k * delta * (v / d)
            forces[i] += f
            forces[j] -= f

    def adjust_potential_energy(self, atoms):
        if not self.pairs:
            return 0.0
        _, lengths = self._mic(atoms)
        return float(sum(0.5 * self.k * self._excess(d, lo, hi) ** 2
                         for (_, _, lo, hi), d in zip(self.pairs, lengths)))

    def max_strain(self, atoms):
        """Largest |d - nearest window edge| (0 if all pairs inside)."""
        if not self.pairs:
            return 0.0
        _, lengths = self._mic(atoms)
        return float(max(abs(self._excess(d, lo, hi))
                         for (_, _, lo, hi), d in zip(self.pairs, lengths)))

    # No todict(): ASE writes a trajectory's constraints only if every
    # constraint has todict(), and reading back a non-ASE constraint name
    # raises ValueError. Without it the trajectories (relax.traj, .gpw) are
    # written without constraints and stay readable; FixAtoms and the leash
    # are re-applied from the 03a sidecar.

    def copy(self):
        return BondWindowLeash(self.pairs, self.k)


class ZWindowTether:
    """Keeps atoms near their reference height: for each (i, z0, low, high)
    entry a force k * (edge - dz) along z acts only while dz = z - z0 is
    outside [low, high], with the energy 0.5 * k * (dz - edge)^2 (excluded
    from recorded energies by model_energy). No todict(), as above."""

    def __init__(self, entries, k):
        self.entries = [(int(i), float(z0), float(lo), float(hi))
                        for (i, z0, lo, hi) in entries]
        self.k = float(k)

    def get_removed_dof(self, atoms):
        return 0

    def adjust_positions(self, atoms, newpositions):
        pass

    def adjust_momenta(self, atoms, momenta):
        pass

    def _excess(self, atoms):
        z = atoms.positions[:, 2]
        return [BondWindowLeash._excess(z[i] - z0, lo, hi)
                for (i, z0, lo, hi) in self.entries]

    def adjust_forces(self, atoms, forces):
        for (i, _, _, _), delta in zip(self.entries, self._excess(atoms)):
            forces[i, 2] -= self.k * delta

    def adjust_potential_energy(self, atoms):
        return float(sum(0.5 * self.k * d ** 2 for d in self._excess(atoms)))

    def max_strain(self, atoms):
        """Largest |dz - nearest window edge| (0 if all inside)."""
        return float(max((abs(d) for d in self._excess(atoms)), default=0.0))

    def copy(self):
        return ZWindowTether(self.entries, self.k)


class LayerRestraint:
    """Layer restraint of a collapsed cocatalyst layer (module/layers.py,
    added 2026-12-03): a BondWindowLeash over the layer bonds of the 02a
    structure (cation-O, O-H) and the O-O minimum-distance pairs, plus a
    part-order term for layered layers: for consecutive parts A (below) and
    B (above), an atom b of B below mean_z(A) + gap feels
    E = 0.5 k (z_b - mean_z(A) - gap)^2 (and the reaction spread over A),
    an atom a of A above mean_z(B) - gap the mirror term. All terms act only
    outside their windows; the energy is excluded from recorded energies
    (model_energy). No todict(), as above."""

    def __init__(self, bond_pairs, oo_pairs, groups, gap, k):
        self.bond_pairs = [list(p) for p in bond_pairs]
        self.oo_pairs = [list(p) for p in oo_pairs]
        self.groups = [[int(i) for i in g] for g in groups]
        self.gap = float(gap)
        self.k = float(k)
        self.leash = BondWindowLeash(self.bond_pairs + self.oo_pairs, self.k)

    @classmethod
    def from_spec(cls, spec):
        return cls(spec["bond_pairs"], spec["oo_pairs"], spec["groups"],
                   spec["gap"], spec["k"])

    def to_spec(self):
        return {"bond_pairs": self.bond_pairs, "oo_pairs": self.oo_pairs,
                "groups": self.groups, "gap": self.gap, "k": self.k}

    def get_removed_dof(self, atoms):
        return 0

    def adjust_positions(self, atoms, newpositions):
        pass

    def adjust_momenta(self, atoms, momenta):
        pass

    def _order(self, atoms):
        """(energy, z forces, largest violation) of the part-order term."""
        z = atoms.positions[:, 2]
        fz = np.zeros(len(atoms))
        e, worst = 0.0, 0.0
        for a_idx, b_idx in zip(self.groups, self.groups[1:]):
            za, zb = z[a_idx].mean(), z[b_idx].mean()
            for b in b_idx:              # B atoms must stay above A
                d = z[b] - (za + self.gap)
                if d < 0.0:
                    e += 0.5 * self.k * d * d
                    fz[b] -= self.k * d
                    fz[a_idx] += self.k * d / len(a_idx)
                    worst = max(worst, -d)
            for a in a_idx:              # A atoms must stay below B
                d = z[a] - (zb - self.gap)
                if d > 0.0:
                    e += 0.5 * self.k * d * d
                    fz[a] -= self.k * d
                    fz[b_idx] += self.k * d / len(b_idx)
                    worst = max(worst, d)
        return e, fz, worst

    def adjust_forces(self, atoms, forces):
        self.leash.adjust_forces(atoms, forces)
        if self.groups:
            forces[:, 2] += self._order(atoms)[1]

    def adjust_potential_energy(self, atoms):
        e = self.leash.adjust_potential_energy(atoms)
        if self.groups:
            e += self._order(atoms)[0]
        return float(e)

    def max_strain(self, atoms):
        """Largest violation (A) of any term (0 if all inside)."""
        s = self.leash.max_strain(atoms)
        if self.groups:
            s = max(s, self._order(atoms)[2])
        return float(s)

    def copy(self):
        return LayerRestraint(self.bond_pairs, self.oo_pairs, self.groups,
                              self.gap, self.k)


def adsorption_leash_pairs(name, site_atoms, anchor_abs, n_surface,
                           d_low=D_ADS_LOW, d_high=D_ADS_HIGH):
    """One (site_atom, anchor, d_low, d_high) pair per site atom (top: 1,
    bridge: 2, hollow: 3, all with the same window) plus the
    intramolecular windows, local indices shifted by n_surface."""
    pairs = [(int(s), int(anchor_abs), d_low, d_high) for s in site_atoms]
    for (li, lj, lo, hi) in ADSORBATE_INTRA_BONDS[name]:
        pairs.append((n_surface + li, n_surface + lj, lo, hi))
    return pairs


def model_energy(atoms):
    """Potential energy without any constraint (leash) energy term."""
    return float(atoms.get_potential_energy(apply_constraint=False))


# --------------------------------------------------------------------------
# gas references and adsorption energy (previous module, unchanged)
# --------------------------------------------------------------------------

GAS_REFERENCES = ["CO2", "H2", "H2O"]
GAS_BOX_ANG = 14.0


def build_gas_reference(name):
    """Isolated CO2 (linear), H2 or H2O (104.5 deg) in a 14 A box,
    pbc False, magmoms 0."""
    if name == "CO2":
        atoms = Atoms("CO2", positions=[[0.0, 0.0, 0.0],
                                        [0.0, 0.0, R_CO_DOUBLE],
                                        [0.0, 0.0, -R_CO_DOUBLE]])
    elif name == "H2":
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    elif name == "H2O":
        a = 104.5 * DEG2RAD
        o = np.array([0.0, 0.0, 0.0])
        atoms = Atoms("OH2", positions=[
            o, o + R_OH * np.array([np.sin(a / 2), 0.0, np.cos(a / 2)]),
            o + R_OH * np.array([-np.sin(a / 2), 0.0, np.cos(a / 2)])])
    else:
        raise ValueError(f"unknown gas reference {name!r}")
    atoms.set_initial_magnetic_moments([0.0] * len(atoms))
    atoms.set_cell([GAS_BOX_ANG] * 3)
    atoms.center()
    atoms.pbc = False
    return atoms


def adsorption_energy(name, e_combined, e_surface, e_refs):
    """E_ads against CO2(g), H2(g), H2O(g) (no ZPE/entropy/-eU terms):
        *CO2 : * + CO2                -> *CO2
        *COOH: * + CO2 + 1/2 H2       -> *COOH
        *CO  : * + CO2 + H2           -> *CO + H2O
        *H   : * + 1/2 H2             -> *H
        *OH  : * + H2O                -> *OH + 1/2 H2
        *O   : * + H2O                -> *O + H2
        *OOH : * + 2 H2O              -> *OOH + 3/2 H2
    """
    co2, h2, h2o = e_refs["CO2"], e_refs["H2"], e_refs["H2O"]
    e_ref = {"CO2": co2, "COOH": co2 + 0.5 * h2, "CO": co2 + h2 - h2o,
             "H": 0.5 * h2, "OH": h2o - 0.5 * h2, "O": h2o - h2,
             "OOH": 2.0 * h2o - 1.5 * h2}[name]
    return e_combined - e_surface - e_ref
