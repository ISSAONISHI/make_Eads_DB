# -*- coding: utf-8 -*-
"""
02a_build_loaded_slabs.py -- put each cocatalyst layer (30 surfaces per
substrate, specification table 3-3) on the 01b slab of each substrate.

Serial, ASE only (seconds).
  python 02a_build_loaded_slabs.py --substrates NaTaO3
  python 02a_build_loaded_slabs.py --substrates NaTaO3 --cocatalysts Fe Cu2O
  python 02a_build_loaded_slabs.py --substrates NaTaO3 --update --cocatalysts RuO2
      (rebuild only these; their rows in manifest.csv are replaced)

Substrate: structure/<substrate>/slab/<slab>/final.traj (01b, status
"converged"; --allow-unconverged-slab also accepts "unconverged").

Cocatalyst layers (one layer, in the substrate's own in-plane cell)
-------------------------------------------------------------------
  Construction of the previous 02a; changes are marked [new].
  None   the bare substrate (reference).
  metals (Fe, Co, Ni, Cu, Ru, Rh, Pd, Ag, Os, Ir, Pt, Au) [Fe, Co, Ru, Os,
      Ir, Pt new]: fcc(100) monolayer, n_a x n_b unit cells (rounded to the
      substrate cell) strained to the substrate cell; strain recorded.
      fcc lattice constant: the ASE reference lattice constant for metals
      whose ASE reference state is fcc (as before); [new] for the others
      (Fe bcc, Co / Ru / Os hcp) a_fcc = (4 V)^(1/3), V = atomic volume of
      the ASE reference state (ase.build.bulk(symbol)). The rule and value
      are recorded (layer.a_fcc_source).
  grid oxides: cations on an n_a x n_b grid spread over the substrate cell
      (spacing from 2 x covalent radius), O on the bridge sites between
      neighbouring cations, each above the bridge midpoint so that both
      cation-O distances equal the covalent-radii sum.
        CoOx   Co:O:H = 4:6:1 (Co4HO6)
        MnOx   Mn:O   = 4:6   (Mn4O6)
        FeOOH  Fe:O:H = 1:2:1 [back in the set]
        NiO    Ni:O   = 1:1   [new]
        Cu2O   Cu:O   = 2:1   [new]
        Cr2O3  Cr:O   = 2:3   [new as a cocatalyst; same layer as the
                               lower part of M-on-Cr2O3]
      Bridge order (the first n_O are occupied): O/cation >= 1: every
      x-bridge (cation (i, j) - (i+1, j)), then the y-bridges with i + j
      even, then odd (as before). [new] O/cation < 1 (Cu2O): the x-bridges
      with i + j even first (a checkerboard), then those with i + j odd,
      then the y-bridges as above; the previous order put every O of Cu2O
      on one half of the cell.
      H (CoOx, FeOOH) starts 0.97 A straight above the x-bridge O of a
      cation, spread evenly over the cations; its final position is left to
      the relaxation.
  rutile trilayers (IrOx = IrO2, RuO2 [new]): the MP rutile bulk of 00c
      (P4_2/mnm); one stoichiometric O-M2O2-O trilayer of the (110) surface
      (ase.build.surface, atoms within half the metal-plane spacing of one
      metal plane), repeated n1 x n2 times, optionally rotated by 90
      degrees, strained to the substrate cell; the repeat / orientation
      with the smallest largest |strain| is used.
  Cr-modified metals (CrOx-on-M, Cr2O3-on-M, M-on-Cr2O3; M = Rh, Au, Ag):
      as before (Kotani et al., EES Catal. 1, 255 (2023), simplified):
      M fcc(100) monolayer + one Cr4 cluster (Cr4O6, or hydrated Cr4O8H4
      for CrOx); M-on-Cr2O3: Cr2O3 grid layer / M monolayer / Cr4O6
      cluster. layer.site_elements = [M] (03a builds sites on M only).
  The layer is lowered onto the slab until the closest layer-slab pair
  touches (covalent-radii sum, every pair, in-plane minimum image); each
  part of the Cr-modified layers is seated on what is below it. The cell
  is re-sized to the loaded slab thickness + the substrate's vacuum (15 A
  total, half per side) and the structure is centred along z. FixAtoms =
  the substrate's fixed (bottom two) planes; the layer is free.
  Layers whose largest |in-plane strain| exceeds 5 % are flagged
  (warning), and the calculation goes on (specification 3.3).

Output (structure/<substrate>/loaded_initial/)
----------------------------------------------
  <slab>_<cocatalyst>.traj / .cif (for viewing) / .json (sidecar),
  manifest.csv (layer formula, strain, cocatalyst type).
"""

import argparse
import os
import sys

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc100, surface
from ase.constraints import FixAtoms
from ase.data import atomic_numbers, covalent_radii, reference_states
from ase.io import read, write

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import substrates as cfg  # noqa: E402
from common import (COCATALYST_BULK_DIR, read_csv, read_json,  # noqa: E402
                    sidecar_path, step_dir, write_csv, write_json)

METALS = ["Fe", "Co", "Ni", "Cu", "Ru", "Rh", "Pd", "Ag", "Os", "Ir", "Pt",
          "Au"]
# cocatalyst -> (cation, O per cation, H per cation)
GRID_OXIDES = {
    "CoOx": ("Co", 6.0 / 4.0, 1.0 / 4.0),
    "MnOx": ("Mn", 6.0 / 4.0, 0.0),
    "FeOOH": ("Fe", 2.0, 1.0),
    "NiO": ("Ni", 1.0, 0.0),
    "Cu2O": ("Cu", 0.5, 0.0),
    "Cr2O3": ("Cr", 3.0 / 2.0, 0.0),
}
# Cr2O3 layer under the M monolayer of "M-on-Cr2O3"
CR2O3_GRID = GRID_OXIDES["Cr2O3"]
# rutile layers: cocatalyst -> (metal, bulk formula of 00c)
RUTILE = {"IrOx": ("Ir", "IrO2"), "RuO2": ("Ru", "RuO2")}
RUTILE_SPACEGROUP = 136   # P4_2/mnm
CR_METALS = ["Rh", "Au", "Ag"]
# name -> (kind, M, hydrated): "shell": M monolayer + Cr4 cluster
# (hydrated or not); "sandwich": Cr2O3 layer + M monolayer + Cr4O6 cluster
CR_COMPOSITES = {}
for _m in CR_METALS:
    CR_COMPOSITES[f"CrOx-on-{_m}"] = ("shell", _m, True)
    CR_COMPOSITES[f"Cr2O3-on-{_m}"] = ("shell", _m, False)
    CR_COMPOSITES[f"{_m}-on-Cr2O3"] = ("sandwich", _m, False)
COCATALYSTS = (["None"] + METALS + list(GRID_OXIDES) + list(RUTILE)
               + list(CR_COMPOSITES))
CR_O_CR_DEG = 120.0
TERMINAL_TILT_DEG = 35.0

OH_BOND_ANG = 0.97
CONFIRM_STRAIN_PCT = 5.0

MANIFEST_FIELDS = ["name", "substrate", "slab", "cocatalyst",
                   "cocatalyst_type", "n_atoms", "layer_formula",
                   "strain_a_pct", "strain_b_pct", "layer_strain_max_pct",
                   "contact_ratio_min"]


def cocatalyst_type(name):
    """metal / oxide / rutile / Cr-modified / none (specification 3.7)."""
    if name == "None":
        return "none"
    if name in METALS:
        return "metal"
    if name in GRID_OXIDES:
        return "oxide"
    if name in RUTILE:
        return "rutile"
    return "Cr-modified"


# --------------------------------------------------------------------------
# substrates
# --------------------------------------------------------------------------

def load_substrate(substrate, name, args):
    sdir = os.path.join(step_dir(substrate, "slab"), name)
    status_path = os.path.join(sdir, "status.json")
    status = read_json(status_path) if os.path.isfile(status_path) else {}
    ok = status.get("status") == "converged" or (
        args.allow_unconverged_slab and status.get("status") == "unconverged")
    if not ok:
        print(f"[skip] {name}: 01b status is "
              f"{status.get('status', 'missing')}")
        return None, status
    slab = read(os.path.join(sdir, "final.traj"))
    slab.calc = None
    if not slab.constraints:
        raise RuntimeError(f"{name}: final.traj has no FixAtoms")
    if list(slab.pbc) != [True, True, False]:
        raise RuntimeError(f"{name}: pbc must be (True, True, False)")
    cell = np.array(slab.cell)
    if np.abs(cell[2, :2]).max() > 1e-8 or np.abs(cell[:2, 2]).max() > 1e-8:
        raise RuntimeError(f"{name}: c axis must be perpendicular to a-b")
    return slab, status


# --------------------------------------------------------------------------
# layers
# --------------------------------------------------------------------------

def _to_target_cell(layer, target_cell_2d):
    old_cell_2d = layer.cell[:2, :2]
    positions = layer.get_positions()
    frac_ab = np.linalg.solve(old_cell_2d.T, positions[:, :2].T).T
    positions[:, :2] = frac_ab @ target_cell_2d
    layer.set_positions(positions)
    new_cell = np.eye(3)
    new_cell[:2, :2] = target_cell_2d
    new_cell[2, 2] = 20.0  # placeholder; replaced when merged with the slab
    layer.set_cell(new_cell)
    layer.pbc = [True, True, False]
    return layer


def fcc_lattice_constant(symbol):
    """(a, source): the ASE reference lattice constant if the ASE reference
    state is fcc (as the previous 02a), else (4 V)^(1/3) from the atomic
    volume V of the ASE reference state."""
    ref = reference_states[atomic_numbers[symbol]]
    if ref and ref.get("symmetry") == "fcc":
        a = float(bulk(symbol, "fcc", cubic=True).cell.lengths()[0])
        return a, "ASE reference fcc lattice constant"
    b = bulk(symbol)
    v = b.get_volume() / len(b)
    return float((4.0 * v) ** (1.0 / 3.0)), (
        f"(4 V)^(1/3), V = {v:.4f} A^3/atom of the ASE reference state "
        f"({ref.get('symmetry')})")


def build_metal_layer(symbol, target_cell_2d):
    a_cubic, source = fcc_lattice_constant(symbol)
    unit = fcc100(symbol, size=(1, 1, 1), a=a_cubic, vacuum=0.0)
    unit_a, unit_b = unit.cell.lengths()[:2]
    target_a, target_b = np.linalg.norm(target_cell_2d, axis=1)
    nx = max(1, round(target_a / unit_a))
    ny = max(1, round(target_b / unit_b))
    layer = fcc100(symbol, size=(nx, ny, 1), a=a_cubic, vacuum=0.0)
    strain = [100.0 * (target_a - nx * unit_a) / (nx * unit_a),
              100.0 * (target_b - ny * unit_b) / (ny * unit_b)]
    info = {"type": "fcc(100) monolayer", "a_fcc_ang": a_cubic,
            "a_fcc_source": source,
            "grid": [nx, ny], "strain_pct": [float(s) for s in strain]}
    return _to_target_cell(layer, target_cell_2d), info


def bridge_sites(nx, ny, o_ratio):
    """Bridge sites in occupation order: (frac a, frac b, cation index,
    axis 0 = x-bridge / 1 = y-bridge)."""
    x = [((i + 0.5) / nx, j / ny, i * ny + j, 0, (i + j) % 2)
         for i in range(nx) for j in range(ny)]
    if o_ratio < 1.0:
        x = [s for s in x if s[4] == 0] + [s for s in x if s[4] == 1]
    sites = [s[:4] for s in x]
    for parity in (0, 1):
        sites += [(i / nx, (j + 0.5) / ny, i * ny + j, 1)
                  for i in range(nx) for j in range(ny)
                  if (i + j) % 2 == parity]
    return sites


def build_grid_oxide_layer(name, target_cell_2d, spec=None):
    cation, o_ratio, h_ratio = spec or GRID_OXIDES[name]
    r_cation = covalent_radii[atomic_numbers[cation]]
    r_o = covalent_radii[atomic_numbers["O"]]
    spacing = 2.0 * r_cation
    target_a, target_b = np.linalg.norm(target_cell_2d, axis=1)
    nx = max(1, round(target_a / spacing))
    ny = max(1, round(target_b / spacing))
    n_cat = nx * ny

    positions, symbols = [], []
    for i in range(nx):
        for j in range(ny):
            xy = (i / nx) * target_cell_2d[0] + (j / ny) * target_cell_2d[1]
            positions.append([xy[0], xy[1], 0.0])
            symbols.append(cation)

    n_o = round(n_cat * o_ratio)
    bond = r_cation + r_o
    if n_o > 2 * n_cat:
        raise ValueError(f"{name}: {n_o} O for {2 * n_cat} bridge sites")
    first_o_of_cation = {}
    half = {0: target_a / nx / 2.0, 1: target_b / ny / 2.0}
    for fa, fb, idx, axis in bridge_sites(nx, ny, o_ratio)[:n_o]:
        xy = fa * target_cell_2d[0] + fb * target_cell_2d[1]
        dz = np.sqrt(max(bond ** 2 - half[axis] ** 2, 0.1))
        if axis == 0:
            first_o_of_cation.setdefault(idx, len(positions))
        positions.append([xy[0], xy[1], dz])
        symbols.append("O")

    n_h = round(n_cat * h_ratio)
    h_cations = (np.linspace(0, n_cat, n_h, endpoint=False).astype(int)
                 if n_h else [])
    for idx in h_cations:
        if idx not in first_o_of_cation:
            raise ValueError(f"{name}: cation {idx} has no x-bridge O for "
                             f"its H")
        o_pos = np.array(positions[first_o_of_cation[idx]])
        positions.append(list(o_pos + [0.0, 0.0, OH_BOND_ANG]))
        symbols.append("H")

    cell3 = np.eye(3)
    cell3[:2, :2] = target_cell_2d
    cell3[2, 2] = 20.0
    layer = Atoms(symbols=symbols, positions=positions, cell=cell3,
                  pbc=[True, True, False])
    info = {"type": "grid oxide, O on cation-cation bridges",
            "bridge_order": ("x-bridges i+j even, then odd, then y-bridges"
                             if o_ratio < 1.0 else
                             "x-bridges, then y-bridges i+j even, then odd"),
            "grid": [nx, ny],
            "n_cation": n_cat, "n_O": n_o, "n_H": n_h,
            "O_per_cation": n_o / n_cat}
    return layer, info


def build_rutile110_layer(metal, target_cell_2d, cif_path, meta_path):
    """One stoichiometric O-M2O2-O trilayer of the rutile (110) surface,
    repeated n1 x n2 times (optionally rotated by 90 degrees) and strained
    to the substrate cell; the combination with the smallest largest
    |strain| is used."""
    if not os.path.isfile(cif_path):
        raise FileNotFoundError(f"{cif_path} not found: run "
                                f"00c_fetch_cocatalyst_bulk.py first")
    meta = read_json(meta_path) if os.path.isfile(meta_path) else {}
    if meta.get("spacegroup_number") != RUTILE_SPACEGROUP:
        raise ValueError(f"{cif_path}: space group "
                         f"{meta.get('spacegroup_number')} is not rutile "
                         f"(P4_2/mnm, {RUTILE_SPACEGROUP})")
    rutile = read(cif_path)
    slab = surface(rutile, (1, 1, 0), 3, vacuum=None)
    z = slab.positions[:, 2]
    sym = np.array(slab.get_chemical_symbols())
    planes = np.unique(np.round(z[sym == metal], 2))
    if len(planes) < 3:
        raise ValueError(f"expected 3 {metal} planes, got {planes}")
    z_mid = planes[len(planes) // 2]
    d = float(np.min(np.diff(planes)))
    keep = np.abs(z - z_mid) < d / 2.0
    tri = slab[keep]
    n_m = int((sym[keep] == metal).sum())
    n_o = int((sym[keep] == "O").sum())
    if n_m == 0 or n_o != 2 * n_m:
        raise ValueError(f"trilayer is {metal}{n_m}O{n_o}, not {metal}O2")
    v1, v2 = np.array(slab.cell)[0, :2], np.array(slab.cell)[1, :2]
    if abs(v1 @ v2) > 1e-6 * np.linalg.norm(v1) * np.linalg.norm(v2):
        raise ValueError("rutile (110) surface cell is not rectangular")
    l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    frac = np.linalg.solve(np.array([v1, v2]).T, tri.positions[:, :2].T).T
    frac %= 1.0
    target_a, target_b = np.linalg.norm(target_cell_2d, axis=1)

    best = None
    for rotated in (False, True):
        la, lb = (l2, l1) if rotated else (l1, l2)
        for n1 in range(1, 9):
            for n2 in range(1, 9):
                strain = (target_a / (n1 * la) - 1.0,
                          target_b / (n2 * lb) - 1.0)
                key = max(abs(strain[0]), abs(strain[1]))
                if best is None or key < best[0] - 1e-12:
                    best = (key, rotated, n1, n2, strain)
    _, rotated, n1, n2, strain = best

    positions, symbols = [], []
    zt = tri.positions[:, 2] - tri.positions[:, 2].min()
    for i in range(n1):
        for j in range(n2):
            for f, zz, e in zip(frac, zt, tri.get_chemical_symbols()):
                # rotated: a 90 degree rotation (not a mirror) of the layer
                fa, fb = (f[1], 1.0 - f[0]) if rotated else (f[0], f[1])
                xy = ((fa + i) / n1) * target_cell_2d[0] + \
                     ((fb + j) / n2) * target_cell_2d[1]
                positions.append([xy[0], xy[1], zz])
                symbols.append(e)
    cell3 = np.eye(3)
    cell3[:2, :2] = target_cell_2d
    cell3[2, 2] = 20.0
    layer = Atoms(symbols=symbols, positions=positions, cell=cell3,
                  pbc=[True, True, False])
    info = {"type": f"rutile (110) O-{metal}2O2-O trilayer",
            "material_id": meta.get("material_id"),
            "spacegroup": meta.get("spacegroup_symbol"),
            "surface_cell_ang": [l1, l2], "rotated_90deg": rotated,
            "repeats": [n1, n2], f"n_{metal}": n1 * n2 * n_m,
            "n_O": n1 * n2 * n_o,
            "strain_pct": [100.0 * strain[0], 100.0 * strain[1]]}
    return layer, info


def build_cr4_cluster(hydrated):
    """Adamantane-like Cr4O6 cage (one Cr on top, three below), or the
    hydrated Cr4O8H4; centred at x = y = 0, lowest atom at z = 0."""
    bond = covalent_radii[atomic_numbers["Cr"]] + \
        covalent_radii[atomic_numbers["O"]]
    # Cr at s(+-1, +-1, +-1) (even parity), O at t(+-1,0,0)...; with the
    # Cr-O-Cr angle a: (t - s)^2 = 2 s^2 (1 + cos a) / (1 - cos a)
    c = np.cos(CR_O_CR_DEG * np.pi / 180.0)
    k = np.sqrt(2.0 * (1.0 + c) / (1.0 - c))
    s = bond / np.sqrt(k ** 2 + 2.0)
    t = s * (1.0 + k)
    cr = s * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    o = t * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                      [0, 0, 1], [0, 0, -1]], dtype=float)
    cl = Atoms("Cr4O6", positions=np.vstack([cr, o]))
    cl.rotate((1, 1, 1), (0, 0, 1))          # Cr0 on top
    pos = cl.positions
    top = int(np.argmax(pos[:4, 2]))
    if hydrated:
        sym = cl.get_chemical_symbols()
        extra = []
        # two terminal OH on the top Cr, tilted +-TERMINAL_TILT_DEG from
        # +z in the x-z plane, H straight above each O (kept inside the
        # cluster's footprint)
        tilt = TERMINAL_TILT_DEG * np.pi / 180.0
        for sign in (1.0, -1.0):
            o_t = pos[top] + bond * np.array([sign * np.sin(tilt), 0.0,
                                              np.cos(tilt)])
            extra += [("O", o_t), ("H", o_t + [0.0, 0.0, OH_BOND_ANG])]
        # H on two of the three O bridging the top Cr, outwards
        upper = [j for j in range(4, 10)
                 if np.linalg.norm(pos[j] - pos[top]) < bond + 1e-6]
        centre = pos[:4].mean(axis=0)
        for j in sorted(upper)[:2]:
            r = pos[j] - centre
            r = r / np.linalg.norm(r)
            extra.append(("H", pos[j] + OH_BOND_ANG * r))
        cl = Atoms(sym + [e for e, _ in extra],
                   positions=np.vstack([pos] + [p for _, p in extra]))
    cl.translate(-np.array([*cl.positions[:4, :2].mean(axis=0),
                            cl.positions[:, 2].min()]))
    return cl, {"type": ("hydrated Cr4 cluster (Cr4O8H4 = 2 Cr2O3.H2O)"
                         if hydrated else "Cr4O6 cluster (2 Cr2O3)"),
                "Cr_O_ang": float(bond), "Cr_O_Cr_deg": CR_O_CR_DEG}


def at_cell_centre(part, cell2d, z0=0.0):
    part = part.copy()
    part.translate([*(0.5 * (cell2d[0] + cell2d[1])), z0])
    return part


def build_cr_composite(name, slab, cell2d):
    """(layer seated on the slab, info, closest contact ratio). Each part
    is seated on everything below it."""
    kind, metal, hydrated = CR_COMPOSITES[name]
    m_layer, mi = build_metal_layer(metal, cell2d)
    cluster, ci = build_cr4_cluster(hydrated)
    if kind == "shell":
        keys = ["lower", "upper"]
        parts, infos = [m_layer, cluster], [mi, ci]
    else:
        oxide, oi = build_grid_oxide_layer("Cr2O3", cell2d, spec=CR2O3_GRID)
        keys = ["lower", "middle", "upper"]
        parts, infos = [oxide, m_layer, cluster], [oi, mi, ci]
    parts[-1] = at_cell_centre(parts[-1], cell2d)
    below = slab.copy()
    below.set_constraint()
    layer, contacts, info = None, [], {}
    for key, part, part_info in zip(keys, parts, infos):
        part.set_cell(below.cell)
        part.pbc = below.pbc
        part, c = seat_layer_z(below, part)
        contacts.append(c)
        below += part
        if layer is None:
            layer = part.copy()
        else:
            layer += part
        info[key] = part_info
        info[f"n_{key}"] = len(part)
    info = {"type": ("M monolayer + Cr4 cluster" if kind == "shell"
                     else "Cr2O3 layer + M monolayer + Cr4O6 cluster"),
            "metal": metal, "site_elements": [metal], **info,
            "strain_pct": mi.get("strain_pct")}
    return layer, info, min(contacts)


# --------------------------------------------------------------------------
# placement
# --------------------------------------------------------------------------

def seat_layer_z(slab, layer, gap_ang=0.0):
    layer = layer.copy()
    slab_pos = slab.get_positions()
    slab_num = slab.get_atomic_numbers()
    lay_num = layer.get_atomic_numbers()
    cell2d = slab.cell[:2, :2]

    def inplane_mic(dxy):
        frac = np.linalg.solve(cell2d.T, dxy)
        frac -= np.round(frac)
        return frac @ cell2d

    lay_pos = layer.get_positions()
    lay_pos[:, 2] += slab_pos[:, 2].max() - lay_pos[:, 2].min() + 2.0
    best = -np.inf
    for i in range(len(layer)):
        for j in range(len(slab)):
            dxy = np.linalg.norm(inplane_mic(lay_pos[i, :2] - slab_pos[j, :2]))
            target = covalent_radii[lay_num[i]] + covalent_radii[slab_num[j]] \
                + gap_ang
            if dxy >= target:
                continue
            delta = slab_pos[j, 2] + np.sqrt(target ** 2 - dxy ** 2) \
                - lay_pos[i, 2]
            best = max(best, delta)
    if best > -np.inf:
        lay_pos[:, 2] += best
    layer.set_positions(lay_pos)

    min_ratio = np.inf
    for i in range(len(layer)):
        for j in range(len(slab)):
            dxy = inplane_mic(layer.positions[i, :2] - slab_pos[j, :2])
            dz = layer.positions[i, 2] - slab_pos[j, 2]
            d = np.sqrt(dxy @ dxy + dz ** 2)
            min_ratio = min(min_ratio, d / (covalent_radii[lay_num[i]]
                                            + covalent_radii[slab_num[j]]))
    return layer, float(min_ratio)


def merge(slab, layer, vacuum):
    loaded = slab.copy()
    loaded.set_constraint()
    loaded += layer
    z = loaded.positions[:, 2]
    cell = np.array(slab.cell)
    cell[2] = [0.0, 0.0, (z.max() - z.min()) + vacuum]
    loaded.set_cell(cell, scale_atoms=False)
    loaded.pbc = [True, True, False]
    loaded.center(axis=2)
    fixed = slab.constraints[0].get_indices().tolist()
    loaded.set_constraint(FixAtoms(indices=fixed))
    return loaded, fixed


def build_layer(cocat, slab, cell2d):
    """(layer or None, info, closest contact ratio or None)."""
    if cocat == "None":
        return None, {"type": "bare substrate"}, None
    if cocat in METALS:
        layer, info = build_metal_layer(cocat, cell2d)
    elif cocat in RUTILE:
        metal, formula = RUTILE[cocat]
        layer, info = build_rutile110_layer(
            metal, cell2d,
            os.path.join(COCATALYST_BULK_DIR, f"{formula}_mp.cif"),
            os.path.join(COCATALYST_BULK_DIR, f"{formula}_mp.json"))
    elif cocat in CR_COMPOSITES:
        return build_cr_composite(cocat, slab, cell2d)
    else:
        layer, info = build_grid_oxide_layer(cocat, cell2d)
    layer, contact = seat_layer_z(slab, layer)
    return layer, info, contact


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def parse_args(argv):
    p = argparse.ArgumentParser(description="Build cocatalyst-loaded slabs")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true")
    target.add_argument("--substrates", nargs="+")
    p.add_argument("--allow-unconverged-slab", action="store_true")
    p.add_argument("--cocatalysts", nargs="+", default=COCATALYSTS,
                   choices=COCATALYSTS)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--update", action="store_true",
                   help="rebuild only the given --cocatalysts and replace "
                        "their rows in the existing manifest.csv (other "
                        "structures and rows are kept)")
    return p.parse_args(argv)


def build_substrate(substrate, args):
    conf = cfg.get(substrate)
    out_dir = step_dir(substrate, "loaded_initial")
    manifest_path = os.path.join(out_dir, "manifest.csv")
    if os.path.exists(manifest_path) and not (args.overwrite or args.update):
        print(f"[skip] {substrate}: {manifest_path} exists; pass "
              f"--overwrite to regenerate (or --update to rebuild only "
              f"some)")
        return
    smanifest = os.path.join(step_dir(substrate, "slab_initial"),
                             "manifest.csv")
    if not os.path.isfile(smanifest):
        print(f"[skip] {substrate}: {smanifest} not found (run 01a, 01b)")
        return
    os.makedirs(out_dir, exist_ok=True)
    vacuum = float(conf["slab"]["vacuum_total_ang"])
    rows = []
    for slab_name in [r["name"] for r in read_csv(smanifest)]:
        slab, slab_status = load_substrate(substrate, slab_name, args)
        if slab is None:
            continue
        cell2d = np.array(slab.cell)[:2, :2]
        print(f"\n{slab_name}: {slab.get_chemical_formula()} "
              f"({len(slab)} atoms), in-plane "
              f"{np.round(np.linalg.norm(cell2d, axis=1), 3).tolist()} A, "
              f"01b status {slab_status.get('status')}")
        for cocat in args.cocatalysts:
            layer, info, contact = build_layer(cocat, slab, cell2d)
            loaded, fixed = merge(slab, layer if layer is not None
                                  else Atoms(cell=slab.cell), vacuum)
            name = f"{slab_name}_{cocat}"
            write(os.path.join(out_dir, f"{name}.traj"), loaded)
            write(os.path.join(out_dir, f"{name}.cif"), loaded)
            n_slab = len(slab)
            z = loaded.positions[:, 2]
            strain = info.get("strain_pct")
            smax = max(abs(s) for s in strain) if strain else None
            warnings = []
            if smax is not None and smax > CONFIRM_STRAIN_PCT:
                warnings.append(f"in-plane strain {smax:.2f}% above "
                                f"{CONFIRM_STRAIN_PCT}%")
            write_json(sidecar_path(out_dir, name), {
                "name": name, "substrate": substrate, "slab": slab_name,
                "cocatalyst": cocat, "cocatalyst_type": cocatalyst_type(cocat),
                "slab_status_01b": slab_status.get("status"),
                "n_slab": n_slab, "n_layer": len(loaded) - n_slab,
                "layer_indices": list(range(n_slab, len(loaded))),
                "fixed_indices": fixed,
                "symbols": loaded.get_chemical_symbols(),
                "layer": info, "contact_ratio_min": contact,
                "layer_strain_max_pct": smax, "warnings": warnings,
                "vacuum_total_ang": vacuum,
                "cell_lengths_ang": [float(x) for x in loaded.cell.lengths()],
                "vacuum_below_above_ang": [float(z.min()),
                                           float(loaded.cell[2, 2] - z.max())],
            })
            note = (f"strain a={strain[0]:+.2f}% b={strain[1]:+.2f}%"
                    if strain else
                    f"{info.get('n_cation', '')} cation(s)" if layer
                    else "")
            print(f"  {name}: +{len(loaded) - n_slab} atoms "
                  f"({(loaded[n_slab:].get_chemical_formula() or '-')}) "
                  f"{note}"
                  + (f", closest contact {contact:.3f} x r_cov sum"
                     if contact else ""))
            for w in warnings:
                print(f"    [WARNING] {w}")
            rows.append({"name": name, "substrate": substrate,
                         "slab": slab_name, "cocatalyst": cocat,
                         "cocatalyst_type": cocatalyst_type(cocat),
                         "n_atoms": len(loaded),
                         "layer_formula":
                             loaded[n_slab:].get_chemical_formula(),
                         "strain_a_pct": strain[0] if strain else "",
                         "strain_b_pct": strain[1] if strain else "",
                         "layer_strain_max_pct": smax if smax is not None
                         else "",
                         "contact_ratio_min": contact if contact else ""})
    n_built = len(rows)
    if args.update and os.path.exists(manifest_path):
        new = {r["name"]: r for r in rows}
        old = read_csv(manifest_path)
        rows = [new.pop(r["name"], r) for r in old] + list(new.values())
    write_csv(manifest_path, rows, MANIFEST_FIELDS)
    print(f"\n{substrate}: wrote {n_built} structures and {manifest_path} "
          f"({len(rows)} rows)")


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    for substrate in (cfg.ready_in_order() if args.all else args.substrates):
        build_substrate(substrate, args)


if __name__ == "__main__":
    main()
