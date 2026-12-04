# -*- coding: utf-8 -*-
"""
03a_build_adsorption_structures.py -- place each adsorbate on every
symmetry-distinct top / bridge / hollow site of the surfaces. No energy
calculation (ASE, numpy, scipy only). Site rules, grouping and placement
of the previous 03a; new layout. Which sites are written follows config
SITE_MODE (decided 2026-11-30: "most_exposed", the previous narrowing,
because every site would not fit the deadline; specification 3.6).

  python 03a_build_adsorption_structures.py --substrates NaTaO3
  python 03a_build_adsorption_structures.py --substrates NaTaO3 --surfaces NaTaO3_f001_Ag
  python 03a_build_adsorption_structures.py --substrates NaTaO3 --all-sites

Input: structure/<substrate>/loaded_md/<name>/final.traj (02c) when its
status is converged and adopted, else structure/<substrate>/loaded/<name>/
final.traj (02b; status "converged" only unless --allow-unconverged), and
the 02a sidecar (atom order, FixAtoms). The bare substrate (cocatalyst
"None") is treated like any other surface.

Sites
-----
  Same rules as pymatgen's AdsorbateSiteFinder (pymatgen 2024.11.13,
  pymatgen/analysis/adsorption.py; Montoya and Persson, npj Comput. Mater.
  3, 14 (2017)), re-implemented with ASE/scipy (previous 03a):
  surface atoms: free atoms within HEIGHT_ANG (0.9 A) of the topmost atom.
  metal sites (not in pymatgen): if the surface atoms contain no metal
    (only O and H), a second set of sites is built the same way from the
    metal atoms within HEIGHT_ANG of the topmost free metal atom (labels
    metal_top001, ..., site_set "metal").
  Cr-modified metals (02a layer.site_elements = [M]): only the metal set,
    built from the M atoms.
  top: every surface atom. bridge: every edge of the periodic 2D Delaunay
    triangulation (x-y projection), at the edge midpoint. hollow: every
    Delaunay triangle with all angles below 90 degrees, at its centroid.
  symmetry: in-plane operations mapping the whole structure onto itself
    within --symprec (0.1 A); equivalent sites are merged (multiplicity
    recorded).
  Bridges and hollows whose site atoms are not neighbours (longest
  distance / sum of covalent radii above LONG_RATIO, 1.6) are dropped;
  those up to NN_RATIO (1.3) are "nn", up to 1.6 "long".

One site per chemical kind (default) or every site
-------------------------------------------------
  SITE_MODE "most_exposed" (default, the previous 03a; --most-exposed-only
  forces it): the sites are grouped by (site set, site type, elements of
  the site atoms) and only the most exposed site of each group is written
  (metal sites: the smallest lift a probe atom needs to be SEAT_DIST_ANG
  from every surface atom, then the highest mean height; other sites: the
  highest mean height of the site atoms).
  SITE_MODE "all" or --all-sites: every symmetry-distinct site is written.
  The site labels come from the full site list in both modes, so a site
  computed in one mode keeps its label (and its 03b result) in the other.

Placement (previous 03a)
------------------------
  Anchor atom at the site's x-y point and at the lowest height at which
  every site atom is at least d_t from the anchor,
      z = max_k [ z_k + sqrt(d_t^2 - r_k^2) ],
  d_t = SEAT_DIST_ANG (1.8 A) if max r_k < 1.8 A,
        (max r_k + D_ADS_HIGH) / 2 if 1.8 A <= max r_k < D_ADS_HIGH,
        max r_k + 0.1 A otherwise (leash window unreachable).
  Metal sites: lifted in 0.05 A steps until no adsorbate atom is closer
  than SEAT_DIST_ANG to a surface atom (raised_for_clash_ang).
  Leash: one (site atom, anchor) pair per site atom, window 1.0-2.0 A, plus
  the intramolecular windows; k 20 eV/A^2 (module/adsorbates.py).
  leash_reachable = False when the window cannot be met at the start.

Output (structure/<substrate>/ads_initial/)
-------------------------------------------
  <surface>/sites.json, <surface>/<adsorbate>/<site>.traj / .cif / .json,
  manifest.csv (every candidate, rebuilt each run). A surface whose folder
  exists is skipped unless --overwrite; --changed-only rebuilds the
  surfaces whose source (02b / 02c path or contents) changed; --add-sites
  adds the missing sites of --adsorbates to an existing folder.
"""

import argparse
import itertools
import os
import shutil
import sys

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.data import atomic_numbers, covalent_radii
from ase.geometry import find_mic
from ase.io import read, write
from scipy.spatial import Delaunay

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "module"))
sys.path.insert(0, os.path.join(ROOT, "config"))
import substrates as cfg  # noqa: E402
from adsorbates import (ADS_LEASH_K_EV_ANG2, ADSORBATE_ORDER,  # noqa: E402
                        D_ADS_HIGH, D_ADS_LOW, adsorption_leash_pairs,
                        build_adsorbate)
from common import (STRUCTURE_DIR, is_oxide_surface, read_csv,  # noqa: E402
                    read_json, sidecar_path, step_dir, write_csv,
                    write_json)
from relax import fingerprint  # noqa: E402

HEIGHT_ANG = 0.9
SEAT_DIST_ANG = 1.8
RAISE_STEP_ANG = 0.05
MAX_RAISE_ANG = 5.0
DEFAULT_SYMPREC = 0.1
SITE_TYPES = ("top", "bridge", "hollow")
NON_METALS = {"O", "H"}
NN_RATIO = 1.3
LONG_RATIO = 1.6

MANIFEST_FIELDS = [
    "name", "substrate", "surface", "slab", "cocatalyst", "adsorbate",
    "site", "site_type", "site_set", "site_atoms", "multiplicity",
    "leash_reachable", "max_site_r_ang", "min_ads_surface_dist_ang",
    "vacuum_above_ang",
]


# --------------------------------------------------------------------------
# geometry helpers (previous 03a)
# --------------------------------------------------------------------------

def surface_atoms(atoms, free):
    z = atoms.positions[:, 2]
    return [int(i) for i in np.where(free & (z >= z.max() - HEIGHT_ANG))[0]]


def site_shape(site, symbols):
    """'nn' if every pair of site atoms is within NN_RATIO x the sum of
    their covalent radii, 'long' if the longest pair is within LONG_RATIO
    x, 'drop' beyond."""
    worst = 0.0
    for a, b in itertools.combinations(range(len(site["atoms"])), 2):
        d = float(np.linalg.norm(site["pos"][a] - site["pos"][b]))
        r = covalent_radii[atomic_numbers[symbols[site["atoms"][a]]]] + \
            covalent_radii[atomic_numbers[symbols[site["atoms"][b]]]]
        worst = max(worst, d / r)
    if worst <= NN_RATIO:
        return "nn"
    return "long" if worst <= LONG_RATIO else "drop"


def is_metal(symbol):
    return symbol not in NON_METALS


def metal_surface_atoms(atoms, free, elements=None):
    """Free metal atoms (only `elements` if given) within HEIGHT_ANG of
    the topmost of them."""
    metal = free & np.array([(s in elements) if elements else is_metal(s)
                             for s in atoms.get_chemical_symbols()])
    if not metal.any():
        return []
    z = atoms.positions[:, 2]
    z_top = z[metal].max()
    return [int(i) for i in np.where(metal & (z >= z_top - HEIGHT_ANG))[0]]


def acute(tri_xy):
    """True if every angle of the triangle is below 90 degrees (pymatgen:
    a corner whose normalised edge vectors have a dot product < 1e-5 makes
    the triangle obtuse or right)."""
    for c in range(3):
        v = [tri_xy[o] - tri_xy[c] for o in range(3) if o != c]
        v = [x / np.linalg.norm(x) for x in v]
        if np.dot(*v) < 1e-5:
            return False
    return True


def enumerate_sites(atoms, surf):
    """All top / bridge / hollow sites. Each site: type, atoms (indices),
    pos (unwrapped Cartesian positions of the site atoms), xy."""
    cell2d = np.array(atoms.cell)[:2, :2]
    base = atoms.positions[surf]
    # A fixed 1e-5 A offset per atom (the same for all its periodic images)
    # used only for the triangulation: it makes the periodic Delaunay
    # triangulation unique when points are exactly co-circular (e.g. a
    # perfect square net), so that all images choose the same diagonal.
    jitter = np.random.default_rng(0).uniform(-1e-5, 1e-5, (len(surf), 2))
    pts, ids, imgs = [], [], []
    for a, b in itertools.product((-1, 0, 1), repeat=2):
        pts.append(base[:, :2] + jitter + a * cell2d[0] + b * cell2d[1])
        ids.extend(surf)
        imgs.extend([(a, b)] * len(surf))
    pts = np.vstack(pts)
    ids = np.array(ids)
    imgs = np.array(imgs)
    shifts = np.zeros((len(pts), 3))
    shifts[:, :2] = imgs @ cell2d
    tri = Delaunay(pts)

    def cart(k):
        return atoms.positions[ids[k]] + shifts[k]

    sites = [{"type": "top", "atoms": [i], "pos": [atoms.positions[i]],
              "xy": atoms.positions[i, :2].copy()} for i in surf]
    seen_edges = set()
    n_triangles = 0
    for simplex in tri.simplices:
        centroid = np.mean([cart(k)[:2] for k in simplex], axis=0)
        frac = np.linalg.solve(cell2d.T, centroid)
        if np.any(np.floor(frac + 1e-7) != 0):
            continue                      # keep the home-cell image only
        n_triangles += 1
        if acute(np.array([cart(k)[:2] for k in simplex])):
            sites.append({"type": "hollow",
                          "atoms": [int(ids[k]) for k in simplex],
                          "pos": [cart(k) for k in simplex], "xy": centroid})
        for k1, k2 in itertools.combinations(simplex, 2):
            # periodic edge identity: the two atoms and their relative
            # lattice translation (exact integers)
            if ids[k1] > ids[k2]:
                k1, k2 = k2, k1
            rel = tuple(int(v) for v in imgs[k2] - imgs[k1])
            if ids[k1] == ids[k2]:
                rel = max(rel, tuple(-v for v in rel))
            key = (int(ids[k1]), int(ids[k2]), rel)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            sites.append({"type": "bridge",
                          "atoms": [int(ids[k1]), int(ids[k2])],
                          "pos": [cart(k1), cart(k2)],
                          "xy": (cart(k1)[:2] + cart(k2)[:2]) / 2.0})
    return sites, n_triangles


def inplane_symmetry_ops(atoms, symprec):
    """(R, t) in fractional x-y coordinates, f' = R f + t, z unchanged,
    mapping every atom onto an atom of the same element within symprec."""
    cell2d = np.array(atoms.cell)[:2, :2]
    metric = cell2d @ cell2d.T
    frac = np.linalg.solve(cell2d.T, atoms.positions[:, :2].T).T
    z = atoms.positions[:, 2]
    num = atoms.numbers
    elems, counts = np.unique(num, return_counts=True)
    ref_elem = elems[np.argmin(counts)]
    ref = np.where(num == ref_elem)[0]
    tol_metric = 2.0 * symprec * np.sqrt(metric.diagonal().max())
    ops = []
    for entries in itertools.product((-1, 0, 1), repeat=4):
        R = np.array(entries, dtype=float).reshape(2, 2)
        if abs(abs(np.linalg.det(R)) - 1.0) > 1e-9:
            continue
        if np.abs(R.T @ metric @ R - metric).max() > tol_metric:
            continue
        for j in ref:
            t = frac[j] - R @ frac[ref[0]]
            mapped = frac @ R.T + t
            ok = True
            for e in elems:
                sel = np.where(num == e)[0]
                d = mapped[sel][:, None, :] - frac[sel][None, :, :]
                d -= np.round(d)
                dxy = np.linalg.norm(d @ cell2d, axis=2)
                dz = np.abs(z[sel][:, None] - z[sel][None, :])
                if not np.all(np.any((dxy < symprec) & (dz < symprec),
                                     axis=1)):
                    ok = False
                    break
            if ok:
                ops.append((R, t))
    return ops


def site_classes(sites, ops, cell2d, symprec):
    """Representative index for every site (union of symmetry images)."""
    rep = list(range(len(sites)))

    def find(i):
        while rep[i] != i:
            rep[i] = rep[rep[i]]
            i = rep[i]
        return i

    fr = np.array([np.linalg.solve(cell2d.T, s["xy"]) for s in sites])
    zz = np.array([np.mean([p[2] for p in s["pos"]]) for s in sites])
    types = np.array([f"{s['set']}:{s['type']}" for s in sites])
    for R, t in ops:
        mapped = fr @ R.T + t
        for i in range(len(sites)):
            same = np.where(types == types[i])[0]
            d = mapped[i] - fr[same]
            d -= np.round(d)
            dxy = np.linalg.norm(d @ cell2d, axis=1)
            hit = same[(dxy < symprec) & (np.abs(zz[same] - zz[i]) < symprec)]
            for j in hit:
                a, b = find(i), find(int(j))
                if a != b:
                    rep[max(a, b)] = min(a, b)
    return [find(i) for i in range(len(sites))]


# --------------------------------------------------------------------------
# placement (previous 03a)
# --------------------------------------------------------------------------

def anchor_height(site):
    """(z of the anchor by the site rule, lateral r of the site atoms,
    d_t); see Placement."""
    xy = np.asarray(site["xy"])
    r = [float(np.linalg.norm(p[:2] - xy)) for p in site["pos"]]
    r_max = max(r)
    if r_max < SEAT_DIST_ANG:
        d_t = SEAT_DIST_ANG
    elif r_max < D_ADS_HIGH:
        d_t = (r_max + D_ADS_HIGH) / 2.0
    else:
        d_t = r_max + 0.1
    z = max(p[2] + np.sqrt(d_t ** 2 - rk ** 2)
            for p, rk in zip(site["pos"], r))
    return z, r, d_t


def min_dist(surface, frag):
    pos = np.vstack([surface.positions, frag.positions])
    n = len(surface)
    _, d = find_mic((pos[n:, None, :] - pos[None, :n, :]).reshape(-1, 3),
                    surface.cell, surface.pbc)
    return float(d.min())


def probe_lift(surface, site):
    """Lift (A) a single atom at the anchor point needs to be at least
    SEAT_DIST_ANG from every surface atom (same steps as place())."""
    z, _, _ = anchor_height(site)
    probe = Atoms("X", positions=[[site["xy"][0], site["xy"][1], z]])
    lift = 0.0
    while min_dist(surface, probe) < SEAT_DIST_ANG and lift < MAX_RAISE_ANG:
        probe.translate([0.0, 0.0, RAISE_STEP_ANG])
        lift += RAISE_STEP_ANG
    return lift


def most_exposed_per_group(surface, sites, reps, symbols):
    """{group key: chosen site index} and {group key: member indices}
    for the representative sites `reps`."""
    groups = {}
    for i in reps:
        s = sites[i]
        key = (s["set"], s["type"] + ("-long" if s["shape"] == "long"
                                      else ""),
               "-".join(sorted(symbols[k] for k in s["atoms"])))
        groups.setdefault(key, []).append(i)

    def exposure(i):
        s = sites[i]
        lift = probe_lift(surface, s) if s["set"] == "metal" else 0.0
        return (round(lift, 6), -float(np.mean([p[2] for p in s["pos"]])))

    return {k: min(v, key=exposure) for k, v in groups.items()}, groups


def place(surface, site, ads_name, fixed):
    """Returns (combined, anchor index, lateral r of the site atoms, min
    adsorbate-surface distance, d_t, raise above the site rule (A))."""
    frag, anchor_local, magmoms = build_adsorbate(ads_name)
    xy = np.asarray(site["xy"])
    z, r, d_t = anchor_height(site)
    frag.translate(np.array([xy[0], xy[1], z])
                   - frag.positions[anchor_local])
    raised = 0.0
    if site["set"] == "metal":
        # metal sites can lie below O / H: lift the adsorbate until every
        # adsorbate atom is at least SEAT_DIST_ANG from every surface atom
        while min_dist(surface, frag) < SEAT_DIST_ANG \
                and raised < MAX_RAISE_ANG:
            frag.translate([0.0, 0.0, RAISE_STEP_ANG])
            raised += RAISE_STEP_ANG
    combined = surface.copy()
    combined.set_constraint()
    n_surface = len(surface)
    combined += frag
    combined.set_cell(surface.cell)
    combined.pbc = surface.pbc
    combined.set_constraint(FixAtoms(indices=sorted(fixed)))
    base_m = np.zeros(n_surface)
    combined.set_initial_magnetic_moments(np.concatenate([base_m, magmoms]))
    anchor = n_surface + anchor_local
    dmin = min(float(combined.get_distances(i, list(range(n_surface)),
                                            mic=True).min())
               for i in range(n_surface, len(combined)))
    return combined, anchor, r, dmin, d_t, raised


# --------------------------------------------------------------------------
# surfaces
# --------------------------------------------------------------------------

def surface_dir(substrate, name):
    """02c loaded_md/<name> if its status is converged and adopted, else
    02b loaded/<name>."""
    md = os.path.join(step_dir(substrate, "loaded_md"), name)
    st = os.path.join(md, "status.json")
    if os.path.isfile(st):
        s = read_json(st)
        if s.get("status") == "converged" and s.get("adopt", True):
            return md
    return os.path.join(step_dir(substrate, "loaded"), name)


def rel_source(path):
    return os.path.relpath(path, STRUCTURE_DIR).replace(os.sep, "/")


def built_source(out):
    """(surface_source, surface_fingerprint, sidecar path) recorded by an
    earlier 03a run in <out>, or (None, None, None)."""
    for ads in ADSORBATE_ORDER:
        adir = os.path.join(out, ads)
        if os.path.isdir(adir):
            for fn in sorted(os.listdir(adir)):
                if fn.endswith(".json"):
                    p = os.path.join(adir, fn)
                    s = read_json(p)
                    return s.get("surface_source"), \
                        s.get("surface_fingerprint"), p
    return None, None, None


def source_changed(out, src_path, src_rel):
    """True if <out> was built from another surface: another path, or the
    same path with other contents (position hash)."""
    old_rel, old_fp, sidecar = built_source(out)
    if old_rel != src_rel:
        return True
    if old_fp is not None:
        return old_fp != fingerprint(src_path)
    return os.path.getmtime(src_path) > os.path.getmtime(sidecar)


def check_layout(atoms, sidecar):
    if atoms.get_chemical_symbols() != sidecar["symbols"]:
        raise RuntimeError("atom order/symbols differ from the 02a sidecar")
    if list(atoms.pbc) != [True, True, False]:
        raise RuntimeError(f"pbc must be (True, True, False), got {atoms.pbc}")


def build_surface(substrate, name, args):
    out = os.path.join(step_dir(substrate, "ads_initial"), name)
    add = args.add_sites and os.path.isdir(out)
    src_dir = surface_dir(substrate, name)
    src = os.path.join(src_dir, "final.traj")
    source_rel = rel_source(src)
    if add:
        if source_changed(out, src, source_rel):
            print(f"[skip] {name}: --add-sites, but the surface is now "
                  f"{source_rel} (rebuild with --changed-only first)")
            return 0
    elif os.path.isdir(out):
        sj = os.path.join(out, "sites.json")
        old_mode = read_json(sj).get("site_mode", "all") \
            if os.path.isfile(sj) else None
        new_mode = "most_exposed" if args.most_exposed_only else "all"
        if args.changed_only and old_mode != new_mode:
            print(f"[mode] {name}: built with site mode {old_mode}, now "
                  f"{new_mode}; rebuilding")
        elif args.changed_only:
            if not source_changed(out, src, source_rel):
                return 0
            print(f"[changed] {name}: surface now {source_rel}")
        elif not args.overwrite:
            print(f"[skip] {name}: {out} exists (--overwrite to rebuild)")
            return 0
        shutil.rmtree(out)
    sidecar = read_json(sidecar_path(step_dir(substrate, "loaded_initial"),
                                     name))
    surface = read(src)
    check_layout(surface, sidecar)
    surface_fp = fingerprint(src)
    if is_oxide_surface(sidecar, surface.get_chemical_symbols()) and \
            src_dir != os.path.join(step_dir(substrate, "loaded_md"), name):
        print(f"  [WARNING] {name}: oxide surface without an adopted 02c "
              f"result; using {source_rel}")
    fixed = sorted(sidecar["fixed_indices"])
    free = np.ones(len(surface), dtype=bool)
    free[fixed] = False
    cell2d = np.array(surface.cell)[:2, :2]

    symbols = surface.get_chemical_symbols()
    surf = surface_atoms(surface, free)
    site_sets = [("surface", surf)]
    site_elements = (sidecar.get("layer") or {}).get("site_elements")
    if site_elements:
        # Cr-modified metals: sites on M only (02a layer.site_elements)
        site_sets = [("metal", metal_surface_atoms(surface, free,
                                                   set(site_elements)))]
    elif not any(is_metal(symbols[i]) for i in surf):
        metal = metal_surface_atoms(surface, free)
        if metal:
            site_sets.append(("metal", metal))
    sites, set_info, warnings = [], {}, []
    for set_name, atoms_set in site_sets:
        ss, n_tri = enumerate_sites(surface, atoms_set)
        for s in ss:
            s["set"] = set_name
        n_t = sum(s["type"] == "top" for s in ss)
        n_b = sum(s["type"] == "bridge" for s in ss)
        n_h = sum(s["type"] == "hollow" for s in ss)
        if n_t - n_b + n_tri != 0:   # Euler characteristic of a torus
            warnings.append(f"{set_name} sites: triangulation not closed: "
                            f"vertices {n_t} - edges {n_b} + triangles "
                            f"{n_tri} != 0")
        kept = []
        for s in ss:
            s["shape"] = site_shape(s, symbols)
            if s["shape"] != "drop":
                kept.append(s)
        set_info[set_name] = {"atoms": atoms_set, "n_triangles": n_tri,
                              "counts_all": {"top": n_t, "bridge": n_b,
                                             "hollow": n_h},
                              "n_dropped_long": len(ss) - len(kept)}
        sites.extend(kept)
    ops = inplane_symmetry_ops(surface, args.symprec)
    rep = site_classes(sites, ops, cell2d, args.symprec)
    mult = {i: rep.count(i) for i in set(rep)}

    labels = {}
    counters = {(n, t): 0 for n, _ in site_sets for t in SITE_TYPES}
    for i, s in enumerate(sites):
        if rep[i] == i:
            key = (s["set"], s["type"])
            counters[key] += 1
            prefix = "" if s["set"] == "surface" else f"{s['set']}_"
            labels[i] = f"{prefix}{s['type']}{counters[key]:03d}"
    for n, info in set_info.items():
        info["counts_unique"] = {t: counters[(n, t)] for t in SITE_TYPES}
        info["symbols"] = [symbols[i] for i in info["atoms"]]
    os.makedirs(out, exist_ok=add)
    if not add:
        write_json(os.path.join(out, "sites.json"), {
            "surface": name, "site_sets": set_info,
            "site_mode": ("most_exposed" if args.most_exposed_only
                          else "all"),
            "n_symmetry_ops": len(ops), "symprec_ang": args.symprec,
            "warnings": warnings,
            "sites": [{"type": s["type"], "set": s["set"],
                       "atoms": s["atoms"],
                       "xy": [float(v) for v in s["xy"]],
                       "representative": int(rep[i]),
                       "label": labels.get(rep[i])}
                      for i, s in enumerate(sites)]})
    print(f"\n=== {name}: {len(ops)} symmetry op(s)")
    for n, info in set_info.items():
        ca, cu = info["counts_all"], info["counts_unique"]
        print(f"  {n} sites: {len(info['atoms'])} atoms "
              f"({''.join(sorted(set(info['symbols'])))}); sites all/unique: "
              f"top {ca['top']}/{cu['top']}, bridge {ca['bridge']}/"
              f"{cu['bridge']}, hollow {ca['hollow']}/{cu['hollow']} "
              f"({info['n_triangles'] - ca['hollow']} obtuse/right "
              f"triangles without a hollow site; {info['n_dropped_long']} "
              f"dropped, site atoms not neighbours)")
    for w in warnings:
        print(f"  [WARNING] {w}")

    reps = [i for i in range(len(sites)) if rep[i] == i]
    group_of = {}
    if args.most_exposed_only and not add:
        chosen, groups = most_exposed_per_group(surface, sites, reps, symbols)
        for key, members in groups.items():
            for i in members:
                group_of[i] = ("/".join(key), len(members))
        keep = set(chosen.values())
        print(f"  {len(reps)} sites in {len(groups)} groups "
              f"(set/type/elements), the most exposed of each kept:")
        for key in sorted(groups):
            print(f"    {'/'.join(key):28s} {len(groups[key]):3d} sites -> "
                  f"{labels[chosen[key]]}")
        sites_json = read_json(os.path.join(out, "sites.json"))
        sites_json["groups"] = {"/".join(k): {
            "members": [labels[i] for i in v],
            "chosen": labels[chosen[k]]} for k, v in groups.items()}
        write_json(os.path.join(out, "sites.json"), sites_json)
    else:
        keep = set(reps)

    n_written = n_unreach = 0
    for i, s in enumerate(sites):
        if i not in keep or s["type"] not in args.site_types:
            continue
        for ads in args.adsorbates:
            if add and os.path.isfile(os.path.join(out, ads,
                                                   labels[i] + ".json")):
                continue
            combined, anchor, r, dmin, d_t, raised = place(surface, s, ads,
                                                           fixed)
            if s["set"] == "metal":
                # the window must hold at the (possibly lifted) start
                reachable = max(float(combined.get_distance(anchor, k,
                                                            mic=True))
                                for k in s["atoms"]) <= D_ADS_HIGH
            else:
                reachable = max(r) < D_ADS_HIGH
            label = labels[i]
            n_surface = len(surface)
            pairs = adsorption_leash_pairs(ads, s["atoms"], anchor, n_surface)
            work = os.path.join(out, ads)
            os.makedirs(work, exist_ok=True)
            base = os.path.join(work, label)
            write(base + ".traj", combined)
            write(base + ".cif", combined)
            vac_above = float(combined.cell[2, 2]
                              - combined.positions[:, 2].max())
            write_json(base + ".json", {
                "name": f"{name}/{ads}/{label}", "substrate": substrate,
                "surface": name, "slab": sidecar["slab"],
                "cocatalyst": sidecar["cocatalyst"],
                "cocatalyst_type": sidecar.get("cocatalyst_type"),
                "adsorbate": ads, "site": label, "site_type": s["type"],
                "site_set": s["set"],
                "site_atoms": s["atoms"],
                "site_symbols": [symbols[k] for k in s["atoms"]],
                "site_xy": [float(v) for v in s["xy"]],
                "site_inplane_r_ang": r, "multiplicity": mult[i],
                "leash_reachable": bool(reachable),
                "anchor_index": int(anchor), "n_surface": n_surface,
                "leash_pairs": [list(p) for p in pairs],
                "leash_k": ADS_LEASH_K_EV_ANG2,
                "d_ads_window_ang": [D_ADS_LOW, D_ADS_HIGH],
                "initial_anchor_site_dist_ang": d_t,
                "raised_for_clash_ang": raised,
                "site_group": group_of.get(i, (None, 1))[0],
                "group_size": group_of.get(i, (None, 1))[1],
                "fixed_indices": fixed,
                "symbols": combined.get_chemical_symbols(),
                "initial_magmoms": [float(m) for m in
                                    combined.get_initial_magnetic_moments()],
                "min_ads_surface_dist_ang": dmin,
                "vacuum_above_ang": vac_above,
                "surface_source": source_rel,
                "surface_fingerprint": surface_fp})
            n_written += 1
            n_unreach += not reachable
    print(f"  wrote {n_written} structures ({n_unreach} with the leash "
          f"window unreachable)")
    return n_written


def rebuild_manifest(substrate):
    out_dir = step_dir(substrate, "ads_initial")
    rows = []
    for surface in sorted(os.listdir(out_dir)):
        sdir = os.path.join(out_dir, surface)
        if not os.path.isfile(os.path.join(sdir, "sites.json")):
            continue
        for ads in ADSORBATE_ORDER:
            adir = os.path.join(sdir, ads)
            if not os.path.isdir(adir):
                continue
            for fn in sorted(os.listdir(adir)):
                if not fn.endswith(".json"):
                    continue
                s = read_json(os.path.join(adir, fn))
                rows.append({
                    "name": s["name"], "substrate": substrate,
                    "surface": s["surface"], "slab": s["slab"],
                    "cocatalyst": s["cocatalyst"],
                    "adsorbate": s["adsorbate"], "site": s["site"],
                    "site_type": s["site_type"],
                    "site_set": s.get("site_set", "surface"),
                    "site_atoms": " ".join(f"{e}@{i}" for e, i in
                                           zip(s["site_symbols"],
                                               s["site_atoms"])),
                    "multiplicity": s["multiplicity"],
                    "leash_reachable": s["leash_reachable"],
                    "max_site_r_ang": f"{max(s['site_inplane_r_ang']):.3f}",
                    "min_ads_surface_dist_ang":
                        f"{s['min_ads_surface_dist_ang']:.3f}",
                    "vacuum_above_ang": f"{s['vacuum_above_ang']:.3f}"})
    path = os.path.join(out_dir, "manifest.csv")
    write_csv(path, rows, MANIFEST_FIELDS)
    return path, rows


def parse_args(argv):
    p = argparse.ArgumentParser(description="Adsorbate placement on all "
                                            "symmetry-distinct sites")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true")
    target.add_argument("--substrates", nargs="+")
    p.add_argument("--surfaces", nargs="+", default=None,
                   help="only these surfaces (default: every surface of the "
                        "02b manifest)")
    p.add_argument("--adsorbates", nargs="+", default=ADSORBATE_ORDER,
                   choices=ADSORBATE_ORDER)
    p.add_argument("--site-types", nargs="+", default=list(SITE_TYPES),
                   choices=SITE_TYPES)
    p.add_argument("--symprec", type=float, default=DEFAULT_SYMPREC,
                   help="tolerance (A) of the symmetry analysis")
    p.add_argument("--allow-unconverged", action="store_true",
                   help="also surfaces whose 02b status is unconverged")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--most-exposed-only", action="store_true",
                      help="write only the most exposed site per set/type/"
                           "elements (config SITE_MODE 'most_exposed')")
    mode.add_argument("--all-sites", action="store_true",
                      help="write every symmetry-distinct site (config "
                           "SITE_MODE 'all')")
    p.add_argument("--changed-only", action="store_true",
                   help="rebuild only surfaces whose source (02b or 02c) "
                        "or site mode differs from the one an earlier run "
                        "used (and surfaces not built yet)")
    p.add_argument("--overwrite", action="store_true",
                   help="rebuild surfaces whose output folder exists")
    p.add_argument("--add-sites", action="store_true",
                   help="keep an existing surface folder and add every site "
                        "of --adsorbates not written yet")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if not (args.most_exposed_only or args.all_sites):
        if cfg.SITE_MODE not in ("most_exposed", "all"):
            sys.exit(f"config SITE_MODE {cfg.SITE_MODE!r}")
        args.most_exposed_only = cfg.SITE_MODE == "most_exposed"
    print(f"site mode: {'most exposed per group' if args.most_exposed_only else 'every site'}")
    for sub in (cfg.ready_in_order() if args.all else args.substrates):
        cfg.get(sub)
        mpath = os.path.join(step_dir(sub, "loaded"), "manifest.csv")
        if not os.path.isfile(mpath):
            print(f"[skip] {sub}: {mpath} not found (run 02b)")
            continue
        manifest_02b = read_csv(mpath)
        ok = {"converged"} | ({"unconverged"} if args.allow_unconverged
                              else set())
        os.makedirs(step_dir(sub, "ads_initial"), exist_ok=True)
        for r in manifest_02b:
            name = r["name"]
            if args.surfaces and name not in args.surfaces:
                continue
            if r["status"] not in ok:
                print(f"[skip] {name}: 02b status is {r['status']}")
                continue
            build_surface(sub, name, args)
        path, rows = rebuild_manifest(sub)
        n_surf = len({r["surface"] for r in rows})
        print(f"\n{sub}: {len(rows)} adsorption structures on {n_surf} "
              f"surface(s) -> {path}")
        per_ads = {}
        for r in rows:
            per_ads[r["adsorbate"]] = per_ads.get(r["adsorbate"], 0) + 1
        print("  per adsorbate: " + ", ".join(f"{a} {per_ads.get(a, 0)}"
                                             for a in ADSORBATE_ORDER))


if __name__ == "__main__":
    main()
