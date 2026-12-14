# -*- coding: utf-8 -*-
"""
neb.py -- geometry helpers and the nudged elastic band (NEB) runner of
05_neb_barriers.py (added 2026-12-03). ASE / numpy only; the calculator is
passed in.

Method (ASE implementation, ase.mep):
  NEB            Jonsson, Mills and Jacobsen, in Classical and Quantum
                 Dynamics in Condensed Phase Simulations (World Scientific,
                 1998), p. 385
  tangent        "improvedtangent": Henkelman and Jonsson, J. Chem. Phys.
                 113, 9978 (2000)
  climbing image Henkelman, Uberuaga and Jonsson, J. Chem. Phys. 113, 9901
                 (2000): after a first stage without it, the highest image
                 climbs to the saddle point
  initial path   IDPP: Smidstrup, Pedersen, Stokbro and Jonsson, J. Chem.
                 Phys. 140, 214106 (2014), minimum-image convention
  optimizer      FIRE (ase.optimize.FIRE) on the whole band

run_neb()
---------
  images: initial state, n_images interior images, final state; every
  image carries the same constraints (FixAtoms and the surface leashes /
  tether / layer restraint of the pipeline; no adsorbate leash, because
  bonds form and break along the path). One calculator is shared by the
  interior images (NEB allow_shared_calculator); the end points are
  evaluated once and frozen.
  stage 1: no climbing image, until fmax_pre or steps_pre
  stage 2: climbing image, until fmax or steps
  "converged": the largest NEB force of the interior images is below fmax
  after stage 2.
  Energies reported are model energies (no constraint energy term), as
  everywhere in the pipeline; inside the optimization the constraint terms
  are included in both forces and energies (they are zero while every
  leash is inside its window).
  Barrier: Ea_forward = E(highest image) - E(initial), Ea_reverse =
  E(highest image) - E(final), dE = E(final) - E(initial). If the highest
  image is an end point the status is "no_barrier" (no saddle point between
  the two states along the path). The saddle point is not verified by a
  vibrational analysis.
Files (in `work`): band.traj (checkpoint of the band, every 10 steps; a
  run that was stopped resumes from it, and an "unconverged" one continues
  from it when called again with a larger `steps`), progress.json, neb.log
  (FIRE), neb.traj (final band, with energies and forces), path.csv (per
  image: path length, energy, the distance of the reacting pair, and the
  largest force on an atom with the constraints applied -- the full force,
  not the NEB projection, so it is small only at the end points and at the
  saddle point), status.json.
"""

import os
import time

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.geometry import find_mic
from ase.io import read, write
from ase.optimize import FIRE

try:
    from ase.mep import NEB
    from ase.mep.neb import idpp_interpolate, interpolate
except ImportError:                      # ASE < 3.23
    from ase.neb import NEB, idpp_interpolate, interpolate

from common import read_json, write_csv, write_json

BOND_SCALE = 1.2          # bond: d < BOND_SCALE x sum of covalent radii
ATTACHED_ANG = 3.0        # a fragment farther from every surface atom left
# a closed-shell product molecule (H2O) is only physisorbed: on Pt(111) UMA
# oc22 puts it 3.12 A above the surface (validation 2026-12-13)
ATTACHED_MOLECULE_ANG = 4.0
R_OH = 0.97
ANGLE_HOH_DEG = 104.5
R_OO_START = 1.25         # start O-O distance of adsorbed O2 (A)

DEFAULT_IMAGES = 7
DEFAULT_K = 0.1
DEFAULT_FMAX = 0.05
DEFAULT_FMAX_PRE = 0.2
DEFAULT_STEPS_PRE = 300
DEFAULT_STEPS = 1000
CHECKPOINT_EVERY = 10
PRINT_EVERY = 50

PATH_FIELDS = ["image", "path_length_ang", "energy_eV", "rel_energy_eV",
               "pair_dist_ang", "fmax_eV_ang"]


# --------------------------------------------------------------------------
# states: which adsorbate atoms are bonded
# --------------------------------------------------------------------------

def _bond_limit(numbers, i, j):
    return BOND_SCALE * (covalent_radii[numbers[i]] + covalent_radii[numbers[j]])


def adsorbate_state(atoms, n_surface, attached=None):
    """Bonds of the adsorbate atoms (indices n_surface..):
      bonds          set of (i, j) local index pairs bonded to each other
      surface_bonds  ["H121-O87 0.98 A", ...]: adsorbate atoms bonded to a
                     surface O or H (the 03b reaction rule)
      detached       local indices of fragments farther than ATTACHED_ANG
                     from every surface atom"""
    num = atoms.numbers
    sym = atoms.get_chemical_symbols()
    ads = list(range(n_surface, len(atoms)))
    surf = list(range(n_surface))
    bonds, surface_bonds = set(), []
    dmin = {}
    for a, i in enumerate(ads):
        d = atoms.get_distances(i, surf, mic=True)
        dmin[a] = float(d.min())
        for j in np.where(d < BOND_SCALE * (covalent_radii[num[i]]
                                            + covalent_radii[num[surf]]))[0]:
            if sym[j] in ("O", "H"):
                surface_bonds.append(f"{sym[i]}{i}-{sym[j]}{j} {d[j]:.2f} A")
        for b in range(a + 1, len(ads)):
            j = ads[b]
            if atoms.get_distance(i, j, mic=True) < _bond_limit(num, i, j):
                bonds.add((a, b))
    # connected fragments of the adsorbate atoms
    parent = list(range(len(ads)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in bonds:
        parent[find(b)] = find(a)
    detached = []
    for root in {find(a) for a in range(len(ads))}:
        members = [a for a in range(len(ads)) if find(a) == root]
        if min(dmin[a] for a in members) > (attached or ATTACHED_ANG):
            detached += members
    return {"bonds": bonds, "surface_bonds": surface_bonds,
            "detached": sorted(detached)}


def check_state(atoms, n_surface, expected_bonds, attached=None):
    """'' if the adsorbate atoms are bonded exactly as `expected_bonds`
    (set of local index pairs), none is bonded to a surface O / H and no
    fragment left the surface; else the reasons."""
    st = adsorbate_state(atoms, n_surface, attached)
    sym = atoms.get_chemical_symbols()
    expected = {tuple(sorted(p)) for p in expected_bonds}
    reasons = []

    def name(p):
        return "-".join(f"{sym[n_surface + k]}{n_surface + k}" for k in p)

    for p in sorted(st["bonds"] - expected):
        reasons.append(f"unexpected bond {name(p)}")
    for p in sorted(expected - st["bonds"]):
        reasons.append(f"bond {name(p)} missing")
    if st["surface_bonds"]:
        reasons.append("bonded to a surface O/H: "
                       + ", ".join(st["surface_bonds"]))
    if st["detached"]:
        reasons.append("left the surface: " + " ".join(
            f"{sym[n_surface + k]}{n_surface + k}" for k in st["detached"]))
    return "; ".join(reasons)


# --------------------------------------------------------------------------
# placement
# --------------------------------------------------------------------------

def min_ads_distance(i, j, numbers):
    """Smallest start distance of two adsorbate atoms that must not be
    bonded: max(1.5 A, 1.3 x the sum of the covalent radii)."""
    return max(1.5, 1.3 * (covalent_radii[numbers[i]]
                           + covalent_radii[numbers[j]]))


def lift_until_clear(atoms, moved, n_surface, d_surface, step=0.05,
                     max_lift=5.0):
    """Lift the atoms `moved` together along z (in `atoms`, in place) until
    each is at least d_surface from every surface atom and at least
    min_ads_distance from every other adsorbate atom. Returns the lift."""
    num = atoms.numbers
    surf = list(range(n_surface))
    others = [k for k in range(n_surface, len(atoms)) if k not in moved]
    lift = 0.0
    while lift < max_lift:
        ok = True
        for i in moved:
            if atoms.get_distances(i, surf, mic=True).min() < d_surface:
                ok = False
                break
            for j in others:
                if atoms.get_distance(i, j, mic=True) < \
                        min_ads_distance(i, j, num):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            break
        atoms.positions[moved, 2] += step
        lift += step
    return lift


def lateral_distance(atoms, xy_a, xy_b):
    """Minimum-image in-plane distance of two x-y points."""
    v = np.array([[xy_b[0] - xy_a[0], xy_b[1] - xy_a[1], 0.0]])
    _, d = find_mic(v, atoms.cell, [True, True, False])
    return float(d[0])


def neighbour_sites(atoms, sites, xy0, d_low, d_high, n):
    """The n sites nearest to the point xy0 with an in-plane distance in
    [d_low, d_high], nearest first. A site is left out if one already
    taken has the same type and a distance within 0.1 A (on a symmetric
    surface: the equivalent sites around xy0; this also merges different
    sites of one type that happen to lie at the same distance) or lies
    within 0.3 A of it. Returns [(distance, site), ...]."""
    cand = sorted(((lateral_distance(atoms, xy0, s["xy"]), k)
                   for k, s in enumerate(sites)), key=lambda x: x[0])
    out = []
    for d, k in cand:
        if d < d_low or d > d_high:
            continue
        if any((s["type"] == sites[k]["type"] and abs(d - d2) < 0.1)
               or lateral_distance(atoms, sites[k]["xy"], s["xy"]) < 0.3
               for d2, s in out):
            continue
        out.append((d, sites[k]))
        if len(out) == n:
            break
    return out


def oh_h_position(atoms, o, clear=1.6):
    """H of an OH on the O atom `o` (O-H R_OH): the 03a *OH geometry (H
    tilted 17 degrees off +z towards +x) if that H is at least `clear`
    from every other atom; else the first direction, going through tilts
    of 17, 45, 75 and 100 degrees and azimuths in 30 degree steps, that
    is; if none is, the direction farthest from every other atom."""
    others = [k for k in range(len(atoms)) if k != o]
    best, best_d = None, -1.0
    for tilt in np.deg2rad([17.2, 45.0, 75.0, 100.0]):
        for phi in np.deg2rad(np.arange(0.0, 360.0, 30.0)):
            d = np.array([np.sin(tilt) * np.cos(phi),
                          np.sin(tilt) * np.sin(phi), np.cos(tilt)])
            p = atoms.positions[o] + R_OH * d
            _, dist = find_mic(atoms.positions[others] - p, atoms.cell,
                               atoms.pbc)
            if dist.min() >= clear:
                return p
            if dist.min() > best_d:
                best, best_d = p, float(dist.min())
    return best


def water_h_position(atoms, o, h):
    """Second H on the O atom `o` of an OH (H atom `h`): O-H R_OH, H-O-H
    ANGLE_HOH_DEG; of the directions on that cone (30 degree steps) the one
    farthest from every other atom."""
    vec, _ = find_mic(np.array([atoms.positions[h] - atoms.positions[o]]),
                      atoms.cell, atoms.pbc)
    u = vec[0] / np.linalg.norm(vec[0])
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 \
        else np.array([0.0, 1.0, 0.0])
    w1 = np.cross(u, ref)
    w1 /= np.linalg.norm(w1)
    w2 = np.cross(u, w1)
    a = np.deg2rad(ANGLE_HOH_DEG)
    others = [k for k in range(len(atoms)) if k not in (o, h)]
    best, best_d = None, -1.0
    for phi in np.deg2rad(np.arange(0.0, 360.0, 30.0)):
        d = np.cos(a) * u + np.sin(a) * (np.cos(phi) * w1 + np.sin(phi) * w2)
        p = atoms.positions[o] + R_OH * d
        _, dist = find_mic(atoms.positions[others] - p, atoms.cell, atoms.pbc)
        if dist.min() > best_d:
            best, best_d = p, float(dist.min())
    return best


def o2_positions(atoms, a, b):
    """Positions of a side-on O2 (R_OO_START) centred between the atoms a
    and b (minimum image) and directed from a to b in the x-y plane, at the
    height of the higher of the two."""
    vec, _ = find_mic(np.array([atoms.positions[b] - atoms.positions[a]]),
                      atoms.cell, atoms.pbc)
    v = vec[0]
    mid = atoms.positions[a] + 0.5 * v
    u = np.array([v[0], v[1], 0.0])
    u /= np.linalg.norm(u)
    mid[2] = max(atoms.positions[a, 2], atoms.positions[a, 2] + v[2])
    return mid - 0.5 * R_OO_START * u, mid + 0.5 * R_OO_START * u


def surface_displacement(a, b, n_surface, fixed):
    """Largest minimum-image displacement (A) of a free surface atom
    between the structures a and b."""
    disp, _ = find_mic(b.positions[:n_surface] - a.positions[:n_surface],
                       a.cell, a.pbc)
    free = np.ones(n_surface, dtype=bool)
    free[list(fixed)] = False
    return float(np.linalg.norm(disp, axis=1)[free].max())


# --------------------------------------------------------------------------
# NEB
# --------------------------------------------------------------------------

def _plain(atoms, energy=None, forces=None):
    """Copy with FixAtoms only (the other constraints cannot be written to
    a trajectory) and, if given, a single-point calculator."""
    out = atoms.copy()
    out.calc = None
    out.set_constraint([c for c in atoms.constraints
                        if isinstance(c, FixAtoms)])
    if energy is not None:
        out.calc = SinglePointCalculator(out, energy=float(energy),
                                         forces=np.array(forces))
    return out


def _path_length(images):
    s = [0.0]
    for a, b in zip(images, images[1:]):
        d, _ = find_mic(b.positions - a.positions, a.cell, a.pbc)
        s.append(s[-1] + float(np.sqrt((d ** 2).sum())))
    return s


def _band_fmax(neb):
    f = neb.get_forces()
    return float(np.sqrt((f ** 2).sum(axis=1).max()))


def run_neb(initial, final, constrain, calc, work, *, pair=None,
            n_images=DEFAULT_IMAGES, k=DEFAULT_K, fmax=DEFAULT_FMAX,
            fmax_pre=DEFAULT_FMAX_PRE, steps_pre=DEFAULT_STEPS_PRE,
            steps=DEFAULT_STEPS, grad_context=None, redo=False, info=None):
    """NEB between the relaxed structures `initial` and `final` (same atom
    order) in `work` (see the module docstring). constrain(atoms) sets the
    constraints and pbc of an image in place; `pair`: two atom indices
    whose distance is recorded along the path (the bond that forms or
    breaks); grad_context: context manager factory wrapped around every
    calculator call (torch.no_grad for UMA). Returns the status dict."""
    import contextlib
    grad_context = grad_context or contextlib.nullcontext
    os.makedirs(work, exist_ok=True)
    status_path = os.path.join(work, "status.json")
    band_path = os.path.join(work, "band.traj")
    prog_path = os.path.join(work, "progress.json")
    if os.path.isfile(status_path) and not redo:
        old = read_json(status_path)
        more = old.get("status") == "unconverged" and \
            steps > (old.get("steps_stage2") or 0)
        if old.get("status") in ("converged", "unconverged", "no_barrier") \
                and not more:
            return old
    if redo:
        for p in (band_path, prog_path):
            if os.path.isfile(p):
                os.remove(p)
    status = {**(info or {}), "status": "running", "failure": None,
              "settings": {"n_images": n_images, "k_eV_ang2": k,
                           "fmax": fmax, "fmax_pre": fmax_pre,
                           "steps_pre": steps_pre, "steps": steps,
                           "method": "improvedtangent",
                           "climbing_image": True, "initial_path": "idpp",
                           "optimizer": "FIRE"}}
    write_json(status_path, status)
    t0 = time.time()
    try:
        images = [initial.copy()] + [initial.copy() for _ in range(n_images)] \
            + [final.copy()]
        for im in images:
            im.calc = None
            # the fairchem calculator compares atoms.info of consecutive
            # structures with "!=": an array value in it raises "truth
            # value of an array is ambiguous" (seen for the O2 start,
            # 2026-12-13/14). Only plain values are kept.
            im.info = {key: v for key, v in im.info.items()
                       if isinstance(v, (str, bool, int, float))}
            constrain(im)
        prog = read_json(prog_path) if os.path.isfile(prog_path) else {}
        saved = read(band_path, index=":") if os.path.isfile(band_path) \
            and prog else []
        if len(saved) == len(images):
            for im, s in zip(images, saved):
                im.set_positions(s.positions, apply_constraint=False)
        else:
            prog = {"stage": 1, "steps_1": 0, "steps_2": 0}
            interpolate(images, mic=True, apply_constraint=False)
            idpp_interpolate(NEB(images, method="improvedtangent"),
                             traj=None, log=None, mic=True, fmax=0.1,
                             steps=200)
            for im in images:
                im.calc = None

        with grad_context():
            for im in (images[0], images[-1]):
                im.calc = calc
                e = im.get_potential_energy(apply_constraint=False)
                f = im.get_forces(apply_constraint=False)
                im.calc = SinglePointCalculator(im, energy=float(e),
                                                forces=np.array(f))
        for im in images[1:-1]:
            im.calc = calc
        neb = NEB(images, k=k, climb=prog["stage"] == 2,
                  method="improvedtangent", allow_shared_calculator=True)

        def checkpoint():
            write(band_path, [_plain(im) for im in images])
            write_json(prog_path, prog)

        def stage(number, target, limit):
            key = f"steps_{number}"
            if prog[key] >= limit:
                return
            done = prog[key]
            with open(os.path.join(work, "neb.log"), "a") as log:
                log.write(f"# stage {number} (climb {neb.climb}), from step "
                          f"{done}\n")
                opt = FIRE(neb, logfile=log)

                def watch():
                    prog[key] = done + opt.nsteps
                    if opt.nsteps and opt.nsteps % CHECKPOINT_EVERY == 0:
                        checkpoint()
                    if opt.nsteps and opt.nsteps % PRINT_EVERY == 0:
                        print(f"    stage {number} step {prog[key]}: "
                              f"E_max - E_IS = "
                              f"{neb.emax - neb.energies[0]:+.3f} eV, "
                              f"residual {neb.get_residual():.3f} eV/A",
                              flush=True)

                opt.attach(watch, interval=1)
                with grad_context():
                    opt.run(fmax=target, steps=limit - done)
                prog[key] = done + opt.nsteps
            checkpoint()

        if prog["stage"] == 1:
            stage(1, fmax_pre, steps_pre)
            prog["stage"] = 2
            neb.climb = True
            checkpoint()
        stage(2, fmax, steps)

        # every image is evaluated once more, one by one: with a shared
        # calculator the per-image results NEB keeps can point to the same
        # arrays
        energies, real_f, cons_f = [], [], []
        with grad_context():
            fmax_now = _band_fmax(neb)
            for im in images:
                energies.append(float(im.get_potential_energy(
                    apply_constraint=False)))
                real_f.append(np.array(im.get_forces(apply_constraint=False)))
                cons_f.append(np.array(im.get_forces()))
        band = [_plain(im, e, f) for im, e, f in zip(images, energies,
                                                     real_f)]
        write(os.path.join(work, "neb.traj"), band)
        s = _path_length(images)
        rows = []
        for i, im in enumerate(images):
            rows.append({
                "image": i, "path_length_ang": f"{s[i]:.4f}",
                "energy_eV": energies[i],
                "rel_energy_eV": energies[i] - energies[0],
                "pair_dist_ang": (f"{im.get_distance(*pair, mic=True):.4f}"
                                  if pair else ""),
                "fmax_eV_ang":
                    f"{np.sqrt((cons_f[i] ** 2).sum(axis=1).max()):.4f}"})
        write_csv(os.path.join(work, "path.csv"), rows, PATH_FIELDS)
        imax = int(np.argmax(energies))
        interior = 0 < imax < len(images) - 1
        status.update({
            "status": ("no_barrier" if not interior else
                       "converged" if fmax_now < fmax else "unconverged"),
            "Ea_forward_eV": energies[imax] - energies[0],
            "Ea_reverse_eV": energies[imax] - energies[-1],
            "dE_eV": energies[-1] - energies[0],
            "saddle_image": imax, "energies_eV": energies,
            "path_length_ang": s, "neb_fmax_eV_ang": fmax_now,
            "steps_stage1": prog["steps_1"], "steps_stage2": prog["steps_2"],
            "elapsed_s": float(time.time() - t0)})
        if pair:
            status.update({
                "pair_dist_initial_ang": float(images[0].get_distance(
                    *pair, mic=True)),
                "pair_dist_saddle_ang": float(images[imax].get_distance(
                    *pair, mic=True)),
                "pair_dist_final_ang": float(images[-1].get_distance(
                    *pair, mic=True))})
    except Exception as exc:
        import traceback
        text = traceback.format_exc()
        with open(os.path.join(work, "traceback.txt"), "w") as f:
            f.write(text)
        print(text, flush=True)
        status.update({"status": "failed",
                       "failure": f"{type(exc).__name__}: {exc}",
                       "elapsed_s": float(time.time() - t0)})
    write_json(status_path, status)
    return status
