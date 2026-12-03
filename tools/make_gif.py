# -*- coding: utf-8 -*-
"""
tools/make_gif.py -- animated GIF of a relaxation or an MD trajectory
(added 2026-12-03, seminar feedback). Any environment with ASE, matplotlib
and Pillow; reads files only.

  python tools\\make_gif.py --traj structure\\SrTiO3\\loaded_md\\SrTiO3_f001_FeOOH\\md.traj
  python tools\\make_gif.py --relax SrTiO3 SrTiO3_f001_Ir CO bridge009
  python tools\\make_gif.py --md SrTiO3 SrTiO3_f001_FeOOH
  python tools\\make_gif.py --ads-md SrTiO3 SrTiO3_f001_Ir CO bridge009
  python tools\\make_gif.py --neb NaTaO3 NaTaO3_f001_Rh OH_formation --fps 3

Inputs (one of):
  --traj FILE [FILE ...]   any ASE trajectories, played one after another
  --relax SUB SURFACE ADS SITE
                           the 03b relaxation of an adsorption structure:
                           the relax.traj of its route stages in order (uma,
                           then mace and uma_after_mace if the MACE fallback
                           was used)
  --md SUB SURFACE         the 02c MD of a loaded surface (loaded_md md.traj,
                           every 10 steps)
  --ads-md SUB SURFACE ADS SITE
                           the MD of tools/md_adsorbed.py (ads_md md.traj)
  --neb SUB SURFACE REACTION
                           the final NEB band of 05_neb_barriers.py
                           (neb/<surface>/<reaction>/neb/neb.traj: initial
                           state, images, final state; a few frames, so use
                           a low --fps)
Note: relax.traj / md.traj are not shared by tools/share.py (too large):
make the GIF where the calculation ran, or share the file with
share.py --paths <file> --max-mb 50.

Options: --view side (default; looking along y) / top / both (side and
top next to each other), --frames 60 (at most this many frames, evenly
picked; the last frame is always kept), --repeat 2 2 (in-plane copies),
--radii 0.7 (scale of the covalent radii), --zmin -3 (hide atoms more than
3 A below the topmost substrate atom; side view only; needs the 02a
sidecar, else ignored), --fps 10, --out FILE (default: next to the first
trajectory, <name>.gif).
"""

import argparse
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ase.io import read  # noqa: E402
from ase.visualize.plot import plot_atoms  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "module"))
from common import (STRUCTURE_DIR, read_json, sidecar_path,  # noqa: E402
                    step_dir)

VIEWS = {"side": "-90x", "top": ""}
STAGES = ("uma", "mace", "uma_after_mace")


def relax_trajs(sub, surface, ads, site):
    work = os.path.join(step_dir(sub, "ads"), surface, ads, site)
    st = os.path.join(work, "status.json")
    stages = list((read_json(st).get("stages") or {}).keys()) \
        if os.path.isfile(st) else []
    order = [s for s in STAGES if s in stages] or list(STAGES)
    out = [os.path.join(work, s, "relax.traj") for s in order
           if os.path.isfile(os.path.join(work, s, "relax.traj"))]
    if not out:
        sys.exit(f"no relax.traj under {work}")
    return out


def substrate_top(sub, surface):
    """Height of the topmost substrate atom in the 02a structure layout
    (n_slab of the sidecar), or None."""
    path = sidecar_path(step_dir(sub, "loaded_initial"), surface)
    return read_json(path)["n_slab"] if os.path.isfile(path) else None


def load_frames(paths, n_max):
    frames = []
    for p in paths:
        frames += read(p, index=":")
    if len(frames) > n_max:
        idx = np.unique(np.linspace(0, len(frames) - 1, n_max).astype(int))
        frames = [frames[i] for i in idx]
    return frames


def render(atoms, views, repeat, radii, keep, size):
    fig, axes = plt.subplots(1, len(views), figsize=(size * len(views),
                                                     size))
    axes = np.atleast_1d(axes)
    for ax, view in zip(axes, views):
        a = atoms.copy()
        if view == "side" and keep is not None:
            del a[[i for i in range(len(a)) if not keep[i]]]
        a = a.repeat((repeat[0], repeat[1], 1))
        plot_atoms(a, ax, rotation=VIEWS[view], radii=radii)
        ax.set_axis_off()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    p = argparse.ArgumentParser(description="GIF of a trajectory")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--traj", nargs="+")
    src.add_argument("--relax", nargs=4,
                     metavar=("SUB", "SURFACE", "ADS", "SITE"))
    src.add_argument("--md", nargs=2, metavar=("SUB", "SURFACE"))
    src.add_argument("--ads-md", nargs=4,
                     metavar=("SUB", "SURFACE", "ADS", "SITE"))
    src.add_argument("--neb", nargs=3,
                     metavar=("SUB", "SURFACE", "REACTION"))
    p.add_argument("--view", choices=["side", "top", "both"], default="side")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--repeat", type=int, nargs=2, default=[2, 2])
    p.add_argument("--radii", type=float, default=0.7)
    p.add_argument("--zmin", type=float, default=-3.0,
                   help="side view: hide atoms more than this far below "
                        "the topmost substrate atom (A); needs the 02a "
                        "sidecar")
    p.add_argument("--size", type=float, default=5.0, help="inches")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    sub = surface = None
    if args.traj:
        paths = args.traj
        name = os.path.splitext(os.path.basename(paths[0]))[0]
    elif args.relax:
        sub, surface, ads, site = args.relax
        paths = relax_trajs(sub, surface, ads, site)
        name = f"relax_{surface}_{ads}_{site}"
    elif args.md:
        sub, surface = args.md
        paths = [os.path.join(step_dir(sub, "loaded_md"), surface,
                              "md.traj")]
        name = f"md_{surface}"
    elif args.neb:
        sub, surface, reaction = args.neb
        paths = [os.path.join(STRUCTURE_DIR, sub, "neb", surface, reaction,
                              "neb", "neb.traj")]
        name = f"neb_{surface}_{reaction}"
    else:
        sub, surface, ads, site = args.ads_md
        paths = [os.path.join(STRUCTURE_DIR, sub, "ads_md", surface, ads,
                              site, "md.traj")]
        name = f"adsmd_{surface}_{ads}_{site}"
    for path in paths:
        if not os.path.isfile(path):
            sys.exit(f"{path} not found (relax.traj / md.traj are only "
                     f"where the calculation ran)")
    frames = load_frames(paths, args.frames)
    views = ["side", "top"] if args.view == "both" else [args.view]
    keep = None
    n_slab = substrate_top(sub, surface) if surface else None
    if n_slab:
        z = frames[0].positions[:, 2]
        keep = z >= z[:n_slab].max() + args.zmin
    images = [render(a, views, args.repeat, args.radii, keep, args.size)
              for a in frames]
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(
        paths[0])), f"{name}.gif")
    images[0].save(out, save_all=True, append_images=images[1:],
                   duration=int(1000 / args.fps), loop=0)
    print(f"{len(images)} frames ({sum(len(read(p, index=':')) for p in paths)}"
          f" in {len(paths)} file(s)) -> {out}")


if __name__ == "__main__":
    main()
