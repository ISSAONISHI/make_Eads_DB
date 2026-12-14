# -*- coding: utf-8 -*-
# 構造緩和・MD・NEB の軌跡（trajectory）から GIF アニメーションを作る道具（ファイルを読むだけ）
# 使い方: python tools\make_gif.py --traj structure\SrTiO3\loaded_md\SrTiO3_f001_FeOOH\md.traj
#         python tools\make_gif.py --relax SrTiO3 SrTiO3_f001_Ir CO bridge009
#         python tools\make_gif.py --neb NaTaO3 NaTaO3_f001_Rh OH_formation --fps 3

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
sys.path.insert(0, ROOT)
from eads.paths import (STRUCTURE_DIR, read_json, sidecar_path,  # noqa: E402
                        step_dir)

VIEWS = {"side": "-90x", "top": ""}  # 見る向き -> ase の plot_atoms の rotation（side: y 方向から見る）
STAGES = ("uma", "mace", "uma_after_mace")  # 緩和の段階のフォルダ（実行される順）


def relax_trajs(sub, surface, ads, site):
    """吸着構造の緩和（05_adsorption_energy.py）の relax.traj を、段階の順に返す（MACE を使ったときは mace, uma_after_mace も）"""
    work = os.path.join(step_dir(sub, "ads"), surface, ads, site)
    st = os.path.join(work, "status.json")
    stages = list((read_json(st).get("stages") or {}).keys()) \
        if os.path.isfile(st) else []
    order = [s for s in STAGES if s in stages] or list(STAGES)
    out = [os.path.join(work, s, "relax.traj") for s in order
           if os.path.isfile(os.path.join(work, s, "relax.traj"))]
    if not out:
        sys.exit(f"{work} の下に relax.traj がありません")
    return out


def substrate_top(sub, surface):
    """光触媒のスラブの原子数（03_cocatalyst.py が作る情報ファイルの n_slab）を返す。情報ファイルが無ければ None"""
    path = sidecar_path(step_dir(sub, "loaded_initial"), surface)
    return read_json(path)["n_slab"] if os.path.isfile(path) else None


def load_frames(paths, n_max):
    """軌跡のファイルを順につないで読み込む（n_max より多いときは等間隔に n_max 個選ぶ。最後の構造は必ず残る）"""
    frames = []
    for p in paths:
        frames += read(p, index=":")
    if len(frames) > n_max:
        idx = np.unique(np.linspace(0, len(frames) - 1, n_max).astype(int))
        frames = [frames[i] for i in idx]
    return frames


def render(atoms, views, repeat, radii, keep, size):
    """
    1つの構造を描いて画像にする

    Parameters
    ----------
    atoms : ase.Atoms
        構造
    views : list of str
        見る向き（"side", "top"）。2つなら横に並べる
    repeat : list of int
        面内の繰り返し数
    radii : float
        共有結合半径に掛ける倍率
    keep : numpy.ndarray or None
        横から見た図に描く原子（bool）。None なら全部
    size : float
        図の1辺 [inch]

    Returns
    -------
    image : PIL.Image.Image
        画像
    """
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
    """
    軌跡を読み込んで GIF を保存する

    relax.traj / md.traj は大きいので tools/share.py では共有されない。GIF は計算を実行した計算機で作るか、
    share.py --paths <file> --max-mb 50 でファイルを共有する
    """
    p = argparse.ArgumentParser(description="軌跡から GIF アニメーションを作る")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--traj", nargs="+",
                     help="ASE の軌跡のファイル（複数のときは順につなぐ）")
    src.add_argument("--relax", nargs=4,
                     metavar=("SUB", "SURFACE", "ADS", "SITE"),
                     help="吸着構造の緩和（05_adsorption_energy.py）。段階ごとの relax.traj を順につなぐ")
    src.add_argument("--md", nargs=2, metavar=("SUB", "SURFACE"),
                     help="助触媒を載せた表面の MD（03_cocatalyst.py。loaded_md の md.traj、10 ステップごと）")
    src.add_argument("--ads-md", nargs=4,
                     metavar=("SUB", "SURFACE", "ADS", "SITE"),
                     help="old/md_adsorbed.py の MD（ads_md の md.traj）")
    src.add_argument("--neb", nargs=3,
                     metavar=("SUB", "SURFACE", "REACTION"),
                     help="07_neb.py の最終の NEB（neb/<surface>/<reaction>/neb/neb.traj: 始状態、イメージ、終状態。"
                          "構造の数が少ないので --fps を小さくする）")
    p.add_argument("--view", choices=["side", "top", "both"], default="side",
                   help="side: y 方向から見る, top: 上から見る, both: 両方を横に並べる")
    p.add_argument("--frames", type=int, default=60,
                   help="フレーム数の上限（等間隔に選ぶ。最後の構造は必ず残る）")
    p.add_argument("--repeat", type=int, nargs=2, default=[2, 2], help="面内の繰り返し数")
    p.add_argument("--radii", type=float, default=0.7, help="共有結合半径に掛ける倍率")
    p.add_argument("--zmin", type=float, default=-3.0,
                   help="横から見た図で、光触媒の最上位の原子よりこの値 [A] を超えて下にある原子を描かない"
                        "（03_cocatalyst.py が作る情報ファイルが必要。無ければ無視する）")
    p.add_argument("--size", type=float, default=5.0, help="図の1辺 [inch]")
    p.add_argument("--fps", type=float, default=10.0, help="1秒あたりのフレーム数")
    p.add_argument("--out", default=None, help="保存先（省略すると、最初の軌跡と同じフォルダの <名前>.gif）")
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
            sys.exit(f"{path} がありません（relax.traj / md.traj は"
                     f"計算を実行した計算機にしかありません）")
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
    print(f"{len(images)} フレーム（{sum(len(read(p, index=':')) for p in paths)}"
          f" 構造、{len(paths)} ファイルから） -> {out}")


if __name__ == "__main__":
    main()
