# -*- coding: utf-8 -*-
# status.json に記録された表面の拘束の復元と、真空をまたいだ接触の判定

import numpy as np
from ase.geometry import find_mic

from .adsorbates import BondWindowLeash, LayerRestraint, ZWindowTether
from .paths import read_json

# UMA のグラフのカットオフ [Å]: これより離れた原子は相互作用しない
Z_IMAGE_CUTOFF_ANG = 6.0
ACROSS_VACUUM = "contact across the vacuum"   # 05_adsorption_energy.py が reason に書く文


def z_image_contact(atoms, cutoff=Z_IMAGE_CUTOFF_ANG):
    """
    真空をまたいだ接触を探す

    原子 i と、3番目の格子ベクトルの方向にある原子 j の周期像との組のうち最も近いものを
    調べる（面内は最小像）。緩和は3方向とも周期境界で行うので、真空を通って表面を
    離れた原子（例: 酸化物の層から放出された O2）はスラブの下面に着く。そうなった構造は
    もう表面のモデルではない。通常のスラブでは、最上部の原子と下面の周期像の間は 10 Å より離れている

    Parameters
    ----------
    atoms : ase.Atoms
        調べる構造
    cutoff : float
        接触とみなす距離 [Å]

    Returns
    -------
    contact : tuple or None
        (距離, i, j)。cutoff より近い組が無ければ None
    """
    pos = atoms.positions
    c = np.array(atoms.cell[2])
    # 原子 i と、+c だけずらした j の周期像: c 方向の間隔が cutoff より小さくなりうる組だけ
    proj = pos @ (c / np.linalg.norm(c))
    dz = (proj[None, :] + np.linalg.norm(c)) - proj[:, None]   # [i, j]
    ii, jj = np.where(np.abs(dz) < cutoff)
    if len(ii) == 0:
        return None
    vec = pos[jj] + c - pos[ii]
    _, d = find_mic(vec, atoms.cell, [True, True, False])
    k = int(np.argmin(d))
    if d[k] >= cutoff:
        return None
    return float(d[k]), int(ii[k]), int(jj[k])


def z_image_text(atoms, cutoff=Z_IMAGE_CUTOFF_ANG):
    """真空をまたいだ接触を文字列にする（例: 'O163 - image of Ba3 3.05 A'。無ければ ''）"""
    hit = z_image_contact(atoms, cutoff)
    if hit is None:
        return ""
    d, i, j = hit
    sym = atoms.get_chemical_symbols()
    return f"{sym[i]}{i} - image of {sym[j]}{j} {d:.2f} A"


def recorded_constraints(status_path, no_junction_leash=False,
                         no_substrate_tether=False):
    """
    status.json に記録された表面の拘束を作り直す

    助触媒担持スラブの緩和（03_cocatalyst.py）が記録した拘束を、後の段階（MD による平衡化、
    吸着構造の緩和）でも同じものを使えるように復元する

    Parameters
    ----------
    status_path : str
        status.json のパス。キー "junction_leash" {pairs, k}、"substrate_tether" {entries, k}、
        あれば "layer_restraint"（layers.py の restraint_spec）を読む
    no_junction_leash : bool
        True なら接合部の leash を使わない
    no_substrate_tether : bool
        True なら光触媒の原子の tether を使わない

    Returns
    -------
    junction : BondWindowLeash or None
        接合部の leash
    tether : ZWindowTether or None
        光触媒の原子の tether
    layer : LayerRestraint or None
        助触媒層の拘束
        （いずれも、使わない・空・記録が無いときは None）
    """
    st = read_json(status_path)
    junction = tether = layer = None
    if not no_junction_leash:
        if "junction_leash" not in st:
            raise SystemExit(f"{status_path}: junction_leash がありません。先に "
                             f"03_cocatalyst.py を実行してください")
        jl = st["junction_leash"]
        if jl["pairs"]:
            junction = BondWindowLeash(jl["pairs"], jl["k"])
    if not no_substrate_tether:
        if "substrate_tether" not in st:
            raise SystemExit(f"{status_path}: substrate_tether がありません。先に "
                             f"03_cocatalyst.py を実行してください")
        tt = st["substrate_tether"]
        if tt["entries"]:
            tether = ZWindowTether(tt["entries"], tt["k"])
    if st.get("layer_restraint"):
        layer = LayerRestraint.from_spec(st["layer_restraint"])
    return junction, tether, layer
