# -*- coding: utf-8 -*-
# 吸着種の構造、吸着種をつなぎとめる拘束（leash）、気体の基準、吸着エネルギー

import numpy as np
from ase import Atoms
from ase.geometry import find_mic

# 基準の結合長 [Å] と角度 [度]
R_CO_DOUBLE = 1.20
R_CO_SINGLE = 1.35
R_CO_TRIPLE = 1.13
R_OH = 0.97
R_OO_PEROXIDE = 1.40
ANGLE_DEG = 120.0
DEG2RAD = np.pi / 180.0
# *OOH と *COOH の X-O-H の角度: 気相の HO2 の H-O-O は約 104 度（マイクロ波分光による
# 構造、Beers and Howard, 1975）。HOCO の H-O-C は cis 形・trans 形とも 107〜108 度
# （気相の構造の理論計算）で、108 度を使う
ANGLE_HOO_DEG = 104.0
ANGLE_HOC_DEG = 108.0


def _bent_h(o, x, angle_deg, away_from):
    """
    o に結合した H の位置を返す（結合長 R_OH、角度 x-o-H = angle_deg、x-z 平面内）

    条件を満たす2つの位置のうち、away_from から遠いほうを選ぶ
    """
    u = (x - o) / np.linalg.norm(x - o)
    a = angle_deg * DEG2RAD
    cands = []
    for sign in (1.0, -1.0):
        # u を y 軸のまわりに +-a だけ回す（分子は x-z 平面内にある）
        c, s = np.cos(sign * a), np.sin(sign * a)
        d = np.array([c * u[0] + s * u[2], 0.0, -s * u[0] + c * u[2]])
        cands.append(o + R_OH * d)
    return max(cands, key=lambda h: np.linalg.norm(h - away_from))


# 吸着種を作る関数はどれも (Atoms, anchor_idx, magmoms) を返す: 表面に結合する原子を原点に、
# 残りを +z 側に置いた分子、結合する原子の番号、初期磁気モーメント
# （閉殻は 0。COOH, OH, OOH, H は二重項で1つの原子に 1。O は三重項で 2）

def _co2():
    """*CO2（C で結合。O-C-O は ANGLE_DEG）"""
    # O-C-O の角度が ANGLE_DEG になるように、C=O をそれぞれ +z から ANGLE_DEG / 2 傾ける
    c = np.array([0.0, 0.0, 0.0])
    half = ANGLE_DEG / 2.0 * DEG2RAD
    o1 = c + R_CO_DOUBLE * np.array([np.sin(half), 0.0, np.cos(half)])
    o2 = c + R_CO_DOUBLE * np.array([-np.sin(half), 0.0, np.cos(half)])
    return Atoms("CO2", positions=[c, o1, o2]), 0, [0.0, 0.0, 0.0]


def _co():
    """*CO（C で結合）"""
    c = np.array([0.0, 0.0, 0.0])
    o = c + np.array([0.0, 0.0, R_CO_TRIPLE])
    return Atoms("CO", positions=[c, o]), 0, [0.0, 0.0]


def _h():
    """*H"""
    return Atoms("H", positions=[[0.0, 0.0, 0.0]]), 0, [1.0]


def _o():
    """*O"""
    return Atoms("O", positions=[[0.0, 0.0, 0.0]]), 0, [2.0]


def _oh():
    """*OH（O で結合）"""
    o = np.array([0.0, 0.0, 0.0])
    h = o + np.array([0.0, 0.0, R_OH]) + np.array([0.3, 0.0, 0.0])
    return Atoms("OH", positions=[o, h]), 0, [1.0, 0.0]


def _ooh():
    """*OOH（O で結合。O-O-H は ANGLE_HOO_DEG）"""
    o1 = np.array([0.0, 0.0, 0.0])
    tilt = (180.0 - ANGLE_DEG) * DEG2RAD
    o2 = o1 + R_OO_PEROXIDE * np.array([np.sin(tilt), 0.0, np.cos(tilt)])
    # O-O-H = ANGLE_HOO_DEG。H は表面から遠い側（z が大きい側）に置く
    h = _bent_h(o2, o1, ANGLE_HOO_DEG, o1 - np.array([0.0, 0.0, 10.0]))
    return Atoms("OOH", positions=[o1, o2, h]), 0, [1.0, 0.0, 0.0]


def _cooh():
    """*COOH（C で結合。C-O-H は ANGLE_HOC_DEG）"""
    c = np.array([0.0, 0.0, 0.0])
    tilt1 = (180.0 - ANGLE_DEG) * DEG2RAD
    o_double = c + R_CO_DOUBLE * np.array([np.sin(tilt1), 0.0, np.cos(tilt1)])
    o_single = c + R_CO_SINGLE * np.array([-np.sin(tilt1), 0.0, np.cos(tilt1)])
    # C-O-H = ANGLE_HOC_DEG。H は表面から遠い側（z が大きい側。C=O に対して cis）に置く。
    # trans の位置では H が結合原子の C と同じ高さ（表面の原子の約 1.8 Å 上）になる
    h = _bent_h(o_single, c, ANGLE_HOC_DEG, c - np.array([0.0, 0.0, 10.0]))
    return (Atoms("CO2H", positions=[c, o_double, o_single, h]), 0,
            [1.0, 0.0, 0.0, 0.0])


ADSORBATE_BUILDERS = {"CO2": _co2, "COOH": _cooh, "CO": _co, "H": _h,
                      "OH": _oh, "O": _o, "OOH": _ooh}
ADSORBATE_ORDER = ["CO2", "COOH", "CO", "H", "OH", "O", "OOH"]
ADSORBATE_REACTION = {"CO2": "CO2RR", "COOH": "CO2RR", "CO": "CO2RR",
                      "H": "HER", "OH": "OER", "O": "OER", "OOH": "OER"}
# 孤立した分子として開殻のもの（上の初期磁気モーメントが 0 でない）
RADICAL_ADSORBATES = {"COOH", "H", "OH", "O", "OOH"}


def build_adsorbate(name):
    """
    吸着種の構造を作る

    Parameters
    ----------
    name : str
        吸着種の名前（ADSORBATE_ORDER のどれか）

    Returns
    -------
    atoms : ase.Atoms
        吸着種（表面に結合する原子が原点、残りは +z 側）
    anchor_idx : int
        表面に結合する原子の番号
    magmoms : list of float
        初期磁気モーメント
    """
    if name not in ADSORBATE_BUILDERS:
        raise ValueError(f"unknown adsorbate {name!r}; valid: "
                         f"{ADSORBATE_ORDER}")
    return ADSORBATE_BUILDERS[name]()


# --------------------------------------------------------------------------
# leash（吸着種をつなぎとめる拘束）
# --------------------------------------------------------------------------

D_ADS_LOW = 1.0     # 結合原子とサイトの各原子の距離の下限 [Å]
D_ADS_HIGH = 2.0    # 同じく上限 [Å]
BOND_TOL_FRAC = 0.10  # 吸着種の中の結合長の窓の幅（結合長に対する割合）
ADS_LEASH_K_EV_ANG2 = 20.0  # leash の力の定数 [eV/Å^2]


def _window(target, frac=BOND_TOL_FRAC):
    """結合長 target の前後 frac の割合の窓 (下限, 上限) を返す"""
    return (target * (1.0 - frac), target * (1.0 + frac))


# 吸着種の中の結合の窓 (i, j, 下限, 上限)。i, j は build_adsorbate(name) の原子の番号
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
    """
    原子間距離を窓の中に保つ拘束（両側の調和ポテンシャル）

    (i, j, low, high) の組ごとに、最小像の距離 d が [low, high] の外にあるときだけ
    力 k * (d - 端) が働き、エネルギー 0.5 * k * (d - 端)^2 が加わる。
    記録するエネルギーにはこの項を含めない（model_energy）
    """

    def __init__(self, pairs, k=ADS_LEASH_K_EV_ANG2):
        """
        Parameters
        ----------
        pairs : list of tuple
            (i, j, low, high)。原子番号 i, j と距離の窓 [Å]
        k : float
            力の定数 [eV/Å^2]
        """
        self.pairs = [(int(i), int(j), float(lo), float(hi))
                      for (i, j, lo, hi) in pairs]
        self.k = float(k)

    def get_removed_dof(self, atoms):
        """ASE の拘束に必要なメソッド（自由度は減らさない）"""
        return 0

    def adjust_positions(self, atoms, newpositions):
        """ASE の拘束に必要なメソッド（位置は変えない）"""
        pass

    def adjust_momenta(self, atoms, momenta):
        """ASE の拘束に必要なメソッド（運動量は変えない）"""
        pass

    def _mic(self, atoms):
        """各組の最小像のベクトルと距離を返す"""
        pos = atoms.get_positions()
        vecs = np.array([pos[j] - pos[i] for (i, j, _, _) in self.pairs])
        return find_mic(vecs, atoms.get_cell(), atoms.get_pbc())

    @staticmethod
    def _excess(d, lo, hi):
        """窓からのはみ出し（上にはみ出せば d - hi、下なら d - lo、窓の中なら 0）を返す"""
        if d > hi:
            return d - hi
        if d < lo:
            return d - lo
        return 0.0

    def adjust_forces(self, atoms, forces):
        """窓の外にある組に、窓へ引き戻す力を加える"""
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
        """拘束のエネルギーを返す"""
        if not self.pairs:
            return 0.0
        _, lengths = self._mic(atoms)
        return float(sum(0.5 * self.k * self._excess(d, lo, hi) ** 2
                         for (_, _, lo, hi), d in zip(self.pairs, lengths)))

    def max_strain(self, atoms):
        """窓の端からのはみ出しの最大値を返す（すべて窓の中なら 0）"""
        if not self.pairs:
            return 0.0
        _, lengths = self._mic(atoms)
        return float(max(abs(self._excess(d, lo, hi))
                         for (_, _, lo, hi), d in zip(self.pairs, lengths)))

    # todict() は持たない: ASE は、すべての拘束に todict() があるときだけ trajectory に拘束を
    # 書き、ASE に無い名前の拘束を読み戻すと ValueError になる。todict() が無ければ
    # trajectory（relax.traj, .gpw）は拘束なしで書かれ、読める状態が保たれる。FixAtoms と
    # leash は、吸着構造の情報ファイル（04_adsorption_sites.py が作る）から付け直す

    def copy(self):
        """同じ内容の拘束を返す"""
        return BondWindowLeash(self.pairs, self.k)


class ZWindowTether:
    """
    原子を基準の高さの近くに保つ拘束

    (i, z0, low, high) ごとに、dz = z - z0 が [low, high] の外にあるときだけ
    z 方向に力 k * (端 - dz) が働き、エネルギー 0.5 * k * (dz - 端)^2 が加わる
    （記録するエネルギーには含めない。model_energy）。
    BondWindowLeash と同じ理由で todict() は持たない
    """

    def __init__(self, entries, k):
        """
        Parameters
        ----------
        entries : list of tuple
            (i, z0, low, high)。原子番号 i、基準の高さ z0 [Å]、dz の窓 [Å]
        k : float
            力の定数 [eV/Å^2]
        """
        self.entries = [(int(i), float(z0), float(lo), float(hi))
                        for (i, z0, lo, hi) in entries]
        self.k = float(k)

    def get_removed_dof(self, atoms):
        """ASE の拘束に必要なメソッド（自由度は減らさない）"""
        return 0

    def adjust_positions(self, atoms, newpositions):
        """ASE の拘束に必要なメソッド（位置は変えない）"""
        pass

    def adjust_momenta(self, atoms, momenta):
        """ASE の拘束に必要なメソッド（運動量は変えない）"""
        pass

    def _excess(self, atoms):
        """各原子の窓からのはみ出しを返す"""
        z = atoms.positions[:, 2]
        return [BondWindowLeash._excess(z[i] - z0, lo, hi)
                for (i, z0, lo, hi) in self.entries]

    def adjust_forces(self, atoms, forces):
        """窓の外にある原子に、窓へ戻す z 方向の力を加える"""
        for (i, _, _, _), delta in zip(self.entries, self._excess(atoms)):
            forces[i, 2] -= self.k * delta

    def adjust_potential_energy(self, atoms):
        """拘束のエネルギーを返す"""
        return float(sum(0.5 * self.k * d ** 2 for d in self._excess(atoms)))

    def max_strain(self, atoms):
        """窓の端からのはみ出しの最大値を返す（すべて窓の中なら 0）"""
        return float(max((abs(d) for d in self._excess(atoms)), default=0.0))

    def copy(self):
        """同じ内容の拘束を返す"""
        return ZWindowTether(self.entries, self.k)


class LayerRestraint:
    """
    壊れた助触媒層の形を保つ拘束（内容は layers.py の restraint_spec で作る）

    助触媒を載せた直後の構造での層内の結合（陽イオン-O, O-H）と、O-O の最小距離の組に
    かける BondWindowLeash に、積層型の層の「部分の順番」の項を加えたもの。
    隣り合う部分 A（下）と B（上）について、B の原子 b が mean_z(A) + gap より下にあると
    E = 0.5 k (z_b - mean_z(A) - gap)^2 が加わり（反作用は A の原子に等分する）、
    A の原子 a が mean_z(B) - gap より上にあるときも同じ形の項が加わる。
    どの項も窓の外でだけ働き、そのエネルギーは記録するエネルギーに含めない（model_energy）。
    BondWindowLeash と同じ理由で todict() は持たない
    """

    def __init__(self, bond_pairs, oo_pairs, groups, gap, k):
        """
        Parameters
        ----------
        bond_pairs : list
            層内の結合の (i, j, low, high)
        oo_pairs : list
            O-O の組の (i, j, low, high)
        groups : list of list
            積層型の層の部分ごとの原子番号（下から順）
        gap : float
            部分の順番の拘束で保つ高さの差 [Å]
        k : float
            力の定数 [eV/Å^2]
        """
        self.bond_pairs = [list(p) for p in bond_pairs]
        self.oo_pairs = [list(p) for p in oo_pairs]
        self.groups = [[int(i) for i in g] for g in groups]
        self.gap = float(gap)
        self.k = float(k)
        self.leash = BondWindowLeash(self.bond_pairs + self.oo_pairs, self.k)

    @classmethod
    def from_spec(cls, spec):
        """restraint_spec / to_spec の辞書から拘束を作る"""
        return cls(spec["bond_pairs"], spec["oo_pairs"], spec["groups"],
                   spec["gap"], spec["k"])

    def to_spec(self):
        """拘束の内容を JSON に書ける辞書にする"""
        return {"bond_pairs": self.bond_pairs, "oo_pairs": self.oo_pairs,
                "groups": self.groups, "gap": self.gap, "k": self.k}

    def get_removed_dof(self, atoms):
        """ASE の拘束に必要なメソッド（自由度は減らさない）"""
        return 0

    def adjust_positions(self, atoms, newpositions):
        """ASE の拘束に必要なメソッド（位置は変えない）"""
        pass

    def adjust_momenta(self, atoms, momenta):
        """ASE の拘束に必要なメソッド（運動量は変えない）"""
        pass

    def _order(self, atoms):
        """部分の順番の項の (エネルギー, z 方向の力, 最大のはみ出し) を返す"""
        z = atoms.positions[:, 2]
        fz = np.zeros(len(atoms))
        e, worst = 0.0, 0.0
        for a_idx, b_idx in zip(self.groups, self.groups[1:]):
            za, zb = z[a_idx].mean(), z[b_idx].mean()
            for b in b_idx:              # B の原子は A より上にとどまる
                d = z[b] - (za + self.gap)
                if d < 0.0:
                    e += 0.5 * self.k * d * d
                    fz[b] -= self.k * d
                    fz[a_idx] += self.k * d / len(a_idx)
                    worst = max(worst, -d)
            for a in a_idx:              # A の原子は B より下にとどまる
                d = z[a] - (zb - self.gap)
                if d > 0.0:
                    e += 0.5 * self.k * d * d
                    fz[a] -= self.k * d
                    fz[b_idx] += self.k * d / len(b_idx)
                    worst = max(worst, d)
        return e, fz, worst

    def adjust_forces(self, atoms, forces):
        """leash の力と、部分の順番の項の力を加える"""
        self.leash.adjust_forces(atoms, forces)
        if self.groups:
            forces[:, 2] += self._order(atoms)[1]

    def adjust_potential_energy(self, atoms):
        """拘束のエネルギーを返す"""
        e = self.leash.adjust_potential_energy(atoms)
        if self.groups:
            e += self._order(atoms)[0]
        return float(e)

    def max_strain(self, atoms):
        """どの項についても最大のはみ出し [Å] を返す（すべて窓の中なら 0）"""
        s = self.leash.max_strain(atoms)
        if self.groups:
            s = max(s, self._order(atoms)[2])
        return float(s)

    def copy(self):
        """同じ内容の拘束を返す"""
        return LayerRestraint(self.bond_pairs, self.oo_pairs, self.groups,
                              self.gap, self.k)


def adsorption_leash_pairs(name, site_atoms, anchor_abs, n_surface,
                           d_low=D_ADS_LOW, d_high=D_ADS_HIGH):
    """
    吸着構造にかける leash の組を作る

    Parameters
    ----------
    name : str
        吸着種の名前
    site_atoms : list of int
        吸着サイトの原子の番号（top: 1個、bridge: 2個、hollow: 3個）
    anchor_abs : int
        表面に結合する吸着種の原子の番号（構造全体での番号）
    n_surface : int
        表面の原子数（吸着種の中の番号をこの数だけずらす）
    d_low, d_high : float
        サイトの原子と結合原子の距離の窓 [Å]（どのサイトの原子にも同じ窓）

    Returns
    -------
    pairs : list of tuple
        サイトの原子ごとの (サイトの原子, 結合原子, d_low, d_high) と、
        吸着種の中の結合の窓（ADSORBATE_INTRA_BONDS）
    """
    pairs = [(int(s), int(anchor_abs), d_low, d_high) for s in site_atoms]
    for (li, lj, lo, hi) in ADSORBATE_INTRA_BONDS[name]:
        pairs.append((n_surface + li, n_surface + lj, lo, hi))
    return pairs


def model_energy(atoms):
    """拘束（leash）のエネルギーを含まないポテンシャルエネルギーを返す"""
    return float(atoms.get_potential_energy(apply_constraint=False))


# --------------------------------------------------------------------------
# 気体の基準と吸着エネルギー
# --------------------------------------------------------------------------

GAS_REFERENCES = ["CO2", "H2", "H2O"]
GAS_BOX_ANG = 14.0  # 気体の分子を入れる箱の1辺 [Å]


def build_gas_reference(name):
    """
    気体の基準の分子を作る

    孤立した CO2（直線）、H2、H2O（104.5 度）を1辺 GAS_BOX_ANG の箱の中央に置く
    （周期境界なし、磁気モーメント 0）
    """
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
    """
    吸着エネルギーを返す（基準は CO2(g), H2(g), H2O(g)。ZPE・エントロピー・-eU の項は含まない）

        *CO2 : * + CO2                -> *CO2
        *COOH: * + CO2 + 1/2 H2       -> *COOH
        *CO  : * + CO2 + H2           -> *CO + H2O
        *H   : * + 1/2 H2             -> *H
        *OH  : * + H2O                -> *OH + 1/2 H2
        *O   : * + H2O                -> *O + H2
        *OOH : * + 2 H2O              -> *OOH + 3/2 H2

    Parameters
    ----------
    name : str
        吸着種の名前
    e_combined : float
        吸着構造のエネルギー [eV]
    e_surface : float
        表面のエネルギー [eV]
    e_refs : dict
        気体の基準のエネルギー [eV]（キーは "CO2", "H2", "H2O"）

    Returns
    -------
    e_ads : float
        吸着エネルギー [eV]
    """
    co2, h2, h2o = e_refs["CO2"], e_refs["H2"], e_refs["H2O"]
    e_ref = {"CO2": co2, "COOH": co2 + 0.5 * h2, "CO": co2 + h2 - h2o,
             "H": 0.5 * h2, "OH": h2o - 0.5 * h2, "O": h2o - h2,
             "OOH": 2.0 * h2o - 1.5 * h2}[name]
    return e_combined - e_surface - e_ref
