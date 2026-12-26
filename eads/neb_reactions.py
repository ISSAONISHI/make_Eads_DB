# -*- coding: utf-8 -*-
# 表面反応（水の生成の2段階と O2 の解離）のエネルギー障壁を NEB 法と UMA で計算する

import glob
import os
import shutil
import sys

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111
from ase.constraints import FixAtoms
from ase.io import read

from . import adsorption_relax, adsorption_sites, calculators
from . import neb as nebmod
from .calculators import MAX_STEPS, UMA_FMAX, UMA_TASK, relax_with_route
from .paths import (STRUCTURE_DIR, read_csv, read_json, step_dir, write_csv,
                    write_json)

# 反応の定義。電極電位の無い中性のスラブ上の化学反応として扱う（プロトンと電子の移動を伴う
# 障壁は対象外。Chan and Norskov, J. Phys. Chem. Lett. 6, 2663 (2015)）。
# 番号は吸着種の原子の順番（base の原子、次に2つ目の原子）。
# base: 先に置く吸着種、mobile: 2つ目の原子、bound / separated: その状態で結合している原子の組、
# pair: 反応で生成または切断する結合、initial: 反応の始状態
REACTIONS = {
    "OH_formation": {"equation": "O* + H* -> OH*", "base": "O",
                     "mobile": "H", "bound": {(0, 1)}, "separated": set(),
                     "pair": (0, 1), "initial": "separated"},
    "H2O_formation": {"equation": "OH* + H* -> H2O*", "base": "OH",
                      "mobile": "H", "bound": {(0, 1), (0, 2)},
                      "separated": {(0, 1)}, "pair": (0, 2),
                      "initial": "separated"},
    "O2_dissociation": {"equation": "O2* -> 2 O*", "base": "O",
                        "mobile": "O", "bound": {(0, 1)},
                        "separated": set(), "pair": (0, 1),
                        "initial": "bound"},
}
BASE_BONDS = {"O": set(), "OH": {(0, 1)}}
# separated の状態の選び方（反応の initial ごと）
#   "closest_to_bound": 有効な候補のうち、bound の状態に最も近いもの（全原子の変位の2乗和の平方根が最小）。
#       経路に反応の1段階だけが入るようにするため。エネルギーが最も低い候補を選ぶと、bound の状態から遠い
#       候補が選ばれることがあり、表面上の拡散と反応が1本の経路に混ざって NEB が収束しない
#       （Rh(111) の OH + H -> H2O で、直線距離 4.8 Å に対して経路の長さが 21.5 Å になった）
#   "lowest_energy": 有効な候補のうち、エネルギーが最も低いもの（O2 の解離。bound の状態を separated の
#       状態から作るので、先に separated の状態を決める必要がある）
SEPARATED_SELECTION = {"separated": "closest_to_bound",
                       "bound": "lowest_energy"}
CR_METALS = ["Rh", "Au", "Ag"]
# Cr で修飾した表面とその元の金属（M, CrOx-on-M, Cr2O3-on-M, M-on-Cr2O3）
CR_FAMILY = [name for m in CR_METALS
             for name in (m, f"CrOx-on-{m}", f"Cr2O3-on-{m}",
                          f"{m}-on-Cr2O3")]
# 始状態と終状態の間で、固定していない表面原子がこれより大きく動いたら surface_changed とする [Å]
# （経路に表面の再配列が含まれ、障壁は反応だけのものではなくなる）
SURFACE_CHANGED_ANG = 1.0
VALIDATION_DIR = os.path.join(STRUCTURE_DIR, "neb_validation")
# 文献の DFT の障壁 [eV]。要旨や書誌情報に書かれた値で、本文は確認していない
# （汎関数・セル・被覆率が異なる。引用する前に論文を確認すること）:
#   Michaelides and Hu, J. Am. Chem. Soc. 123, 4235 (2001): Pt(111)
#   Wilke, Natoli and Cohen, J. Chem. Phys. 112, 9986 (2000): Rh(111), Pt(111)
#     （22 と 18 kcal/mol。プレプリントの要旨では Rh は約 20 kcal/mol）
LITERATURE = {
    ("Pt", "OH_formation"): "about 1.0 (Michaelides and Hu 2001); about "
                            "0.78 (Wilke et al. 2000)",
    ("Pt", "H2O_formation"): "about 0.2 (Michaelides and Hu 2001)",
    ("Rh", "OH_formation"): "about 0.95 (Wilke et al. 2000; about 0.87 in "
                            "the preprint abstract)",
}

SUMMARY_FIELDS = [
    "substrate", "surface", "cocatalyst", "reaction", "equation", "status",
    "detail", "Ea_forward_eV", "Ea_reverse_eV", "dE_eV", "saddle_image",
    "n_images", "neb_fmax_eV_ang", "steps_stage1", "steps_stage2",
    "pair_dist_initial_ang", "pair_dist_saddle_ang", "pair_dist_final_ang",
    "base_site", "separated_site", "separated_dist_ang",
    "n_separated_valid", "surface_max_disp_ang", "surface_changed", "model",
    "task", "elapsed_s", "literature_eV", "separated_selection",
    "separated_to_bound_ang", "separated_dE_vs_lowest_eV",
]


def check_neb_settings(uma_task, validation, reactions):
    """
    NEB の設定を確かめる（使えない設定なら終了する）

    Parameters
    ----------
    uma_task : str
        UMA のタスク。担持表面は oc22 で計算済みなので、oc22 以外は検証のときだけ使える
    validation : bool
        True なら清浄な金属表面での検証、False なら光触媒の担持表面
    reactions : list of str
        計算する反応の名前
    """
    unknown = [r for r in reactions if r not in REACTIONS]
    if unknown:
        sys.exit(f"neb_reactions {unknown}: 使える反応は {list(REACTIONS)} です")
    if not validation and uma_task != UMA_TASK:
        sys.exit(f"neb_uma_task = {uma_task!r}: 担持表面は {UMA_TASK} で"
                 f"計算されています。ほかのタスクは検証"
                 f"（neb_validation = True）のときだけ使えます")


# --------------------------------------------------------------------------
# 表面
# --------------------------------------------------------------------------

class Surface:
    """反応を計算する表面（拘束、サイトを作る原子、base の吸着種が最安定サイトにある構造）"""

    def __init__(self, substrate, name, cocatalyst, work, n_surface, fixed,
                 surface_cons, base):
        self.substrate = substrate
        self.name = name
        self.cocatalyst = cocatalyst
        self.work = work
        self.n = n_surface
        self.fixed = sorted(fixed)
        self.surface_cons = surface_cons
        self.base = base     # base(ads) -> (Atoms, info) または (None, 理由)

    def constrain(self, atoms):
        """構造に表面の拘束と周期境界条件を設定して返す"""
        atoms.set_constraint([FixAtoms(indices=self.fixed)]
                             + [c.copy() for c in self.surface_cons if c])
        atoms.pbc = True
        return atoms


def relax_state(ctx, atoms, work, name, calcs, force_threshold=UMA_FMAX,
                maximum_steps=MAX_STEPS, redo=False):
    """
    1つの状態（表面 + 吸着種）を緩和する

    Parameters
    ----------
    ctx : Surface
        表面
    atoms : ase.Atoms
        開始構造
    work : str
        計算のフォルダ
    name : str
        status.json に書く名前
    calcs : eads.calculators.Calculators
        計算機
    force_threshold : float
        緩和を終える力のしきい値 [eV/Å]
    maximum_steps : int
        緩和の最大ステップ数
    redo : bool
        True なら以前の結果を無視して計算し直す

    Returns
    -------
    st : dict
        緩和の結果（status.json の内容）
    final : ase.Atoms or None
        緩和後の構造。失敗したときは None
    """
    atoms = ctx.constrain(atoms.copy())
    st = relax_with_route(atoms, work, calcs, {"name": name},
                          fmax_uma=force_threshold, max_steps=maximum_steps,
                          redo=redo)
    final = os.path.join(work, "final.traj")
    if st["status"] in ("converged", "unconverged") and os.path.isfile(final):
        return st, read(final)
    return st, None


def site_list(surface_part, site_atoms):
    """原子 site_atoms の上の top / bridge / hollow サイトを返す（吸着サイトの列挙と同じ方法。
    原子どうしが隣接していない bridge と hollow は除く）"""
    sym = surface_part.get_chemical_symbols()
    sites, _ = adsorption_sites.enumerate_sites(surface_part,
                                                list(site_atoms))
    return [s for s in sites if adsorption_sites.site_shape(s, sym) != "drop"]


def add_at_site(atoms, symbol, site, n_surface, metal_set):
    """構造にサイト site の上の原子を1つ足して返す（高さは吸着構造を作るときと同じ規則で決め、
    ほかの原子から離れるまで持ち上げる）"""
    out = atoms.copy()
    out.set_constraint()
    z = adsorption_sites.anchor_height(site)[0]
    out += Atoms(symbol, positions=[[site["xy"][0], site["xy"][1], z]])
    nebmod.lift_until_clear(
        out, [len(out) - 1], n_surface,
        adsorption_sites.SEAT_DIST_ANG if metal_set else 1.5)
    return out


def surface_name(substrate, wanted):
    """
    助触媒の名前または表面の名前から、担持表面を探す

    Parameters
    ----------
    substrate : str
        光触媒の名前
    wanted : str
        助触媒の名前、または表面の名前

    Returns
    -------
    name : str or None
        表面の名前。見つからなければ None
    cocatalyst : str or None
        助触媒の名前
    """
    rows = read_csv(os.path.join(step_dir(substrate, "loaded_initial"),
                                 "manifest.csv"))
    for r in rows:
        if wanted in (r["cocatalyst"], r["name"]):
            return r["name"], r["cocatalyst"]
    return None, None


def loaded_surface(substrate, name, cocatalyst):
    """
    光触媒の担持表面を準備する（吸着サイトと吸着エネルギーの計算結果を使う）

    base の吸着種の構造は、吸着エネルギーの計算で最安定だったサイトの緩和後の構造。
    2つ目の原子を置くサイトは、そのサイトと同じ組の原子（Cr で修飾した表面では金属原子）から作る。
    拘束は吸着エネルギーの計算と同じ（FixAtoms、接合部と基板の距離の拘束、層の拘束）。
    ただし吸着種の拘束は付けない

    Parameters
    ----------
    substrate : str
        光触媒の名前
    name : str
        表面の名前
    cocatalyst : str
        助触媒の名前

    Returns
    -------
    surface : Surface or None
        表面。準備できなければ None
    reason : str
        準備できなかった理由
    """
    in_dir = os.path.join(step_dir(substrate, "ads_initial"), name)
    ads_dir = step_dir(substrate, "ads")
    bpath = os.path.join(ads_dir, "best_sites.csv")
    sites_path = os.path.join(in_dir, "sites.json")
    if not os.path.isfile(bpath) or not os.path.isfile(sites_path):
        return None, ("04_adsorption_sites.py / 05_adsorption_energy.py の"
                      "結果がありません")
    _, _, any_sidecar = adsorption_sites.built_source(in_dir)
    if any_sidecar is None:
        return None, "04_adsorption_sites.py の吸着構造がありません"
    sc0 = read_json(any_sidecar)
    src_dir = os.path.dirname(os.path.join(STRUCTURE_DIR,
                                           sc0["surface_source"]))
    surface_cons = adsorption_relax.surface_constraints(src_dir)
    best = {r["adsorbate"]: r for r in read_csv(bpath)
            if r["surface"] == name}
    site_sets = read_json(sites_path)["site_sets"]

    def base(ads):
        row = best.get(ads)
        if row is None:
            return None, f"no most stable site of {ads} in best_sites.csv"
        site = row["best_site"]
        final = os.path.join(ads_dir, name, ads, site, "final.traj")
        sc_path = os.path.join(in_dir, ads, f"{site}.json")
        if not os.path.isfile(final) or not os.path.isfile(sc_path):
            return None, f"{final} or its 03a sidecar not found"
        sc = read_json(sc_path)
        site_set = sc.get("site_set", "surface")
        return read(final), {"site": site, "site_set": site_set,
                             "site_atoms": site_sets[site_set]["atoms"],
                             "metal_set": site_set == "metal"}

    work = os.path.join(STRUCTURE_DIR, substrate, "neb", name)
    return Surface(substrate, name, cocatalyst, work, sc0["n_surface"],
                   sc0["fixed_indices"], surface_cons, base), ""


def validation_surface(metal, calcs, force_threshold=UMA_FMAX,
                       maximum_steps=MAX_STEPS, redo=False):
    """
    検証用の清浄な金属 fcc(111) 表面を作る（UMA の障壁を文献の DFT の値と比べるため）

    バルクの格子定数を UMA で緩和し、3 x 3 のセル・4層（下の2層を固定）・上下 10 Å ずつの真空の
    スラブを作って緩和する。base の吸着種は top / bridge / fcc / hcp サイトに置いて緩和し、
    最も安定なものを使う

    Parameters
    ----------
    metal : str
        fcc 金属の元素記号（例: 'Pt'）
    calcs : eads.calculators.Calculators
        計算機
    force_threshold : float
        スラブと吸着構造の緩和を終える力のしきい値 [eV/Å]
    maximum_steps : int
        スラブと吸着構造の緩和の最大ステップ数
    redo : bool
        True なら以前の結果を無視して計算し直す

    Returns
    -------
    surface : Surface or None
        表面。バルクまたはスラブの緩和が収束しなければ None
    reason : str
        準備できなかった理由
    """
    root = os.path.join(VALIDATION_DIR, calcs.uma_task, f"{metal}111")
    cell = bulk(metal, "fcc", cubic=True)
    st = relax_with_route(cell, os.path.join(root, "bulk"), calcs,
                          {"name": f"{metal} bulk"},
                          cell_mask=[True, True, True, False, False, False],
                          redo=redo)
    if st["status"] != "converged":
        return None, f"バルクの緩和が {st['status']}"
    a = float(np.mean(read(os.path.join(root, "bulk", "final.traj"))
                      .cell.lengths()))
    slab = fcc111(metal, size=(3, 3, 4), a=a, vacuum=10.0)
    slab.pbc = True
    tags = slab.get_tags()
    n = len(slab)
    fixed = [int(i) for i in np.where(tags >= 3)[0]]
    top = [int(i) for i in np.where(tags == 1)[0]]
    second = [int(i) for i in np.where(tags == 2)[0]]
    ctx = Surface("validation", f"{metal}111", metal, root, n, fixed,
                  (None, None, None), None)
    st, clean = relax_state(ctx, slab, os.path.join(root, "surface"),
                            f"{metal}111/surface", calcs,
                            force_threshold=force_threshold,
                            maximum_steps=maximum_steps, redo=redo)
    if clean is None or st["status"] != "converged":
        return None, f"清浄なスラブの緩和が {st['status']}"
    print(f"\n=== {metal}(111): a = {a:.4f} A (UMA {calcs.uma_task}), "
          f"{n} 原子, 清浄なスラブ E = {st['energy_eV']:.4f} eV", flush=True)
    cache = {}

    def site_classes():
        out = {}
        for s in site_list(clean, top):
            kind = s["type"]
            if kind == "hollow":
                below = min(nebmod.lateral_distance(
                    clean, s["xy"], clean.positions[j, :2]) for j in second)
                kind = "hcp" if below < 0.5 else "fcc"
            out.setdefault(kind, s)
        return out

    def base(ads):
        if ads in cache:
            return cache[ads]
        results = []
        for kind, s in site_classes().items():
            start = add_at_site(clean, "O", s, n, False)
            if ads == "OH":
                start += Atoms("H", positions=[nebmod.oh_h_position(start,
                                                                    n)])
            st, fin = relax_state(
                ctx, start, os.path.join(root, "base", ads, kind),
                f"{metal}111/{ads}/{kind}", calcs,
                force_threshold=force_threshold, maximum_steps=maximum_steps,
                redo=redo)
            reason = (nebmod.check_state(fin, n, BASE_BONDS[ads])
                      if fin is not None else st.get("failure") or "failed")
            print(f"  base {ads:2s} {kind:6s} {st['status']:11s} "
                  f"E={st.get('energy_eV')}"
                  + (f"  [{reason}]" if reason else ""), flush=True)
            if st["status"] == "converged" and not reason:
                results.append((st["energy_eV"], kind, fin))
        if not results:
            cache[ads] = (None, f"no valid {ads} structure")
        else:
            e, kind, fin = min(results, key=lambda x: x[0])
            cache[ads] = (fin, {"site": kind, "site_set": "surface",
                                "site_atoms": top, "metal_set": False})
        return cache[ads]

    ctx.base = base
    return ctx, ""


# --------------------------------------------------------------------------
# 1つの反応
# --------------------------------------------------------------------------

def run_reaction(ctx, reaction, calcs, number_of_neighbour_sites=4,
                 minimum_site_distance=1.5, maximum_site_distance=3.6,
                 number_of_images=nebmod.DEFAULT_IMAGES,
                 spring_constant=nebmod.DEFAULT_K,
                 neb_force_threshold=nebmod.DEFAULT_FMAX,
                 neb_force_threshold_stage1=nebmod.DEFAULT_FMAX_PRE,
                 neb_maximum_steps_stage1=nebmod.DEFAULT_STEPS_PRE,
                 neb_maximum_steps=nebmod.DEFAULT_STEPS,
                 force_threshold=UMA_FMAX, maximum_steps=MAX_STEPS,
                 redo=False):
    """
    1つの表面で1つの反応の両端の状態を作って緩和し、NEB で障壁を計算する
    （結果は <表面のフォルダ>/<反応>/status.json）

    両端の状態（どれも吸着種の拘束なしで緩和する）:
        base       base の吸着種（O, OH, O）が最安定サイトにある構造
        separated  base + 2つ目の原子（H, H, O）を近くのサイトに置いた構造。base の原子からの
                   面内距離が minimum_site_distance〜maximum_site_distance のサイトを近い順に
                   number_of_neighbour_sites 個まで試す（同じ種類で距離の差が 0.1 Å 以内の
                   サイトは1つと数える）。離れたまま収束した候補のうち、O + H -> OH と
                   OH + H -> H2O では bound の状態に最も近いもの、O2 の解離ではエネルギーが
                   最も低いものを使う（SEPARATED_SELECTION の説明を参照）
        bound      OH: base の O に H を付ける。H2O: base の OH の O に2つ目の H を付ける
                   （H-O-H 104.5 度）。O2: separated の2つの O の中間に横向きの O2
                   （O-O 1.25 Å）を置く
    状態が有効である条件: 吸着種の原子がその状態のとおりに結合している（結合: 距離が共有結合半径の
    和の 1.2 倍未満）、表面の O / H と結合していない、表面から 3 Å（生成物の H2O は物理吸着なので
    4 Å）より離れた断片が無い。
    O2 が緩和中に2つの O に分かれたら status は "spontaneous"（この開始構造からは分子状の O2 の
    状態が得られず、障壁は無い。分子状の状態が全く無いことの証明ではない）。
    NEB は eads/neb.py の run_neb（UMA のみ。エネルギーに拘束の項は含めない）。
    完了済みの反応は飛ばす（redo=True で計算し直す）。中断した NEB は band.traj から再開し、
    "unconverged" の NEB は neb_maximum_steps が実行済みのステップ数より大きければ続きから計算する

    Parameters
    ----------
    ctx : Surface
        表面（loaded_surface または validation_surface の結果）
    reaction : str
        反応の名前（REACTIONS のキー）
    calcs : eads.calculators.Calculators
        計算機
    number_of_neighbour_sites : int
        2つ目の原子を置いてみるサイトの数
    minimum_site_distance, maximum_site_distance : float
        2つ目の原子を置くサイトの、base の原子からの面内距離の範囲 [Å]
    number_of_images : int
        NEB の中間イメージの数
    spring_constant : float
        NEB のばね定数 [eV/Å^2]
    neb_force_threshold : float
        NEB を終える力のしきい値 [eV/Å]
    neb_force_threshold_stage1 : float
        第1段階（climbing image なし）を終える力のしきい値 [eV/Å]
    neb_maximum_steps_stage1 : int
        第1段階の最大ステップ数
    neb_maximum_steps : int
        第2段階（climbing image あり）の最大ステップ数
    force_threshold : float
        両端の状態の緩和を終える力のしきい値 [eV/Å]
    maximum_steps : int
        両端の状態の緩和の最大ステップ数
    redo : bool
        True なら以前の結果を無視して計算し直す

    Returns
    -------
    out : dict
        反応の結果（status.json の内容）
    """
    spec = REACTIONS[reaction]
    n = ctx.n
    work = os.path.join(ctx.work, reaction)
    status_path = os.path.join(work, "status.json")
    if os.path.isfile(status_path) and not redo:
        old = read_json(status_path)
        more = old.get("status") == "unconverged" and \
            neb_maximum_steps > (old.get("steps_stage2") or 0)
        outdated = old.get("separated_selection") != \
            SEPARATED_SELECTION[spec["initial"]]
        if outdated:
            # 以前の選び方で計算した結果: 両端の状態の緩和は再利用し、NEB は最初からやり直す
            print(f"[redo] {ctx.name} {reaction}: separated の状態の選び方が"
                  f"変わったので NEB を計算し直します", flush=True)
            shutil.rmtree(os.path.join(work, "neb"), ignore_errors=True)
        elif old.get("status") not in ("running", "failed") and not more:
            print(f"[skip] {ctx.name} {reaction}: {old.get('status')}",
                  flush=True)
            return old
    os.makedirs(work, exist_ok=True)
    out = {"substrate": ctx.substrate, "surface": ctx.name,
           "cocatalyst": ctx.cocatalyst, "reaction": reaction,
           "equation": spec["equation"], "status": "running", "detail": "",
           "model": calcs.uma_model, "task": calcs.uma_task,
           "separated_selection": SEPARATED_SELECTION[spec["initial"]]}
    print(f"\n--- {ctx.name}: {reaction} ({spec['equation']})", flush=True)

    def finish(status, detail=""):
        out.update({"status": status, "detail": detail})
        write_json(status_path, out)
        print(f"  -> {status}" + (f": {detail}" if detail else ""),
              flush=True)
        return out

    base, binfo = ctx.base(spec["base"])
    if base is None:
        return finish("no_base_site", binfo)
    out["base_site"] = binfo["site"]
    reason = nebmod.check_state(base, n, BASE_BONDS[spec["base"]])
    if reason:
        return finish("no_base_site", f"base {spec['base']}: {reason}")
    try:
        sites = site_list(base[:n], binfo["site_atoms"])
    except Exception as exc:
        return finish("no_separated_state",
                      f"sites: {type(exc).__name__}: {exc}")

    # separated の状態: 2つ目の原子を近くのサイトに置く
    cands = []
    near = nebmod.neighbour_sites(base, sites, base.positions[n, :2],
                                  minimum_site_distance,
                                  maximum_site_distance,
                                  number_of_neighbour_sites)
    for k, (d, s) in enumerate(near, start=1):
        start = add_at_site(base, spec["mobile"], s, n, binfo["metal_set"])
        st, fin = relax_state(ctx, start,
                              os.path.join(work, f"separated_{k}"),
                              f"{ctx.name}/{reaction}/separated_{k}", calcs,
                              force_threshold=force_threshold,
                              maximum_steps=maximum_steps, redo=redo)
        reason = (nebmod.check_state(fin, n, spec["separated"])
                  if fin is not None else st.get("failure") or "failed")
        if st["status"] != "converged" and not reason:
            reason = st["status"]
        label = f"{s['type']}@{'-'.join(str(i) for i in s['atoms'])}"
        print(f"  separated_{k} ({label}, {d:.2f} A) {st['status']:11s} "
              f"E={st.get('energy_eV')}"
              + (f"  [{reason}]" if reason else ""), flush=True)
        if not reason:
            cands.append((st["energy_eV"], k, label, d, fin))
    out["n_separated_valid"] = len(cands)
    if not cands:
        return finish("no_separated_state",
                      f"none of {len(near)} neighbouring sites gave a "
                      f"separated state")
    # O2 の解離では bound の状態を separated の状態から作るので、ここでエネルギーが最も低い候補に決める。
    # ほかの反応では bound の状態を緩和したあとで、それに最も近い候補を選ぶ
    separated = min(cands, key=lambda x: x[0])[4]

    # bound の状態
    if reaction == "OH_formation":
        start = base.copy()
        start.set_constraint()
        start += Atoms("H", positions=[nebmod.oh_h_position(base, n)])
    elif reaction == "H2O_formation":
        start = base.copy()
        start.set_constraint()
        start += Atoms("H", positions=[nebmod.water_h_position(base, n,
                                                               n + 1)])
    else:
        start = separated.copy()
        start.set_constraint()
        pa, pb = nebmod.o2_positions(separated, n, n + 1)
        start.positions[n], start.positions[n + 1] = pa, pb
        nebmod.lift_until_clear(start, [n, n + 1], n,
                                adsorption_sites.SEAT_DIST_ANG)
    st, bound = relax_state(ctx, start, os.path.join(work, "bound"),
                            f"{ctx.name}/{reaction}/bound", calcs,
                            force_threshold=force_threshold,
                            maximum_steps=maximum_steps, redo=redo)
    attached = nebmod.ATTACHED_MOLECULE_ANG \
        if reaction == "H2O_formation" else None
    reason = (nebmod.check_state(bound, n, spec["bound"], attached)
              if bound is not None else st.get("failure") or "failed")
    if st["status"] != "converged" and not reason:
        reason = st["status"]
    print(f"  bound {st['status']:11s} E={st.get('energy_eV')}"
          + (f"  [{reason}]" if reason else ""), flush=True)
    if reason and reaction == "O2_dissociation" and bound is not None \
            and st["status"] == "converged" and \
            not nebmod.check_state(bound, n, spec["separated"]):
        # 表面に置いた O2 が緩和中に2つの O に分かれた:
        # この開始構造からは分子状の状態が得られず、障壁は無い
        out.update({"pair_dist_final_ang": float(bound.get_distance(
            n, n + 1, mic=True))})
        return finish("spontaneous",
                      "O2 separates into 2 O during the relaxation of the "
                      "bound state (no molecular state from this start)")
    if reason:
        return finish("bound_state_invalid", reason)

    e_low = min(c[0] for c in cands)
    if SEPARATED_SELECTION[spec["initial"]] == "closest_to_bound":
        chosen = min(cands, key=lambda x:
                     nebmod.configuration_distance(x[4], bound))
    else:
        chosen = min(cands, key=lambda x: x[0])
    e_sep, k, label, d, separated = chosen
    out.update({"separated_site": f"separated_{k} ({label})",
                "separated_dist_ang": d,
                "separated_to_bound_ang":
                    nebmod.configuration_distance(separated, bound),
                "separated_dE_vs_lowest_eV": e_sep - e_low})
    print(f"  separated_{k} を使用（bound の状態までの直線距離 "
          f"{out['separated_to_bound_ang']:.2f} A, 最もエネルギーの低い"
          f"候補より {out['separated_dE_vs_lowest_eV']:+.3f} eV）",
          flush=True)

    initial, final = (separated, bound) if spec["initial"] == "separated" \
        else (bound, separated)
    disp = nebmod.surface_displacement(initial, final, n, ctx.fixed)
    out.update({"surface_max_disp_ang": disp,
                "surface_changed": disp > SURFACE_CHANGED_ANG})
    pair = (n + spec["pair"][0], n + spec["pair"][1])
    st = nebmod.run_neb(
        initial, final, ctx.constrain, calcs.uma(),
        os.path.join(work, "neb"), pair=pair, n_images=number_of_images,
        k=spring_constant, fmax=neb_force_threshold,
        fmax_pre=neb_force_threshold_stage1,
        steps_pre=neb_maximum_steps_stage1, steps=neb_maximum_steps,
        grad_context=lambda: calculators._no_grad(True), redo=redo,
        info={"name": f"{ctx.name}/{reaction}"})
    if st["status"] == "failed":
        return finish("failed", st.get("failure") or "")
    out.update({key: st.get(key) for key in (
        "Ea_forward_eV", "Ea_reverse_eV", "dE_eV", "saddle_image",
        "neb_fmax_eV_ang", "steps_stage1", "steps_stage2",
        "pair_dist_initial_ang", "pair_dist_saddle_ang",
        "pair_dist_final_ang", "elapsed_s")})
    out["n_images"] = number_of_images
    res = finish(st["status"],
                 "surface changed between the end points" if
                 out["surface_changed"] else "")
    print(f"     Ea = {out['Ea_forward_eV']:.3f} eV（逆反応 "
          f"{out['Ea_reverse_eV']:.3f} eV）, dE = {out['dE_eV']:+.3f} eV, "
          f"鞍点のイメージ {out['saddle_image']}, 鞍点での結合距離 "
          f"{out['pair_dist_saddle_ang']:.2f} A", flush=True)
    return res


def summarize(root, path, literature=False):
    """
    反応ごとの結果（<root>/<表面>/<反応>/status.json）を1つの表にまとめて保存し、表示する

    Parameters
    ----------
    root : str
        表面のフォルダが並ぶフォルダ
    path : str
        保存先（CSV）
    literature : bool
        True なら文献の障壁（LITERATURE）の列を埋める
    """
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "*", "*", "status.json"))):
        s = read_json(p)
        if "reaction" not in s:
            continue
        if literature:
            s["literature_eV"] = LITERATURE.get((s.get("cocatalyst"),
                                                 s["reaction"]), "")
        rows.append({k: s.get(k, "") for k in SUMMARY_FIELDS})
    if not rows:
        return
    write_csv(path, rows, SUMMARY_FIELDS)
    print(f"\nまとめ（{len(rows)} 反応） -> {path}")
    for r in rows:
        ea = r["Ea_forward_eV"]
        print(f"  {r['surface']:28s} {r['reaction']:16s} {r['status']:20s} "
              + (f"Ea {float(ea):.3f} eV, dE {float(r['dE_eV']):+.3f} eV"
                 if ea not in ("", None) else str(r["detail"])[:60])
              + (f"   [文献: {r['literature_eV']}]"
                 if r.get("literature_eV") else ""))


def summarize_loaded_surfaces(substrate):
    """光触媒の担持表面の NEB の結果をまとめる（structure/<光触媒>/neb/summary.csv。
    06_features.py が読む）"""
    root_glob = os.path.join(STRUCTURE_DIR, substrate, "neb")
    summary = os.path.join(root_glob, "summary.csv")
    summarize(root_glob, summary)


def summarize_validation():
    """検証の NEB の結果を、UMA のタスクごと（structure/neb_validation/<タスク>/summary.csv）と
    全タスク（structure/neb_validation/summary.csv。文献の値つき）にまとめる"""
    root_glob = os.path.join(VALIDATION_DIR, "*")
    summary = os.path.join(VALIDATION_DIR, "summary.csv")
    for d in sorted(glob.glob(root_glob)):
        if os.path.isdir(d):
            summarize(d, os.path.join(d, "summary.csv"), literature=True)
    rows = []
    for d in sorted(glob.glob(root_glob)):
        f = os.path.join(d, "summary.csv")
        if os.path.isfile(f):
            rows += read_csv(f)
    if rows:
        write_csv(summary, rows, SUMMARY_FIELDS)
        print(f"\n全タスク -> {summary}")
