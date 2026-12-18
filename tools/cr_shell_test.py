# -*- coding: utf-8 -*-
# Cr 酸化物の層で金属を覆いきった Cr 修飾表面を作り、緩和するテスト用の道具
# （本番の structure/<光触媒>/ と DB には触れない。結果は structure/cr_shell_test/ に保存する）
# 使い方（uma_env）: python tools\cr_shell_test.py
#                    python tools\cr_shell_test.py --substrates NaTaO3 SrTiO3 --metals Rh
#                    python tools\cr_shell_test.py --build-only
#                    python tools\cr_shell_test.py --summary-only

import argparse
import os
import sys

import numpy as np
from ase import Atoms
from ase.io import read, write

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eads import layers, paths  # noqa: E402
from eads import substrates as cfg  # noqa: E402
from eads.cocatalyst_build import (build_grid_oxide_layer,  # noqa: E402
                                   build_metal_layer, load_substrate, merge,
                                   seat_layer_z)
from eads.paths import (read_csv, read_json, sidecar_path,  # noqa: E402
                        step_dir, write_csv, write_json)
import settings  # noqa: E402

TEST_ROOT = os.path.join(paths.STRUCTURE_DIR, "cr_shell_test")  # テストの結果を置くフォルダ
# 殻の層の組成: 名前 -> (陽イオン, 陽イオン1個あたりの O の数, H の数)（格子状の酸化物の層として作る）
SHELLS = {
    "Cr2O3": ("Cr", 3.0 / 2.0, 0.0),   # Cr:O = 2:3
    "CrOOH": ("Cr", 2.0, 1.0),         # Cr:O:H = 1:2:1（水和した Cr(III) 酸化物）
}
CR_METALS = ["Rh", "Au", "Ag"]
LATERAL_COVER_ANG = 2.0   # 金属原子の真上からこの距離 [Å] 以内に殻の原子があれば「覆われている」とする
FIELDS = ["substrate", "name", "metal", "shell", "shell_layers", "n_atoms",
          "layer_formula", "metal_strain_max_pct", "contact_ratio_min",
          "status", "relax_route", "steps", "energy_eV", "fmax_eV_ang",
          "n_metal", "n_metal_exposed_initial", "n_metal_exposed_final",
          "n_crossings", "n_oo_bonds", "n_detached", "detached", "collapsed",
          "max_dz_ang", "warnings"]


def shell_name(shell, metal, n_layers):
    """表面の名前（例: Cr2O3shell-on-Rh、2層なら Cr2O3shell2-on-Rh）を返す"""
    return f"{shell}shell{'' if n_layers == 1 else n_layers}-on-{metal}"


def build_shell_layer(metal, shell, n_layers, slab, cell2d):
    """
    金属の fcc(100) 単原子層を、格子状の Cr 酸化物の層 n_layers 枚で覆った層を作る

    金属の層は本番の Cr 修飾表面と同じもの（build_metal_layer）。殻は本番の Cr2O3 と同じ
    作り方の格子状の層（build_grid_oxide_layer。Cr を格子に並べ、O を Cr の間のブリッジに置く）を
    面内いっぱいに敷く。各部品は、それより下にあるものすべての上に順に載せる

    Parameters
    ----------
    metal : str
        中の金属（Rh, Au, Ag）
    shell : str
        殻の組成（SHELLS のキー）
    n_layers : int
        殻の層の数（1 または 2）
    slab : ase.Atoms
        光触媒のスラブ
    cell2d : numpy.array
        光触媒の面内のセル（2 x 2）

    Returns
    -------
    layer : ase.Atoms
        スラブに載せた位置にある層（金属、殻の順）
    info : dict
        層の情報（layers.parts_of が読む n_lower / n_middle / n_upper を含む）
    contact : float
        最も近い原子対の距離 / 共有結合半径の和（各部品の最小値）
    """
    m_layer, mi = build_metal_layer(metal, cell2d)
    parts, infos = [m_layer], [mi]
    for _ in range(n_layers):
        oxide, oi = build_grid_oxide_layer(shell, cell2d, spec=SHELLS[shell])
        parts.append(oxide)
        infos.append(oi)
    keys = ["lower", "upper"] if n_layers == 1 else ["lower", "middle", "upper"]
    below = slab.copy()
    below.set_constraint()
    layer, contacts, info = None, [], {}
    for key, part, part_info in zip(keys, parts, infos):
        part.set_cell(below.cell)
        part.pbc = below.pbc
        part, c = seat_layer_z(below, part)
        contacts.append(c)
        below += part
        layer = part.copy() if layer is None else layer + part
        info[key] = part_info
        info[f"n_{key}"] = len(part)
    info = {"type": f"M monolayer + {n_layers} full {shell} grid layer(s)",
            "metal": metal, "shell": shell, "shell_layers": n_layers, **info,
            "strain_pct": mi.get("strain_pct")}
    return layer, info, min(contacts)


def exposed_metal(atoms, sidecar):
    """
    殻に覆われていない金属原子の数を返す

    金属原子の真上（それより高い位置）に、面内の距離 LATERAL_COVER_ANG 以内の殻の原子が
    1つもなければ「露出している」とする（面内は最近接の周期像で測る）

    Returns
    -------
    n_metal : int
        金属原子の数
    n_exposed : int
        露出している金属原子の数
    """
    n_slab = sidecar["n_slab"]
    n_m = sidecar["layer"]["n_lower"]
    metal_idx = list(range(n_slab, n_slab + n_m))
    shell_idx = list(range(n_slab + n_m, len(atoms)))
    cell2d = np.array(atoms.cell)[:2, :2]
    pos = atoms.positions
    n_exposed = 0
    for i in metal_idx:
        d = pos[shell_idx, :2] - pos[i, :2]
        frac = np.linalg.solve(cell2d.T, d.T).T
        frac -= np.round(frac)
        lateral = np.linalg.norm(frac @ cell2d, axis=1)
        above = pos[shell_idx, 2] > pos[i, 2]
        if not np.any(above & (lateral < LATERAL_COVER_ANG)):
            n_exposed += 1
    return len(metal_idx), n_exposed


def build(substrate, metals, shells, n_layers):
    """
    1つの光触媒について、殻で覆った表面の初期構造を
    structure/cr_shell_test/<光触媒>/loaded_initial/ に作る

    光触媒のスラブは本番の structure/<光触媒>/slab/ の緩和済みのものを読む

    Returns
    -------
    names : list of str
        作った構造の名前
    """
    conf = cfg.get(substrate)
    vacuum = float(conf["slab"]["vacuum_total_ang"])
    smanifest = os.path.join(step_dir(substrate, "slab_initial"),
                             "manifest.csv")
    if not os.path.isfile(smanifest):
        print(f"[skip] {substrate}: {smanifest} がありません")
        return []
    built = []
    for slab_name in [r["name"] for r in read_csv(smanifest)]:
        slab, slab_status = load_substrate(substrate, slab_name)
        if slab is None:
            continue
        cell2d = np.array(slab.cell)[:2, :2]
        out_dir = os.path.join(TEST_ROOT, substrate, "loaded_initial")
        os.makedirs(out_dir, exist_ok=True)
        for metal in metals:
            for shell in shells:
                cocat = shell_name(shell, metal, n_layers)
                layer, info, contact = build_shell_layer(metal, shell,
                                                         n_layers, slab,
                                                         cell2d)
                loaded, fixed = merge(slab, layer, vacuum)
                name = f"{slab_name}_{cocat}"
                write(os.path.join(out_dir, f"{name}.traj"), loaded)
                write(os.path.join(out_dir, f"{name}.cif"), loaded)
                n_slab = len(slab)
                strain = info.get("strain_pct")
                sidecar = {
                    "name": name, "substrate": substrate, "slab": slab_name,
                    "cocatalyst": cocat, "cocatalyst_type": "Cr-modified",
                    "slab_status_01b": slab_status.get("status"),
                    "n_slab": n_slab, "n_layer": len(loaded) - n_slab,
                    "layer_indices": list(range(n_slab, len(loaded))),
                    "fixed_indices": fixed,
                    "symbols": loaded.get_chemical_symbols(),
                    "layer": info, "contact_ratio_min": contact,
                    "layer_strain_max_pct": (max(abs(s) for s in strain)
                                             if strain else None),
                    "warnings": [], "vacuum_total_ang": vacuum,
                    "cell_lengths_ang": [float(x)
                                         for x in loaded.cell.lengths()]}
                write_json(sidecar_path(out_dir, name), sidecar)
                n_m, n_exp = exposed_metal(loaded, sidecar)
                print(f"  {name}: +{len(loaded) - n_slab} 原子 "
                      f"({loaded[n_slab:].get_chemical_formula()}), "
                      f"殻 {info['upper']['n_cation']} Cr / "
                      f"{info['upper']['n_O']} O / {info['upper']['n_H']} H"
                      f"（1 層あたり）, 露出した {metal} {n_exp} / {n_m}, "
                      f"最も近い原子対は共有結合半径の和の {contact:.3f} 倍")
                built.append(name)
        rows = [{"name": n, "substrate": substrate, "slab": slab_name,
                 "cocatalyst": read_json(sidecar_path(out_dir, n))
                 ["cocatalyst"]} for n in built]
        write_csv(os.path.join(out_dir, "manifest.csv"), rows,
                  ["name", "substrate", "slab", "cocatalyst"])
    return built


def summarise(substrate, names):
    """結果を表示し、structure/cr_shell_test/<光触媒>/summary.csv に保存する"""
    in_dir = os.path.join(TEST_ROOT, substrate, "loaded_initial")
    rows = []
    for name in names:
        sc = read_json(sidecar_path(in_dir, name))
        initial = read(os.path.join(in_dir, f"{name}.traj"))
        n_m, n_exp0 = exposed_metal(initial, sc)
        row = {"substrate": substrate, "name": name,
               "metal": sc["layer"]["metal"], "shell": sc["layer"]["shell"],
               "shell_layers": sc["layer"]["shell_layers"],
               "n_atoms": len(initial),
               "layer_formula": initial[sc["n_slab"]:].get_chemical_formula(),
               "metal_strain_max_pct": sc.get("layer_strain_max_pct"),
               "contact_ratio_min": sc.get("contact_ratio_min"),
               "n_metal": n_m, "n_metal_exposed_initial": n_exp0}
        work = os.path.join(TEST_ROOT, substrate, "loaded", name)
        st_path = os.path.join(work, "status.json")
        if os.path.isfile(st_path):
            st = read_json(st_path)
            row.update({k: st.get(k) for k in
                        ("status", "relax_route", "steps", "energy_eV",
                         "fmax_eV_ang", "max_dz_ang")})
            row["warnings"] = "; ".join(st.get("warnings") or [])
            final_path = os.path.join(work, "final.traj")
            if os.path.isfile(final_path):
                final = read(final_path)
                row["n_metal_exposed_final"] = exposed_metal(final, sc)[1]
                integ = layers.integrity(final, sc)
                row.update({k: integ[k] for k in
                            ("n_crossings", "n_oo_bonds", "n_detached",
                             "collapsed")})
                row["detached"] = " ".join(integ["detached"])
        rows.append(row)
    path = os.path.join(TEST_ROOT, substrate, "summary.csv")
    write_csv(path, rows, FIELDS)
    print(f"\n{substrate}: 緩和の結果")
    print(f"  {'name':38s} {'status':11s} {'steps':>5s} {'exposed':>9s} "
          f"{'cross':>5s} {'O-O':>4s} {'detach':>6s}")
    for r in rows:
        print(f"  {r['name']:38s} {str(r.get('status', '-')):11s} "
              f"{str(r.get('steps', '-')):>5s} "
              f"{r['n_metal_exposed_initial']}->"
              f"{r.get('n_metal_exposed_final', '-')}/{r['n_metal']:<3d} "
              f"{str(r.get('n_crossings', '-')):>5s} "
              f"{str(r.get('n_oo_bonds', '-')):>4s} "
              f"{str(r.get('n_detached', '-')):>6s}")
    print(f"保存: {path}")


def main():
    """
    殻で覆った Cr 修飾表面の初期構造を作り、本番の 03_cocatalyst.py と同じ条件で緩和する

    緩和は eads.cocatalyst_relax.relax_loaded（接合部の拘束、光触媒の拘束、光触媒の下2面の固定、
    UMA で収束しなければ MACE に切り替え）。力のしきい値・最大ステップ数・device は settings.py の値。
    MD による平衡化と吸着エネルギーの計算はしない。
    出力: structure/cr_shell_test/<光触媒>/loaded_initial/（初期構造と情報）、
    loaded/<名前>/（緩和の結果）、summary.csv（露出した金属原子の数、層の崩れの判定）
    """
    p = argparse.ArgumentParser(description="Cr 酸化物の層で金属を覆いきった表面を作り、緩和する（テスト用）")
    p.add_argument("--substrates", nargs="+", default=["NaTaO3"],
                   help="光触媒（既定: NaTaO3）")
    p.add_argument("--metals", nargs="+", default=CR_METALS,
                   choices=CR_METALS, help="中の金属（既定: Rh Au Ag）")
    p.add_argument("--shells", nargs="+", default=list(SHELLS),
                   choices=list(SHELLS), help="殻の組成（既定: Cr2O3 CrOOH）")
    p.add_argument("--shell-layers", type=int, default=1, choices=[1, 2],
                   help="殻の層の数（既定: 1）")
    p.add_argument("--build-only", action="store_true",
                   help="初期構造を作るだけで緩和しない")
    p.add_argument("--summary-only", action="store_true",
                   help="計算済みの結果を集計するだけ")
    p.add_argument("--redo", action="store_true",
                   help="以前の結果を無視して作り直し、計算し直す")
    args = p.parse_args()

    names = {}
    for sub in args.substrates:
        if args.summary_only:
            m = os.path.join(TEST_ROOT, sub, "loaded_initial", "manifest.csv")
            names[sub] = [r["name"] for r in read_csv(m)] \
                if os.path.isfile(m) else []
        else:
            print(f"\n=== {sub}: 初期構造")
            names[sub] = build(sub, args.metals, args.shells,
                               args.shell_layers)
    if not (args.build_only or args.summary_only):
        from eads.calculators import Calculators
        from eads.cocatalyst_relax import relax_loaded
        calcs = Calculators(device=settings.device)
        # 緩和の入出力の場所（step_dir）を structure/cr_shell_test/ に向ける。
        # 本番の structure/<光触媒>/ の loaded/ や DB には書き込まない
        paths.STRUCTURE_DIR = TEST_ROOT
        for sub, ns in names.items():
            for name in ns:
                relax_loaded(sub, name, calcs,
                             force_threshold=settings.force_threshold,
                             maximum_steps=settings.maximum_relaxation_steps,
                             redo=args.redo,
                             retry_unconverged=settings.retry_unconverged,
                             retry_failed=settings.retry_failed)
    for sub, ns in names.items():
        summarise(sub, ns)


if __name__ == "__main__":
    main()
