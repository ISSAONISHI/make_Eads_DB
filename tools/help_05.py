# -*- coding: utf-8 -*-
# 05_adsorption_energy.py をすでに動かしているときに、その計算とぶつからないように吸着構造の緩和を手伝う道具
# （3 つ目の計算として足す。今動いている 05 は止めなくてよい）
#
# 05 は、光触媒ごとに、終わっていない吸着構造を前から順に計算する（表面の名前の順、その中は吸着構造の一覧の順）。
# 計算済みの構造は飛ばすが、計算中の構造は見分けられないので、この道具は次の決まりで動く:
#   1. 指定された光触媒を順に見て、05 がまだ入っていない光触媒だけを計算する
#   2. 光触媒の中では、05 とは逆に後ろから計算する
#   3. 05 が次に計算する（前から数えて最初の）GAP 個の未完了の構造には手を付けない
#   4. 1 構造ごとに、その光触媒のフォルダに自分以外が最近ファイルを書いていないかを確かめ、
#      書いていれば（05 が入ってきたら）その光触媒から手を引き、二度と戻らない
#   5. 集計（candidates.csv, best_sites.csv）と表面の差し替えはしない（あとで 05 がする）
# 緩和の方法と条件は 05 と同じ（eads.adsorption_relax.run_surface、settings.py の値）。
# 使い方（uma_env）: python tools\help_05.py SrTiO3 BiVO4 SrTaO2N TiO2
#   光触媒は、05 が最後の方に計算する順に並べる（今動いている 05 の各列の後ろから）

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eads.adsorbates import ADSORBATE_ORDER  # noqa: E402
from eads.adsorption_relax import SITE_TYPES, run_surface  # noqa: E402
from eads.paths import (read_csv, read_json, step_dir,  # noqa: E402
                        substrate_dir)
import settings  # noqa: E402

GAP = 5             # 05 が次に計算する未完了の構造のうち、手を付けない数
RECENT_S = 180      # この秒数以内に自分以外がファイルを書いていたら、05 が入ってきたとみなす
WATCH_STEPS = ["ads", "ads_initial", "loaded_md"]   # 05 が書き込むフォルダ（structure/<光触媒>/ の下）


def finished(status_path):
    """status.json があり、計算の途中（running）でなければ True を返す（05 と同じ判定）"""
    if not os.path.isfile(status_path):
        return False
    try:
        return read_json(status_path).get("status") != "running"
    except Exception:
        return False


def work_items(substrate):
    """
    05 が計算する順に、1 つの光触媒の作業（清浄表面と吸着構造）を並べる

    Returns
    -------
    items : list of dict
        surface（表面の名前）, kind（"surface" または "ads"）, work（計算のフォルダ）,
        cand（吸着構造の初期構造と情報。kind が "ads" のとき）, done（終わっていれば True）
    """
    in_dir = step_dir(substrate, "ads_initial")
    out_dir = step_dir(substrate, "ads")
    manifest = read_csv(os.path.join(in_dir, "manifest.csv"))
    by_surface = {}
    for r in manifest:
        if r["adsorbate"] in ADSORBATE_ORDER and r["site_type"] in SITE_TYPES:
            by_surface.setdefault(r["surface"], []).append(r)
    items = []
    for surface in sorted(by_surface):
        clean = os.path.join(out_dir, surface, "surface")
        items.append({"surface": surface, "kind": "surface", "work": clean,
                      "done": finished(os.path.join(clean, "status.json"))})
        for r in by_surface[surface]:
            base = os.path.join(in_dir, surface, r["adsorbate"], r["site"])
            work = os.path.join(out_dir, surface, r["adsorbate"], r["site"])
            items.append({"surface": surface, "kind": "ads", "work": work,
                          "cand": {"traj": base + ".traj",
                                   "sidecar": read_json(base + ".json")},
                          "done": finished(os.path.join(work,
                                                        "status.json"))})
    return items


def others_active(substrate, own_dirs, since):
    """
    自分以外が、光触媒のフォルダに最近ファイルを書いたかどうかを返す

    Parameters
    ----------
    own_dirs : set of str
        自分が計算したフォルダ（その下のファイルは数えない）
    since : float
        この時刻（time.time()）より後に書かれたファイルだけを数える
    """
    root = substrate_dir(substrate)
    for step in WATCH_STEPS:
        top = os.path.join(root, step)
        for dirpath, _, filenames in os.walk(top):
            if any(dirpath == d or dirpath.startswith(d + os.sep)
                   for d in own_dirs):
                continue
            for f in filenames:
                try:
                    if os.path.getmtime(os.path.join(dirpath, f)) > since:
                        return os.path.join(dirpath, f)
                except OSError:
                    continue
    return None


def help_substrate(substrate, calcs):
    """
    1 つの光触媒について、05 とぶつからない範囲の吸着構造を後ろから計算する

    Returns
    -------
    n_done : int
        計算した構造の数
    """
    if not os.path.isfile(os.path.join(step_dir(substrate, "ads_initial"),
                                       "manifest.csv")):
        print(f"[skip] {substrate}: 吸着構造の一覧がありません", flush=True)
        return 0
    own = set()
    n_done = 0
    while True:
        hit = others_active(substrate, own, time.time() - RECENT_S)
        if hit:
            print(f"[leave] {substrate}: ほかの計算が書き込んでいます"
                  f"（{os.path.relpath(hit, substrate_dir(substrate))}）。"
                  f"この光触媒から手を引きます", flush=True)
            return n_done
        items = work_items(substrate)
        todo = [i for i in items if not i["done"]]
        allowed = todo[GAP:]           # 05 が次に計算する GAP 個は残す
        allowed_works = {i["work"] for i in allowed}
        # 後ろから、吸着構造を 1 つ選ぶ。清浄表面が終わっていなければ一緒に計算するので、
        # その清浄表面にも手を付けてよい（GAP 個に入っていない）ときだけ選ぶ
        pick = None
        for i in reversed(allowed):
            if i["kind"] != "ads":
                continue
            clean = os.path.join(step_dir(substrate, "ads"), i["surface"],
                                 "surface")
            if not finished(os.path.join(clean, "status.json")) and \
                    clean not in allowed_works:
                continue
            pick = i
            break
        if pick is None:
            print(f"[done] {substrate}: 手を付けてよい構造は残っていません"
                  f"（未完了 {len(todo)} 個は 05 に任せます）", flush=True)
            return n_done
        own.add(pick["work"])
        own.add(os.path.join(step_dir(substrate, "ads"), pick["surface"],
                             "surface"))
        cands = [pick["cand"]]
        print(f"\n[help] {substrate}: {os.path.relpath(pick['work'], step_dir(substrate, 'ads'))}"
              f"（未完了 {len(todo)} 個）", flush=True)
        run_surface(substrate, pick["surface"], cands, calcs,
                    force_threshold=settings.force_threshold,
                    maximum_steps=settings.maximum_relaxation_steps,
                    redo=settings.redo_calculation,
                    retry_unconverged=settings.retry_unconverged,
                    retry_failed=settings.retry_failed)
        n_done += 1


def main():
    """コマンドで指定した光触媒を順に、05 とぶつからない範囲で計算する"""
    subs = sys.argv[1:]
    if not subs:
        raise SystemExit("光触媒の名前を並べてください（例: python tools\\help_05.py SrTiO3 BiVO4）")
    unknown = [s for s in subs if s not in settings.photocatalysts]
    if unknown:
        raise SystemExit(f"settings.py の photocatalysts に無い光触媒です: {unknown}")
    from eads.calculators import Calculators
    calcs = Calculators(device=settings.device)
    total = 0
    for sub in subs:
        print(f"\n===== {sub}", flush=True)
        total += help_substrate(sub, calcs)
    print(f"\n##### 手伝いが終わりました（{total} 構造）。集計は 05 がします", flush=True)


if __name__ == "__main__":
    main()
