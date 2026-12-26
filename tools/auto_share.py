# -*- coding: utf-8 -*-
# 光触媒の計算が終わったら、その結果を自動で data-share ブランチに共有する道具
# （計算とは別のコンソールで起動しておく。GPU は使わず、結果を読むだけ）
# 使い方: python tools\auto_share.py
#         python tools\auto_share.py --interval 5 --include-finished
#         python tools\auto_share.py --once

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# このファイルをリポジトリの最上位（settings.py と同じフォルダ）に置いても、tools/ に置いても動く
ROOT = HERE if os.path.isfile(os.path.join(HERE, "settings.py")) \
    else os.path.dirname(HERE)
STRUCTURE_DIR = os.path.join(ROOT, "structure")
DB_CSV = os.path.join(ROOT, "db", "adsorption_energy_db.csv")
# 共有済みの光触媒の記録（最初からやり直すときは、このファイルを消す）
STATE = os.path.join(STRUCTURE_DIR, "run_logs", "auto_share_state.json")
SHARE = os.path.join(ROOT, "tools", "share.py")


def log(text):
    """時刻を付けて表示する"""
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {text}", flush=True)


def ready_substrates():
    """設定がそろった光触媒の名前を計算する順番で返す（eads/substrates.py を読めないときは None）"""
    sys.path.insert(0, ROOT)
    try:
        from eads import substrates as cfg
        return list(cfg.ready_in_order())
    except Exception:
        return None


def db_substrates():
    """DB の CSV に行がある光触媒の名前を返す"""
    if not os.path.isfile(DB_CSV):
        return []
    try:
        with open(DB_CSV, newline="", encoding="utf-8") as f:
            seen = []
            for r in csv.DictReader(f):
                if r.get("substrate") and r["substrate"] not in seen:
                    seen.append(r["substrate"])
            return seen
    except Exception:
        return []            # 05_adsorption_energy.py が書き込み中: 次の確認に回す


def newest_mtime(substrate):
    """structure/<光触媒>/ の下で最も新しいファイルの更新時刻を返す"""
    newest = 0.0
    for d, _, names in os.walk(os.path.join(STRUCTURE_DIR, substrate)):
        for n in names:
            try:
                newest = max(newest, os.path.getmtime(os.path.join(d, n)))
            except OSError:
                pass             # 走査中に消された（05_adsorption_energy.py が古い結果を削除した）
    return newest


def finished_now():
    """
    今の時点で計算が終わっているように見える光触媒を返す

    05_adsorption_energy.py は最後に db/adsorption_energy_db.csv を書き直す。DB の CSV に行があり、
    structure/<光触媒>/ の下に CSV より新しいファイルが無い光触媒を「終わっている」とみなす。
    main() は、2回続けて同じ結果になったときに共有する（計算をやり直し始めた光触媒を、終わったものと
    取り違えないため）

    Returns
    -------
    finished : dict
        {光触媒の名前: 最も新しいファイルの更新時刻}
    """
    if not os.path.isfile(DB_CSV):
        return {}
    t_db = os.path.getmtime(DB_CSV)
    out = {}
    for sub in db_substrates():
        t = newest_mtime(sub)
        if t and t <= t_db:
            out[sub] = t
    return out


def read_state():
    """共有済みの記録（STATE）を読み込む（無い、または読めないときは None）"""
    if os.path.isfile(STATE):
        try:
            with open(STATE) as f:
                return json.load(f)
        except Exception:
            pass
    return None


def write_state(state):
    """共有済みの記録（STATE）を書き出す"""
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    with open(STATE, "w") as f:
        json.dump(state, f, indent=2)


def upload(substrate):
    """
    1つの光触媒の結果を共有する（成功したら True）

    python tools/share.py --structures <光触媒> --summary <光触媒> --db を実行する
    （構造、manifest.csv、その光触媒の実行ログ、DB）
    """
    cmd = [sys.executable, SHARE, "--structures", substrate, "--summary",
           substrate, "--db"]
    log(f"{substrate} を共有します: {' '.join(cmd[1:])}")
    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace")
    for line in proc.stdout.strip().splitlines()[-5:]:
        print(f"    {line}", flush=True)
    if proc.returncode:
        log(f"[FAILED] {substrate} の共有に失敗しました (exit {proc.returncode})。"
            f"次の確認でもう一度試します")
    return proc.returncode == 0


def main():
    """
    計算が終わった光触媒を見つけて共有することを、一定の間隔で繰り返す

    最初の起動: すでに終わっている光触媒は（手で共有済みとみなして）記録するだけで、共有しない
    （--include-finished を付けると共有する）。
    その後: 新しく終わった光触媒を共有する。共有した後でファイルが変わった光触媒（例: 表面を計算し直した）は、
    もう一度終わったときに共有し直す。共有に失敗したとき（ネットワークの不調など）は、次の確認でもう一度試す。
    eads/substrates.py の設定がそろった光触媒がすべて終わって共有済みになると、自分で止まる
    （--forever を付けると見張りを続ける）。Ctrl+C でいつ止めてもよい
    """
    p = argparse.ArgumentParser(description="計算が終わった光触媒の結果を自動で共有する")
    p.add_argument("--interval", type=float, default=10.0,
                   help="確認の間隔 [分]（既定 10）")
    p.add_argument("--include-finished", action="store_true",
                   help="最初の起動のとき、すでに終わっている光触媒も共有する")
    p.add_argument("--once", action="store_true",
                   help="1回だけ確認して（共有するものがあれば共有して）終わる")
    p.add_argument("--forever", action="store_true",
                   help="設定がそろった光触媒をすべて共有した後も止まらない")
    args = p.parse_args()
    if not os.path.isfile(SHARE):
        sys.exit(f"{SHARE} がありません。このファイルはリポジトリの最上位"
                 f"（settings.py と同じフォルダ）か、その tools フォルダに置いてください")
    ready = ready_substrates()
    state = read_state()
    first = finished_now()
    if state is None:
        state = {"uploaded": {}}
        if not args.include_finished:
            state["uploaded"] = dict(first)
            log("最初の起動: 次の光触媒は共有済みとみなします: "
                + (", ".join(first) or "-")
                + " (これらも共有するには --include-finished を付ける)")
        write_state(state)
    log(f"{DB_CSV} を {args.interval:g} 分ごとに確認します。設定がそろった光触媒: "
        f"{', '.join(ready) if ready else 'unknown'}。止めるには Ctrl+C")
    previous = {} if not args.once else first
    try:
        while True:
            now = finished_now()
            for sub, t in now.items():
                done = state["uploaded"].get(sub)
                if done is not None and t <= done:
                    continue                 # 共有済みで、新しいファイルは無い
                if previous.get(sub) != t:
                    log(f"{sub} は終わったようです。次の確認で"
                        f"確かめます")
                    continue
                if upload(sub):
                    state["uploaded"][sub] = t
                    write_state(state)
            previous = now
            running = [s for s in (ready or []) if s not in now]
            if args.once:
                break
            if ready and not running and not args.forever and all(
                    state["uploaded"].get(s, -1) >= now[s] for s in ready):
                log("設定がそろった光触媒はすべて終わり、共有済みです。"
                    "終了します")
                break
            time.sleep(args.interval * 60.0)
    except KeyboardInterrupt:
        log("停止しました")


if __name__ == "__main__":
    main()
