# -*- coding: utf-8 -*-
# 01〜06 のスクリプトを番号順に実行する（設定は settings.py。NEB の 07_neb.py は含めない）
# 実行環境: uma_env。各スクリプトの出力は structure/run_logs/<スクリプト名>.log にも保存する

import datetime
import os
import subprocess
import sys

# 実行するスクリプト（上から順）
scripts = ['01_bulk.py', '02_slab.py', '03_cocatalyst.py', '04_adsorption_sites.py', '05_adsorption_energy.py',
           '06_features.py']

repository_directory = os.path.dirname(os.path.abspath(__file__))
log_directory = os.path.join(repository_directory, 'structure', 'run_logs')
os.makedirs(log_directory, exist_ok=True)

# 画面に出せない文字があっても止まらないようにする
sys.stdout.reconfigure(errors='replace')

for script in scripts:
    start_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f'\n##### {start_time} {script}', flush=True)

    # スクリプトを実行し、出力を画面とログの両方に書く
    log_path = os.path.join(log_directory, script.replace('.py', '.log'))
    with open(log_path, 'a', encoding='utf-8') as log_file:
        log_file.write(f'\n##### {start_time} {script}\n')
        process = subprocess.Popen([sys.executable, '-u', os.path.join(repository_directory, script)],
                                   cwd=repository_directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace',
                                   env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        for line in process.stdout:
            sys.stdout.write(line)
            log_file.write(line)
        process.wait()
        log_file.write(f'##### exit {process.returncode}\n')

    # 失敗したら、そこで止める（計算済みの構造は次回の実行で skip されるので、原因を直してもう一度実行すればよい）
    if process.returncode != 0:
        sys.exit(f'##### {script} が失敗しました（終了コード {process.returncode}）。ログ: {log_path}')

print('\n##### すべて終了しました')
