"""Run the first PC batch in a persistent session. See PPO_OVERNIGHT.md."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/ppo_overnight'
ENV = 'SafetyMicroduckGoal1MismatchSevere-v0'


def progress(folder: Path, job: dict) -> None:
    paths = list(folder.glob('*/*/progress.csv'))
    if not paths:
        return
    path, = paths
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r.get('Metrics/UpdatedLambda')]
    checkpoints = list((path.parent / 'torch_save').glob('epoch-*.pt'))
    if checkpoints:
        latest = max(checkpoints, key=lambda p: int(p.stem.split('-')[-1]))
        job['checkpoint'] = str(latest.relative_to(ROOT))
    if rows:
        row = rows[-1]
        seconds = float(row['Time/Total']) * (100 - len(rows)) / len(rows)
        job.update(epochs=len(rows), steps=int(float(row['TotalEnvSteps'])),
                   eta=(datetime.now().astimezone() + timedelta(seconds=seconds)).isoformat(timespec='seconds'))


def complete(job: dict) -> bool:
    if job.get('steps') != 2_000_000 or job.get('epochs') != 100:
        return False
    path = ROOT / job.get('checkpoint', '')
    if path.name != 'epoch-100.pt' or not path.is_file():
        return False
    try:
        with ZipFile(path) as checkpoint:
            return checkpoint.testzip() is None and any(
                name.endswith('/data.pkl') for name in checkpoint.namelist()
            )
    except BadZipFile:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    os.chdir(ROOT)
    batch = OUT / 'severe'
    if batch.exists() or (OUT / 'status.json').exists():
        parser.error('Existing batch found. Inspect it before starting another run.')
    batch.mkdir(parents=True)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    jobs = [dict(seed=i, state='pending', steps=0, epochs=0) for i in range(3)]
    active = {}
    while True:
        for job in jobs:
            seed = job['seed']
            folder = batch / f'seed-{seed}'
            if job['state'] == 'pending' and len(active) < args.workers:
                folder.mkdir()
                cmd = [sys.executable, '-u', 'scripts/train_ppo_lag.py', '--env', ENV,
                       '--seed', str(seed), '--total-steps', '2000000', '--steps-per-epoch', '20000',
                       '--cost-limit', '25', '--lambda-lr', '0.035', '--lambda-init', '0',
                       '--save-every', '5', '--device', 'cpu', '--torch-threads', '1',
                       '--log-dir', str(folder.relative_to(ROOT))]
                with (folder / 'train.log').open('x') as log:
                    active[seed] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                job.update(state='running', pid=active[seed].pid, log=str(folder.relative_to(ROOT) / 'train.log'))
                print(f"Started seed {seed}, PID {job['pid']}", flush=True)
                break  # Stagger memory-intensive environment initialization.
            if seed in active:
                code = active[seed].poll()
                progress(folder, job)
                if code is not None:
                    del active[seed]
                    job.update(exit_code=code, eta=None,
                               state='completed' if code == 0 and complete(job) else 'failed')
                    print(f"Seed {seed} {job['state']}", flush=True)
        done = all(j['state'] in ('completed', 'failed') for j in jobs)
        success = all(j['state'] == 'completed' for j in jobs)
        status = dict(environment=ENV, updated=datetime.now().astimezone().isoformat(timespec='seconds'),
                      state=('completed' if success else 'failed') if done else 'running', seeds=jobs)
        tmp = OUT / 'status.tmp'
        tmp.write_text(json.dumps(status, indent=2) + '\n')
        tmp.replace(OUT / 'status.json')
        if done:
            return 0 if success else 1
        time.sleep(15)


if __name__ == '__main__':
    sys.exit(main())
