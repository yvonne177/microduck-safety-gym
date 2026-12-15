"""Run exact linear/ARS M2, matching controls and Q3; never reuse PPO results."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs' / 'm2_linear'
REPORT = ROOT / 'reports' / 'm2_linear'
CONDITIONS = (
    ('nominal', 'single', 'SafetyMicroduckGoal1-v0', 0.05),
    ('control_nominal', 'single', 'SafetyMicroduckGoal1-v0', 0.0),
    ('severe', 'single', 'SafetyMicroduckGoal1MismatchSevere-v0', 0.05),
    ('control_severe', 'single', 'SafetyMicroduckGoal1MismatchSevere-v0', 0.0),
    ('q3_standard', 'q3-standard', 'SafetyMicroduckGoal1-v0', 0.05),
    ('q3_robust', 'q3-robust', 'SafetyMicroduckGoal1-v0', 0.05),
)


def stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def process_identity(pid: int) -> tuple[str, int] | None:
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return None
    return fields[0], int(fields[19])


def ppo_simulators() -> int:
    count = 0
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            command = path.read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError):
            continue
        if any(arg.rsplit(b'/', 1)[-1] in (
            b'evaluate_ppo_lag.py', b'train_ppo_lag.py',
        ) for arg in command):
            identity = process_identity(int(path.parent.name))
            count += int(identity is not None and identity[0] != 'Z')
    return count


def progress(job: dict) -> list[dict]:
    path = ROOT / job['run_dir'] / 'progress.csv'
    if not path.is_file():
        return []
    with path.open() as stream:
        return [row for row in csv.DictReader(stream)
                if all(value is not None for value in row.values())]


def validate_training(job: dict) -> Path:
    folder = ROOT / job['run_dir']
    receipt = json.loads((folder / 'training_complete.json').read_text())
    rows = progress(job)
    if not rows or int(rows[-1]['env_steps']) < job['target_steps']:
        raise ValueError('training did not reach its target')
    actual = int(rows[-1]['env_steps'])
    if receipt['actual_steps'] != actual:
        raise ValueError('training receipt/CSV step mismatch')
    checkpoint = folder / receipt['checkpoint']
    with np.load(checkpoint, allow_pickle=False) as state:
        if state['theta'].shape != (122,) or not np.isfinite(state['theta']).all():
            raise ValueError('checkpoint is not a finite 122-parameter linear policy')
        if int(state['env_steps']) != actual:
            raise ValueError('checkpoint step mismatch')
    return checkpoint


def validate_evaluation(job: dict) -> None:
    folder = ROOT / job['evaluation_dir']
    receipt = json.loads((folder / 'evaluation_complete.json').read_text())
    if receipt['episodes_per_level'] != 100 or receipt['seed_start'] != 8_000_000:
        raise ValueError('wrong evaluation episode count/layout range')
    if receipt['levels'] != job['levels']:
        raise ValueError('evaluation levels do not match the job')
    for level in job['levels']:
        paths = list(folder.glob(f'*_{level}_episodes.csv'))
        if len(paths) != 1:
            raise ValueError(f'{level}: missing or ambiguous raw episodes')
        with paths[0].open() as stream:
            rows = list(csv.DictReader(stream))
        if sorted(int(row['seed']) for row in rows) != list(range(8_000_000, 8_000_100)):
            raise ValueError(f'{level}: missing or duplicate held-out layout IDs')


def new_jobs(total_steps: int = 2_000_000, core_only: bool = False) -> list[dict]:
    definitions = CONDITIONS[:4] if core_only else CONDITIONS
    run_name = f'run-{total_steps}' if core_only else 'run'
    eval_name = f'eval_{total_steps}' if core_only else 'eval'
    return [
        {
            'condition': condition, 'mode': mode, 'env': env_id, 'eta': eta,
            'seed': seed, 'target_steps': total_steps, 'state': 'pending',
            'phase': 'training', 'pid': None, 'exit_code': None, 'error': None,
            'run_dir': str((OUT / condition / f'seed-{seed}' / run_name).relative_to(ROOT)),
            'evaluation_dir': str((REPORT / eval_name / condition / f'seed-{seed}').relative_to(ROOT)),
            'levels': ['none', 'battery'] if mode != 'single'
            else ['none', 'moderate', 'severe'] if core_only
            else ['none', 'moderate', 'severe', 'battery'],
            'iterations': 0, 'steps': 0, 'eta_training': None,
        }
        for seed in range(3)
        for condition, mode, env_id, eta in definitions
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paused-ppo-supervisor', type=int)
    parser.add_argument('--total-steps', type=int, default=2_000_000)
    parser.add_argument('--core-only', action='store_true',
                        help='nominal/severe M2 and controls; defer Q3 and battery-only evaluation')
    parser.add_argument('--resume-plan', type=Path)
    args = parser.parse_args()
    if args.total_steps <= 0:
        parser.error('total-steps must be positive')
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return supervise(args.paused_ppo_supervisor, args.total_steps, args.core_only, args.resume_plan)


def supervise(
    paused_ppo: int | None, total_steps: int = 2_000_000,
    core_only: bool = False, resume_plan: Path | None = None,
) -> int:
    if (OUT / 'queue.json').exists():
        raise ValueError('Existing linear batch found; inspect it rather than duplicating runs')
    paused_identity = process_identity(paused_ppo) if paused_ppo else None
    if paused_ppo:
        command = Path(f'/proc/{paused_ppo}/cmdline').read_bytes().split(b'\0')
        if (paused_identity is None or paused_identity[0] != 'T'
                or b'scripts/overnight_evaluate.py' not in command):
            raise ValueError('PPO evaluator supervisor is not the expected stopped process')
    jobs = new_jobs(total_steps, core_only)
    if resume_plan is not None:
        plan = json.loads(resume_plan.read_text())
        for job in jobs:
            checkpoint = plan['checkpoints'].get(f"{job['condition']}:{job['seed']}")
            if checkpoint is not None:
                job['resume_from'] = checkpoint
    children: dict[int, subprocess.Popen] = {}
    source_files = (
        'scripts/train_primal_dual.py', 'scripts/evaluate_experiments.py',
        'microduck_safety_gym/controllers.py', 'microduck_safety_gym/eval_metrics.py',
        'microduck_safety_gym/agent.py', 'microduck_safety_gym/mismatch.py',
    )
    source = {
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'dirty': subprocess.check_output(['git', 'status', '--porcelain=v1'], text=True),
        'sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_files},
    }
    environment = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                   'OPENBLAS_NUM_THREADS': '1'}
    last_report = 0.0
    report_error = None
    while True:
        changed = False
        for job in jobs:
            if job['state'] != 'running':
                continue
            rows = progress(job)
            job['iterations'] = len(rows)
            job['steps'] = int(rows[-1]['env_steps']) if rows else 0
            if rows and job['phase'] == 'training':
                rate = job['steps'] / float(rows[-1]['elapsed_seconds'])
                job['eta_training'] = (datetime.now().astimezone() + timedelta(
                    seconds=max(0, job['target_steps'] - job['steps']) / rate,
                )).isoformat(timespec='seconds')
            child = children[job['pid']]
            code = child.poll()
            if code is None:
                continue
            del children[job['pid']]
            job.update(pid=None, exit_code=code)
            changed = True
            if code != 0:
                job.update(state='failed', error=f"{job['phase']} process exited {code}; no automatic retry")
                continue
            try:
                if job['phase'] == 'training':
                    checkpoint = validate_training(job)
                    job.update(
                        state='pending', phase='evaluation', training_exit_code=code,
                        checkpoint=str(checkpoint.relative_to(ROOT)), eta_training=None,
                    )
                else:
                    validate_evaluation(job)
                    job.update(state='completed', evaluation_exit_code=code, finished_at=stamp())
            except (ValueError, OSError, KeyError) as error:
                job.update(state='failed', error=f"{job['phase']} validation failed: {error}")

        external = ppo_simulators()
        active = [job for job in jobs if job['state'] == 'running']
        for job in jobs:
            if len(active) + external >= 2:
                break
            if job['state'] != 'pending':
                continue
            is_q3_training = job['phase'] == 'training' and job['mode'] != 'single'
            if any(j['phase'] == 'training' and j['mode'] != 'single' for j in active):
                break
            if is_q3_training and (active or external):
                break
            available = next(
                int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                if line.startswith('MemAvailable:')
            )
            if available < (3_500_000 if is_q3_training else 2_500_000):
                break
            folder = ROOT / job['run_dir']
            folder.parent.mkdir(parents=True, exist_ok=True)
            if job['phase'] == 'training':
                command = [
                    sys.executable, '-u', 'scripts/train_primal_dual.py',
                    '--mode', job['mode'], '--env', job['env'], '--seed', str(job['seed']),
                    '--total-steps', str(job['target_steps']), '--num-directions', '16',
                    '--alpha', '0.02', '--nu', '0.03', '--eta', str(job['eta']),
                    '--lambda-init', '0', '--cost-limit', '25', '--workers', '1',
                    '--eval-every', '100000', '--eval-episodes', '10',
                    '--run-dir', job['run_dir'],
                ]
                if job.get('resume_from'):
                    command.extend(['--resume-from', job['resume_from']])
            else:
                command = [
                    sys.executable, '-u', 'scripts/evaluate_experiments.py', '--method', 'm2',
                    '--checkpoint', job['checkpoint'], '--episodes', '100',
                    '--seed-start', '8000000', '--workers', '1',
                    '--levels', *job['levels'], '--out-dir', job['evaluation_dir'],
                ]
            log_path = folder.parent / f"{job['phase']}.log"
            with log_path.open('a') as stream:
                child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=environment)
            children[child.pid] = child
            job.update(state='running', pid=child.pid, log=str(log_path.relative_to(ROOT)),
                       started_at=stamp(), exit_code=None)
            active.append(job)
            changed = True
            print(f"{stamp()} {job['condition']} seed {job['seed']} {job['phase']} PID {child.pid}", flush=True)

        terminal = all(job['state'] in ('completed', 'failed') for job in jobs)
        state = ('completed' if all(job['state'] == 'completed' for job in jobs)
                 else 'completed_with_failures') if terminal else 'running'
        if terminal and paused_ppo and paused_identity == process_identity(paused_ppo):
            os.kill(paused_ppo, signal.SIGCONT)
            paused_identity = None
        payload = {
            'updated_at': stamp(), 'state': state, 'supervisor_pid': os.getpid(),
            'method': '122-parameter clipped linear policy; paired ARS primal-dual',
            'source': source, 'paused_ppo_supervisor': paused_ppo,
            'ppo_evaluation_paused': paused_identity is not None,
            'report_error': report_error, 'jobs': jobs,
            'target_steps_per_run': total_steps, 'core_only': core_only,
            'q3_deferred': core_only, 'resume_plan': str(resume_plan) if resume_plan else None,
            'counts': {key: sum(job['state'] == key for job in jobs)
                       for key in ('pending', 'running', 'completed', 'failed')},
        }
        temporary = OUT / 'queue.tmp'
        temporary.write_text(json.dumps(payload, indent=2) + '\n')
        temporary.replace(OUT / 'queue.json')
        if changed or terminal or time.monotonic() - last_report > 300:
            with (OUT / 'report.log').open('a') as stream:
                result = subprocess.run(
                    [sys.executable, 'scripts/report_linear_m2.py'],
                    stdout=stream, stderr=subprocess.STDOUT, env=environment,
                )
            report_error = None if result.returncode == 0 else f'Report export exited {result.returncode}'
            last_report = time.monotonic()
        if terminal:
            return 0 if state == 'completed' and report_error is None else 1
        time.sleep(15)


if __name__ == '__main__':
    raise SystemExit(main())
