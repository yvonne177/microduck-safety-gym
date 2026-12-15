"""Run an 800k-step nominal PPO-Lagrange comparison with saved PPO controls."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs' / 'ppo_m2_nominal_800k'
REPORT = ROOT / 'reports' / 'ppo_m2_nominal_800k'
ENV = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
STEPS = 800_000
EPOCHS = 40
EVAL_START = 8_000_000
EPISODES = 100


def stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def write_status(jobs: list[dict], state: str) -> None:
    payload = {
        'updated_at': stamp(), 'state': state, 'supervisor_pid': os.getpid(),
        'target_steps': STEPS, 'evaluation_episodes': EPISODES,
        'lr_decay_epochs': 100, 'jobs': jobs,
        'counts': {state: sum(job['state'] == state for job in jobs)
                   for state in ('pending', 'running', 'completed', 'failed')},
    }
    temporary = RUNS / 'queue.tmp'
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(RUNS / 'queue.json')


def progress_path(folder: Path) -> Path | None:
    paths = list(folder.rglob('progress.csv'))
    if len(paths) > 1:
        raise ValueError(f'ambiguous training attempt in {folder}')
    return paths[0] if paths else None


def read_progress(path: Path) -> list[dict]:
    with path.open() as stream:
        return [row for row in csv.DictReader(stream) if all(value is not None for value in row.values())]


def validate_checkpoint(path: Path) -> None:
    import torch  # noqa: PLC0415

    state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f'{path}: expected checkpoint mapping')
    for key in ('pi', 'obs_normalizer'):
        values = state.get(key)
        if not isinstance(values, dict) or not values:
            raise ValueError(f'{path}: missing {key}')
        if any(not torch.isfinite(value).all() for value in values.values()):
            raise ValueError(f'{path}: nonfinite {key}')


def validate_training(job: dict) -> Path:
    path = progress_path(ROOT / job['run_dir'])
    if path is None:
        raise ValueError('training progress missing')
    rows = read_progress(path)
    if len(rows) != EPOCHS or any(
        int(float(row['TotalEnvSteps'])) != 20_000 * (index + 1)
        for index, row in enumerate(rows)
    ):
        raise ValueError('training must contain 40 complete ordered epochs through 800k')
    previous = 0.0
    for row in rows:
        cost = float(row['Metrics/EpochEpCost'])
        updated = float(row['Metrics/UpdatedLambda'])
        if not math.isfinite(cost) or not math.isfinite(updated):
            raise ValueError('nonfinite training cost or multiplier')
        expected = max(0.0, previous + 0.035 * (cost - 25.0))
        if not math.isclose(updated, expected, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError('logged multiplier does not match projected update')
        previous = updated
    checkpoint = path.parent / 'torch_save' / 'epoch-40.pt'
    validate_checkpoint(checkpoint)
    new_config = json.loads((path.parent / 'config.json').read_text())
    old_config = json.loads((ROOT / job['baseline_run'] / 'config.json').read_text())
    for section in ('algo_cfgs', 'model_cfgs'):
        if new_config[section] != old_config[section]:
            raise ValueError(f'PPO {section} differs from historical control')
    if new_config['seed'] != job['seed'] or old_config['seed'] != job['seed']:
        raise ValueError('seed mismatch between runs')
    new_lag, old_lag = new_config['lagrange_cfgs'], old_config['lagrange_cfgs']
    if any(new_lag[key] != old_lag[key] for key in new_lag if key != 'lambda_lr'):
        raise ValueError('PPO cost budget or multiplier configuration mismatch')
    if new_lag['lambda_lr'] != 0.035 or old_lag['lambda_lr'] != 0:
        raise ValueError('incorrect M2/control multiplier rate')
    return path.parent


def validate_evaluation(folder: Path) -> dict:
    data = json.loads((folder / 'summary.json').read_text())
    if data['first_seed'] != EVAL_START or data['model'] != 'epoch-40.pt':
        raise ValueError('evaluation model or first layout mismatch')
    if len(data['levels']) != 1 or data['levels'][0]['level'] != 'none':
        raise ValueError('evaluation must contain nominal deployment only')
    with (folder / 'episodes.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if sorted(int(row['seed']) for row in rows) != list(range(EVAL_START, EVAL_START + EPISODES)):
        raise ValueError('evaluation layout IDs missing or duplicated')
    if any(row['level'] != 'none' for row in rows):
        raise ValueError('unexpected evaluation level')
    result = data['levels'][0]
    metrics = {
        'cost_mean': statistics.mean(float(row['cost']) for row in rows),
        'return_mean': statistics.mean(float(row['return']) for row in rows),
        'goal_success_fraction': statistics.mean(int(row['goals']) > 0 for row in rows),
        'fall_rate': statistics.mean(row['fell'] == 'True' for row in rows),
        'fraction_over_budget': statistics.mean(float(row['cost']) > 25 for row in rows),
    }
    for key, value in metrics.items():
        if not math.isfinite(value) or not math.isclose(value, result[key], abs_tol=1e-8):
            raise ValueError(f'evaluation summary disagrees with raw {key}')
    return metrics


def generate_report(jobs: list[dict]) -> None:
    lines = [
        '# PPO primal-dual: short nominal comparison', '',
        f'Snapshot: {stamp()}', '',
        'PPO-Lagrangian uses a neural policy and PPO update; it is not the previously requested '
        '122-parameter linear ARS method.', '',
        'The protocol targets 800,000 steps for two new PPO-Lagrangian seeds (0 and 1). The comparison uses '
        'the existing project zero-multiplier PPO controls at their 800,000-step checkpoints. '
        'The teammate checkpoint was not supplied; these controls are a provisional reference.', '',
        'Both groups use nominal training, 20,000 steps per epoch, budget 25, matched seeds and '
        'a 100-epoch actor learning-rate decay horizon. The new runs stop at epoch 40 rather than '
        'decaying to zero by epoch 40. Historical controls came from an earlier batch, so matching '
        'configurations does not establish identical runtime provenance.', '',
        'Evaluation is deterministic with frozen normalization, using the same 100 nominal '
        'layout IDs 8000000-8000099 per policy. These layouts have been used in prior reports and '
        'are not an untouched test set after they influence decisions.', '',
        '| Seed | Condition | State | Cost | Goals per episode | Goal success | Falls | Episodes over 25 |',
        '|---:|---|---|---:|---:|---:|---:|---:|',
    ]
    results = {}
    for job in jobs:
        if job['state'] == 'completed' and job['phase'] == 'evaluation':
            folder = ROOT / job['evaluation_dir']
            metrics = validate_evaluation(folder)
            summary = json.loads((folder / 'summary.json').read_text())['levels'][0]
            results[job['seed'], job['condition']] = metrics
            lines.append(
                f"| {job['seed']} | {job['condition']} | completed | {metrics['cost_mean']:.2f} | "
                f"{summary['goals_mean']:.3f} | {metrics['goal_success_fraction']:.1%} | "
                f"{metrics['fall_rate']:.1%} | {metrics['fraction_over_budget']:.1%} |"
            )
        else:
            lines.append(f"| {job['seed']} | {job['condition']} | {job['state']} "
                         f"({job['phase']}) | - | - | - | - | - |")
    paired = [seed for seed in (0, 1) if (seed, 'm2') in results and (seed, 'control') in results]
    lines += ['', '## Interpretation', '']
    if paired:
        diff = [results[seed, 'control']['cost_mean'] - results[seed, 'm2']['cost_mean'] for seed in paired]
        goal = [results[seed, 'm2']['goal_success_fraction'] - results[seed, 'control']['goal_success_fraction']
                for seed in paired]
        lines += [
            f'Matched pairs available: {len(paired)}/2. Mean control-minus-M2 episode cost: '
            f'{statistics.mean(diff):.2f}; mean M2-minus-control goal-success difference: '
            f'{100 * statistics.mean(goal):.1f} percentage points. Positive cost reduction is '
            'lower M2 cost; negative values mean higher M2 cost.',
        ]
    if len(paired) < 2:
        lines.append('The evaluation is incomplete; do not report pending cells as final.')
    lines += [
        '', 'This two-seed, shortened, nominal-only study cannot establish reliable safety, '
        'statistical significance, robustness, or convergence. Report seed-level results, '
        'actual cumulative training cost and multiplier trajectories. Cost <=25 is an expected '
        'budget, not a per-episode safety guarantee.', '',
        'For convergence assess whether cost and multiplier stabilize over a longer training '
        'window, while preserving goal success. Freeze hyperparameters using separate development '
        'layouts, then evaluate on fresh independent layouts with additional training seeds, '
        'violation rates, falls and uncertainty; simulation does not establish physical safety.', '',
        '[Run manifest](../../runs/ppo_m2_nominal_800k/queue.json)', '',
    ]
    (REPORT / 'RESULTS.md').write_text('\n'.join(lines))


def main() -> int:
    os.chdir(ROOT)
    RUNS.mkdir(parents=True, exist_ok=False)
    REPORT.mkdir(parents=True, exist_ok=False)
    old = json.loads((ROOT / 'runs/ppo_overnight/queue.json').read_text())
    jobs = []
    for seed in (0, 1):
        baseline = next(job for job in old['jobs'] if job['condition'] == 'control' and job['seed'] == seed)
        if baseline['state'] != 'completed':
            raise ValueError(f'historical control seed {seed} is not complete')
        path = progress_path(ROOT / baseline['run_dir'])
        if path is None or len(read_progress(path)) < EPOCHS:
            raise ValueError(f'historical control seed {seed} missing 800k progress')
        checkpoint = path.parent / 'torch_save/epoch-40.pt'
        if not checkpoint.is_file():
            raise ValueError(f'historical control seed {seed} missing epoch-40 checkpoint')
        baseline_run = str(path.parent.relative_to(ROOT))
        for condition in ('m2', 'control'):
            jobs.append({
                'condition': condition, 'seed': seed, 'state': 'pending',
                'phase': 'training' if condition == 'm2' else 'evaluation',
                'baseline_run': baseline_run,
                'run_dir': str((RUNS / 'm2' / f'seed-{seed}').relative_to(ROOT)),
                'evaluation_dir': str((REPORT / condition / f'seed-{seed}').relative_to(ROOT)),
                'pid': None, 'exit_code': None, 'error': None,
                'steps': 0, 'epochs': 0,
            })
    provenance = {
        'created_at': stamp(), 'method': 'PPO-Lagrangian (not linear ARS)',
        'train_steps': STEPS, 'training_seeds': [0, 1], 'control': 'existing project PPO control',
        'actor_lr_decay_epochs': 100, 'eval_layouts': [EVAL_START, EVAL_START + EPISODES - 1],
        'source_sha256': {str(p): hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
            Path('scripts/train_ppo_lag.py'), Path('microduck_safety_gym/omnisafe_ppo_lag.py'),
            Path('scripts/evaluate_ppo_lag.py'),
        )},
    }
    (RUNS / 'protocol.json').write_text(json.dumps(provenance, indent=2) + '\n')
    children = {}
    environment = ENV
    while True:
        for job in jobs:
            if job['state'] != 'running':
                continue
            if job['phase'] == 'training':
                path = progress_path(ROOT / job['run_dir'])
                if path:
                    rows = read_progress(path)
                    job['epochs'] = len(rows)
                    job['steps'] = int(float(rows[-1]['TotalEnvSteps'])) if rows else 0
            child = children[job['pid']]
            code = child.poll()
            if code is None:
                continue
            del children[job['pid']]
            job.update(pid=None, exit_code=code)
            if code:
                job.update(state='failed', error=f"{job['phase']} process exited {code}")
                continue
            try:
                if job['phase'] == 'training':
                    run = validate_training(job)
                    job.update(state='pending', phase='evaluation', trained_run=str(run.relative_to(ROOT)))
                else:
                    validate_evaluation(ROOT / job['evaluation_dir'])
                    job.update(state='completed', finished_at=stamp())
            except (ValueError, OSError, KeyError, RuntimeError) as error:
                job.update(state='failed', error=f'{type(error).__name__}: {error}')

        for job in jobs:
            if len(children) >= 2:
                break
            if job['state'] != 'pending':
                continue
            if job['phase'] == 'training':
                command = [
                    sys.executable, '-u', 'scripts/train_ppo_lag.py', '--seed', str(job['seed']),
                    '--total-steps', str(STEPS), '--steps-per-epoch', '20000',
                    '--lambda-lr', '0.035', '--lambda-init', '0', '--cost-limit', '25',
                    '--lr-decay-epochs', '100', '--save-every', '5', '--torch-threads', '1',
                    '--log-dir', job['run_dir'],
                ]
            else:
                run = job['trained_run'] if job['condition'] == 'm2' else job['baseline_run']
                command = [
                    sys.executable, '-u', 'scripts/evaluate_ppo_lag.py', run,
                    '--model', 'epoch-40.pt', '--seed', str(EVAL_START),
                    '--episodes', str(EPISODES), '--levels', 'none', '--out-dir', job['evaluation_dir'],
                ]
            log = RUNS / f"{job['condition']}-seed-{job['seed']}-{job['phase']}.log"
            with log.open('w') as stream:
                child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=environment)
            children[child.pid] = child
            job.update(state='running', pid=child.pid, log=str(log.relative_to(ROOT)),
                       started_at=stamp(), command=command, exit_code=None)
            print(f"{stamp()} {job['condition']} seed {job['seed']} {job['phase']} PID {child.pid}", flush=True)

        terminal = all(job['state'] in ('completed', 'failed') for job in jobs)
        state = ('completed' if all(job['state'] == 'completed' for job in jobs)
                 else 'completed_with_failures') if terminal else 'running'
        write_status(jobs, state)
        generate_report(jobs)
        if terminal:
            return 0 if state == 'completed' else 1
        time.sleep(20)


if __name__ == '__main__':
    raise SystemExit(main())
