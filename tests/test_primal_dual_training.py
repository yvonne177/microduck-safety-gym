"""Verify the actual linear random-search equations, not PPO surrogates."""

import importlib.util
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    'train_primal_dual', Path(__file__).parents[1] / 'scripts' / 'train_primal_dual.py',
)
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)


def test_ars_step_matches_paired_equation_without_extra_nu_factor():
    theta = np.array([0.5, -0.5])
    updated, sigma = trainer.ars_step(
        theta, np.eye(2), np.array([3.0, 1.0]), np.array([1.0, 3.0]), 0.2,
    )
    assert sigma == 1
    np.testing.assert_allclose(updated, [0.7, -0.7])
    np.testing.assert_allclose(theta, [0.5, -0.5])


def test_zero_variance_is_explicit_and_does_not_move_parameters():
    theta = np.zeros(122)
    with pytest.warns(RuntimeWarning, match='primal update skipped'):
        updated, sigma = trainer.ars_step(theta, np.ones((2, 122)), np.ones(2), np.ones(2), 0.02)
    np.testing.assert_array_equal(updated, theta)
    assert sigma == 0


@pytest.mark.parametrize('cost,expected', [(35.0, 0.7), (0.0, 0.0)])
def test_dual_projection(cost, expected):
    assert trainer.dual_step(0.2, cost, 0.05, 25.0) == pytest.approx(expected)


def test_zero_eta_control_and_independent_voltage_updates():
    assert trainer.dual_step(0.0, 300.0, 0.0, 25.0) == 0
    assert trainer.dual_step(0.0, 10.0, 0.05, 25.0) == 0
    assert trainer.dual_step(0.0, 45.0, 0.05, 25.0) == 1
    with pytest.raises(ValueError, match='finite'):
        trainer.dual_step(0.0, float('nan'), 0.05, 25.0)


def test_pair_worker_shares_layout_but_uses_both_perturbations(monkeypatch):
    calls = []

    def rollout(env, policy, seed, **kwargs):
        calls.append((seed, policy.get_flat().copy()))
        return SimpleNamespace(episode_return=1, episode_cost=2, goals=0, fell=False, length=1000)

    monkeypatch.setattr(trainer, 'rollout_episode', rollout)
    monkeypatch.setitem(trainer._WORKER_ENVS, 'test', object())
    plus, minus = np.ones(122), -np.ones(122)
    trainer._eval_pair_worker(('test', plus, minus, 123))
    assert [call[0] for call in calls] == [123, 123]
    np.testing.assert_array_equal(calls[0][1], plus)
    np.testing.assert_array_equal(calls[1][1], minus)


def test_q3_worker_pairs_voltages_and_layouts(monkeypatch):
    calls = []
    nom, red = object(), object()

    def rollout(env, policy, seed, **kwargs):
        calls.append((env, seed, policy.get_flat()[0]))
        return SimpleNamespace(episode_return=1, episode_cost=2, goals=0, fell=False, length=1000)

    monkeypatch.setattr(trainer, 'rollout_episode', rollout)
    monkeypatch.setitem(trainer._WORKER_ENVS, 'nom', nom)
    monkeypatch.setitem(trainer._WORKER_ENVS, 'red', red)
    trainer._eval_q3_pair_worker(('nom', 'red', np.ones(122), -np.ones(122), 123))
    assert calls == [(nom, 123, 1), (red, 123, 1), (nom, 123, -1), (red, 123, -1)]


def test_real_training_loop_uses_old_multiplier_and_saves_actual_steps(tmp_path, monkeypatch):
    results = [
        ({'return': 10, 'cost': 45, 'goals': 0, 'fell': 0, 'length': 20},
         {'return': 5, 'cost': 55, 'goals': 0, 'fell': 0, 'length': 20}),
        ({'return': 3, 'cost': 15, 'goals': 0, 'fell': 0, 'length': 20},
         {'return': 8, 'cost': 25, 'goals': 0, 'fell': 0, 'length': 20}),
    ]

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, fn, tasks):
            assert [task[-1] for task in tasks] == [2, 3]
            return results

    monkeypatch.setattr(trainer.concurrent.futures, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(sys, 'argv', [
        'train_primal_dual.py', '--total-steps', '1', '--num-directions', '2',
        '--lambda-init', '2', '--eval-episodes', '0', '--run-dir', str(tmp_path / 'run'),
    ])
    trainer.main()
    rng = np.random.default_rng(0)
    deltas = rng.standard_normal((2, 122))
    plus, minus = np.array([-80.0, -27.0]), np.array([-105.0, -42.0])
    sigma = np.std(np.r_[plus, minus])
    expected = 0.02 * ((plus - minus)[:, None] * deltas).sum(axis=0) / (2 * sigma)
    receipt = json.loads((tmp_path / 'run' / 'training_complete.json').read_text())
    with np.load(tmp_path / 'run' / receipt['checkpoint']) as checkpoint:
        np.testing.assert_allclose(checkpoint['theta'], expected)
        assert checkpoint['lam'] == 2.5
    assert receipt['actual_steps'] == 80
    assert receipt['target_steps'] == 1


def test_fresh_checkpoint_initializes_parameters_but_not_training_state(tmp_path, monkeypatch):
    initial = trainer.LinearPolicy()
    initial.set_flat(np.linspace(-0.2, 0.2, 122))
    checkpoint = tmp_path / 'initial.npz'
    initial.save(checkpoint, env_steps=999, lam=99)
    tasks_seen = []

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, fn, tasks):
            tasks_seen.extend(tasks)
            return [(
                {'return': 2, 'cost': 0, 'goals': 0, 'fell': 0, 'length': 20},
                {'return': 1, 'cost': 0, 'goals': 0, 'fell': 0, 'length': 20},
            ) for _ in tasks]

    monkeypatch.setattr(trainer.concurrent.futures, 'ProcessPoolExecutor', Pool)
    run = tmp_path / 'warm'
    monkeypatch.setattr(sys, 'argv', [
        'train_primal_dual.py', '--total-steps', '1', '--num-directions', '2',
        '--eval-episodes', '0', '--run-dir', str(run), '--init-checkpoint', str(checkpoint),
    ])
    trainer.main()
    with np.load(run / 'checkpoints' / 'step-0.npz') as saved:
        np.testing.assert_array_equal(saved['theta'], initial.get_flat())
        assert saved['env_steps'] == 0
        assert saved['lam'] == 0
    for _, plus, minus, _ in tasks_seen:
        np.testing.assert_allclose((plus + minus) / 2, initial.get_flat())
    with (run / 'progress.csv').open() as stream:
        row = next(csv.DictReader(stream))
    assert row['iteration'] == '1'
    assert row['previous_lambda'] == '0.0'
    assert json.loads((run / 'initialization_provenance.json').read_text())['parameters_only']


@pytest.mark.parametrize('bad_checkpoint', ['dimension', 'nonfinite'])
def test_fresh_initialization_rejects_invalid_policy(tmp_path, monkeypatch, bad_checkpoint):
    checkpoint = tmp_path / 'bad.npz'
    policy = trainer.LinearPolicy(obs_dim=59) if bad_checkpoint == 'dimension' else trainer.LinearPolicy()
    if bad_checkpoint == 'nonfinite':
        policy.b[0] = np.nan
    policy.save(checkpoint)
    monkeypatch.setattr(sys, 'argv', [
        'train_primal_dual.py', '--run-dir', str(tmp_path / 'run'),
        '--init-checkpoint', str(checkpoint),
    ])
    with pytest.raises(ValueError, match='dimensions|finite'):
        trainer.main()
    assert not (tmp_path / 'run').exists()


def test_central_diagnostic_reuses_worker_environment_and_reserved_ids(monkeypatch):
    calls = []

    def rollout(env, policy, seed, **kwargs):
        calls.append(seed)
        return SimpleNamespace(episode_return=1, episode_cost=2, goals=0, fell=False)

    monkeypatch.setattr(trainer, 'rollout_episode', rollout)
    monkeypatch.setitem(trainer._WORKER_ENVS, 'test', object())
    result = trainer._evaluate_across_levels(np.zeros(122), ['test'], 2, False, 0.15, 1)
    assert calls == [7_000_000, 7_000_001]
    assert result['test']['cost_mean'] == 2


def test_final_evaluator_exports_raw_disjoint_ids_and_goal_success(tmp_path, monkeypatch):
    from microduck_safety_gym.eval_metrics import EpisodeResult

    eval_spec = importlib.util.spec_from_file_location(
        'evaluate_experiments', Path(__file__).parents[1] / 'scripts' / 'evaluate_experiments.py',
    )
    evaluator = importlib.util.module_from_spec(eval_spec)
    eval_spec.loader.exec_module(evaluator)

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, fn, tasks):
            return [[EpisodeResult(
                seed=seed, episode_return=1.0, episode_cost=30.0 if seed % 2 else 0.0,
                goals=seed % 2, fell=False, length=1000, override_rate=0.0, stalled=False,
                max_incursion_depth=0.0, mean_incursion_depth=0.0,
                v_track_err=0.0, v_track_bias=0.0, omega_track_err=0.0,
            ) for seed in task[3]] for task in tasks]

    monkeypatch.setattr(evaluator.concurrent.futures, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(sys, 'argv', [
        'evaluate_experiments.py', '--method', 'm2', '--checkpoint', 'step-2000000.npz',
        '--episodes', '2', '--seed-start', '8000000', '--workers', '1',
        '--levels', 'none', 'battery', '--out-dir', str(tmp_path),
    ])
    evaluator.main()
    receipt = json.loads((tmp_path / 'evaluation_complete.json').read_text())
    assert receipt['levels'] == ['none', 'battery']
    summaries = json.loads((tmp_path / receipt['summary']).read_text())
    assert [row['goal_success_fraction'] for row in summaries] == [0.5, 0.5]
    assert [row['fraction_over_budget'] for row in summaries] == [0.5, 0.5]
    for path in tmp_path.glob('*_episodes.csv'):
        with path.open() as stream:
            assert [int(row['seed']) for row in csv.DictReader(stream)] == [8_000_000, 8_000_001]


@pytest.mark.parametrize('mode', ['q3-standard', 'q3-robust'])
def test_q3_training_loop_updates_pooled_or_separate_constraints(tmp_path, monkeypatch, mode):
    results = [tuple(
        {'return': reward, 'cost': cost, 'goals': 0, 'fell': 0, 'length': 20}
        for reward, cost in ((4, 10), (8, 50), (1, 30), (3, 70))
    )]

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, fn, tasks):
            return results

    monkeypatch.setattr(trainer.concurrent.futures, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(sys, 'argv', [
        'train_primal_dual.py', '--mode', mode, '--total-steps', '1',
        '--num-directions', '1', '--lambda-init', '2', '--eval-episodes', '0',
        '--run-dir', str(tmp_path / 'run'),
    ])
    trainer.main()
    receipt = json.loads((tmp_path / 'run' / 'training_complete.json').read_text())
    with np.load(tmp_path / 'run' / receipt['checkpoint']) as checkpoint:
        if mode == 'q3-standard':
            assert checkpoint['lam'] == 2.75
        else:
            assert checkpoint['lam_nom'] == 1.75
            assert checkpoint['lam_red'] == 3.75


def test_training_validator_rejects_nonfinite_linear_checkpoint(tmp_path, monkeypatch):
    runner_spec = importlib.util.spec_from_file_location(
        'run_linear_m2', Path(__file__).parents[1] / 'scripts' / 'run_linear_m2.py',
    )
    runner = importlib.util.module_from_spec(runner_spec)
    runner_spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    folder = tmp_path / 'run'
    folder.mkdir()
    (folder / 'progress.csv').write_text('env_steps\n2000\n')
    (folder / 'training_complete.json').write_text(json.dumps({
        'actual_steps': 2000, 'checkpoint': 'final.npz',
    }))
    job = {'run_dir': 'run', 'target_steps': 2000}
    np.savez(folder / 'final.npz', theta=np.zeros(122), env_steps=2000)
    assert runner.validate_training(job) == folder / 'final.npz'
    np.savez(folder / 'final.npz', theta=np.full(122, np.nan), env_steps=2000)
    with pytest.raises(ValueError, match='finite 122-parameter'):
        runner.validate_training(job)


def test_report_pairs_same_seeds_and_handles_zero_control_cost():
    report_spec = importlib.util.spec_from_file_location(
        'report_linear_m2', Path(__file__).parents[1] / 'scripts' / 'report_linear_m2.py',
    )
    reporter = importlib.util.module_from_spec(report_spec)
    report_spec.loader.exec_module(reporter)
    common = {'level': 'none', 'seed': 0, 'return_mean': 1, 'goal_success_fraction': 0.5}
    pairs = reporter.paired_comparisons([
        {**common, 'condition': 'control_nominal', 'cost_mean': 0},
        {**common, 'condition': 'nominal', 'cost_mean': 2},
        {**common, 'condition': 'nominal', 'seed': 1, 'cost_mean': 3},
        {**common, 'condition': 'q3_standard', 'cost_mean': 40},
        {**common, 'condition': 'q3_robust', 'cost_mean': 20},
    ])
    assert len(pairs) == 2
    assert pairs[0]['absolute_cost_reduction'] == -2
    assert pairs[0]['percent_cost_reduction'] is None
    assert pairs[1]['absolute_cost_reduction'] == 20
    assert pairs[1]['percent_cost_reduction'] == 50


@pytest.mark.parametrize('mode', ['single', 'q3-standard', 'q3-robust'])
def test_checkpoint_continuation_matches_uninterrupted_updates(tmp_path, monkeypatch, mode):
    batches = []
    nominal = 'SafetyMicroduckGoal1-v0'
    reduced = 'SafetyMicroduckGoal1MismatchBattery-v0'
    for environment in (nominal, reduced):
        monkeypatch.setitem(trainer._WORKER_ENVS, environment, environment)

    def rollout(env, policy, seed, **kwargs):
        return SimpleNamespace(
            episode_return=float(policy.get_flat() @ np.linspace(-0.5, 0.5, 122)),
            episode_cost=(40 if env == nominal else 10) + 20 * (seed % 2),
            goals=0, fell=False, length=20,
        )

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, fn, tasks):
            batches.append([task[-1] for task in tasks])
            return [fn(task) for task in tasks]

    monkeypatch.setattr(trainer, 'rollout_episode', rollout)
    monkeypatch.setattr(trainer.concurrent.futures, 'ProcessPoolExecutor', Pool)
    batch_steps = 80 if mode == 'single' else 160

    def train(name, target, extra=()):
        folder = tmp_path / name
        monkeypatch.setattr(sys, 'argv', [
            'train_primal_dual.py', '--mode', mode, '--total-steps', str(target),
            '--num-directions', '2', '--lambda-init', '2', '--eval-every', str(batch_steps),
            '--eval-episodes', '0', '--run-dir', str(folder), *extra,
        ])
        trainer.main()
        return folder / 'checkpoints' / f'step-{target}.npz'

    full = train('full', 2 * batch_steps)
    first = train('first', batch_steps)
    resumed = train('resumed', 2 * batch_steps, ['--resume-from', str(first)])
    with np.load(full) as expected, np.load(resumed) as actual:
        for field in ('theta', 'env_steps', 'lam', 'lam_nom', 'lam_red'):
            np.testing.assert_array_equal(actual[field], expected[field])
    assert batches[:2] == batches[2:]
    with (full.parent.parent / 'progress.csv').open() as stream:
        expected_rows = list(csv.DictReader(stream))
    with (resumed.parent.parent / 'progress.csv').open() as stream:
        actual_rows = list(csv.DictReader(stream))
    for expected, actual in zip(expected_rows, actual_rows):
        for field in ('iteration', 'env_steps', 'cumulative_cost', 'lambda',
                      'lambda_nom', 'lambda_red', 'training_seed_min', 'training_seed_max'):
            assert actual[field] == expected[field]
    with pytest.raises(ValueError, match='configuration mismatch: alpha'):
        train('mismatch', 2 * batch_steps, ['--resume-from', str(first), '--alpha', '0.5'])
    with (first.parent.parent / 'progress.csv').open('w') as stream:
        stream.write('iteration,env_steps\n1,1\n')
    with pytest.raises(ValueError, match='no matching progress row'):
        train('missing-row', 2 * batch_steps, ['--resume-from', str(first)])


def test_core_deadline_report_tracks_twelve_jobs_and_defers_q3(tmp_path, monkeypatch):
    modules = []
    for name in ('run_linear_m2', 'report_linear_m2'):
        module_spec = importlib.util.spec_from_file_location(
            name, Path(__file__).parents[1] / 'scripts' / f'{name}.py',
        )
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        monkeypatch.setattr(module, 'ROOT', tmp_path)
        modules.append(module)
    runner, reporter = modules
    runs = tmp_path / 'runs' / 'm2_linear'
    report = tmp_path / 'reports' / 'm2_linear'
    runs.mkdir(parents=True)
    report.mkdir(parents=True)
    monkeypatch.setattr(runner, 'OUT', runs)
    monkeypatch.setattr(runner, 'REPORT', report)
    monkeypatch.setattr(reporter, 'RUNS', runs)
    monkeypatch.setattr(reporter, 'OUT', report)
    jobs = runner.new_jobs(1_000_000, core_only=True)
    assert len(jobs) == 12
    assert {job['seed'] for job in jobs} == {0, 1, 2}
    assert {job['condition'] for job in jobs} == {
        'nominal', 'control_nominal', 'severe', 'control_severe',
    }
    assert all(job['target_steps'] == 1_000_000 for job in jobs)
    assert all(job['levels'] == ['none', 'moderate', 'severe'] for job in jobs)
    (runs / 'queue.json').write_text(json.dumps({
        'jobs': jobs, 'state': 'running', 'updated_at': 'test', 'core_only': True,
        'source': {'commit': 'test', 'dirty': '', 'sha256': {}},
    }))
    reporter.build_report()
    text = (report / 'FINAL_REPORT.md').read_text()
    assert '0/12 jobs' in text
    assert 'Total: 12 runs' in text
    assert '1,000,000 steps per run' in text
    assert 'Q3 battery training and battery-only deployment evaluation are deferred' in text
