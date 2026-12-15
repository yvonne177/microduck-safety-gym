"""Tests for the project PPO-Lagrangian integration."""

from __future__ import annotations

import importlib
import importlib.util
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from microduck_safety_gym.omnisafe_ppo_lag import (
    MetricsAdapter,
    ProjectPPOLag,
    projected_multiplier,
)
from omnisafe.adapter import OnPolicyAdapter
from omnisafe.algorithms.on_policy.base.ppo import PPO
from omnisafe.common.lagrange import Lagrange


def test_short_run_can_match_full_run_actor_learning_rate_schedule():
    spec = importlib.util.spec_from_file_location('train_ppo_lag', Path(__file__).parents[1] / 'scripts/train_ppo_lag.py')
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    optimizers = [torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.003) for _ in range(2)]
    full = torch.optim.lr_scheduler.LinearLR(optimizers[0], start_factor=1.0, end_factor=0.0, total_iters=100)
    short = torch.optim.lr_scheduler.LinearLR(optimizers[1], start_factor=1.0, end_factor=0.0, total_iters=40)
    agent = SimpleNamespace(agent=SimpleNamespace(_actor_critic=SimpleNamespace(actor_scheduler=short)))
    trainer.set_lr_decay_horizon(agent, 100)
    for _ in range(40):
        assert short.get_last_lr() == pytest.approx(full.get_last_lr())
        for optimizer, scheduler in zip(optimizers, (full, short)):
            optimizer.step()
            scheduler.step()
    assert short.get_last_lr() == pytest.approx(full.get_last_lr())
    with pytest.raises(ValueError, match='before training'):
        trainer.set_lr_decay_horizon(agent, 100)


def test_comparison_evaluation_rejects_unpaired_ids_and_wrong_summaries(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        'ppo_comparison', Path(__file__).parents[1] / 'scripts/run_ppo_m2_comparison.py',
    )
    comparison = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comparison)
    monkeypatch.setattr(comparison, 'EPISODES', 2)
    rows = [
        {'level': 'none', 'seed': 8000000, 'return': 2, 'cost': 30, 'goals': 1, 'fell': 'False'},
        {'level': 'none', 'seed': 8000001, 'return': 0, 'cost': 0, 'goals': 0, 'fell': 'False'},
    ]
    summary = {
        'first_seed': 8000000, 'model': 'epoch-40.pt',
        'levels': [{'level': 'none', 'cost_mean': 15, 'return_mean': 1,
                    'goal_success_fraction': 0.5, 'fall_rate': 0, 'fraction_over_budget': 0.5}],
    }

    def save():
        with (tmp_path / 'episodes.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        (tmp_path / 'summary.json').write_text(json.dumps(summary))

    save()
    assert comparison.validate_evaluation(tmp_path)['cost_mean'] == 15
    rows[1]['seed'] = 8000000
    save()
    with pytest.raises(ValueError, match='IDs missing or duplicated'):
        comparison.validate_evaluation(tmp_path)
    rows[1]['seed'] = 8000001
    summary['levels'][0]['cost_mean'] = 0
    save()
    with pytest.raises(ValueError, match='disagrees with raw cost'):
        comparison.validate_evaluation(tmp_path)


@pytest.mark.parametrize(
    ('initial', 'cost', 'expected'),
    [(1.0, 30.0, 1.5), (1.0, 20.0, 0.5), (0.1, 20.0, 0.0)],
)
def test_projected_sgd_multiplier(initial, cost, expected):
    lagrange = Lagrange(
        cost_limit=25.0, lagrangian_multiplier_init=initial,
        lambda_lr=0.1, lambda_optimizer='SGD',
    )
    lagrange.update_lagrange_multiplier(cost)
    assert lagrange.lagrangian_multiplier.item() == pytest.approx(expected)


@pytest.mark.parametrize(
    ('initial', 'cost', 'lr', 'expected'),
    [
        (0.71925, 50.05, 0.035, max(0.0, 0.71925 + 0.035 * (50.05 - 25.0))),
        (1.58725, 56.65, 0.035, max(0.0, 1.58725 + 0.035 * (56.65 - 25.0))),
        (1.41225, 0.0, 0.035, max(0.0, 1.41225 + 0.035 * (0.0 - 25.0))),
        (0.4, 25.0, 0.035, 0.4),
    ],
)
def test_projected_sgd_equation(initial, cost, lr, expected):
    lagrange = Lagrange(
        cost_limit=25.0,
        lagrangian_multiplier_init=initial,
        lambda_lr=lr,
        lambda_optimizer='SGD',
    )
    lagrange.update_lagrange_multiplier(cost)
    assert lagrange.lagrangian_multiplier.item() == pytest.approx(expected)
    assert lagrange.lagrangian_multiplier.item() >= 0.0


def test_combined_advantage():
    algo = ProjectPPOLag.__new__(ProjectPPOLag)
    algo._lagrange = SimpleNamespace(lagrangian_multiplier=torch.tensor(2.0))
    result = algo._compute_adv_surrogate(torch.tensor([6.0]), torch.tensor([1.5]))
    assert result.item() == pytest.approx(1.0)


def test_update_uses_current_epoch_cost(monkeypatch):
    algo = ProjectPPOLag.__new__(ProjectPPOLag)
    lagrange = Lagrange(cost_limit=25.0, lagrangian_multiplier_init=1.0, lambda_lr=0.1, lambda_optimizer='SGD')
    algo._lagrange = lagrange
    stored = []
    algo._logger = SimpleNamespace(
        get_stats=lambda key: (30.0,) if key == 'Metrics/EpochEpCost' else pytest.fail(key),
        store=stored.append,
    )
    updates = []
    monkeypatch.setattr(PPO, '_update', lambda self: updates.append(self))
    algo._update()
    assert updates == [algo]
    assert lagrange.lagrangian_multiplier.item() == pytest.approx(1.5)
    assert stored[0]['Metrics/LagrangeMultiplier'] == pytest.approx(1.5)
    assert stored[0]['Metrics/PreviousLambda'] == pytest.approx(1.0)
    assert stored[0]['Metrics/ConstraintViolation'] == pytest.approx(5.0)
    assert stored[0]['Metrics/UpdatedLambda'] == pytest.approx(1.5)


def test_no_completed_episode_fails_before_update(monkeypatch):
    algo = ProjectPPOLag.__new__(ProjectPPOLag)
    algo._logger = SimpleNamespace(get_stats=lambda key: (float('nan'),))
    monkeypatch.setattr(PPO, '_update', lambda self: pytest.fail('must not update'))
    with pytest.raises(RuntimeError, match='No completed episodes'):
        algo._update()


def _initialized_adapter():
    adapter = MetricsAdapter.__new__(MetricsAdapter)
    adapter.cumulative_cost = 0.0
    adapter._epoch_hazard_cost = 0.0
    adapter._epoch_env_steps = 0
    adapter._episode_cost = 0.0
    adapter._episode_return = 0.0
    adapter._episode_length = 0
    adapter._episode_goals = 0
    adapter._episode_returns = []
    adapter._episode_costs = []
    adapter._episode_lengths = []
    adapter._episode_goals_list = []
    adapter._episode_falls = []
    adapter._rollout_voltages = []
    adapter._episode_cost_nom = []
    adapter._episode_cost_red = []
    adapter._episode_return_nom = []
    adapter._episode_return_red = []
    adapter._episode_lengths_nom = []
    adapter._episode_lengths_red = []
    adapter._episode_falls_nom = []
    adapter._episode_falls_red = []
    adapter._episode_goals_nom = []
    adapter._episode_goals_red = []
    return adapter


def test_training_cost_goals_falls_and_timeout(monkeypatch):
    adapter = _initialized_adapter()
    sequence = iter([
        (torch.tensor([1.0]), torch.tensor([1.0]), torch.tensor([False]), torch.tensor([False]), {'goal_met': True}),
        (torch.tensor([2.0]), torch.tensor([2.0]), torch.tensor([True]), torch.tensor([False]), {'final_info': {'goal_met': False}}),
        (torch.tensor([3.0]), torch.tensor([1.0]), torch.tensor([False]), torch.tensor([True]), {'final_info': {'goal_met': False}}),
    ])
    def fake_step(self, action):
        reward, cost, terminated, truncated, info = next(sequence)
        return (
            torch.zeros(1),
            reward,
            cost,
            terminated,
            truncated,
            {'original_reward': reward, 'original_cost': cost, **info},
        )
    monkeypatch.setattr(OnPolicyAdapter, 'step', fake_step)
    adapter.step(torch.zeros(1))
    adapter.step(torch.zeros(1))
    adapter.step(torch.zeros(1))
    assert adapter.cumulative_cost == 4.0
    assert adapter._epoch_hazard_cost == 4.0
    assert adapter._epoch_env_steps == 3
    assert adapter._episode_costs == [3.0, 1.0]
    assert adapter._episode_returns == [3.0, 3.0]
    assert adapter._episode_lengths == [2, 1]
    assert adapter._episode_goals_list == [1, 0]
    assert adapter._episode_falls == [True, False]


def test_episode_metrics_and_final_info(monkeypatch):
    adapter = _initialized_adapter()
    adapter._episode_cost = 27.0
    adapter._episode_return = 3.0
    adapter._episode_length = 1
    adapter._episode_goals = 1
    monkeypatch.setattr(
        OnPolicyAdapter, 'step',
        lambda self, action: (
            torch.zeros(1), torch.zeros(1), torch.tensor([1.0]),
            torch.tensor([True]), torch.tensor([False]),
            {'original_reward': torch.tensor([3.0]), 'original_cost': torch.tensor([1.0]),
             'final_info': {'goal_met': True}},
        ),
    )
    records = []
    logger = SimpleNamespace(store=records.append)
    adapter.step(torch.zeros(1))
    def fake_rollout(self, *args):
        self._epoch_hazard_cost = 28.0
        self._epoch_env_steps = 2
        self._episode_returns = [4.0]
        self._episode_costs = [28.0]
        self._episode_lengths = [2]
        self._episode_goals_list = [2]
        self._episode_falls = [True]
    monkeypatch.setattr(OnPolicyAdapter, 'rollout', fake_rollout)
    adapter.rollout(20000, None, None, logger)
    record = records[0]
    assert record['Metrics/EpochEpCost'] == 28.0
    assert record['Metrics/EpochGoals'] == 2.0
    assert record['Metrics/EpochFalls'] == 1.0
    assert record['Metrics/CompletedEpisodes'] == 1.0
    assert record['Metrics/MeanEpisodeLength'] == 2.0


def test_evaluation_uses_frozen_statistics_and_records_goals(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    evaluate = importlib.import_module('evaluate_ppo_lag')
    normalizer = {
        '_count': torch.tensor(10),
        '_mean': torch.tensor([2.0]),
        '_std': torch.tensor([2.0]),
        '_clip': torch.tensor([5.0]),
    }

    class Env:
        def reset(self, seed):
            assert seed == 100
            return torch.tensor([99.0]), {'original_obs': torch.tensor([6.0])}

        def step(self, action):
            assert action.item() == pytest.approx(2.0)
            return (
                torch.tensor([99.0]), torch.tensor(3.0), torch.tensor(1.0),
                torch.tensor(True), torch.tensor(False), {'final_info': {'goal_met': True}},
            )

    actor = SimpleNamespace(predict=lambda obs, deterministic: obs)
    result = evaluate.evaluate_episode(Env(), actor, 100, normalizer)
    assert result == {'seed': 100, 'return': 3.0, 'cost': 1.0, 'goals': 1, 'fell': True, 'length': 1}
    assert normalizer['_mean'].item() == 2.0


@pytest.mark.parametrize(
    ('initial', 'cost', 'expected'),
    [
        (0.0, 30.0, 0.175),
        (1.0, 20.0, 0.825),
        (1.0, 25.0, 1.0),
        (0.1, 0.0, 0.0),
    ],
)
def test_robust_projected_multipliers(initial, cost, expected):
    assert projected_multiplier(initial, cost, 25.0, 0.035) == pytest.approx(expected)


def test_robust_projected_multiplier_skips_missing_group():
    initial = 1.25
    assert projected_multiplier(initial, float('nan'), 25.0, 0.035) == initial


def test_mixed_voltage_advantage_pairs():
    adv_r = torch.tensor([6.0, 6.0])
    adv_c = torch.tensor([1.5, 1.5])
    voltage = torch.tensor([7.4, 6.0])
    lambda_nom = torch.tensor(1.0)
    lambda_red = torch.tensor(2.0)
    batch_is_red = voltage <= 6.7
    lambda_batch = torch.where(batch_is_red, lambda_red, lambda_nom)
    combined = (adv_r - lambda_batch * adv_c) / (1.0 + lambda_batch)
    assert combined.tolist() == pytest.approx([2.25, 1.0])
