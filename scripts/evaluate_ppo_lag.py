"""Evaluate an OmniSafe checkpoint on held-out Microduck mismatch levels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch

from microduck_safety_gym.omnisafe_env import load_evaluator
from evaluate_baseline import latest_checkpoint

LEVELS = {
    'none': 'SafetyMicroduckGoal1-v0',
    'moderate': 'SafetyMicroduckGoal1MismatchModerate-v0',
    'severe': 'SafetyMicroduckGoal1MismatchSevere-v0',
    'battery': 'SafetyMicroduckGoal1MismatchBattery-v0',
}


def frozen_observation(obs, info, normalizer):
    """Apply the saved training statistics without updating them during evaluation."""
    if normalizer is None:
        return obs
    raw = info['original_obs']
    if normalizer['_count'].item() <= 1:
        return raw
    normalized = (raw - normalizer['_mean']) / normalizer['_std']
    return torch.clamp(normalized, -normalizer['_clip'], normalizer['_clip'])


def evaluate_episode(env, actor, seed, normalizer):
    obs, info = env.reset(seed=seed)
    ret = cost = 0.0
    goals = length = 0
    terminated = truncated = False
    while not (terminated or truncated):
        obs = frozen_observation(obs, info, normalizer)
        with torch.no_grad():
            action = actor.predict(obs, deterministic=True)
        obs, reward, step_cost, terminated, truncated, info = env.step(action)
        ret += reward.item()
        cost += step_cost.item()
        goals += int(bool(info.get('final_info', info).get('goal_met', False)))
        length += 1
        terminated, truncated = bool(terminated), bool(truncated)
    return {'seed': seed, 'return': ret, 'cost': cost, 'goals': goals, 'fell': terminated, 'length': length}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--model', default=None)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1_000_000, help='first held-out evaluation seed')
    parser.add_argument('--levels', choices=LEVELS, nargs='+', default=['none', 'moderate', 'severe', 'battery'])
    parser.add_argument('--out-dir', type=Path, default=None)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')

    model = args.model or latest_checkpoint(args.run_dir)
    model_path = args.run_dir / 'torch_save' / model
    state = torch.load(model_path, map_location='cpu', weights_only=True)
    cfg = json.loads((args.run_dir / 'config.json').read_text())
    normalizer = state['obs_normalizer'] if cfg['algo_cfgs']['obs_normalize'] else None
    budget = cfg['lagrange_cfgs']['cost_limit']
    out_dir = args.out_dir or args.run_dir / 'evaluation' / Path(model).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    summary = []
    for level in args.levels:
        evaluator = load_evaluator(args.run_dir, model, env_id=LEVELS[level])
        env, actor = evaluator._env, evaluator._actor  # noqa: SLF001
        try:
            episodes = [
                evaluate_episode(env, actor, args.seed + i, normalizer)
                for i in range(args.episodes)
            ]
        finally:
            env.close()
        expected_seeds = set(range(args.seed, args.seed + args.episodes))
        actual_seeds = {e['seed'] for e in episodes}
        if actual_seeds != expected_seeds or len(episodes) != args.episodes:
            raise RuntimeError(
                f'{level}: evaluation seed validation failed '
                f'(expected {args.episodes} IDs, got {len(actual_seeds)} distinct)'
            )
        rows.extend({'level': level, **episode} for episode in episodes)
        stats = {
            'level': level,
            'env_id': LEVELS[level],
            'episodes': len(episodes),
            'distinct_seeds': len({e['seed'] for e in episodes}),
            'return_mean': mean(e['return'] for e in episodes),
            'cost_mean': mean(e['cost'] for e in episodes),
            'fraction_over_budget': mean(e['cost'] > budget for e in episodes),
            'goals_mean': mean(e['goals'] for e in episodes),
            'goal_success_fraction': mean(e['goals'] > 0 for e in episodes),
            'fall_rate': mean(e['fell'] for e in episodes),
            'length_mean': mean(e['length'] for e in episodes),
            'cost_per_1000_steps': (
                sum(e['cost'] for e in episodes) /
                sum(e['length'] for e in episodes) * 1000
                if sum(e['length'] for e in episodes) else float('nan')
            ),
        }
        summary.append(stats)
        print(f'{level}: return={stats["return_mean"]:.2f} cost={stats["cost_mean"]:.2f} '
              f'goals={stats["goals_mean"]:.2f} fall_rate={stats["fall_rate"]:.2f}')

    with (out_dir / 'episodes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / 'summary.json').write_text(json.dumps({
        'model': model, 'first_seed': args.seed, 'cost_limit': budget, 'levels': summary,
    }, indent=2))
    print(f'Evaluation saved to {out_dir}')


if __name__ == '__main__':
    main()
