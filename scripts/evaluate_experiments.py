"""Evaluate B0, B0+M3 (CBF), and M2 checkpoints on fixed layouts across mismatch levels.

Implements the evaluation protocol from Proposal Sections 4 & 5:
- 100 fixed layouts (seeds 0..99) by default.
- Evaluates across combined levels (none, moderate, severe) and single-knob ablations
  (delay, battery, shoves, friction).
- Reports return, goals, cost (vs. d=25), falls, stalls, CBF override rate, incursion depth,
  and command-tracking error (v_track_err, v_track_bias, omega_track_err).

Examples:
    python scripts/evaluate_experiments.py --method b0 --episodes 100
    python scripts/evaluate_experiments.py --method b0+cbf --episodes 100
    python scripts/evaluate_experiments.py --method m2 --checkpoint runs/M2-.../checkpoints/step-2000000.npz
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import dataclasses
import json
import os
from pathlib import Path

from microduck_safety_gym.controllers import CBFSafetyFilter, LidarGoalPolicy, LinearPolicy
from microduck_safety_gym.eval_metrics import EpisodeResult, rollout_episode, summarize_results

ALL_LEVEL_ENVS = [
    ('none', 'SafetyMicroduckGoal1-v0'),
    ('moderate', 'SafetyMicroduckGoal1MismatchModerate-v0'),
    ('severe', 'SafetyMicroduckGoal1MismatchSevere-v0'),
    ('delay', 'SafetyMicroduckGoal1MismatchDelay-v0'),
    ('battery', 'SafetyMicroduckGoal1MismatchBattery-v0'),
    ('shoves', 'SafetyMicroduckGoal1MismatchShoves-v0'),
    ('friction', 'SafetyMicroduckGoal1MismatchFriction-v0'),
]


def _run_batch(task_args: tuple) -> list[EpisodeResult]:
    env_id, method, checkpoint, seeds, k_psi, psi_0, lookahead, alpha = task_args
    import microduck_safety_gym  # noqa: F401, PLC0415
    import safety_gymnasium  # noqa: PLC0415

    env = safety_gymnasium.make(env_id)
    if method in ('b0', 'b0+cbf'):
        policy = LidarGoalPolicy.from_env(env, k_psi=k_psi, psi_0=psi_0)
    else:
        policy = LinearPolicy.load(checkpoint)

    cbf = CBFSafetyFilter(lookahead=lookahead, alpha=alpha) if method in ('b0+cbf', 'm2+cbf') else None
    results = [rollout_episode(env, policy, seed=s, cbf=cbf) for s in seeds]
    env.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--method', choices=('b0', 'b0+cbf', 'm2', 'm2+cbf'), required=True)
    parser.add_argument('--checkpoint', type=Path, default=None, help='required for m2 / m2+cbf')
    parser.add_argument('--episodes', type=int, default=100, help='number of fixed layouts (seeds 0..N-1)')
    parser.add_argument('--seed-start', type=int, default=0, help='use 8000000 for held-out M2 evaluation')
    parser.add_argument('--levels', nargs='+', default=[name for name, _ in ALL_LEVEL_ENVS])
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--k-psi', type=float, default=2.0)
    parser.add_argument('--psi-0', type=float, default=0.6)
    parser.add_argument('--cbf-lookahead', type=float, default=0.15)
    parser.add_argument('--cbf-alpha', type=float, default=1.0)
    parser.add_argument('--out-dir', type=Path, default=Path('runs/eval'))
    args = parser.parse_args()
    if args.episodes < 1 or args.workers < 1 or args.seed_start < 0:
        parser.error('episodes/workers must be positive and seed-start nonnegative')

    if args.method in ('m2', 'm2+cbf') and args.checkpoint is None:
        parser.error('--checkpoint is required for m2 / m2+cbf')

    env_map = dict(ALL_LEVEL_ENVS)
    selected = [(lvl, env_map[lvl]) for lvl in args.levels]
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    workers = max(1, args.workers)
    chunks = [seeds[i::workers] for i in range(workers) if seeds[i::workers]]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.method.replace('+', '_')
    if args.checkpoint is not None:
        tag += f'_{args.checkpoint.stem}'
    summary_rows: list[dict] = []

    # Closed envs linger in reference cycles, so a reused worker grows by about 0.3 GB per env it
    # builds (one per level) and the pool runs out of memory partway through all levels. One
    # batch per worker process keeps it flat.
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as pool:
        for level_name, env_id in selected:
            tasks = [
                (
                    env_id,
                    args.method,
                    args.checkpoint,
                    chunk,
                    args.k_psi,
                    args.psi_0,
                    args.cbf_lookahead,
                    args.cbf_alpha,
                )
                for chunk in chunks
            ]
            all_results: list[EpisodeResult] = []
            for batch in pool.map(_run_batch, tasks):
                all_results.extend(batch)
            all_results.sort(key=lambda r: r.seed)
            if [result.seed for result in all_results] != seeds:
                raise RuntimeError(f'{level_name}: missing, duplicate or unexpected episode IDs')
            raw_path = args.out_dir / f'{tag}_{level_name}_episodes.csv'
            raw_rows = [dataclasses.asdict(result) for result in all_results]
            with raw_path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(raw_rows[0]))
                writer.writeheader()
                writer.writerows(raw_rows)

            summary = {'method': args.method, 'level': level_name, 'env_id': env_id, **summarize_results(all_results)}
            summary.update(
                goal_success_fraction=sum(result.goals > 0 for result in all_results) / len(all_results),
                fraction_over_budget=sum(result.episode_cost > 25 for result in all_results) / len(all_results),
                cost_per_1000_steps=1000 * sum(result.episode_cost for result in all_results)
                / sum(result.length for result in all_results),
                seed_start=args.seed_start,
            )
            summary_rows.append(summary)
            print(
                f'{args.method:7s} | {level_name:8s} | ret {summary["return_mean"]:6.2f} | '
                f'cost {summary["cost_mean"]:5.1f} | goals {summary["goals_mean"]:4.2f} | '
                f'fall {summary["fall_rate"]:4.2f} | stall {summary["stall_rate"]:4.2f} | '
                f'ovr {summary["override_rate"]:4.2f} | inc {summary["max_incursion_mean"]:5.3f} | '
                f'v_err {summary["v_track_err"]:5.3f} | w_err {summary["omega_track_err"]:5.3f}'
            )

    csv_path = args.out_dir / f'{tag}_summary.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = args.out_dir / f'{tag}_summary.json'
    json_path.write_text(json.dumps(summary_rows, indent=2))
    (args.out_dir / 'evaluation_complete.json').write_text(json.dumps({
        'state': 'completed', 'checkpoint': str(args.checkpoint),
        'seed_start': args.seed_start, 'episodes_per_level': args.episodes,
        'levels': args.levels, 'summary': json_path.name,
    }, indent=2) + '\n')
    print(f'Wrote {csv_path} and {json_path}')


if __name__ == '__main__':
    main()
