"""Train the project PPO-Lagrangian method with OmniSafe.

    python scripts/train_ppo_lag.py --seed 0 --total-steps 2000000
"""

from __future__ import annotations

import argparse
import math

from microduck_safety_gym.omnisafe_ppo_lag import ProjectPPOAgent


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError('must be finite and non-negative')
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--env', default='SafetyMicroduckGoal1-v0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--total-steps', type=int, default=2_000_000)
    parser.add_argument('--steps-per-epoch', type=int, default=20_000)
    parser.add_argument('--cost-limit', type=nonnegative_float, default=25.0)
    parser.add_argument('--lambda-lr', type=nonnegative_float, default=0.035)
    parser.add_argument('--lambda-init', type=nonnegative_float, default=0.0)
    parser.add_argument('--save-every', type=int, default=5)
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--log-dir', default='./runs')
    args = parser.parse_args()

    if args.steps_per_epoch < 1000:
        parser.error('--steps-per-epoch must be at least 1000')
    if args.total_steps < args.steps_per_epoch or args.total_steps % args.steps_per_epoch:
        parser.error('--total-steps must be a positive multiple of --steps-per-epoch')
    if args.save_every < 1 or args.torch_threads < 1:
        parser.error('--save-every and --torch-threads must be positive')

    cfg = {
        'seed': args.seed,
        'train_cfgs': {
            'total_steps': args.total_steps,
            'torch_threads': args.torch_threads,
            'device': args.device,
        },
        'algo_cfgs': {
            'steps_per_epoch': args.steps_per_epoch,
            'cost_gamma': 1.0,
            'cost_normalize': False,
            'reward_normalize': False,
        },
        'lagrange_cfgs': {
            'cost_limit': args.cost_limit,
            'lambda_lr': args.lambda_lr,
            'lagrangian_multiplier_init': args.lambda_init,
            'lambda_optimizer': 'SGD',
        },
        'logger_cfgs': {'log_dir': args.log_dir, 'save_model_freq': args.save_every},
    }
    agent = ProjectPPOAgent('PPOLag', args.env, custom_cfgs=cfg)
    agent.learn()
    agent.agent.logger.torch_save()


if __name__ == '__main__':
    main()
