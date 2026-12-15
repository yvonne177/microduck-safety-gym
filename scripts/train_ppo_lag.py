"""Train the project PPO-Lagrangian method with OmniSafe.

    python scripts/train_ppo_lag.py --seed 0 --total-steps 2000000
"""

from __future__ import annotations

import argparse
import math
import os

import torch

from microduck_safety_gym.omnisafe_ppo_lag import ProjectPPOAgent


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError('must be finite and non-negative')
    return number


def set_lr_decay_horizon(agent: ProjectPPOAgent, epochs: int) -> None:
    scheduler = agent.agent._actor_critic.actor_scheduler  # noqa: SLF001
    if not isinstance(scheduler, torch.optim.lr_scheduler.LinearLR):
        raise ValueError('actor must use a linear learning-rate scheduler')
    if scheduler.last_epoch != 0:
        raise ValueError('learning-rate horizon must be configured before training')
    scheduler.total_iters = epochs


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
    parser.add_argument('--method', choices=('single', 'standard', 'robust'), default='single')
    parser.add_argument('--lr-decay-epochs', type=int, default=None,
                        help='optional actor LR decay horizon, independent of the run length')
    args = parser.parse_args()

    if args.steps_per_epoch < 1000:
        parser.error('--steps-per-epoch must be at least 1000')
    if args.total_steps < args.steps_per_epoch or args.total_steps % args.steps_per_epoch:
        parser.error('--total-steps must be a positive multiple of --steps-per-epoch')
    if args.save_every < 1 or args.torch_threads < 1:
        parser.error('--save-every and --torch-threads must be positive')
    if args.lr_decay_epochs is not None and args.lr_decay_epochs < args.total_steps // args.steps_per_epoch:
        parser.error('lr-decay-epochs must be at least the number of training epochs')
    os.environ['MICRODUCK_BATTERY_MODE'] = args.method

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
    if args.lr_decay_epochs is not None:
        set_lr_decay_horizon(agent, args.lr_decay_epochs)
        print(f'Actor linear learning-rate decay horizon: {args.lr_decay_epochs} epochs', flush=True)
    agent.learn()
    agent.agent.logger.torch_save()


if __name__ == '__main__':
    main()
