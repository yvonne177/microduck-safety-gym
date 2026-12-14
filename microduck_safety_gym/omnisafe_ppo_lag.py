"""PPO-Lagrangian with per-epoch and cumulative Microduck training metrics."""

from __future__ import annotations

import math

import microduck_safety_gym.omnisafe_env  # noqa: F401  (register envs before OmniSafe)
import torch
from omnisafe.adapter import OnPolicyAdapter
from omnisafe.algorithms.algo_wrapper import AlgoWrapper
from omnisafe.algorithms.on_policy.base.ppo import PPO
from omnisafe.algorithms.on_policy.naive_lagrange.ppo_lag import PPOLag
from omnisafe.utils.config import check_all_configs


class MetricsAdapter(OnPolicyAdapter):
    """Track undiscounted episode metrics and all environment-step exposure."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cumulative_cost = 0.0
        self._epoch_hazard_cost = 0.0
        self._epoch_env_steps = 0
        self._episode_cost = 0.0
        self._episode_return = 0.0
        self._episode_length = 0
        self._episode_goals = 0
        self._episode_returns: list[float] = []
        self._episode_costs: list[float] = []
        self._episode_lengths: list[int] = []
        self._episode_goals_list: list[int] = []
        self._episode_falls: list[bool] = []

    def step(self, action):
        obs, reward, cost, terminated, truncated, info = super().step(action)
        original_reward = info.get('original_reward', reward)
        original_cost = info.get('original_cost', cost)
        step_reward = float(original_reward.sum().item())
        step_cost = float(original_cost.sum().item())
        self.cumulative_cost += step_cost
        self._epoch_hazard_cost += step_cost
        self._epoch_env_steps += int(original_cost.numel())

        self._episode_return += step_reward
        self._episode_cost += step_cost
        self._episode_length += int(original_cost.numel())

        step_info = info.get('final_info', info)
        if bool(step_info.get('goal_met', False)):
            self._episode_goals += 1

        done = bool(terminated.any().item()) or bool(truncated.any().item())
        if done:
            self._episode_returns.append(self._episode_return)
            self._episode_costs.append(self._episode_cost)
            self._episode_lengths.append(self._episode_length)
            self._episode_goals_list.append(self._episode_goals)
            self._episode_falls.append(bool(terminated.any().item()))
            self._episode_cost = 0.0
            self._episode_return = 0.0
            self._episode_length = 0
            self._episode_goals = 0
        return obs, reward, cost, terminated, truncated, info

    def rollout(self, steps_per_epoch, agent, buffer, logger):
        self._epoch_hazard_cost = 0.0
        self._epoch_env_steps = 0
        self._episode_cost = 0.0
        self._episode_return = 0.0
        self._episode_length = 0
        self._episode_goals = 0
        self._episode_returns = []
        self._episode_costs = []
        self._episode_lengths = []
        self._episode_goals_list = []
        self._episode_falls = []
        super().rollout(steps_per_epoch, agent, buffer, logger)
        if not self._episode_costs:
            return
        logger.store({
            'Metrics/EpochEpCost': float(sum(self._episode_costs) / len(self._episode_costs)),
            'Metrics/EpochGoals': float(sum(self._episode_goals_list) / len(self._episode_goals_list)),
            'Metrics/EpochFalls': float(sum(self._episode_falls) / len(self._episode_falls)),
            'Metrics/CompletedEpisodes': float(len(self._episode_costs)),
            'Metrics/HazardExposureRate': (
                float(self._epoch_hazard_cost / self._epoch_env_steps)
                if self._epoch_env_steps > 0 else 0.0
            ),
            'Metrics/MeanEpisodeLength': float(sum(self._episode_lengths) / len(self._episode_lengths)),
            'Metrics/CurrentEpochEpRet': float(sum(self._episode_returns) / len(self._episode_returns)),
            'Metrics/CumulativeTrainingCost': self.cumulative_cost,
        })

    def _log_metrics(self, logger, idx):
        super()._log_metrics(logger, idx)


class ProjectPPOLag(PPOLag):
    """Use OmniSafe PPO and one projected SGD multiplier update per epoch."""

    def _init_env(self):
        self._env = MetricsAdapter(self._env_id, 1, self._seed, self._cfgs)
        self._steps_per_epoch = self._cfgs.algo_cfgs.steps_per_epoch

    def _init_log(self):
        super()._init_log()
        for key in (
            'Metrics/EpochEpCost',
            'Metrics/EpochGoals',
            'Metrics/EpochFalls',
            'Metrics/CompletedEpisodes',
            'Metrics/HazardExposureRate',
            'Metrics/MeanEpisodeLength',
            'Metrics/CurrentEpochEpRet',
            'Metrics/CumulativeTrainingCost',
            'Metrics/PreviousLambda',
            'Metrics/ConstraintViolation',
            'Metrics/UpdatedLambda',
        ):
            self._logger.register_key(key)

    def _update(self):
        cost = self._logger.get_stats('Metrics/EpochEpCost')[0]
        if not math.isfinite(cost):
            raise RuntimeError(
                'No completed episodes in this epoch; increase --steps-per-epoch '
                'to at least the episode horizon (1000 steps).'
            )
        previous_lambda = float(self._lagrange.lagrangian_multiplier.item())
        violation = cost - float(self._lagrange.cost_limit)
        self._lagrange.update_lagrange_multiplier(cost)
        PPO._update(self)
        updated_lambda = float(self._lagrange.lagrangian_multiplier.item())
        self._logger.store({
            'Metrics/LagrangeMultiplier': updated_lambda,
            'Metrics/PreviousLambda': previous_lambda,
            'Metrics/ConstraintViolation': violation,
            'Metrics/UpdatedLambda': updated_lambda,
        })


class ProjectPPOAgent(AlgoWrapper):
    """Reuse OmniSafe's PPOLag configuration with the project's metrics adapter."""

    def _init_algo(self):
        check_all_configs(self.cfgs, self.algo_type)
        if self.cfgs.train_cfgs.parallel != 1 or self.cfgs.train_cfgs.vector_env_nums != 1:
            raise ValueError('Project PPO-Lagrangian requires one process and one environment')
        device = self.cfgs.train_cfgs.device
        if device == 'cpu':
            torch.set_num_threads(self.cfgs.train_cfgs.torch_threads)
        else:
            torch.set_num_threads(1)
            torch.cuda.set_device(device)
        self.agent = ProjectPPOLag(env_id=self.env_id, cfgs=self.cfgs)
