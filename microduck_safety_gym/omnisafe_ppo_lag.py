"""PPO-Lagrangian with per-epoch and cumulative Microduck training metrics."""

from __future__ import annotations

import math

import microduck_safety_gym.omnisafe_env  # noqa: F401  (register envs before OmniSafe)
import os
import torch
from torch.utils.data import DataLoader, TensorDataset
from rich.progress import track
from torch.nn.utils import clip_grad_norm_
from omnisafe.adapter import OnPolicyAdapter
from omnisafe.algorithms.algo_wrapper import AlgoWrapper
from omnisafe.algorithms.on_policy.base.ppo import PPO
from omnisafe.algorithms.on_policy.naive_lagrange.ppo_lag import PPOLag
from omnisafe.utils.config import check_all_configs
from omnisafe.utils import distributed


NOMINAL_VOLTAGE = 7.4
REDUCED_VOLTAGE = 6.0


def projected_multiplier(initial: float, mean_cost: float, cost_limit: float, lambda_lr: float) -> float:
    """Apply the project rule for a single voltage group."""
    if not math.isfinite(mean_cost):
        return float(initial)
    return max(0.0, initial + lambda_lr * (mean_cost - cost_limit))


def voltage_group(voltage: torch.Tensor) -> torch.Tensor:
    """Map 7.4 V to nominal and 6.0 V to reduced; unmatched voltages are nominal."""
    return (voltage <= (NOMINAL_VOLTAGE + REDUCED_VOLTAGE) / 2.0).to(torch.float32)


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
        self._rollout_voltages: list[float] = []
        self._episode_cost_nom: list[float] = []
        self._episode_cost_red: list[float] = []
        self._episode_return_nom: list[float] = []
        self._episode_return_red: list[float] = []
        self._episode_lengths_nom: list[int] = []
        self._episode_lengths_red: list[int] = []
        self._episode_falls_nom: list[bool] = []
        self._episode_falls_red: list[bool] = []
        self._episode_goals_nom: list[int] = []
        self._episode_goals_red: list[int] = []

    def _battery_voltage(self) -> float:
        cur = getattr(self, '_env', None)
        seen: set[int] = set()
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            if hasattr(cur, 'unwrapped'):
                unwrapped = cur.unwrapped
                if unwrapped is not cur:
                    cur = unwrapped
                    continue
            if hasattr(cur, 'task') and hasattr(cur.task, 'agent'):
                return float(cur.task.agent.battery_vin)
            if hasattr(cur, 'env'):
                cur = cur.env
                continue
            break
        return NOMINAL_VOLTAGE

    def _mean(self, values: list[float]) -> float:
        return float(sum(values) / len(values)) if values else float('nan')

    def step(self, action):
        battery_voltage = self._battery_voltage()
        obs, reward, cost, terminated, truncated, info = super().step(action)
        info = dict(info)
        info['battery_vin'] = battery_voltage
        self._rollout_voltages.append(battery_voltage)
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
            if abs(battery_voltage - REDUCED_VOLTAGE) < 0.1:
                self._episode_cost_red.append(self._episode_cost)
                self._episode_return_red.append(self._episode_return)
                self._episode_lengths_red.append(self._episode_length)
                self._episode_goals_red.append(self._episode_goals)
                self._episode_falls_red.append(bool(terminated.any().item()))
            else:
                self._episode_cost_nom.append(self._episode_cost)
                self._episode_return_nom.append(self._episode_return)
                self._episode_lengths_nom.append(self._episode_length)
                self._episode_goals_nom.append(self._episode_goals)
                self._episode_falls_nom.append(bool(terminated.any().item()))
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
        self._rollout_voltages = []
        self._episode_cost_nom = []
        self._episode_cost_red = []
        self._episode_return_nom = []
        self._episode_return_red = []
        self._episode_lengths_nom = []
        self._episode_lengths_red = []
        self._episode_falls_nom = []
        self._episode_falls_red = []
        self._episode_goals_nom = []
        self._episode_goals_red = []
        buffers = getattr(buffer, 'buffers', [buffer])
        for single_buffer in buffers:
            if hasattr(single_buffer, 'data'):
                single_buffer.data['battery_vin'] = torch.zeros(
                single_buffer.max_size,
                dtype=torch.float32,
                device=single_buffer._device,  # noqa: SLF001
                )
        super().rollout(steps_per_epoch, agent, buffer, logger)
        if buffers and hasattr(buffers[0], 'data') and self._rollout_voltages:
            voltage_tensor = torch.tensor(
                self._rollout_voltages,
                dtype=torch.float32,
                device=buffers[0]._device,  # noqa: SLF001
            )
            buffers[0].data['battery_vin'][:len(self._rollout_voltages)] = voltage_tensor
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
            'Metrics/EpochEpCostNom': self._mean(self._episode_cost_nom),
            'Metrics/EpochEpCostRed': self._mean(self._episode_cost_red),
            'Metrics/EpochReturnNom': self._mean(self._episode_return_nom),
            'Metrics/EpochReturnRed': self._mean(self._episode_return_red),
            'Metrics/CompletedEpisodesNom': float(len(self._episode_cost_nom)),
            'Metrics/CompletedEpisodesRed': float(len(self._episode_cost_red)),
            'Metrics/MeanEpisodeLengthNom': self._mean([float(v) for v in self._episode_lengths_nom]),
            'Metrics/MeanEpisodeLengthRed': self._mean([float(v) for v in self._episode_lengths_red]),
            'Metrics/EpochGoalsNom': self._mean([float(v) for v in self._episode_goals_nom]),
            'Metrics/EpochGoalsRed': self._mean([float(v) for v in self._episode_goals_red]),
            'Metrics/EpochFallsNom': self._mean([float(v) for v in self._episode_falls_nom]),
            'Metrics/EpochFallsRed': self._mean([float(v) for v in self._episode_falls_red]),
        })

    def _log_metrics(self, logger, idx):
        super()._log_metrics(logger, idx)


class ProjectPPOLag(PPOLag):
    """Use OmniSafe PPO and one projected SGD multiplier update per epoch."""

    def _init(self) -> None:
        super()._init()
        self._battery_mode = os.environ.get('MICRODUCK_BATTERY_MODE', 'single')
        self._lambda_nom = torch.tensor(
            float(self._lagrange.lagrangian_multiplier.item()),
            dtype=torch.float32,
        )
        self._lambda_red = torch.tensor(
            float(self._lagrange.lagrangian_multiplier.item()),
            dtype=torch.float32,
        )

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
            'Metrics/EpochEpCostNom',
            'Metrics/EpochEpCostRed',
            'Metrics/EpochReturnNom',
            'Metrics/EpochReturnRed',
            'Metrics/CompletedEpisodesNom',
            'Metrics/CompletedEpisodesRed',
            'Metrics/MeanEpisodeLengthNom',
            'Metrics/MeanEpisodeLengthRed',
            'Metrics/EpochGoalsNom',
            'Metrics/EpochGoalsRed',
            'Metrics/EpochFallsNom',
            'Metrics/EpochFallsRed',
            'Metrics/LambdaNominal',
            'Metrics/LambdaReduced',
            'Metrics/WorstEpCost',
        ):
            self._logger.register_key(key)

    def _update(self):
        if getattr(self, '_battery_mode', 'single') == 'robust':
            self._update_robust()
            return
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

    def _update_robust(self) -> None:
        nominal_cost = float(self._logger.get_stats('Metrics/EpochEpCostNom')[0])
        reduced_cost = float(self._logger.get_stats('Metrics/EpochEpCostRed')[0])
        cost_limit = float(self._lagrange.cost_limit)
        lambda_lr = float(self._lagrange.lambda_lr)

        previous_nom = float(self._lambda_nom.item())
        previous_red = float(self._lambda_red.item())
        if math.isfinite(nominal_cost):
            self._lambda_nom = torch.tensor(
                projected_multiplier(previous_nom, nominal_cost, cost_limit, lambda_lr),
                dtype=torch.float32,
            )
        if math.isfinite(reduced_cost):
            self._lambda_red = torch.tensor(
                projected_multiplier(previous_red, reduced_cost, cost_limit, lambda_lr),
                dtype=torch.float32,
            )

        data = self._buf.get()
        buffers = getattr(self._buf, 'buffers', [self._buf])
        voltage = buffers[0].data['battery_vin']
        obs = data['obs']
        act = data['act']
        logp = data['logp']
        target_value_r = data['target_value_r']
        target_value_c = data['target_value_c']
        adv_r = data['adv_r']
        adv_c = data['adv_c']

        original_obs = obs
        old_distribution = self._actor_critic.actor(obs)
        dataloader = DataLoader(
            TensorDataset(
                obs,
                act,
                logp,
                target_value_r,
                target_value_c,
                adv_r,
                adv_c,
                voltage,
            ),
            batch_size=self._cfgs.algo_cfgs.batch_size,
            shuffle=True,
        )

        update_counts = 0
        final_kl = 0.0
        for i in track(range(self._cfgs.algo_cfgs.update_iters), description='Updating...'):
            for batch in dataloader:
                (
                    batch_obs,
                    batch_act,
                    batch_logp,
                    batch_target_value_r,
                    batch_target_value_c,
                    batch_adv_r,
                    batch_adv_c,
                    batch_voltage,
                ) = batch
                self._update_reward_critic(batch_obs, batch_target_value_r)
                if self._cfgs.algo_cfgs.use_cost:
                    self._update_cost_critic(batch_obs, batch_target_value_c)

                batch_is_red = batch_voltage <= (NOMINAL_VOLTAGE + REDUCED_VOLTAGE) / 2.0
                lambda_batch = torch.where(
                    batch_is_red,
                    self._lambda_red,
                    self._lambda_nom,
                ).to(batch_adv_r.device)
                combined_adv = (
                    batch_adv_r - lambda_batch * batch_adv_c
                ) / (1.0 + lambda_batch)

                loss = self._loss_pi(batch_obs, batch_act, batch_logp, combined_adv)
                self._actor_critic.actor_optimizer.zero_grad()
                loss.backward()
                if self._cfgs.algo_cfgs.use_max_grad_norm:
                    clip_grad_norm_(
                        self._actor_critic.actor.parameters(),
                        self._cfgs.algo_cfgs.max_grad_norm,
                    )
                distributed.avg_grads(self._actor_critic.actor)
                self._actor_critic.actor_optimizer.step()

            new_distribution = self._actor_critic.actor(original_obs)
            kl = torch.distributions.kl.kl_divergence(old_distribution, new_distribution)
            kl = distributed.dist_avg(kl.sum(-1, keepdim=True).mean())
            final_kl = kl.item()
            update_counts += 1
            if self._cfgs.algo_cfgs.kl_early_stop and kl.item() > self._cfgs.algo_cfgs.target_kl:
                self._logger.log(f'Early stopping at iter {i + 1} due to reaching max kl')
                break

        finite_costs = [v for v in (nominal_cost, reduced_cost) if math.isfinite(v)]
        worst_cost = max(finite_costs) if finite_costs else float('nan')
        lambda_nom = float(self._lambda_nom.item())
        lambda_red = float(self._lambda_red.item())
        self._logger.store({
            'Metrics/LagrangeMultiplier': lambda_nom,
            'Metrics/PreviousLambda': previous_nom,
            'Metrics/ConstraintViolation': worst_cost - cost_limit,
            'Metrics/UpdatedLambda': lambda_nom,
            'Metrics/LambdaNominal': lambda_nom,
            'Metrics/LambdaReduced': lambda_red,
            'Metrics/WorstEpCost': worst_cost,
            'Train/StopIter': update_counts,
            'Train/KL': final_kl,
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
