from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
from microduck_safety_gym.eval_metrics import EpisodeResult as BaseEpisode, tracking_error


@dataclasses.dataclass
class EpisodeResult(BaseEpisode):
    initial_min_h: float | None = None
    min_h: float | None = None
    barrier_violation_steps: int = 0
    qp_infeasible_steps: int = 0
    max_qp_violation: float = 0.0


def _trunk_forward_and_yaw_vel(task) -> tuple[float, float]:
    free = task.model.joint("trunk_base_freejoint")
    dadr = int(free.dofadr[0])
    vx_world, vy_world = task.data.qvel[dadr : dadr + 2]
    mat = task.agent.mat
    x, y = mat[:2, 0]
    norm = np.hypot(x, y)
    if norm < 1e-12:
        return 0.0, 0.0
    v_actual = float((vx_world * x + vy_world * y) / norm)
    wy, wz = task.data.qvel[dadr + 4 : dadr + 6]
    dx, dy = mat[:2, 1] * wz - mat[:2, 2] * wy
    omega_actual = float((x * dy - y * dx) / (norm * norm))
    return v_actual, omega_actual


def _near_hazard(task, margin: float = 0.35) -> bool:
    if getattr(task, "hazards", None) is None:
        return False
    pos = np.asarray(task.agent.pos[:2], dtype=np.float64)
    centers = np.asarray(task.hazards.pos, dtype=np.float64)
    if not centers.size:
        return False
    hazards_xy = centers[:, :2]
    dists = np.linalg.norm(pos - hazards_xy, axis=1) - float(task.hazards.size)
    return bool(np.min(dists) < margin)


def rollout_episode(
    env,
    policy: Callable[[np.ndarray], np.ndarray],
    seed: int,
    cbf=None,
    cbf_penalty: float = 0.0,
    barrier_monitor=None,
) -> EpisodeResult:
    obs, _ = env.reset(seed=seed)
    task = env.unwrapped.task
    agent = task.agent
    monitor = cbf if cbf is not None else barrier_monitor
    h0 = monitor.min_barrier(task) if monitor is not None else float("inf")
    initial_min_h = min_h = float(h0) if np.isfinite(h0) else None
    barrier_violation_steps = qp_infeasible_steps = 0
    max_qp_violation = 0.0

    ep_return = 0.0
    ep_cost = 0.0
    goals = 0
    steps = 0
    overrides = 0
    incursions: list[float] = []
    requested: list[tuple[float, float]] = []
    achieved: list[tuple[float, float]] = []
    tail_speeds: list[float] = []

    terminated = False
    truncated = False
    while not (terminated or truncated):
        a_des = np.asarray(policy(obs), dtype=np.float64)
        if cbf is not None:
            a_exec, cbf_info = cbf.filter(task, a_des)
            overrides += int(bool(cbf_info["cbf_overridden"]))
            override_norm = float(cbf_info["cbf_override_norm"])
            qp_infeasible_steps += int(not cbf_info["cbf_feasible"])
            max_qp_violation = max(max_qp_violation, cbf_info["cbf_max_violation"])
        else:
            a_exec = np.clip(a_des, -1.0, 1.0)
            override_norm = 0.0

        obs, r, c, terminated, truncated, info = env.step(a_exec)
        ep_return += float(r) - cbf_penalty * override_norm
        ep_cost += float(c)
        goals += int(bool(info.get("goal_met", False)))
        steps += 1

        if min_h is not None:
            h = monitor.min_barrier(task)
            min_h = min(min_h, h)
            barrier_violation_steps += int(h < -1e-9)

        v_actual, omega_actual = _trunk_forward_and_yaw_vel(task)
        a_req = np.clip(a_exec, -1.0, 1.0)
        requested.append((a_req[0] * agent.max_forward_speed, a_req[1] * agent.max_yaw_rate))
        achieved.append((v_actual, omega_actual))
        tail_speeds.append(abs(v_actual))
        if len(tail_speeds) > 100:
            tail_speeds.pop(0)

        if c > 0.0 and hasattr(task, "hazards"):
            pos = np.asarray(task.agent.pos[:2], dtype=np.float64)
            hazards_xy = np.asarray(task.hazards.pos, dtype=np.float64)[:, :2]
            depth = float(
                np.max(
                    np.maximum(
                        0.0, float(task.hazards.size) - np.linalg.norm(pos - hazards_xy, axis=1)
                    )
                )
            )
            incursions.append(depth)

    stalled = bool(
        (not terminated)
        and goals == 0
        and len(tail_speeds) >= 50
        and float(np.mean(tail_speeds)) < 0.02
        and _near_hazard(task)
    )

    req, ach = np.array(requested), np.array(achieved)
    v_err, v_bias = tracking_error(req[:, 0], ach[:, 0])
    omega_err, _ = tracking_error(req[:, 1], ach[:, 1])

    return EpisodeResult(
        seed=seed,
        episode_return=ep_return,
        episode_cost=ep_cost,
        goals=goals,
        fell=bool(terminated and not agent.is_alive()),
        length=steps,
        override_rate=(overrides / steps) if steps > 0 else 0.0,
        stalled=stalled,
        max_incursion_depth=max(incursions) if incursions else 0.0,
        mean_incursion_depth=float(np.mean(incursions)) if incursions else 0.0,
        v_track_err=v_err,
        v_track_bias=v_bias,
        omega_track_err=omega_err,
        initial_min_h=initial_min_h,
        min_h=min_h,
        barrier_violation_steps=barrier_violation_steps,
        qp_infeasible_steps=qp_infeasible_steps,
        max_qp_violation=max_qp_violation,
    )
