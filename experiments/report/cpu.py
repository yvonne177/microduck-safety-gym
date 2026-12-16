import ctypes
import gc
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from .protocol import ASSETS

sys.path.insert(0, str(ASSETS / "bam"))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from microduck_safety_gym import safety_gymnasium
from . import headless
from microduck_safety_gym.controllers import LinearPolicy
from .cbf import PhysicalCBFFilter
from .navigation import NavigationPolicy
from microduck_safety_gym.eval_metrics import summarize_results
from .metrics import rollout_episode
from microduck_safety_gym.mismatch import LEVELS

ENV = None


class MotionEnv:
    def __init__(self, env):
        self.env = env
        self.unwrapped = env.unwrapped

    def reset(self, **kwargs):
        state = self.env.reset(**kwargs)
        self.start = self.unwrapped.task.agent.pos[:2]
        self.maximum = 0.0
        self.command_sum = np.zeros(2)
        return state

    def step(self, action):
        state = self.env.step(action)
        distance = np.linalg.norm(self.unwrapped.task.agent.pos[:2] - self.start)
        self.maximum = max(self.maximum, float(distance))
        self.command_sum += action
        return state


def pool_start(workers=None):
    global ENV
    workers = workers if workers is not None else int(os.environ.get("M2_WORKERS", "8"))
    headless.install()
    ENV = safety_gymnasium.make("SafetyMicroduckGoal1-v0")
    gc.collect()
    if sys.platform.startswith("linux"):
        ctypes.CDLL(None).malloc_trim(0)
    return ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    )


def run(args):
    config, theta, level, seed, metrics = args
    env = ENV
    env.unwrapped.task.agent.mismatch = env.unwrapped.mismatch = LEVELS[level]
    options = dict(config)
    use_cbf = bool(options.pop("apply_cbf", False))
    p = LinearPolicy() if options.get("kind") == "legacy" else NavigationPolicy(**options)
    p.set_flat(theta)
    if metrics:
        wrapper = MotionEnv(env)
        monitor = PhysicalCBFFilter()
        result = rollout_episode(
            wrapper, p, seed=seed, cbf=monitor if use_cbf else None, barrier_monitor=monitor
        )
        return result, dict(
            max_displacement_m=wrapper.maximum,
            end_displacement_m=float(
                np.linalg.norm(env.unwrapped.task.agent.pos[:2] - wrapper.start)
            ),
            mean_forward_action=wrapper.command_sum[0] / result.length,
            mean_turn_action=wrapper.command_sum[1] / result.length,
        )
    return rollout_episode(env, p, seed=seed, cbf=PhysicalCBFFilter() if use_cbf else None)


def evaluate(pool, config, theta, start, n):
    tasks = [
        (config, theta, lev, s, True)
        for lev in ("none", "battery")
        for s in range(start, start + n)
    ]
    eps = list(pool.map(run, tasks))
    summaries = {}
    for i, level in enumerate(("none", "battery")):
        group = eps[i * n : (i + 1) * n]
        summaries[level] = {
            **summarize_results([r for r, m in group]),
            "median_max_displacement_m": float(
                np.median([m["max_displacement_m"] for r, m in group])
            ),
            "fraction_reaching_goal": float(np.mean([r.goals > 0 for r, m in group])),
        }
    return summaries, eps
