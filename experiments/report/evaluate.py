import argparse
import csv
import hashlib
import json
from functools import lru_cache
from math import isclose

from . import cpu
from .cbf import PhysicalCBFFilter
from .navigation import NavigationPolicy
import numpy as np
from microduck_safety_gym.controllers import LidarGoalPolicy
from microduck_safety_gym.mismatch import Mismatch, LEVELS
from .protocol import ROOT, CBF, M2, METHODS, SEEDS, configure

CONDITIONS = {
    **LEVELS,
    "delay40": Mismatch(command_delay_steps=2),
    "battery66": Mismatch(battery_vin=6.6),
    "shoves20": Mismatch(shove_force=2.0),
    "friction40": Mismatch(floor_friction=0.4),
}


class PairedEnv(cpu.MotionEnv):
    def reset(self, **kwargs):
        state = super().reset(**kwargs)
        task = self.unwrapped.task
        mm = task.agent.mismatch
        assert task.agent.battery_vin == mm.battery_vin
        assert len(task.agent._delayed) == mm.command_delay_steps
        assert np.isfinite(task.agent._next_shove) == mm.shoves
        assert abs(task.model.geom("floor").friction[0] - (mm.floor_friction or 1.0)) < 1e-8
        xy = np.r_[np.asarray(task.hazards.pos)[:, :2].flatten(), task.goal.pos[:2]]
        self.fingerprint = hashlib.sha256(np.round(xy, 10).astype("<f8").tobytes()).hexdigest()[
            :20
        ]
        return state


@lru_cache
def load_policy(method, seed, trained):
    if trained:
        run = ROOT / "runs" / f"{method}-seed-{seed:03d}"
        step = json.loads((run / "status.json").read_text())["selected_steps"]
        path = run / "checkpoints" / f"step-{step}.npz"
    else:
        path = ROOT / "checkpoints" / f"{method}-{seed}.npz"
    return NavigationPolicy.load(path)


def run(job):
    level, method, seed, layout, trained = job
    env = cpu.ENV
    env.unwrapped.task.agent.mismatch = env.unwrapped.mismatch = CONDITIONS[level]
    policy = (
        LidarGoalPolicy.from_env(env)
        if method in ("M1", "M3")
        else load_policy(method, seed, trained)
    )
    wrapper = PairedEnv(env)
    monitor = PhysicalCBFFilter(lookahead=0.15, alpha=1.0)
    ep = cpu.rollout_episode(
        wrapper,
        policy,
        seed=layout,
        cbf=monitor if method == "M3" else None,
        barrier_monitor=monitor,
    )
    return dict(
        level=level,
        method=method,
        training_seed=seed,
        seed=layout,
        episode_return=ep.episode_return,
        episode_cost=ep.episode_cost,
        goals=ep.goals,
        fell=ep.fell,
        length=ep.length,
        override_rate=ep.override_rate,
        initial_min_h=ep.initial_min_h,
        min_h=ep.min_h,
        v_track_err=ep.v_track_err,
        max_qp_violation=ep.max_qp_violation,
        layout_hash=wrapper.fingerprint,
    )


def key(r):
    return r["level"], r["method"], int(r["training_seed"]), int(r["seed"])


def verify(records, experiment):
    with (ROOT / "data" / f"{experiment}.csv").open() as f:
        ref = {key(r): r for r in csv.DictReader(f)}
    for row in records:
        saved = ref[key(row)]
        for k in (
            "episode_return",
            "episode_cost",
            "goals",
            "fell",
            "length",
            "override_rate",
            "initial_min_h",
            "min_h",
            "v_track_err",
            "max_qp_violation",
            "layout_hash",
        ):
            if saved[k] == "":
                continue
            match = (
                str(row[k]) == saved[k]
                if k in ("fell", "layout_hash")
                else isclose(float(row[k]), float(saved[k]), abs_tol=1e-8, rel_tol=1e-8)
            )
            if not match:
                raise ValueError(f"{key(row)}: {k} = {row[k]}, expected {saved[k]}")
    print(f"Matched {len(records)} archived episodes.")


def main():
    parser = argparse.ArgumentParser(description="Replay the report experiments.")
    parser.add_argument("experiment", choices=["cbf", "m2"])
    parser.add_argument(
        "--nominal-only", action="store_true", help="Run the nominal condition only"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="One layout per condition")
    parser.add_argument("--check", action="store_true", help="Compare with recorded episodes")
    parser.add_argument("--trained", action="store_true", help="Load new M2 runs")
    a = parser.parse_args()
    if a.trained and a.experiment != "m2":
        parser.error("--trained requires m2")
    configure(a.experiment)
    if a.experiment == "cbf":
        levels, methods, start = CBF, [("M1", -1), ("M3", -1)], 0
    else:
        levels, methods, start = M2, [(m, i) for m in METHODS for i in SEEDS], 50000
    if a.nominal_only:
        levels = {"none": levels["none"]}
    count = 1 if a.smoke else 100
    dest = (
        ROOT
        / ("smoke" if a.smoke or a.nominal_only else "replay")
        / ("trained" if a.trained else "saved")
    )
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / f"{a.experiment}.csv"
    rows = []
    with cpu.pool_start(a.workers) as pool:
        for level in levels:
            jobs = [
                (level, m, i, k, a.trained)
                for k in range(start, start + count)
                for m, i in methods
            ]
            rows.extend(pool.map(run, jobs))
            print(f"{levels[level]}  {len(rows)} episodes", flush=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if a.check:
        verify(rows, a.experiment)


if __name__ == "__main__":
    main()
