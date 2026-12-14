"""Compare policies on common development or test layouts using the project evaluators."""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
LEVELS = ("none", "moderate", "severe", "battery")
DEFAULT_METHODS = ("ppo0", "ppo1", "ppo2", "b0", "b0+cbf")


def evaluate(job):
    method, level, seeds, checkpoint, out = job
    file = out / f"{method}_{level}.csv"
    if file.exists():
        with file.open() as stream:
            return list(csv.DictReader(stream))

    from evaluate_ppo_lag import LEVELS as env_ids

    if method.startswith("ppo"):
        from evaluate_ppo_lag import evaluate_episode, load_evaluator, torch

        torch.set_num_threads(1)
        config, = (ROOT / "runs").glob(f"ppo-lag-full-20261213-seed{method[-1]}/*/*/config.json")
        model = "epoch-100.pt"
        state = torch.load(config.parent / "torch_save" / model, map_location="cpu", weights_only=True)
        ev = load_evaluator(config.parent, model, env_id=env_ids[level])
        try:
            rows = [
                evaluate_episode(ev._env, ev._actor, s, state["obs_normalizer"]) for s in seeds
            ]
        finally:
            ev._env.close()
    else:
        from evaluate_experiments import _run_batch

        results = _run_batch((env_ids[level], method, checkpoint, seeds, 2., .6, .15, 1.))
        rows = [
            dict(seed=r.seed, cost=r.episode_cost, goals=r.goals, fell=r.fell,
                 length=r.length, **{"return": r.episode_return}) for r in results
        ]
    tmp = file.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)
    return rows


def summarize(method, level, rows):
    costs = [float(r["cost"]) for r in rows]
    steps = sum(int(r["length"]) for r in rows)
    stats = dict(method=method, level=level, episodes=len(rows))
    for col in ("return", "cost", "goals", "length"):
        stats[col] = mean(float(r[col]) for r in rows)
    stats.update(
        falls=sum(str(r["fell"]) == "True" for r in rows),
        over_25=sum(c > 25 for c in costs),
        positive_cost_episodes=sum(c > 0 for c in costs),
        max_episode_cost=max(costs),
        cost_per_1000_steps=1000 * sum(costs) / steps,
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="use the reserved 100-layout set")
    parser.add_argument("--m2", type=Path, help="evaluate this linear checkpoint with and without M3")
    args = parser.parse_args()
    seeds = range(8_000_000, 8_000_100) if args.test else range(9_000_000, 9_000_012)
    methods = DEFAULT_METHODS
    out = HERE / "test" if args.test else HERE
    if args.m2:
        if not args.m2.is_file():
            parser.error("missing M2 checkpoint")
        methods = ("m2", "m2+cbf")
        out = out / args.m2.parent.parent.name / args.m2.stem
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(m, l, seeds, args.m2, out) for l in LEVELS for m in methods]
    stats = []
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as pool:
        for (method, level, *_), rows in zip(jobs, pool.map(evaluate, jobs), strict=True):
            if [int(r["seed"]) for r in rows] != list(seeds):
                raise ValueError(f"Unexpected layout IDs for {method} {level}")
            stats.append(summarize(method, level, rows))
            print(stats[-1], flush=True)
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=stats[0])
        writer.writeheader()
        writer.writerows(stats)


if __name__ == "__main__":
    main()
