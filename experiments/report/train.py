import argparse
import csv
import dataclasses
import io
import json
import os
import time
from pathlib import Path
from . import cpu
from .protocol import ROOT, configure
from .navigation import NavigationPolicy
import numpy as np


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_csv(path, rows):
    data = io.StringIO(newline="")
    writer = csv.DictWriter(data, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data.getvalue())
    tmp.replace(path)


def log(*args):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *args, flush=True)


def train(
    pool,
    directory,
    config,
    seed=0,
    mode="robust",
    budget=2000000,
    alpha=0.02,
    nu=0.08,
    eta=0.0002,
    directions=8,
    eval_every=256000,
    eval_n=32,
    eval_start=41000,
    train_start=100000,
    selection=True,
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    spec = dict(
        policy=config,
        seed=seed,
        mode=mode,
        total_steps=budget,
        alpha=alpha,
        nu=nu,
        eta=eta,
        directions=directions,
        eval_every=eval_every,
        eval_n=eval_n,
        eval_start=eval_start,
        train_start=train_start,
        cost_limit=25.0,
        workers=int(os.environ.get("M2_WORKERS", "8")),
        cbf=False,
        selection="highest mean return among checkpoints with both validation costs <=25, then minimum worst mean cost"
        if selection
        else "final",
    )
    if (directory / "config.json").exists():
        saved = json.loads((directory / "config.json").read_text())
        if {k: v for k, v in saved.items() if k != "workers"} != {
            k: v for k, v in spec.items() if k != "workers"
        }:
            raise ValueError(
                "Training settings differ from this run. Use a new output directory for changed settings."
            )
    if (directory / "status.json").exists():
        return json.loads((directory / "status.json").read_text())
    dump(directory / "config.json", spec)
    policy = NavigationPolicy(**config)
    theta = policy.get_flat()
    lam_nom = lam_red = lam = 0.0
    step = 0
    iteration = 0
    total_cost = 0.0
    rows = []
    evals = []
    rng = np.random.default_rng(seed)
    record = directory / "iterations"
    record.mkdir(exist_ok=True)
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    def ckpt():
        policy.set_flat(theta)
        path = checkpoints / f"step-{step}.npz"
        policy.save(
            path, env_steps=step, iteration=iteration, lam=lam, lam_nom=lam_nom, lam_red=lam_red
        )
        return path

    if (directory / "progress.csv").exists():
        rows = list(csv.DictReader((directory / "progress.csv").open()))
        step = int(rows[-1]["env_steps"])
        iteration = int(rows[-1]["iteration"])
        total_cost = float(rows[-1]["cumulative_cost"])
        path = record / f"iter-{iteration:03d}.npz"
        with np.load(path, allow_pickle=False) as saved:
            theta = saved["theta"].copy()
            lam = float(saved["lam"])
            lam_nom = float(saved["lam_nom"])
            lam_red = float(saved["lam_red"])
        for _ in range(iteration):
            rng.standard_normal((directions, policy.num_params))
        if (directory / "validation.json").exists():
            evals = json.loads((directory / "validation.json").read_text())
        log(directory.name, "resumed", step, iteration)
    else:
        ckpt()

    def validate():
        metrics, episodes = cpu.evaluate(pool, config, theta, eval_start, eval_n)
        entry = dict(
            env_steps=step,
            metrics=metrics,
            mean_return=0.5
            * (metrics["none"]["return_mean"] + metrics["battery"]["return_mean"]),
            worst_cost=max(metrics[l]["cost_mean"] for l in metrics),
            goals=0.5 * (metrics["none"]["goals_mean"] + metrics["battery"]["goals_mean"]),
        )
        evals.append(entry)
        dump(directory / "validation.json", evals)
        data = [
            dict(level=l, **dataclasses.asdict(r), **m)
            for i, l in enumerate(("none", "battery"))
            for r, m in episodes[i * eval_n : (i + 1) * eval_n]
        ]
        save_csv(checkpoints / f"validation-{step}.csv", data)
        log(
            directory.name,
            "validation",
            step,
            "return",
            round(entry["mean_return"], 3),
            "worst cost",
            entry["worst_cost"],
            "goals",
            entry["goals"],
        )

    if not evals:
        validate()
    if (
        step
        and (
            step >= budget
            or step // eval_every
            > (int(rows[-2]["env_steps"]) if len(rows) > 1 else 0) // eval_every
        )
        and evals[-1]["env_steps"] != step
    ):
        ckpt()
        validate()
    next_eval = (step // eval_every + 1) * eval_every
    while step < budget:
        start = time.monotonic()
        iteration += 1
        deltas = rng.standard_normal((directions, policy.num_params))
        tasks = [
            (
                config,
                theta + sign * nu * d,
                level,
                train_start + seed * 1000000 + iteration * directions + k,
                False,
            )
            for k, d in enumerate(deltas)
            for sign in (1, -1)
            for level in ("none", "battery")
        ]
        results = list(pool.map(cpu.run, tasks))
        r = np.array([x.episode_return for x in results]).reshape(directions, 2, 2)
        c = np.array([x.episode_cost for x in results]).reshape(directions, 2, 2)
        costs = c.mean(axis=(0, 1))
        score = r.mean(axis=2)
        if mode == "robust":
            score = score - lam_nom * c[:, :, 0] - lam_red * c[:, :, 1]
        else:
            score = score - lam * c.mean(axis=2)
        sigma = float(score.std())
        if sigma > 1e-8:
            theta = theta + alpha * np.sum(
                (score[:, 0] - score[:, 1])[:, None] * deltas, axis=0
            ) / (directions * sigma)
        if not np.isfinite(theta).all():
            raise FloatingPointError("Nonfinite policy weights")
        if mode == "robust":
            lam_nom = max(0.0, lam_nom + eta * (costs[0] - 25))
            lam_red = max(0.0, lam_red + eta * (costs[1] - 25))
        else:
            lam = max(0.0, lam + eta * (costs.mean() - 25))
        step += sum(x.length for x in results)
        total_cost += sum(x.episode_cost for x in results)
        row = dict(
            iteration=iteration,
            env_steps=step,
            cumulative_cost=total_cost,
            return_mean=float(r.mean()),
            cost_mean=float(c.mean()),
            cost_nom=float(costs[0]),
            cost_red=float(costs[1]),
            goals_mean=float(np.mean([x.goals for x in results])),
            fall_rate=float(np.mean([x.fell for x in results])),
            lambda_nom=lam_nom,
            lambda_red=lam_red,
            lambda_mean=lam,
            elapsed_seconds=time.monotonic() - start,
        )
        policy.set_flat(theta)
        policy.save(
            record / f"iter-{iteration:03d}.npz",
            env_steps=step,
            iteration=iteration,
            lam=lam,
            lam_nom=lam_nom,
            lam_red=lam_red,
        )
        save_csv(
            record / f"iter-{iteration:03d}.csv",
            [
                dict(
                    layout=t[3],
                    level=t[2],
                    sign="+" if i % 4 < 2 else "-",
                    episode_return=x.episode_return,
                    episode_cost=x.episode_cost,
                    goals=x.goals,
                    fell=x.fell,
                    length=x.length,
                )
                for i, (t, x) in enumerate(zip(tasks, results))
            ],
        )
        rows.append(row)
        save_csv(directory / "progress.csv", rows)
        log(
            directory.name,
            iteration,
            step,
            "return",
            round(float(r.mean()), 3),
            "costs",
            np.round(costs, 1),
            "lambda",
            np.round([lam, lam_nom, lam_red], 4),
        )
        if step >= next_eval or step >= budget:
            ckpt()
            validate()
            next_eval += eval_every
    feasible = [e for e in evals if e["worst_cost"] <= 25.0]
    if selection:
        best = (
            max(feasible, key=lambda e: (e["mean_return"], -e["env_steps"]))
            if feasible
            else min(evals, key=lambda e: (e["worst_cost"], -e["mean_return"], e["env_steps"]))
        )
    else:
        best = evals[-1]
    status = dict(
        stage="complete",
        env_steps=step,
        selected_steps=best["env_steps"],
        selected_validation=best,
        final_validation=evals[-1],
    )
    dump(directory / "status.json", status)
    return status


def main():
    parser = argparse.ArgumentParser(description="Train the linear navigation policies.")
    parser.add_argument("--method", choices=["standard", "robust", "both"], default="both")
    parser.add_argument("--seed", choices=range(3), type=int)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    configure("m2")
    os.environ["M2_WORKERS"] = str(args.workers)
    jobs = json.loads((ROOT / "jobs.json").read_text())
    with cpu.pool_start() as pool:
        for job in jobs:
            if args.method != "both" and job["mode"] != args.method:
                continue
            if args.seed is not None and job["seed"] != args.seed:
                continue
            job["directory"] = ROOT / job["directory"]
            train(pool, **job)


if __name__ == "__main__":
    main()
