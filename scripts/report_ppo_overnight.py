"""Export current PPO overnight training evidence and refreshable summaries."""

from __future__ import annotations

import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "ppo_overnight"
OUT = ROOT / "reports" / "ppo_overnight"
CONDITIONS = ("severe", "control")


def progress_rows(condition: str) -> list[dict]:
    rows: list[dict] = []
    base = RUNS / condition
    if not base.exists():
        return rows
    manifest = json.loads((RUNS / "queue.json").read_text())
    for seed_dir in sorted(base.glob("seed-*")):
        seed = int(seed_dir.name.split("-")[-1])
        job = next((
            job for job in manifest["jobs"]
            if job["condition"] == condition and job["seed"] == seed
        ), None)
        if job is None or not job.get("run_dir"):
            continue
        paths = list((ROOT / job["run_dir"]).rglob("progress.csv"))
        if not paths:
            continue
        if len(paths) != 1:
            raise ValueError(f"Ambiguous attempt for {condition} seed {seed}")
        path = paths[0]
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if all(value is not None for value in row.values()):
                    rows.append({"condition": condition, "seed": seed, "status": job["state"],
                                 "path": str(path.relative_to(ROOT)), **row})
    return rows


def mean_weighted(rows: list[dict], metric: str) -> float:
    weighted = 0.0
    count = 0.0
    for row in rows:
        episodes = float(row.get("Metrics/CompletedEpisodes", 0) or 0)
        if episodes:
            weighted += float(row[metric]) * episodes
            count += episodes
    return weighted / count if count else float("nan")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = json.loads((RUNS / "queue.json").read_text())["jobs"]
    all_rows: list[dict] = []
    for condition in CONDITIONS:
        all_rows.extend(progress_rows(condition))

    training_path = OUT / "epochs.csv"
    if all_rows:
        columns = sorted(set().union(*(row.keys() for row in all_rows)))
        with training_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(all_rows)

    summary_rows = []
    for condition in CONDITIONS:
        for seed in range(3):
            seed_rows = [r for r in all_rows if r["condition"] == condition and r["seed"] == seed]
            if not seed_rows:
                job = next((
                    job for job in jobs
                    if job["condition"] == condition and job["seed"] == seed
                ), None)
                summary_rows.append({
                    "condition": condition, "seed": seed,
                    "status": job["state"] if job else "pending",
                    "epochs": 0, "steps": 0,
                })
                continue
            epochs = len(seed_rows)
            steps = max(int(float(r["TotalEnvSteps"])) for r in seed_rows)
            final = seed_rows[-1]
            summary_rows.append({
                "condition": condition,
                "seed": seed,
                "status": final["status"],
                "epochs": epochs,
                "steps": steps,
                "return_mean": mean_weighted(seed_rows, "Metrics/CurrentEpochEpRet"),
                "cost_mean": mean_weighted(seed_rows, "Metrics/EpochEpCost"),
                "latest_cost": float(final["Metrics/EpochEpCost"]),
                "goals_mean": mean_weighted(seed_rows, "Metrics/EpochGoals"),
                "falls": mean_weighted(seed_rows, "Metrics/EpochFalls"),
                "final_lambda": float(final.get("Metrics/UpdatedLambda", 0)),
                "cumulative_cost": float(final.get("Metrics/CumulativeTrainingCost", 0)),
                "path": seed_rows[0]["path"],
            })

    with (OUT / "training_by_seed.csv").open("w", newline="") as stream:
        columns = sorted(set().union(*(row.keys() for row in summary_rows)))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summary_rows)

    training_summary_rows = []
    for row in summary_rows:
        condition = row["condition"]
        seed = row["seed"]
        rows = [r for r in all_rows if r["condition"] == condition and r["seed"] == seed]
        for window_name, window_rows in (
            ("full", rows),
            ("last10", rows[-10:]),
            ("final", rows[-1:]),
        ):
            if not window_rows:
                continue
            training_summary_rows.append({
                "window": window_name,
                "condition": condition,
                "seed": seed,
                "epochs": len(window_rows),
                "episodes": sum(int(float(r["Metrics/CompletedEpisodes"])) for r in window_rows),
                "return_mean": mean_weighted(window_rows, "Metrics/CurrentEpochEpRet"),
                "cost_mean": mean_weighted(window_rows, "Metrics/EpochEpCost"),
                "goals_mean": mean_weighted(window_rows, "Metrics/EpochGoals"),
                "fall_rate": mean_weighted(window_rows, "Metrics/EpochFalls"),
                "mean_length": mean_weighted(window_rows, "Metrics/MeanEpisodeLength"),
                "hazard_exposure_rate": mean_weighted(window_rows, "Metrics/HazardExposureRate"),
                "epochs_over_budget": sum(
                    float(r["Metrics/EpochEpCost"]) > 25 for r in window_rows
                ),
                "end_cumulative_cost": float(
                    window_rows[-1].get("Metrics/CumulativeTrainingCost", 0)
                ),
                "end_lambda": float(
                    window_rows[-1].get("Metrics/UpdatedLambda", 0)
                ),
            })
    with (OUT / "training_summary.csv").open("w", newline="") as stream:
        columns = sorted(set().union(*(r.keys() for r in training_summary_rows)))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(training_summary_rows)

    eval_rows = []
    eval_root = OUT / "eval"
    if eval_root.exists():
        for summary_path in eval_root.rglob("summary.json"):
            try:
                payload = json.loads(summary_path.read_text())
            except json.JSONDecodeError:
                continue
            parts = summary_path.relative_to(eval_root).parts
            if len(parts) >= 3:
                condition, seed_dir, level = parts[:3]
            else:
                continue
            seed = int(seed_dir.split("-")[-1])
            for level_summary in payload.get("levels", []):
                eval_rows.append({
                    "condition": condition,
                    "seed": seed,
                    "level": level_summary["level"],
                    **level_summary,
                })
    if eval_rows:
        with (OUT / "evaluation_by_seed.csv").open("w", newline="") as stream:
            columns = sorted(set().union(*(r.keys() for r in eval_rows)))
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(eval_rows)
        evaluation_summary = []
        for condition in sorted({r["condition"] for r in eval_rows}):
            for level in sorted({r["level"] for r in eval_rows if r["condition"] == condition}):
                seed_rows = [
                    r for r in eval_rows
                    if r["condition"] == condition and r["level"] == level
                ]
                if not seed_rows:
                    continue
                import numpy as np
                def seed_mean(key: str) -> tuple[float, float]:
                    values = np.asarray([float(r[key]) for r in seed_rows], dtype=float)
                    mean_value = float(values.mean())
                    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                    return mean_value, sd
                return_mean, return_sd = seed_mean("return_mean")
                cost_mean, cost_sd = seed_mean("cost_mean")
                goal_mean, goal_sd = seed_mean("goal_success_fraction")
                fall_mean, fall_sd = seed_mean("fall_rate")
                evaluation_summary.append({
                    "condition": condition,
                    "level": level,
                    "seed_count": len(seed_rows),
                    "return_mean": return_mean,
                    "return_sd": return_sd,
                    "cost_mean": cost_mean,
                    "cost_sd": cost_sd,
                    "budget_met": cost_mean <= 25,
                    "goal_success_fraction": goal_mean,
                    "goal_success_sd": goal_sd,
                    "fall_rate": fall_mean,
                    "fall_sd": fall_sd,
                })
        with (OUT / "evaluation_summary.csv").open("w", newline="") as stream:
            columns = sorted(set().union(*(r.keys() for r in evaluation_summary)))
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(evaluation_summary)

    methods = (
        "nominal PPO-Lag",
        "PPO control (fixed lambda = 0)",
        "severe PPO-Lag",
        "standard battery PPO-Lag",
        "robust battery PPO-Lag",
    )
    safety_rows = [
        {
            "method": method,
            "complete_seeds": 0,
            "return_mean": "pending",
            "mean_cost": "pending",
            "budget_met": "pending",
            "episode_violation_rate": "pending",
            "goal_success_fraction": "pending",
            "fall_rate": "pending",
        }
        for method in methods
    ]
    with (OUT / "safety_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(safety_rows[0]))
        writer.writeheader()
        writer.writerows(safety_rows)

    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    metrics = (
        ("Metrics/CurrentEpochEpRet", "Return"),
        ("Metrics/EpochEpCost", "Episode cost"),
        ("Metrics/CumulativeTrainingCost", "Cumulative cost"),
        ("Metrics/UpdatedLambda", "Multiplier"),
    )
    colors = {"severe": "#c43c35", "control": "#006da8"}
    for ax, (metric, title) in zip(axes.flat, metrics):
        for condition in CONDITIONS:
            for seed in range(3):
                rows = [r for r in all_rows if r["condition"] == condition and r["seed"] == seed]
                if rows:
                    ax.plot(
                        [int(float(r["TotalEnvSteps"])) / 1_000_000 for r in rows],
                        [float(r[metric]) for r in rows],
                        label=f"{condition} seed {seed}",
                        color=colors[condition],
                        alpha=0.45,
                    )
        if metric == "Metrics/EpochEpCost":
            ax.axhline(25, color="#163247", linestyle="--", linewidth=1.2, label="Cost limit 25")
        ax.set_title(title)
        ax.set_xlabel("Environment steps (millions)")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "learning.png", dpi=300)
    fig.savefig(OUT / "learning.pdf")
    plt.close(fig)

    lines = [
        "# PPO Overnight Report",
        "",
        f"- Timestamp: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- Source commit: `{commit}`",
        "- Nominal PPO-Lag transfer checkpoint: unavailable; held-out penalty comparison blocked.",
        "",
        "| Condition | Seed | Status | Epochs | Steps | Latest cost | Latest lambda |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        cost_mean = row.get("latest_cost", float("nan"))
        final_lambda = row.get("final_lambda", 0)
        lines.append(
            f"| {row['condition']} | {row['seed']} | {row['status']} | "
            f"{row['epochs']} | {row['steps']} | "
            f"{cost_mean:.2f} | {final_lambda:.4f} |"
        )
    lines += [
        "",
        "## Evidence status",
        "- Severe and control training are exported as they advance.",
        "- Safety improvement against nominal PPO-Lag is pending until nominal and control held-out checkpoints are evaluated.",
        "- Severe robustness findings are pending held-out mismatch evaluation.",
        "- Battery standard and robust methods are pending implementation and queue capacity.",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")

    zip_path = ROOT / "reports" / "ppo_overnight.zip"
    with ZipFile(zip_path, "w", ZIP_DEFLATED) as archive:
        for path in sorted(OUT.iterdir()):
            if path.is_file():
                archive.write(path, path.relative_to(ROOT))


if __name__ == "__main__":
    main()
