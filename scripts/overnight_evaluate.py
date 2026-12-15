"""Evaluate finished severe and control PPO checkpoints automatically."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "ppo_overnight" / "eval"
CONDITIONS = ("severe", "control")
LEVELS = ("none", "moderate", "severe", "battery")


def find_run(seed_dir: Path) -> tuple[Path, Path] | None:
    manifest = json.loads((ROOT / "runs" / "ppo_overnight" / "queue.json").read_text())
    job = next((
        job for job in manifest["jobs"]
        if job["condition"] == seed_dir.parent.name
        and job["seed"] == int(seed_dir.name.split("-")[-1])
    ), None)
    if job is None or job["state"] != "completed":
        return None
    progress = list((ROOT / job["run_dir"]).rglob("progress.csv"))
    if not progress:
        return None
    if len(progress) != 1:
        raise ValueError(f"Ambiguous completed attempt for {seed_dir}")
    progress_path = progress[0]
    run_dir = progress_path.parent
    checkpoint = run_dir / "torch_save" / "epoch-100.pt"
    if not checkpoint.is_file():
        return None
    try:
        with checkpoint.open("rb") as stream:
            stream.read(1)
        return run_dir, checkpoint
    except OSError:
        return None


def evaluate(condition: str, seed: int, run_dir: Path) -> None:
    for level in LEVELS:
        output = OUT / condition / f"seed-{seed}" / level
        marker = output / "summary.json"
        if marker.is_file():
            continue
        output.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "scripts/evaluate_ppo_lag.py",
            str(run_dir), "--model", "epoch-100.pt",
            "--seed", "8000000", "--episodes", "100",
            "--levels", level, "--out-dir", str(output),
        ]
        log = output / "evaluate.log"
        with log.open("a") as stream:
            result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            (output / "status.json").write_text(
                json.dumps({"state": "failed", "exit_code": result.returncode}, indent=2)
            )
            return
        (output / "status.json").write_text(
            json.dumps({"state": "completed", "exit_code": 0, "level": level}, indent=2)
        )


def main() -> int:
    os.chdir(ROOT)
    while True:
        manifest = json.loads((ROOT / "runs" / "ppo_overnight" / "queue.json").read_text())
        # Training already fills the two measured-safe simulator slots.
        if manifest["state"] == "running":
            time.sleep(60)
            continue
        for condition in CONDITIONS:
            base = ROOT / "runs" / "ppo_overnight" / condition
            if not base.exists():
                continue
            for seed_dir in sorted(base.glob("seed-*")):
                found = find_run(seed_dir)
                if found is None:
                    continue
                run_dir, _ = found
                seed = int(seed_dir.name.split("-")[-1])
                evaluate(condition, seed, run_dir)
        time.sleep(600)


if __name__ == "__main__":
    raise SystemExit(main())
