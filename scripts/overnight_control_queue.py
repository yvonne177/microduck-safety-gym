"""Persistent supervisor for the nominal fixed-zero PPO control batch."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "ppo_overnight"
CONTROL = OUT / "control"


def progress(seed: int) -> tuple[int, int, Path | None]:
    folder = CONTROL / f"seed-{seed}"
    matches = list(folder.glob("*/*/progress.csv"))
    if not matches:
        matches = list(folder.glob("*/**/progress.csv"))
    if not matches:
        return 0, 0, None
    path = matches[0]
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    final = path.parent / "torch_save" / "epoch-100.pt"
    checkpoint = final if final.is_file() else None
    steps = int(float(rows[-1]["TotalEnvSteps"])) if rows else 0
    return len(rows), steps, checkpoint


def clean_checkpoint(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        with ZipFile(path) as archive:
            return archive.testzip() is None
    except Exception:
        return False


def running_control_pids() -> dict[int, int]:
    output = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, check=True).stdout
    found: dict[int, int] = {}
    for line in output.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        pid_text, command = parts
        if "scripts/train_ppo_lag.py" not in command or "--log-dir" not in command:
            continue
        for seed in range(3):
            if f"control/seed-{seed}" in command:
                found[seed] = int(pid_text)
                break
    return found


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main() -> int:
    os.chdir(ROOT)
    CONTROL.mkdir(parents=True, exist_ok=True)
    jobs = [{"seed": seed, "state": "pending", "pid": None, "epochs": 0, "steps": 0} for seed in range(3)]
    process_by_seed = running_control_pids()
    for seed, pid in process_by_seed.items():
        jobs[seed].update(state="running", pid=pid)

    while True:
        for job in jobs:
            seed = job["seed"]
            epochs, steps, checkpoint = progress(seed)
            job.update(epochs=epochs, steps=steps,
                       checkpoint=str(checkpoint.relative_to(ROOT)) if checkpoint else None)

            if epochs == 100 and steps == 2_000_000 and clean_checkpoint(checkpoint):
                job["state"] = "completed"
                process_by_seed.pop(seed, None)
                continue

            pid = process_by_seed.get(seed)
            if pid is not None:
                if not process_alive(pid):
                    process_by_seed.pop(seed, None)
                    job["state"] = "running"
                continue
            if job["state"] in ("completed", "failed") or any(process_by_seed.values()):
                continue

            folder = CONTROL / f"seed-{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable, "-u", "scripts/train_ppo_lag.py",
                "--env", "SafetyMicroduckGoal1-v0", "--seed", str(seed),
                "--total-steps", "2000000", "--steps-per-epoch", "20000",
                "--cost-limit", "25", "--lambda-init", "0", "--lambda-lr", "0",
                "--save-every", "5", "--torch-threads", "1", "--device", "cpu",
                "--log-dir", str(folder.relative_to(ROOT)),
            ]
            log = (folder / "train.log").open("a")
            process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            process_by_seed[seed] = process.pid
            job.update(state="running", pid=process.pid,
                       log=str((folder / "train.log").relative_to(ROOT)))
            print(f"Started control seed {seed} PID {process.pid}", flush=True)

        status = {
            "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
            "environment": "SafetyMicroduckGoal1-v0",
            "method": "PPO control (fixed lambda = 0)",
            "state": "completed" if all(j["state"] == "completed" for j in jobs) else "running",
            "seeds": jobs,
        }
        temp = OUT / "control_status.tmp"
        temp.write_text(json.dumps(status, indent=2) + "\n")
        temp.replace(OUT / "control_status.json")
        if all(j["state"] in ("completed", "failed") for j in jobs):
            return 0 if all(j["state"] == "completed" for j in jobs) else 1
        time.sleep(30)


if __name__ == "__main__":
    raise SystemExit(main())
