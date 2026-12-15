"""Supervise the six report-essential PPO runs without restarting adopted jobs."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import pickle
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "ppo_overnight"
TOTAL_STEPS = 2_000_000
EPOCHS = 100


def process_info(pid: int) -> tuple[str, int, int] | None:
    """Return state, start ticks and wait status, including unreaped children."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return None
    fields = stat.rsplit(")", 1)[1].split()
    return fields[0], int(fields[19]), int(fields[49])


def progress_for(folder: Path) -> tuple[list[dict[str, str]], Path | None]:
    matches = list(folder.rglob("progress.csv"))
    if not matches:
        return [], None
    if len(matches) != 1:
        raise ValueError(f"Ambiguous attempt directory: {folder}")
    path = matches[0]
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    # A writer may be halfway through its last row.
    rows = [row for row in rows if all(value is not None for value in row.values())]
    return rows, path.parent / "torch_save" / "epoch-100.pt"


def validate_final(folder: Path) -> None:
    rows, checkpoint = progress_for(folder)
    if len(rows) != EPOCHS or any(
        int(float(row["TotalEnvSteps"])) != (index + 1) * 20_000
        for index, row in enumerate(rows)
    ):
        raise ValueError(f"{folder}: expected 100 ordered epochs through 2M steps")
    if checkpoint is None or not checkpoint.is_file():
        raise ValueError(f"{folder}: final checkpoint missing")
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"{checkpoint}: checkpoint must be a mapping")
    for key in ("pi", "obs_normalizer"):
        if not isinstance(state.get(key), dict) or not state[key]:
            raise ValueError(f"{checkpoint}: missing {key}")
        if any(not torch.isfinite(value).all() for value in state[key].values()):
            raise ValueError(f"{checkpoint}: nonfinite {key}")


def make_jobs() -> list[dict]:
    return [
        {
            "condition": condition,
            "env": env_id,
            "method": "PPO control (fixed lambda = 0)" if condition == "control"
            else "PPO-Lagrange severe",
            "seed": seed, "state": "pending", "pid": None,
            "process_start": None, "run_dir": None, "log": None,
            "epochs": 0, "steps": 0, "eta": None, "checkpoint": None,
            "exit_code": None, "error": None,
        }
        for seed in range(3)
        for condition, env_id in (
            ("severe", "SafetyMicroduckGoal1MismatchSevere-v0"),
            ("control", "SafetyMicroduckGoal1-v0"),
        )
    ]


def finish_job(job: dict, exit_code: int) -> None:
    job.update(exit_code=exit_code, pid=None, eta=None)
    if exit_code != 0:
        job.update(state="failed", error=f"Trainer exited with code {exit_code}; no automatic retry")
        return
    try:
        validate_final(ROOT / job["run_dir"])
    except (ValueError, OSError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
        job.update(state="failed", error=f"Final validation failed: {error}")
        return
    job.update(state="completed", error=None)


def write_status(jobs: list[dict], workers: int, source_commit: str, dirty: str) -> str:
    counts = {
        state: sum(job["state"] == state for job in jobs)
        for state in ("pending", "running", "completed", "failed", "awaiting_exit")
    }
    active = counts["pending"] + counts["running"] + counts["awaiting_exit"]
    state = "running" if active else "completed" if not counts["failed"] else "failed"
    transfer = ROOT / "reports" / "ppo_lag_20261213.zip"
    nominal = False
    if transfer.is_file():
        with ZipFile(transfer) as archive:
            nominal = any(name.endswith("epoch-100.pt") for name in archive.namelist())
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    for job in jobs:
        job["heartbeat"] = now
    payload = {
        "updated_at": now, "heartbeat": now, "supervisor_pid": os.getpid(),
        "workers": workers, "source_commit": source_commit, "source_dirty": dirty,
        "state": state, "counts": counts, "jobs": jobs,
        "nominal_checkpoints_available": nominal,
        "held_out_penalty_comparison_blocked": not nominal,
    }
    temporary = OUT / "queue.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(OUT / "queue.json")
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--adopt", nargs=4, action="append", default=[],
                        metavar=("CONDITION", "SEED", "PID", "ATTEMPT"))
    parser.add_argument("--legacy-supervisor", type=int)
    args = parser.parse_args()
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return supervise(args)


def supervise(args: argparse.Namespace) -> int:
    jobs = make_jobs()
    if not args.adopt and (OUT / "queue.json").is_file():
        saved = json.loads((OUT / "queue.json").read_text())
        if "workers" not in saved:
            raise ValueError("Legacy queue requires explicit --adopt arguments")
        jobs = saved["jobs"]
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    for condition, seed, pid_text, folder in args.adopt:
        pid = int(pid_text)
        info = process_info(pid)
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if (info is None or info[0] == "Z"
                or b"scripts/train_ppo_lag.py" not in command
                or os.fsencode(folder) not in command):
            raise ValueError(f"Cannot adopt trainer {pid}: command/attempt mismatch")
        job = next(j for j in jobs if j["condition"] == condition and j["seed"] == int(seed))
        job.update(
            state="running", pid=pid, process_start=info[1], boot_id=boot_id,
            run_dir=folder, log=str(Path(folder) / "train.log"),
        )

    legacy = process_info(args.legacy_supervisor) if args.legacy_supervisor else None
    legacy_children: set[int] = set()
    if args.legacy_supervisor:
        command = Path(f"/proc/{args.legacy_supervisor}/cmdline").read_bytes()
        if legacy is None or legacy[0] != "T" or b"scripts/overnight_queue.py" not in command:
            raise ValueError("Legacy supervisor must be stopped before handover")
        legacy_children = {
            int(pid) for pid in Path(
                f"/proc/{args.legacy_supervisor}/task/{args.legacy_supervisor}/children",
            ).read_text().split()
        }
        adopted = {job["pid"] for job in jobs if job["state"] == "running"}
        if not legacy_children or not legacy_children <= adopted:
            raise ValueError("All legacy children must be explicitly adopted")
    children: dict[int, subprocess.Popen] = {}
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain=v1"], text=True)
    while True:
        for job in jobs:
            if not job["run_dir"] or job["state"] not in ("running", "awaiting_exit"):
                continue
            folder = ROOT / job["run_dir"]
            rows, checkpoint = progress_for(folder)
            job.update(
                epochs=len(rows),
                steps=int(float(rows[-1]["TotalEnvSteps"])) if rows else 0,
                checkpoint=str(checkpoint.relative_to(ROOT))
                if checkpoint and checkpoint.is_file() else None,
            )
            if rows:
                # Last few epochs reflect measured parallel throughput, not startup.
                recent = rows[-5:]
                seconds = sum(float(row["Time/Epoch"]) for row in recent) / len(recent)
                job["eta"] = (datetime.now().astimezone() + timedelta(
                    seconds=seconds * max(0, EPOCHS - len(rows)),
                )).isoformat(timespec="seconds")
            pid = job["pid"]
            if pid in children:
                exit_code = children[pid].poll()
                if exit_code is not None:
                    del children[pid]
                    finish_job(job, exit_code)
                continue
            info = process_info(pid)
            same_process = (
                info is not None and info[1] == job["process_start"]
                and job.get("boot_id") == boot_id
            )
            if same_process and info[0] != "Z":
                continue
            receipt = folder / "exit-code.json"
            if same_process and info[0] == "Z":
                finish_job(job, os.waitstatus_to_exitcode(info[2]))
            elif receipt.is_file():
                recorded = json.loads(receipt.read_text(encoding="utf-8-sig"))
                if recorded["pid"] != pid:
                    raise ValueError(f"{receipt}: exit receipt PID mismatch")
                finish_job(job, recorded["exit_code"])
            else:
                job.update(state="awaiting_exit", error="Trainer ended; awaiting verified exit receipt")

        if legacy and not any(j["pid"] in legacy_children for j in jobs):
            current = process_info(args.legacy_supervisor)
            if current and current[1] == legacy[1]:
                os.kill(args.legacy_supervisor, signal.SIGKILL)
            legacy = None

        active = sum(job["state"] == "running" for job in jobs)
        for job in jobs:
            if active >= args.workers:
                break
            if job["state"] != "pending":
                continue
            folder = OUT / job["condition"] / f"seed-{job['seed']}" / (
                "parallel-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            )
            folder.mkdir(parents=True, exist_ok=False)
            log_path = folder / "train.log"
            command = [
                sys.executable, "-u", "scripts/train_ppo_lag.py",
                "--env", job["env"], "--seed", str(job["seed"]),
                "--total-steps", str(TOTAL_STEPS), "--steps-per-epoch", "20000",
                "--cost-limit", "25", "--lambda-init", "0",
                "--lambda-lr", "0" if job["condition"] == "control" else "0.035",
                "--save-every", "5", "--torch-threads", "1", "--device", "cpu",
                "--method", "single", "--log-dir", str(folder.relative_to(ROOT)),
            ]
            env = {**os.environ, "OMP_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
            with log_path.open("a") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            children[process.pid] = process
            job.update(
                state="running", pid=process.pid, process_start=process_info(process.pid)[1],
                boot_id=boot_id, run_dir=str(folder.relative_to(ROOT)),
                log=str(log_path.relative_to(ROOT)), error=None,
            )
            active += 1
            print(f"Started {job['condition']} seed {job['seed']} PID {process.pid}", flush=True)
        state = write_status(jobs, args.workers, source_commit, dirty)
        if state != "running":
            return 0 if state == "completed" else 1
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(main())
