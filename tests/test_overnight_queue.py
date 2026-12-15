"""Focused lifecycle and attempt-selection tests for overnight supervision."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


spec = importlib.util.spec_from_file_location(
    "overnight_queue", Path(__file__).parents[1] / "scripts" / "overnight_queue.py",
)
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def write_progress(folder, steps):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "progress.csv").write_text(
        "TotalEnvSteps,Time/Epoch\n" + "".join(f"{step},240\n" for step in steps),
    )


def test_progress_is_scoped_to_attempt_and_ignores_partial_row(tmp_path):
    write_progress(tmp_path / "old", [20_000])
    assert queue.progress_for(tmp_path / "fresh") == ([], None)
    write_progress(tmp_path / "fresh" / "nested", [20_000])
    with (tmp_path / "fresh" / "nested" / "progress.csv").open("a") as stream:
        stream.write("40000")
    rows, _ = queue.progress_for(tmp_path / "fresh")
    assert [row["TotalEnvSteps"] for row in rows] == ["20000"]
    with pytest.raises(ValueError, match="Ambiguous"):
        queue.progress_for(tmp_path)


def test_final_requires_all_steps_and_loadable_actor_normalizer(tmp_path):
    steps = list(range(20_000, 2_000_001, 20_000))
    write_progress(tmp_path, steps)
    saves = tmp_path / "torch_save"
    saves.mkdir()
    checkpoint = saves / "epoch-100.pt"
    torch.save({"pi": {"weight": torch.ones(1)}}, checkpoint)
    with pytest.raises(ValueError, match="obs_normalizer"):
        queue.validate_final(tmp_path)
    torch.save({
        "pi": {"weight": torch.ones(1)},
        "obs_normalizer": {"_mean": torch.zeros(1)},
    }, checkpoint)
    queue.validate_final(tmp_path)
    write_progress(tmp_path, steps[:-1] + [1_999_999])
    with pytest.raises(ValueError, match="100 ordered epochs"):
        queue.validate_final(tmp_path)


def test_failed_exit_does_not_retry_or_accept_checkpoint(monkeypatch):
    monkeypatch.setattr(queue, "validate_final", lambda _: pytest.fail("Must check exit first"))
    job = {"pid": 42, "run_dir": "unused"}
    queue.finish_job(job, 7)
    assert job["state"] == "failed"
    assert job["exit_code"] == 7
    assert "no automatic retry" in job["error"]


@pytest.mark.parametrize("exit_code", [0, 7])
def test_adopted_zombie_exposes_true_exit_code(exit_code):
    with subprocess.Popen([sys.executable, "-c", f"raise SystemExit({exit_code})"]) as child:
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
        state, _, status = queue.process_info(child.pid)
        assert state == "Z"
        assert os.waitstatus_to_exitcode(status) == exit_code


def test_scheduler_starts_only_two_matched_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    monkeypatch.setattr(queue, "OUT", tmp_path)
    monkeypatch.setattr(queue.subprocess, "check_output", lambda *a, **k: "test")
    launched = []

    def launch(command, **kwargs):
        launched.append(command)
        return SimpleNamespace(pid=1000 + len(launched))

    monkeypatch.setattr(queue.subprocess, "Popen", launch)
    monkeypatch.setattr(queue, "process_info", lambda pid: ("R", 123, 0))

    def status(jobs, workers, *args):
        running = [job for job in jobs if job["state"] == "running"]
        assert [(job["condition"], job["seed"]) for job in running] == [
            ("severe", 0), ("control", 0),
        ]
        assert len(launched) == workers == 2
        assert sum(job["state"] == "pending" for job in jobs) == 4
        return "completed"

    monkeypatch.setattr(queue, "write_status", status)
    queue.supervise(SimpleNamespace(workers=2, adopt=[], legacy_supervisor=None))


def test_scheduler_adopts_two_jobs_without_relaunch(tmp_path, monkeypatch):
    commands = [
        [sys.executable, "-c", "import time; time.sleep(60)",
         "scripts/train_ppo_lag.py", f"attempt-{index}"]
        for index in range(2)
    ]
    children = [subprocess.Popen(command) for command in commands]
    try:
        monkeypatch.setattr(queue, "ROOT", tmp_path)
        monkeypatch.setattr(queue, "OUT", tmp_path)
        monkeypatch.setattr(queue.subprocess, "check_output", lambda *a, **k: "test")
        monkeypatch.setattr(
            queue.subprocess, "Popen", lambda *a, **k: pytest.fail("Duplicate launch"),
        )

        def status(jobs, *args):
            assert {job["pid"] for job in jobs if job["state"] == "running"} == {
                child.pid for child in children
            }
            return "completed"

        monkeypatch.setattr(queue, "write_status", status)
        queue.supervise(SimpleNamespace(
            workers=2, legacy_supervisor=None,
            adopt=[
                [condition, "0", str(child.pid), f"attempt-{index}"]
                for index, (condition, child) in enumerate(zip(("severe", "control"), children))
            ],
        ))
    finally:
        for child in children:
            child.terminate()
            child.wait()


@pytest.mark.parametrize("module_name", ["overnight_evaluate", "report_ppo_overnight"])
def test_consumers_follow_selected_attempt_not_stale_progress(tmp_path, monkeypatch, module_name):
    module_spec = importlib.util.spec_from_file_location(
        module_name, Path(__file__).parents[1] / "scripts" / f"{module_name}.py",
    )
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    runs = tmp_path / "runs" / "ppo_overnight"
    seed_dir = runs / "control" / "seed-0"
    fresh = seed_dir / "fresh" / "algorithm" / "run"
    write_progress(seed_dir / "old" / "run", [20_000])
    write_progress(fresh, [20_000, 40_000])
    saves = fresh / "torch_save"
    saves.mkdir()
    (saves / "epoch-100.pt").write_bytes(b"test")
    manifest = {
        "jobs": [{
            "condition": "control", "seed": 0, "state": "running",
            "run_dir": str(fresh.parent.parent.relative_to(tmp_path)),
        }],
    }
    (runs / "queue.json").write_text(json.dumps(manifest))
    if module_name == "overnight_evaluate":
        assert module.find_run(seed_dir) is None
        manifest["jobs"][0]["state"] = "completed"
        (runs / "queue.json").write_text(json.dumps(manifest))
        assert module.find_run(seed_dir)[0] == fresh
    else:
        monkeypatch.setattr(module, "RUNS", runs)
        rows = module.progress_rows("control")
        assert [row["TotalEnvSteps"] for row in rows] == ["20000", "40000"]
        assert {row["status"] for row in rows} == {"running"}
