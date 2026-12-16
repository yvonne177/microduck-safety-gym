# CBF and voltage robustness

Run these commands from the repository root. The experiments use the shared
Microduck simulator and leave its default controllers and scripts unchanged.

## Rebuild the report tables

```bash
python3 -m experiments.report.summarize
```

This reads the archived records in [data](data/) using only the Python standard
library. It checks paired layouts and writes [Tables II–IV and diagnostics](tables/).

| Tables | Controllers | Walking policy | Test layouts | Episodes |
|---|---|---|---|---:|
| II and III | M1 and M3 | v8 | 0–99 across 7 conditions | 1,400 |
| IV | M2-Linear and M2-Robust | archive | 50000–50099 across 11 conditions and 3 training seeds | 6,600 |

Compare controllers within each row. The walking networks and layouts differ
between rows. Table IV covers the linear random-search experiment. The team's
PPO-Lagrangian study is separate.

- [cbf.py](cbf.py) projects M1's proposed velocity in m/s and rad/s with a
  0.15 m look-ahead and gain 1. If infeasible, it finds the smallest common
  relaxation by bisection. A crossing means the sampled barrier fell below
  −1e−9 after a safe start. A hazard entry means positive episode cost.
- [train.py](train.py) uses paired 7.4 V and 6.0 V rollouts with the CBF off.
  The standard variant uses one multiplier on pooled cost. The robust variant
  sums two separately weighted voltage costs. Each job completes 63 batches
  of 32 episodes for 2,016,000 steps.
- [jobs.json](jobs.json) defines the six runs. On layouts 41000–41031, selection
  maximizes mean return among checkpoints with both mean costs at most 25.
  If none qualify, it minimizes the larger cost. The selected policies are
  in [checkpoints](checkpoints/).

## Replay in MuJoCo

Use Linux x86-64 with Python 3.12, uv, curl, tar, sha256sum and the MuJoCo
system libraries. Setup creates a separate environment, downloads the robot,
BAM and both ONNX walkers, and checks their SHA-256 hashes. The downloads
retain their upstream licenses. See the robot repository's LICENSE-MODELS.md.

```bash
bash experiments/report/prepare.sh
source experiments/report/.venv/bin/activate
python -m unittest experiments.report.test_report
python -m experiments.report.evaluate cbf --smoke --check
python -m experiments.report.evaluate m2 --smoke --check
```

The smoke tests replay one layout per condition and compare with the recorded
episodes. Add `--nominal-only` for a shorter check or `--workers 1` to use one
CPU worker. Physics trajectories may differ across platforms.

For the full evaluation, run the following. Results go to `replay/saved/`
under this directory. Add `--check` to either evaluation to compare episodes.

```bash
python -m experiments.report.evaluate cbf
python -m experiments.report.evaluate m2
python -m experiments.report.summarize --replay saved
```

## Retrain the linear policies

```bash
python -m experiments.report.train
python -m experiments.report.evaluate m2 --trained
python -m experiments.report.summarize --replay trained
```

Training resumes from `runs/`. To train one job, add `--method robust --seed 0`
to the training command. Complete all six jobs before using `--trained`.
New results go to `replay/trained/`. The archived records remain unchanged.
