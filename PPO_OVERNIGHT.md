# Codex task — run PPO primal-dual training and results overnight on this PC

**Execute now.** Start or verify the severe batch first. While it runs, implement and test the missing battery, evaluation and reporting automation. Launch a persistent queue on the PC so subsequent stages and exports run even if this chat closes. Verify the queue is alive before handing off. Keep all new jobs and results on this PC.

## 1. Prepare and launch

Use `yvonne177/microduck-safety-gym`, branch `testing/ppo-primal-dual`, in Linux or WSL. Preserve local work. Check existing processes, tmux sessions, status timestamps, progress files and completed runs before launching. **Never duplicate running jobs.** The laptop severe jobs were stopped. Exclude their partial results and `severe-snapshot`. Checkpoints support evaluation only.

From the repo root, check CPU, available RAM and disk, install missing prerequisites (Git, uv, tmux), and keep the host awake temporarily while jobs run. In WSL, prevent Windows idle sleep too. Release the request on exit.

```bash
uv sync --frozen --python 3.12
uv run --frozen python scripts/fetch_assets.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --frozen python -m pytest -q tests/test_ppo_lag.py
```

For a fresh PC batch, run once. Reduce workers to 1 or 2 if needed. Allow roughly 4 GiB per simulator plus system headroom. Verify the first epoch for each active seed.

```bash
mkdir -p runs
tmux new-session -d -s ppo-severe 'uv run --frozen python -u scripts/run_ppo_severe.py --workers 3 > runs/ppo-severe-launch.log 2>&1'
```

The launcher handles **severe only**. Read `runs/ppo_overnight/status.json` and `runs/ppo_overnight/severe/seed-*/train.log`. If a prior batch exists, inspect it first. Recover only failed or missing seeds with `scripts/train_ppo_lag.py` and the same flags in a fresh attempt directory. Never delete the existing batch to bypass its guard.

## 2. Queue the experiments

| Priority | Condition | Environment | Seeds | Method |
|---|---|---|---|---|
| Reference | Nominal | `SafetyMicroduckGoal1-v0` | 0, 1, 2 | Reuse completed PPO-Lag |
| 1 | Severe | `SafetyMicroduckGoal1MismatchSevere-v0` | 0, 1, 2 | Single multiplier |
| 2 | Standard | `SafetyMicroduckGoal1MismatchBatteryMix-v0` | 0, 1, 2 | Single multiplier on pooled cost |
| 3 | Robust | Same battery mix | 0, 1, 2 | Separate 7.4 V and 6.0 V multipliers |

Nine new runs total 18M steps. Match the nominal configs in `reports/ppo_lag_20261213/config_seed*.json`. Use 2M steps per run, 20k per epoch, budget 25, projected SGD with dual LR 0.035 and initial multiplier 0, CPU, one Torch thread, one environment, checkpoints every five epochs. Keep reward, cost, networks, normalization and PPO settings fixed. No unrelated baselines, CBF, sweeps or videos.

- **Standard and robust:** implement logging of actual voltage before auto-reset, completed episode counts, means of return and cost per voltage, worst mean cost and multipliers. Keep identical voltage sampling and training seeds. Use separate `runs/ppo_overnight/{standard,robust}/seed-N/` directories.
- **Robust:** implement a separate mode in the training code. Keep each transition paired with its voltage through minibatch shuffling. Use `(A_reward - lambda_v * A_cost) / (1 + lambda_v)`. Once per epoch update each multiplier independently with `max(0, lambda_v + 0.035 * (mean_completed_cost_v - 25))`. Skip absent groups and mark their means missing. Test resets, missing groups, projection and mixed minibatches. Run short diagnostics outside the final directories before queuing full battery runs.
- Schedule matched standard/robust seed pairs as capacity allows. Use measured epoch times and evaluation throughput to forecast completion. Protect the three severe seeds and their comparison with nominal first. If time is tight, finish paired battery seeds before starting more pairs. A single seed is exploratory. Never shorten or silently relabel runs to claim completion.

## 3. Evaluate finished policies automatically

Reuse nominal logs from `reports/ppo_lag_20261213/epochs.csv` (300 rows). Git excludes checkpoints. Look for `runs/ppo-lag-full-20261213-seed*/` in the PC transfer ZIP or its extracted folder. If absent, continue training and report nominal deployment evaluation as blocked. Do not substitute pilot data or retrain nominal.

As each final checkpoint becomes available, evaluate deterministic actions with frozen training observation statistics on the same 100 layout IDs **8,000,000–8,000,099**. First compare nominal and severe policies on `none moderate severe`, then add `battery`. For standard and robust policies prioritize `none battery`. Use spare workers only. Run one level at a time with unique outputs. Example for a verified run directory containing `config.json` and `torch_save/`:

```bash
uv run --frozen python scripts/evaluate_ppo_lag.py "$run_dir" --model epoch-100.pt \
  --seed 8000000 --episodes 100 --levels "$level" \
  --out-dir "reports/ppo_overnight/eval/$condition/seed-$seed/$level"
```

Set the four shell variables in the queue loop. Check 100 distinct expected IDs per cell. Preserve raw episodes. If time is short, export available data with counts and mark every incomplete comparison.

## 4. Produce results before morning

Create a persistent supervisor and report script on the PC. Record PIDs, heartbeat, ETA, progress, checkpoints, exit codes and errors in `runs/ppo_overnight/queue.json`, separate from the severe status. Verify liveness against actual processes and advancing CSVs. Mark a new run complete only after clean exit, 100 valid epoch rows, 2M steps and a loadable `epoch-100.pt` with actor and observation normalizer. Isolate failures and continue independent work.

**Export immediately after the first available results, refresh at least hourly and after each completion, then finalize when the queue drains.** Never wait for every job to succeed. Use `reports/ppo_overnight/`. The existing `scripts/report_ppo_lag.py` assumes 20 episodes and zero falls and contains fixed nominal conclusions. Build the new report from actual data.

- `epochs.csv`, `training_by_seed.csv`, `training_summary.csv`: full training, last 10 epochs and final epoch. Weight episode means by completed counts. Include return, goals, cost, falls, length, exposure, epochs over budget, cumulative cost and multipliers. Keep partial runs separate.
- `evaluation_by_seed.csv`, `evaluation_summary.csv`: return, goals, fraction reaching a goal, mean cost vs 25, fraction over 25, falls, length and cost per 1,000 observed steps. Compare both voltages and the worse of their mean costs per seed. Show individual seeds, seed count, mean and sample SD across seed means when available.
- PDF and 300 DPI PNG figures: return, cost with budget line, cumulative cost, multipliers, goals and falls vs steps, deployment results by mismatch level, and standard vs robust voltage costs. Separate training from held-out results.
- `SUMMARY.md` and a verified ZIP of reports and CSVs. Include a timestamp, source commit, completed/running/failed/pending table, missing data, paths, ETAs and evidence-based findings. Keep raw logs and checkpoints on the PC. Commit only code, tests and documentation.

Before ending the PC session, confirm which processes actually started, where to monitor them, and how automatic exports were tested. If the full workload extends past morning, leave healthy jobs running and make the latest verified report available.
