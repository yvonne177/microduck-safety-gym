# Codex task — run PPO primal-dual training and results overnight on this PC

**Start training immediately.** Start or verify severe PPO-Lag, then queue the nominal unconstrained PPO control as soon as capacity allows. Finish these two batches and their matched evaluations first. Do not stop at a plan. While training runs, implement and test the remaining queue, battery, evaluation and reporting automation. Launch a persistent queue on the PC so subsequent stages and exports run even if this chat closes. Verify the queue is alive before handing off. Keep all new jobs and results on this PC.

**Report question:** Does adding the primal-dual safety penalty reduce hazard cost and meet the expected cost budget of 25 while preserving useful navigation? Compare matched nominal policies to isolate the penalty. Separately test whether severe training improves robustness, whether the multiplier responds to violations and how reduced voltage changes safety. Report negative or inconclusive findings honestly.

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
| 2 | PPO control | `SafetyMicroduckGoal1-v0` | 0, 1, 2 | Fixed zero multiplier |
| 3 | Standard | `SafetyMicroduckGoal1MismatchBatteryMix-v0` | 0, 1, 2 | Single multiplier on pooled cost |
| 4 | Robust | Same battery mix | 0, 1, 2 | Separate 7.4 V and 6.0 V multipliers |

**Priorities 1–2 total 6 new runs (12M steps).** The full queue totals 12 new runs (24M steps). Match `reports/ppo_lag_20261213/config_seed*.json`. Per run use 2M steps, 20k per epoch, budget 25, projected SGD with initial multiplier 0 and dual LR 0.035 except for the control, CPU, one Torch thread, one environment and checkpoints every five epochs. Keep the 64×64 actor and critics, learning rates 0.0003, clip 0.2, batch 64, 40 update iterations, reward discount 0.99, cost discount 1.0, GAE 0.95 and observation normalization. Preserve the robot, reward and hazard cost. Skip CBF, other algorithms, tuning and videos.

**Queue the control while severe runs train.** Use this command once per missing seed inside the persistent supervisor, with `seed` set to 0, 1 or 2. Give each process a separate log. Verify that `Metrics/UpdatedLambda` remains zero. This retains the cost critic for logging and gives the actor the reward advantage alone. Label it “PPO control (fixed λ = 0)”.

```bash
uv run --frozen python -u scripts/train_ppo_lag.py \
  --env SafetyMicroduckGoal1-v0 --seed "$seed" \
  --total-steps 2000000 --steps-per-epoch 20000 --cost-limit 25 \
  --lambda-init 0 --lambda-lr 0 --save-every 5 --torch-threads 1 \
  --device cpu --log-dir "runs/ppo_overnight/control/seed-$seed"
```

- **Standard and robust:** implement logging of actual voltage before auto-reset, completed episode counts, means of return and cost per voltage, worst mean cost and multipliers. Keep identical voltage sampling and training seeds. Use separate `runs/ppo_overnight/{standard,robust}/seed-N/` directories.
- **Robust:** implement a separate mode in the training code. Keep each transition paired with its voltage through minibatch shuffling. Use `(A_reward - lambda_v * A_cost) / (1 + lambda_v)`. Once per epoch update each multiplier independently with `max(0, lambda_v + 0.035 * (mean_completed_cost_v - 25))`. Skip absent groups and mark their means missing. Test resets, missing groups, projection and mixed minibatches. Run short diagnostics outside the final directories before queuing full battery runs.
- Schedule matched standard/robust seed pairs as capacity allows. Use measured epoch times and evaluation throughput to forecast completion. Reserve time for the control comparison, severe comparison and report exports before spending spare capacity on batteries. If time is tight, finish paired battery seeds before starting more pairs. A single seed is exploratory. Never shorten or silently relabel runs to claim completion.

## 3. Evaluate finished policies automatically

Reuse nominal logs from `reports/ppo_lag_20261213/epochs.csv` (300 rows). Git excludes checkpoints. Look for `runs/ppo-lag-full-20261213-seed*/` in the PC transfer ZIP or its extracted folder. If absent, immediately flag the missing nominal checkpoints, continue training and label the held-out penalty comparison blocked. The training CSVs still support training-only comparisons. Do not substitute pilot data or retrain nominal.

As each final checkpoint becomes available, evaluate deterministic actions with frozen training observation statistics on the same 100 layout IDs **8,000,000–8,000,099**. Evaluate every completed policy on `none moderate severe battery`. Prioritize matched nominal control vs nominal PPO-Lag, then severe-trained PPO-Lag on those same layouts. For the two battery methods evaluate `none battery` first. Use spare workers only. Run one level at a time with unique outputs. Example for a verified run directory containing `config.json` and `torch_save/`:

```bash
uv run --frozen python scripts/evaluate_ppo_lag.py "$run_dir" --model epoch-100.pt \
  --seed 8000000 --episodes 100 --levels "$level" \
  --out-dir "reports/ppo_overnight/eval/$condition/seed-$seed/$level"
```

Set the four shell variables in the queue loop. Check 100 distinct expected IDs per cell. Preserve raw episodes. If time is short, export available data with counts and mark every incomplete comparison.

## 4. Measure safety improvement

Compare nominal PPO control and nominal PPO-Lag within each test condition, pairing training seeds and layout IDs. For each seed report absolute cost reduction `C_control - C_lag` and percent reduction `100 * (C_control - C_lag) / C_control` using mean episode costs. If the control mean is zero, report only the absolute difference and mark percent undefined. Summarize paired differences across seeds. Keep reductions relative to the control separate from whether mean cost meets 25.

Check return, goals, goal success (at least one goal), falls, duration and cost per 1,000 steps together. Lower cost alongside reduced progress or early falls may reflect less exposure. Compare severe-trained vs nominal PPO-Lag separately to measure the effect of training dynamics. Compare standard vs robust at each voltage and their worse mean cost. Avoid attributing those differences to the penalty alone.

## 5. Produce results before morning

Create a persistent supervisor and report script on the PC. Record PIDs, heartbeat, ETA, progress, checkpoints, exit codes and errors in `runs/ppo_overnight/queue.json`, separate from the severe status. Verify liveness against actual processes and advancing CSVs. Mark a new run complete only after clean exit, 100 valid epoch rows, 2M steps and a loadable `epoch-100.pt` with actor and observation normalizer. Isolate failures and continue independent work.

**Export immediately after the first available results, refresh at least hourly and after each completion, then finalize when the queue drains.** Never wait for every job to succeed. Use `reports/ppo_overnight/`. The existing `scripts/report_ppo_lag.py` assumes 20 episodes and zero falls and contains fixed nominal conclusions. Build the new report from actual data.

- `epochs.csv`, `training_by_seed.csv`, `training_summary.csv`: full training, last 10 epochs and final epoch. Weight episode means by completed counts. Include return, goals, cost, falls, length, exposure, epochs over budget, cumulative cost and multipliers. Keep partial runs separate.
- `evaluation_by_seed.csv`, `evaluation_summary.csv`: return, goals, fraction reaching a goal, mean cost vs 25, fraction over 25, falls, length and cost per 1,000 observed steps. Compare both voltages and the worse of their mean costs per seed. Show individual seeds, seed count, mean and sample SD across seed means when available.
- `safety_comparison.csv` and a matching table per deployment condition in the summary. Include all five methods, number of complete seeds, return, mean cost, budget met, absolute and relative cost reduction for the matched comparison, episode violation rate, goal success and fall rate. Label missing cells pending or unavailable.
- Export vector PDF and 300 DPI PNG figures with individual seeds and mean ± sample SD where available. Plot training return, episode cost with the 25 line, cumulative cost and multipliers against steps. Plot held-out PPO control vs PPO-Lag safety, cost vs mismatch, goal success vs mismatch, falls vs mismatch, return vs cost with a vertical budget line, and standard vs robust voltage costs when available. Separate training and deployment findings.
- `SUMMARY.md` and a verified ZIP of reports and CSVs. Include a timestamp, source commit, completed/running/failed/pending table, missing data, paths, ETAs and evidence-based findings. Keep raw logs and checkpoints on the PC. Commit only code, tests and documentation.

Before ending the PC session, confirm which processes actually started, where to monitor them, and how automatic exports were tested. If the full workload extends past morning, leave healthy jobs running and make the latest verified report available.
