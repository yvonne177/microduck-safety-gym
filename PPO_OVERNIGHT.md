# Codex task — overnight PPO primal-dual training on this PC

Run all remaining training on **this PC**. Start the severe runs tonight, then queue the rest as capacity permits. The laptop severe runs were stopped. Exclude those partial results. Save all new runs, summaries and plots on this PC. Reuse the completed nominal seeds 0–2. Their reference configs are in `reports/ppo_lag_20261213/`. Laptop policy checkpoints cannot resume training.

## Prepare

From the repo root in WSL or Linux, check available RAM, CPU and disk. Install any missing prerequisites, then run:

```bash
uv sync --frozen --python 3.12
uv run --frozen python scripts/fetch_assets.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --frozen python -m pytest -q tests/test_ppo_lag.py
```

## Train in priority order

1. **Severe mismatch first.** Start seeds 0–2 from scratch with the launcher below. If any PC jobs already exist, monitor them instead of duplicating them.
2. **Standard battery mix.** Repeat with `SafetyMicroduckGoal1MismatchBatteryMix-v0` and a separate `standard` output folder. Keep one multiplier. Log episode counts and mean return and cost separately at 7.4 V and 6.0 V.
3. **Robust battery mix.** While severe runs train, implement and test a separate two-multiplier PPO variant. Use the same battery sampling as standard. Tag transitions with their actual voltage before auto-reset. Apply the corresponding multiplier to each sample. Update each multiplier once per epoch with `max(0, lambda + 0.035 * (mean_cost_at_voltage - 25))` using completed episodes only. Skip missing groups. Test voltage assignment, resets and updates before training seeds 0–2 under `robust`.

After setup, run this **once** from the repo root. Check memory first. Use 3 workers if the PC has enough available memory for three simulators (allow about 4 GiB each plus system headroom), otherwise use 1 or 2. Ensure the PC stays awake.

```bash
mkdir -p runs
tmux new-session -d -s ppo-severe 'uv run --frozen python -u scripts/run_ppo_severe.py --workers 3 > runs/ppo-severe-launch.log 2>&1'
```

Check `runs/ppo_overnight/status.json` and the seed logs. The launcher handles severe only. Keep its status file intact. Queue the two battery variants separately after testing. Match the severe settings and seeds, changing only environment, multiplier method and output path.

## Keep it running

Use persistent sessions, separate logs and a temporary sleep inhibitor. Preserve existing runs. Verify the first epoch and estimate finish times from measured speed. Prioritize three complete severe seeds over partial batches. Skip unrelated training, sweeps and evaluation.

Track PIDs, steps, checkpoints, failures and ETAs per batch. Export per-seed and aggregate training CSVs and curves under `reports/ppo_overnight/` on the PC. Mark a seed complete only after a clean exit, 100 progress rows, 2M steps and a valid `torch_save/epoch-100.pt`. Report completed, running and pending seeds. Commit code and tests only. Keep training artifacts local.
