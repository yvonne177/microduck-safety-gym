# Codex task — overnight PPO primal-dual training on this PC

Run all remaining training on **this PC**. Start the severe runs tonight, then queue the rest as capacity permits. Do not depend on the laptop or wait for its results. Reuse the completed nominal seeds 0–2. Their reference configs are in `reports/ppo_lag_20261213/`. Laptop policy checkpoints cannot resume training.

## Prepare

From the repo root in WSL or Linux, check available RAM, CPU and disk. Install any missing prerequisites, then run:

```bash
uv sync --frozen --python 3.12
uv run --frozen python scripts/fetch_assets.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --frozen python -m pytest -q tests/test_ppo_lag.py
```

## Train in priority order

1. **Severe mismatch first.** Start fresh for seeds 0, 1 and 2. Use the command below once per seed, changing `seed`. Stagger starts and check memory before adding workers.
2. **Standard battery mix.** Repeat with `SafetyMicroduckGoal1MismatchBatteryMix-v0` and a separate `standard` output folder. Keep one multiplier. Log episode counts and mean return and cost separately at 7.4 V and 6.0 V.
3. **Robust battery mix.** While severe runs train, implement and test a separate two-multiplier PPO variant. Use the same battery sampling as standard. Tag transitions with their actual voltage before auto-reset. Apply the corresponding multiplier to each sample. Update each multiplier once per epoch with `max(0, lambda + 0.035 * (mean_cost_at_voltage - 25))` using completed episodes only. Skip missing groups. Test voltage assignment, resets and updates before training seeds 0–2 under `robust`.

```bash
seed=0
uv run --frozen python -u scripts/train_ppo_lag.py \
  --env SafetyMicroduckGoal1MismatchSevere-v0 --seed "$seed" \
  --total-steps 2000000 --steps-per-epoch 20000 --cost-limit 25 \
  --lambda-lr 0.035 --lambda-init 0 --save-every 5 --torch-threads 1 \
  --device cpu --log-dir "runs/ppo_overnight/severe/seed-$seed"
```

## Keep it running

Use persistent sessions, separate logs and a temporary sleep inhibitor. Preserve existing runs. Verify the first epoch and estimate finish times from measured speed. Prioritize three complete severe seeds over partial batches. Skip unrelated training, sweeps and evaluation.

Track PIDs, steps, checkpoints, failures and ETAs in `runs/ppo_overnight/status.json`. Mark a seed complete only after a clean exit, 100 progress rows, 2M steps and a valid `torch_save/epoch-100.pt`. Report completed, running and pending seeds. Commit code and tests only. Keep training artifacts local.
