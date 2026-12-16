# Trained policies

Copies of the policies saved under the git-ignored `runs/` folder. Each run keeps its original
directory layout. TensorBoard event files and console logs are not included.

## PPO-Lagrangian (`ppo_lag/`)

Each run directory holds `config.json`, `progress.csv` and `torch_save/epoch-N.pt` (actor and
observation normalizer). Only the three December 13 nominal runs finished training.

| Run | Training env | Seed | Epochs logged | Last checkpoint | State |
|---|---|---:|---:|---|---|
| `ppo-lag-full-20261213-seed0` | nominal | 0 | 100 | `epoch-100.pt` | complete (2M steps) |
| `ppo-lag-full-20261213-seed1` | nominal | 1 | 100 | `epoch-100.pt` | complete (2M steps) |
| `ppo-lag-full-20261213-seed2` | nominal | 2 | 100 | `epoch-100.pt` | complete (2M steps) |
| `ppo-lag-full-20261211` | nominal | 0 | 38 | `epoch-35.pt` | partial, stopped early |
| `ppo-lag-severe-20261213` | severe | 0, 1, 2 | 8 each | `epoch-5.pt` | partial, stopped at 160k steps |
| `ppo-lag-diagnostic-20261213` | nominal | 0 | 1 | `epoch-1.pt` | short diagnostic run |

`ppo-lag-full-20261211/status.json` still says `running`; that run was stopped and never resumed.

Evaluate a run by passing its inner directory to the evaluation script:

```bash
uv run python scripts/evaluate_ppo_lag.py \
    "trained_policies/ppo_lag/ppo-lag-full-20261213-seed0/PPOLag-{SafetyMicroduckGoal1-v0}/seed-000-2026-12-13-10-25-11" \
    --model epoch-100.pt --episodes 100 --seed 8000000
```

`scripts/report_ppo_lag.py` reads the three complete runs from `runs/`; copy them back there to
rebuild `reports/ppo_lag_20261213/`.

## Linear M2 pilot (`m2_linear/quick-pilot/`)

Two 122-parameter linear policies from `scripts/train_primal_dual.py`, one seed each, with a
200k-step target. Results are in `reports/m2_linear/quick-pilot/`.

| Run | Training env | Seed | Actual steps | Final checkpoint |
|---|---|---:|---:|---|
| `nominal-seed-0` | nominal | 0 | 224,000 | `checkpoints/step-224000.npz` |
| `severe-seed-0` | severe | 0 | 222,819 | `checkpoints/step-222819.npz` |
