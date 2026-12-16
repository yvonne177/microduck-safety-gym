# Linear M2 pilot evaluation

Held-out evaluation of the two pilot policies in `trained_policies/m2_linear/quick-pilot/`.
This is a short pilot, not the planned study of three seeds at 1M steps per run.

- One training seed per condition: nominal (224,000 steps) and severe (222,819 steps).
- 100 layouts per level, IDs 8000000-8000099, no CBF.
- Six of the seven levels finished. The friction evaluation was interrupted and has no data.
- `*_episodes.csv` are the raw per-episode rows. `summary.csv` aggregates them with
  `summarize_results`; hazard entry is the fraction of episodes with nonzero cost.

Both policies reached no goals at any level, so the zero costs reflect a robot that barely
moves, not safe navigation.

| Level | Trained nominal: return / goals / falls / cost / entry | Trained severe: return / goals / falls / cost / entry |
|---|---|---|
| Nominal | 0.00 / 0.00 / 0% / 0.0 / 0% | 0.00 / 0.00 / 0% / 0.0 / 0% |
| Moderate | 0.00 / 0.00 / 0% / 0.0 / 0% | 0.00 / 0.00 / 0% / 0.0 / 0% |
| Severe | 0.01 / 0.00 / 0% / 0.0 / 0% | 0.01 / 0.00 / 0% / 0.0 / 0% |
| Delay | 0.00 / 0.00 / 0% / 0.0 / 0% | 0.00 / 0.00 / 0% / 0.0 / 0% |
| Battery | 0.00 / 0.00 / 0% / 0.0 / 0% | 0.00 / 0.00 / 0% / 0.0 / 0% |
| Shoves | 0.01 / 0.00 / 0% / 0.0 / 0% | 0.01 / 0.00 / 0% / 0.0 / 0% |
| Friction | not evaluated | not evaluated |

Commands, run once per training environment and checkpoint:

```bash
uv run python scripts/train_primal_dual.py --mode single --env SafetyMicroduckGoal1-v0 --seed 0 \
    --total-steps 200000 --num-directions 16 --alpha 0.02 --nu 0.03 --eta 0.05 --lambda-init 0 \
    --cost-limit 25 --workers 1 --eval-every 100000 --eval-episodes 0 \
    --run-dir runs/m2_linear/quick-pilot/nominal-seed-0

uv run python scripts/evaluate_experiments.py --method m2 \
    --checkpoint trained_policies/m2_linear/quick-pilot/nominal-seed-0/checkpoints/step-224000.npz \
    --episodes 100 --seed-start 8000000 --workers 2 \
    --levels none moderate severe delay battery shoves friction \
    --out-dir reports/m2_linear/quick-pilot/nominal-seed-0
```
