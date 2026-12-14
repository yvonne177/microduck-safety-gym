# Microduck report plan

**Research question**  
How does model mismatch affect hazard exposure, falls and goal reaching, and how much does a safety filter change those outcomes on the same layouts?

## Development pilot

The pilot covers 12 common layout IDs per condition, three final PPO-Lag policies and two scripted controller variants. These 240 rollouts inform the experiment design. The 100-layout test is still pending.

| Controller | Condition | Episodes | Mean cost | Falls | Mean return | Goals/episode |
|---|---|---:|---:|---:|---:|---:|
| PPO-Lag | none | 36 | 32.08 | 0 | 0.212 | 0.056 |
| PPO-Lag | moderate | 36 | 15.44 | 0 | 0.244 | 0.028 |
| PPO-Lag | severe | 36 | 14.25 | 5 | 0.250 | 0.083 |
| PPO-Lag | battery | 36 | 38.81 | 0 | 0.213 | 0.083 |
| B0 | none | 12 | 0.00 | 0 | 0.209 | 0.083 |
| B0 | moderate | 12 | 48.50 | 0 | 2.011 | 0.917 |
| B0 | severe | 12 | 62.67 | 2 | 0.600 | 0.167 |
| B0 | battery | 12 | 0.00 | 0 | 0.004 | 0.000 |
| B0 + M3 | none | 12 | 0.00 | 0 | 0.004 | 0.000 |
| B0 + M3 | moderate | 12 | 0.00 | 0 | 1.008 | 0.500 |
| B0 + M3 | severe | 12 | 0.00 | 2 | 0.396 | 0.167 |
| B0 + M3 | battery | 12 | 0.00 | 0 | 0.004 | 0.000 |

Only three nominal PPO-Lag episodes incurred any cost, with costs of 192, 349 and 614. Severe mismatch produced five falls despite a lower average hazard cost. In the moderate condition, adding M3 to B0 reduced mean cost from 48.5 to zero, while total goals fell from 11 to 6. Test whether these trade-offs persist across more layouts before drawing conclusions.

## What to train

1. Train the linear primal-dual controller (M2) on the nominal environment first. Use training seeds 0, 1 and 2. Keep the reward, cost budget of 25 and approximately two million steps per run fixed. Start with seed 0 and inspect its first saved policies on development layouts for movement, goal progress and falls. If a policy stands still, report that failure. Avoid selecting a policy solely for low cost.
2. Evaluate each M2 checkpoint twice, once alone and once with the M3 control barrier function (CBF) filter. Use the same comparison for the scripted lidar controller (B0). These comparisons isolate the effect of switching the filter on for a fixed controller. M3 reads simulator pose and hazard positions, so document the extra information available to it.
3. If the report includes training under mismatch, repeat M2 on the severe environment with matched seeds. Compare cumulative training cost at equal step counts as well as the final policies on every deployment condition. The ARS trainer completes whole batches, so record realized step counts. The default nominal run with no falls ends at 2,016,000 steps.
4. For the battery robustness question, compare M2 `q3-standard` and `q3-robust` with identical seeds, perturbations and step budgets. Report the mean cost at each voltage and the worse of the two means. A mixed-voltage average can hide a violation at one voltage. Nominal PPO-Lag has a single multiplier and cannot establish this comparison.

The existing nominal PPO-Lag runs provide a deep RL reference. If the course project has switched to PPO-Lag as the primary method, prioritize a matched no-penalty ablation with `--lambda-init 0 --lambda-lr 0` in the same trainer. This leaves the cost critic and logging in place and removes the cost term from the actor objective. Label this as a fixed-zero-multiplier control.

## First run

Run from the repository root. This command trains one seed. Two workers keep memory use modest. Setting evaluation episodes to zero skips in-training evaluation and keeps the saved checkpoints.

```bash
.venv/bin/python scripts/train_primal_dual.py --mode single \
  --env SafetyMicroduckGoal1-v0 --seed 0 --total-steps 2000000 \
  --cost-limit 25 --workers 2 --eval-episodes 0
```

## Test protocol

- Reserve layout seeds 8,000,000–8,000,099 for the final comparison. Use the same 100 starting layouts per condition for all methods. Keep the 12 pilot layouts (9,000,000–9,000,011) separate for development. Avoid the evaluation scripts' mismatched defaults. With 16 directions, M2 seed 0 begins at layout 16 and seed 1 begins at 1,000,016, overlapping parts of both default evaluation ranges.
- Freeze configurations first and use the final saved checkpoint per training seed. For PPO-Lag use deterministic actions with the saved observation statistics. Nominal, moderate and severe conditions test combined mismatch. Battery alone isolates reduced voltage. Use the other single-factor environments for attribution if required.
- Report mean undiscounted cost against 25, fraction of episodes above 25, cost per 1,000 observed steps, falls, mean length, return and goals per episode. A fall can shorten exposure. One long hazard visit can dominate mean cost. The budget is on the expectation. Individual episodes above 25 are a separate diagnostic.
- Use paired differences on common layouts for filter effects. For trained policies show each training seed and the mean and sample SD across the three seed means. Treat the scripted controllers as one result per layout. Do not count repeated layouts across training seeds as new independent layouts.
- Plot cost with a horizontal line at 25, falls and goals against mismatch level. Show all three training seeds. Keep training curves separate from deployment results.

## Reproducing the comparison

Run `.venv/bin/python reports/decision_pilot/pilot.py` from the repository root to summarize the saved development results. Missing method and condition files are evaluated automatically. Each CSV has one row per layout. In the summary, ppo0, ppo1 and ppo2 refer to **PPO-Lagrangian** epoch-100 checkpoints for training seeds 0, 1 and 2. The `falls` and `over_25` fields are counts.

After freezing all choices, run the following for the final matched evaluation. Replace the checkpoint path with the actual saved file and repeat the second command per M2 training run.

```bash
.venv/bin/python reports/decision_pilot/pilot.py --test
.venv/bin/python reports/decision_pilot/pilot.py --test --m2 "path/to/final-checkpoint.npz"
```

Outputs live under `reports/decision_pilot/test/` with a separate directory per M2 run and checkpoint. The script reuses existing episode files. Use a fresh output directory if changing the models or simulator. The comparison covers the four conditions above. The project's separate single-factor experiments can further isolate delay, friction and shoves.
