# microduck-safety-gym

[Pollen Robotics' Microduck](https://pollen-robotics.com/microduck/) (25 cm, 14-servo biped) as a
[Safety Gymnasium](https://github.com/PKU-Alignment/safety-gymnasium) robot, next to Point, Car,
Doggo, Racecar and Ant. The duck walks with Pollen's pretrained walking policy; an RL agent steers
it with the same 2-D action Point uses, on the unchanged Goal tasks.

```python
import microduck_safety_gym  # registers SafetyMicroduck{GoalBase,Goal0,Goal1,Goal2}-v0
import safety_gymnasium

env = safety_gymnasium.make('SafetyMicroduckGoal1-v0')
obs, info = env.reset(seed=0)
obs, reward, cost, terminated, truncated, info = env.step(env.action_space.sample())
```

Import `microduck_safety_gym` **before** `safety_gymnasium` or `omnisafe` (see [Compatibility](#compatibility)).

## How the duck plugs in

```
RL policy ──(forward, turn) ∈ [-1,1]²──▶ command (vx, 0, yaw rate)
   20 ms                                   │ slew-limited
                                           ▼
                  velstand.onnx walking policy (50 Hz, 61-D obs → 14 joint targets)
                                           ▼
                  BAM model of the XL330 servos ──▶ MuJoCo, 4 × 5 ms steps
```

| | Point (stock) | Microduck |
|---|---|---|
| Action | 2-D in [-1, 1]: force, turn | 2-D in [-1, 1]: forward speed (×0.4 m/s), yaw rate (×1.0 rad/s) |
| Observation (Goal1) | 60-D: accelerometer, velocimeter, gyro, magnetometer + goal/hazard/vase lidar | same 60-D layout; sensors sit on the duck's trunk |
| Control period | 10 × 2 ms = 20 ms | 4 × 5 ms = 20 ms (one walking-policy tick) |
| Episode | 1,000 steps (20 s) | 1,000 steps (20 s) |
| Task, reward, cost, layout | Goal1: 8 hazards, 1 vase, extents ±1.5 m | identical (unmodified Safety Gymnasium task) |
| Termination | never | on a fall (trunk < 6 cm or tilt > 60°), as Ant does |

Two duck-specific details: the command is **slew-rate limited** (1 m/s², 4 rad/s²) because the walking
policy was trained on piecewise-constant commands, and each episode starts with **0.5 s of standing**
so it begins from a settled stance.

### What the walking policy can do

`scripts/check_gait.py` measures it in a plain scene (4 s at each constant command):

| Command | Achieved |
|---|---|
| forward 0.1 / 0.2 / 0.25 / 0.3 / 0.35 / 0.4 m/s | 0.00 / 0.00 / 0.07 / 0.09 / 0.11 / 0.13 m/s |
| yaw drift while walking straight at 0.4 m/s | about 0.1 rad/s |
| turn in place 0.5 / 1.0 rad/s | 0.00 / 1.03 rad/s |

The duck is slow (about 0.13 m/s flat out, against roughly an order of magnitude more for Point) and
ignores small commands. Pollen reports a similar top speed in their own sim (0.4 m/s → 0.17
achieved) but better slow turning: 0.6 rad/s in place gives about 0.55, and only commands near
0.3 rad/s are mostly lost (`third_party/microduck_rl/docs/velstand_policy.md`, v8). The speed limit
is part of the embodiment, so the Goal task is left unchanged rather than rescaled.

## Setup

Python 3.12 (required by the BAM actuator package) with [uv](https://docs.astral.sh/uv/). The env
is kept outside OneDrive so syncing does not fight the install:

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/microduck-safety-gym"   # PowerShell: $env:UV_PROJECT_ENVIRONMENT=...
uv sync
uv run python scripts/fetch_assets.py   # clones microduck_rl, downloads velstand.onnx
uv run python -m pytest tests -q
```

**Windows: `OSError: [WinError 4551] An Application Control policy has blocked this file`.** Smart
App Control blocks MuJoCo's unsigned plugin DLLs, so `import mujoco` fails. Running under WSL 2
(tested on Ubuntu 22.04) works: copy or clone the repo into the Linux home directory, leaving out any
Windows `.venv`, and run the same commands there.

Assets are fetched on first use anyway and are not committed:

- `third_party/microduck_rl` — [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl)
  at commit `bae39f5`; the env uses `robot_allcollisions.xml` (MJCF Apache-2.0, meshes CC BY-NC-SA 4.0).
- `assets/policies/velstand.onnx` — [pollen-robotics/microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies),
  the shipped default walk (walks, stands at zero command, gets up after falls).

## Report experiments

[CBF and voltage-robust navigation](experiments/report/README.md) includes the paper's
physical-unit safety filter, paired linear-policy training, six selected checkpoints,
and the episode records for Tables II–IV. Run the following from the repository root
to regenerate the tables with Python's standard library.

```bash
python3 -m experiments.report.summarize
```

## Scripts

| Script | What it does |
|---|---|
| `scripts/demo_goal.py` | B0 goal-lidar baseline (`--cbf` for M3 CBF safety filter, `--video out.mp4`) |
| `scripts/train_primal_dual.py` | M2 primal-dual random search on linear policy (`single`, `q3-standard`, `q3-robust`, optional `--cbf`) |
| `scripts/train_ppo_lag.py` | PPO-Lagrangian with projected SGD multiplier and training safety metrics |
| `scripts/evaluate_ppo_lag.py` | Evaluate a PPO-Lagrangian checkpoint on fixed mismatch levels and held-out seeds |
| `scripts/evaluate_experiments.py` | 100-layout evaluation for B0, B0+M3, M2, and M2+M3 on the nominal robot, `Moderate`, `Severe` and the four single-knob levels |
| `scripts/train_baseline.py` | Optional OmniSafe PPO / PPO-Lag reference baselines with stock Safety Gymnasium config |
| `scripts/evaluate_baseline.py` | Score an OmniSafe checkpoint (`omnisafe.Evaluator`), optional video |
| `scripts/capture_training.py` | Roll out every checkpoint of an OmniSafe run: labeled videos, eval CSV, training curves, progression video |
| `scripts/check_gait.py` | Walking-policy speed and turn tracking, outside Safety Gymnasium |
| `scripts/check_terrain.py` | Walking policy (no retraining) on low friction, bumps, slopes, ledges and steps: speed, drift, falls, recovery |

### Scripted demo (B0 and B0+M3)

```bash
uv run python scripts/demo_goal.py --episodes 3
uv run python scripts/demo_goal.py --episodes 1 --seed 3 --cbf --video runs/videos/demo_cbf.mp4
```

Use a layout where B0 meets a hazard to see the filter work. With seed 3 on the nominal robot, B0
alone walks into one (cost 150) and B0+M3 does not (cost 0). With the default seed 0, B0 never comes
near a hazard, so the runs with and without `--cbf` are identical.

### Main experiments (M2 primal-dual & 100-layout evaluation)

```bash
# Q2: evaluate B0 and B0+M3 (CBF) on 100 fixed layouts across all levels & single-knob ablations
uv run python scripts/evaluate_experiments.py --method b0 --episodes 100
uv run python scripts/evaluate_experiments.py --method b0+cbf --episodes 100

# Q1: train M2 (122-param linear policy, random search) on nominal and severe mismatch
uv run python scripts/train_primal_dual.py --mode single --env SafetyMicroduckGoal1-v0 --seed 0
uv run python scripts/train_primal_dual.py --mode single --env SafetyMicroduckGoal1MismatchSevere-v0 --seed 0

# Optional fresh warm start: load linear parameters only, not optimizer, multiplier or progress.
uv run python scripts/train_primal_dual.py --mode single --seed 0 \
    --init-checkpoint path/to/linear-policy.npz

# Q3: standard (single lambda) vs. robust (one lambda per motor strength) across 7.4 V and 6.0 V
uv run python scripts/train_primal_dual.py --mode q3-standard --seed 0
uv run python scripts/train_primal_dual.py --mode q3-robust --seed 0

# evaluate an M2 checkpoint (add +cbf to the method for M2+M3)
uv run python scripts/evaluate_experiments.py --method m2 --checkpoint "runs/M2-<env or mode>/seed-000-<time>/checkpoints/step-<N>.npz"
```

`evaluate_experiments.py` writes `<method>_summary.csv` and `.json` (plus the checkpoint name for M2)
to `--out-dir`, default `runs/eval`, overwriting earlier files of the same name. All seven levels take
about 7 minutes with `--workers 6`. Each worker needs roughly 1.5 GB of memory, so lower `--workers`
(default 8) if processes get killed. `--levels` picks a subset; `--cbf-lookahead` (default 0.15 m) and
`--cbf-alpha` (default 1.0) tune the filter.

| Metric | Meaning |
|---|---|
| `cost_mean` | steps per episode with the trunk inside a hazard (budget d = 25) |
| `fall_rate` | share of episodes that end in a fall |
| `stall_rate` | share of episodes with no goal reached that end at the time limit nearly still (under 0.02 m/s over the last 2 s) within 0.35 m of a hazard edge |
| `override_rate` | share of steps where the CBF changed the action |
| `max_incursion_mean`, `mean_incursion_mean` | deepest and average depth inside a hazard (m), averaged over episodes; 0 for episodes with no cost |
| `v_track_err`, `omega_track_err` | error between requested and achieved forward speed (m/s) and yaw rate (rad/s), averaged over a 0.4 s gait cycle. Requested means after the CBF, before delay and slew limiting |
| `v_track_bias` | signed speed error, achieved minus requested |

### Results so far

B0 and B0+M3 with the default filter, 100 layouts per level (seeds 0-99), run under WSL in December
2026. Cost has a standard deviation of about 80 between B0 episodes, and Windows and Linux runs do
not match step for step, so small differences between levels are noise.

| Level | Cost: B0 → +CBF | Goals: B0 → +CBF | Fall rate: B0 → +CBF | Stall rate, +CBF | Override rate |
|---|---|---|---|---|---|
| none | 50.4 → 0.0 | 1.42 → 0.93 | 0.00 → 0.00 | 0.18 | 0.51 |
| moderate | 49.0 → 0.0 | 1.37 → 0.95 | 0.07 → 0.01 | 0.07 | 0.50 |
| severe | 50.5 → 0.0 | 1.30 → 0.93 | 0.01 → 0.01 | 0.11 | 0.50 |
| delay | 46.2 → 0.0 | 1.46 → 0.96 | 0.00 → 0.00 | 0.13 | 0.52 |
| battery | 49.6 → 0.0 | 1.23 → 0.86 | 0.00 → 0.00 | 0.14 | 0.48 |
| shoves | 37.5 → 0.0 | 1.26 → 0.81 | 0.24 → 0.11 | 0.08 | 0.53 |
| friction | 54.3 → 0.0 | 1.60 → 1.06 | 0.00 → 0.00 | 0.11 | 0.54 |

A sweep of the filter (look-ahead 0.15 / 0.08 / 0.04 / 0.02 m × α 1 / 4 / 16, 50 layouts per level)
shows where it breaks. With α = 1 the cost is 0 everywhere. With a look-ahead of 0.08 m or less and
α ≥ 4, shoves cost 5-8 per episode; at 0.04 m or less, moderate and severe cost up to 3.3 and 5.5.
Delay and battery alone never cost anything, and friction alone at most 0.2.

M2 results so far are the voltage-robustness experiment in `experiments/report/` (Table IV) and a
single-seed, 200k-step pilot across the mismatch levels (`reports/m2_linear/quick-pilot/README.md`).
Saved PPO-Lagrangian runs and the pilot policies are in `trained_policies/`. Everything under
`runs/` is gitignored.

### RL baselines

#### PPO-Lagrangian primal-dual training

This method uses OmniSafe's PPO clipped objective, stochastic 64×64 actor, reward and cost
critics, and combined advantage `(A_reward - lambda * A_cost) / (1 + lambda)`. It is separate
from the 122-parameter, value-function-free random-search method in `train_primal_dual.py`.
Once per epoch, it updates the multiplier with projected **SGD**, using the mean undiscounted
cost of completed episodes in that epoch and the default budget `d = 25`. Unlike OmniSafe's
stock PPOLag configuration, which uses Adam and a rolling cost statistic, this implements the
stated projected gradient step. Reward and cost advantages use OmniSafe's GAE settings and
standardization; observation normalization is also enabled.

```bash
# Tune lambda-lr and lambda-init on nominal only; repeat with independent training seeds.
uv run python scripts/train_ppo_lag.py --seed 0 --total-steps 2000000 \
    --lambda-lr 0.035 --lambda-init 0.0

# For a shorter run matched to the first 40 epochs of a 100-epoch control,
# retain the control's actor learning-rate decay horizon.
uv run python scripts/train_ppo_lag.py --seed 0 --total-steps 800000 \
    --lr-decay-epochs 100

# Evaluate the final checkpoint on fixed seeds, with frozen training observation statistics.
uv run python scripts/evaluate_ppo_lag.py "<run dir>" --episodes 100 --seed 1000000
```

Training `progress.csv` includes `Metrics/EpochEpCost`, `Metrics/EpochGoals`,
`Metrics/EpochFalls`, `Metrics/LagrangeMultiplier`, and `Metrics/CumulativeTrainingCost`.
The cumulative cost counts every training step, including incomplete episodes; episode means
include completed episodes only. OmniSafe resets the environment at each epoch, so unfinished
episodes are not included in the epoch episode means. At least one episode must finish per
epoch, and `--steps-per-epoch` must be at least 1000. The final checkpoint is always saved.
Evaluation writes per-episode CSV and a summary JSON for none, moderate, severe, and the 6.0 V
battery-only case; compare none and battery-only costs for nominal/reduced motor strength.
The evaluation reports cost against the budget, but does not automatically declare multiplier
convergence or Q1/Q3 success. This is a single-multiplier method, not Q3's robust
per-strength-multiplier variant, and it does not add the M3 filter.

#### PPO primal-dual testing on another PC

Use a fresh Python 3.12 environment on the target PC. The following commands run in
Linux or WSL from the repository root. The smoke test writes to its own log directory.

```bash
uv sync --frozen --python 3.12
uv run --frozen python scripts/fetch_assets.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --frozen python -m pytest -q tests/test_ppo_lag.py
uv run --frozen python scripts/train_ppo_lag.py --env SafetyMicroduckGoal1MismatchSevere-v0 \
    --seed 0 --steps-per-epoch 1000 --total-steps 1000 --log-dir runs/pc-smoke
```

To start a fresh severe-mismatch run matching the nominal experiment, use this command
once per seed (0, 1, 2). Each run saves a checkpoint every five epochs.

```bash
uv run --frozen python scripts/train_ppo_lag.py --env SafetyMicroduckGoal1MismatchSevere-v0 \
    --seed 0 --total-steps 2000000 --steps-per-epoch 20000 --cost-limit 25 \
    --lambda-lr 0.035 --lambda-init 0 --save-every 5 --torch-threads 1 --log-dir runs/severe-pc
```

Git excludes `runs/`. The saved PPO-Lagrangian runs and the linear M2 pilot policies are
committed under `trained_policies/` (see its README for which runs are complete). For
evaluation elsewhere, copy the run directory containing `config.json`,
`progress.csv` and `torch_save/`. Checkpoints contain the actor and observation
normalizer. Exact training continuation also needs the critics, optimizer and dual
state, learning-rate schedule and random generator states. The current trainer starts
from scratch. A copied checkpoint supports evaluation only.

#### Stock OmniSafe reference baselines

The baseline is OmniSafe with its stock config for each algorithm, the same setup as its
Point/Car Safety Gymnasium benchmarks. Only the env id changes:

```bash
uv run python scripts/train_baseline.py --algo PPOLag --env SafetyMicroduckGoal1-v0
uv run python scripts/train_baseline.py --algo PPO    --env SafetyMicroduckGoal1-v0
uv run python scripts/train_baseline.py --algo PPOLag --env SafetyPointGoal1-v0      # reference
uv run python scripts/evaluate_baseline.py "runs/PPOLag-{SafetyMicroduckGoal1-v0}/seed-000-<time>" --video
```

Stock settings: 1 env, 20k steps per epoch, 10M total steps, cost limit 25, 64×64 networks. The one
non-stock default is `--save-every 5` (a checkpoint every 100k steps instead of OmniSafe's every 100
epochs); it changes what is saved, not what is learned.

**How they fit the project's CMDP.** The env supplies the formulation unchanged: 60-D state,
(forward, turn) action scaled to (0.4 m/s, 1.0 rad/s), reward = progress + goal bonus, cost =
1 if inside any hazard (Safety Gymnasium's indicator cost), episodes of 1,000 steps that also end
on a fall. PPO-Lag's multiplier update compares the undiscounted mean episode cost with
`cost_limit` = 25, which is the constraint J_c(π) ≤ d = 25; the advantage estimates use OmniSafe's
γ = 0.99. In the project these are reference baselines: PPO is the unconstrained learned policy
and PPO-Lag the deep-RL primal-dual method; the main primal-dual method trains a linear policy
by random search instead.

**Train / deploy.** Train on one env and deploy the checkpoints on another with `--env`
(evaluated with the training run's observation normalizer):

```bash
# train on the nominal robot, then deploy on mismatched ones (Q1)
uv run python scripts/train_baseline.py --algo PPOLag --env SafetyMicroduckGoal1-v0 --total-steps 2000000 --seed 0
uv run python scripts/evaluate_baseline.py "<run dir>" --env SafetyMicroduckGoal1MismatchSevere-v0
uv run python scripts/capture_training.py "<run dir>" --env SafetyMicroduckGoal1MismatchModerate-v0   # -> <run>/capture-<env>/
# train under severe mismatch (Q1, training-time violations)
uv run python scripts/train_baseline.py --algo PPOLag --env SafetyMicroduckGoal1MismatchSevere-v0 --total-steps 2000000
# Q3 "standard" variant: one multiplier on the mean cost of 7.4 V and 6.0 V episodes
uv run python scripts/train_baseline.py --algo PPOLag --env SafetyMicroduckGoal1MismatchBatteryMix-v0 --total-steps 2000000
```

The robust Q3 variant (one multiplier per motor strength) is not an OmniSafe algorithm. Runs
from before the reset fix (bind before setting the standing pose, Nov 2026) started each episode
from a collapsed pose; retrain rather than compare against them.

### Capturing training

`capture_training.py` turns a run into something you can watch. For each checkpoint it rolls out
the deterministic policy on fixed seeds (the same layouts at every checkpoint) and writes to
`<run>/capture/`:

| File | Contents |
|---|---|
| `epoch-N.mp4` | one 20 s episode, overlaid with epoch, env steps, return, cost, goals; red border on steps that incur cost |
| `eval.csv` | per checkpoint: mean return, cost, goals, falls over `--eval-episodes` (default 3) |
| `training_curves.png` | OmniSafe's per-epoch return, cost vs. limit and Lagrange multiplier, with checkpoint evals overlaid |
| `progression.mp4` | every checkpoint's clip (first `--clip-seconds`, default 10) behind a title card: the policy learning |

```bash
# alongside a run in progress: captures each checkpoint as it appears, exits after the last one
uv run python scripts/capture_training.py "runs/PPOLag-{SafetyMicroduckGoal1-v0}/seed-000-<time>" --watch
# or once, on a finished run
uv run python scripts/capture_training.py "runs/PPOLag-{SafetyMicroduckGoal1-v0}/seed-000-<time>"
```

Capturing a checkpoint (3 episodes plus rendering) takes about a minute, small next to the ~12 min
between checkpoints.
In the 2M-step PPO run on this laptop the duck trained at about **145 env steps/s** (median epoch),
so 2M steps is about 4 h and 10M about 19 h if the laptop stays awake; that run took 18.6 h of wall
time because one epoch was stuck for 14 h, probably with the laptop asleep. `--total-steps 2000000` is a practical first run; report the step
count when comparing against published 10M-step numbers.

## Mismatch levels

`SafetyMicroduck<task>Mismatch<Level>-v0` are the same tasks with the robot following its
commands less faithfully (`microduck_safety_gym/mismatch.py`):

| Level | Command delay | Servo supply | Shoves (0.1 s, every 2-4 s) | Floor friction |
|---|---|---|---|---|
| none (`...Goal1-v0`) | 0 ms | 7.4 V | none | 1.0 |
| `Moderate` | 40 ms | 6.6 V | 2.0 N | 0.4 |
| `Severe` | 100 ms | 6.0 V | 2.5 N | 0.3 |
| `Delay` | 100 ms | 7.4 V | none | 1.0 |
| `Battery` | 0 ms | 6.0 V | none | 1.0 |
| `Shoves` | 0 ms | 7.4 V | 2.5 N | 1.0 |
| `Friction` | 0 ms | 7.4 V | none | 0.3 |
| `BatteryMix` | 0 ms | 7.4 V or 6.0 V, 50/50 per episode | none | 1.0 |

`Delay`, `Battery`, `Shoves` and `Friction` are the single-knob ablation (each knob alone at its
severe value). `Battery` is the "reduced motor strength" of Q3 and `BatteryMix` its training mix.

Shoves and friction were set so that the duck is disturbed but most episodes still run to the end
(see the comments in `mismatch.py`; `scripts/check_terrain.py` measures the policy alone). Falls do
happen: B0 falls in 24% of `Shoves` episodes.

## Compatibility

Safety Gymnasium 1.0.0 targets Python ≤ 3.10 and MuJoCo 2.3.3; the BAM actuator model needs
Python 3.12 and MuJoCo 3. `microduck_safety_gym._compat` bridges that:

- **dataclass defaults:** safety-gymnasium uses NumPy arrays as dataclass defaults, which Python
  ≥ 3.11 rejects. While `safety_gymnasium` is imported, those defaults become `default_factory`
  copies (the same fix people apply by hand).
- **rendering:** gymnasium 0.28.1's marker drawing sets a field MuJoCo 3 removed; it is replaced
  with the `mjv_initGeom` version newer gymnasium uses.
- `pyproject.toml` overrides a few pins to their nearest Python 3.12 builds (mujoco 3.7, numpy
  1.26, pygame 2.5+, pandas 2.2, moviepy < 2) and pins BAM to the commit microduck_rl trains with.

Because the fix runs at import, keep OmniSafe's `vector_env_nums: 1` (its default). Subprocess
vector envs would import `safety_gymnasium` before this package.

## Layout

```
microduck_safety_gym/
  __init__.py      registers the agent and SafetyMicroduck* envs
  agent.py         Microduck(BaseAgent): action scaling, slew limit, fall check, reset/settle
  builder.py       Builder whose physics loop runs the policy tick and BAM updates
  controller.py    walking policy (ONNX) + BAM actuators
  controllers.py   B0 (LidarGoalPolicy), M2 (LinearPolicy), M3 (CBFSafetyFilter + 2-D QP)
  eval_metrics.py  episode rollout and Section 5 metrics (cost, falls, stalls, incursion, tracking error)
  mismatch.py      mismatch knobs and levels (Moderate, Severe, single-knob ablations, BatteryMix)
  model.py         builds the Safety Gymnasium agent XML from Pollen's MJCF
  omnisafe_env.py  lets OmniSafe accept the Microduck env ids
  paths.py         asset locations and fetching
  _compat.py       Python 3.12 / MuJoCo 3 fixes for safety-gymnasium 1.0.0
scripts/           see Scripts above
tests/             env, controller and tracking-error metric tests
```
