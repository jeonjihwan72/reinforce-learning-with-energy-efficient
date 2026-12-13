# Reinforcement Learning with Energy Efficiency

MuJoCo single-environment PPO setup for the four-finger gripper. The initial
environment and task are based on the reference project `left-rl-with-mujoco`.
All runnable code and model assets are kept in this repository.

## Environment

- MuJoCo model: `my-robot/scene.xml`
- Task: close and hold the fixed target cube with the four-finger gripper
- Observation: four tendon positions and four tendon velocities
- Action: normalized target positions for the four position actuators
- Control period: 30 ms (15 MuJoCo simulation steps at the model's 2 ms timestep)
- Episode limit: 150 control steps (4.5 seconds of simulated time)
- Algorithm: PPO with an MLP policy

The reward includes grip force, contact, stable hold, slip, action smoothness,
switching, and a provisional energy penalty. The energy quantity is estimated
per physics substep as the sum of absolute actuator force times actuator
velocity, integrated over time. This is a mechanical-work proxy from MuJoCo,
not electrical energy consumed by the real motors. The initial energy weight
and normalization scale are provisional and should be varied in the experiment.

## Setup

Use Python 3.10 or newer, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Train

From this repository root:

```powershell
python scripts/main.py --timesteps 100000 --seed 42
```

To show the simulation during training, add `--render-training`. Models and
training logs are written under `runs/ppo/`.

### Evaluation history and paper figure

Use a separate log directory for each energy weight and training seed. Each run
writes `evaluation_history.csv` in its log directory.

```powershell
python scripts/main.py --energy-weight 0 --seed 42 --log-dir runs/w0_s42
python scripts/main.py --energy-weight 0.1 --seed 42 --log-dir runs/w01_s42
python scripts/plot_history.py runs/w0_s42/evaluation_history.csv runs/w01_s42/evaluation_history.csv --output runs/energy_comparison.pdf
```

Add `--show` to open the graph. Pass more CSV paths to include more weights or
training seeds. A fresh training run rewrites the history in its log directory.

Evaluation runs before learning, at the first PPO rollout boundary after each
scheduled interval (default `--eval-interval 10000`), and after the final
update. The CSV records the actual number of training steps. Each evaluation
uses the same five cube positions (nominal and ±1 mm along each horizontal
axis) and 150 control steps per episode. Success requires at least 2 N of
normal contact force per finger for 10 consecutive control steps. Mechanical
work is accumulated over the full episode, including unsuccessful episodes.

## Evaluate

After training:

```powershell
python scripts/evaluate.py --model-kind final
```

Use `--model-kind best` to load the best checkpoint instead.
