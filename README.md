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

## Evaluate

After training:

```powershell
python scripts/evaluate.py --model-kind final
```

Use `--model-kind best` to load the best checkpoint instead.
