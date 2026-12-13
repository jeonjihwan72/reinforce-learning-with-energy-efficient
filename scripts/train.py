"""Training logic for PPO on the MuJoCo finger robot."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from finger_robot_env import FingerRobotEnv, make_env


EVALUATION_STEPS = 150
SUCCESS_FORCE_N = 2.0
SUCCESS_HOLD_STEPS = 10
# Nominal cube position and four 1 mm offsets, shared by every policy.
EVALUATION_CUBE_OFFSETS_M = (
    (0.0, 0.0),
    (0.001, 0.0),
    (-0.001, 0.0),
    (0.0, 0.001),
    (0.0, -0.001),
)
HISTORY_FIELDS = (
    "training_steps", "energy_weight", "train_seed", "eval_episode", "success", "mechanical_work_j",
)


class BestModelSaveCallback(BaseCallback):
    """Save the best-performing policy seen so far."""

    def __init__(self, log_dir: Path, verbose: int = 1) -> None:
        super().__init__(verbose)
        self.log_dir = Path(log_dir)
        self.best_model_path = self.log_dir / "finger_robot_ppo_best.zip"
        self.best_mean_reward = float("-inf")

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            episode = info.get("episode")
            if episode is None:
                continue

            episode_reward = float(episode.get("r", float("-inf")))
            if episode_reward > self.best_mean_reward:
                self.best_mean_reward = episode_reward
                self.model.save(self.best_model_path)
                if self.verbose > 0:
                    print(
                        f"[BestModelSaveCallback] Saved best model with mean reward={episode_reward:.4f} "
                        f"at {self.best_model_path}"
                    )
        return True


class EvaluationHistoryCallback(BaseCallback):
    """Evaluate frozen policies in a separate environment and log each episode."""

    def __init__(
        self,
        env: FingerRobotEnv,
        history_path: Path,
        interval: int,
        energy_weight: float,
        train_seed: int,
    ) -> None:
        super().__init__()
        self.eval_env = env
        self.history_path = history_path
        self.interval = interval
        self.energy_weight = energy_weight
        self.train_seed = train_seed
        self.next_eval_step = 0
        self.last_eval_step = -1

        cube_geom_id = env.model.geom("target_cube_body").id
        cube_body_id = env.model.geom_bodyid[cube_geom_id]
        self.cube_xy = env.model.body_pos[cube_body_id, :2]
        self.nominal_cube_xy = self.cube_xy.copy()

    def _on_training_start(self) -> None:
        with self.history_path.open("w", encoding="utf-8", newline="") as history:
            csv.writer(history).writerow(HISTORY_FIELDS)

    def _on_rollout_start(self) -> None:
        # The previous rollout's PPO update is complete at this point.
        if self.num_timesteps >= self.next_eval_step:
            self._record_evaluation()
            self.next_eval_step = (self.num_timesteps // self.interval + 1) * self.interval

    def _on_step(self) -> bool:
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps != self.last_eval_step:
            self._record_evaluation()

    def _record_evaluation(self) -> None:
        rows = []
        for episode, offset in enumerate(EVALUATION_CUBE_OFFSETS_M, start=1):
            self.cube_xy[:] = self.nominal_cube_xy + offset
            observation, _ = self.eval_env.reset(seed=episode)
            consecutive_hold_steps = 0
            success = False
            mechanical_work_j = 0.0

            for _ in range(EVALUATION_STEPS):
                action, _ = self.model.predict(observation, deterministic=True)
                observation, _, _, _, info = self.eval_env.step(action)
                mechanical_work_j += info["estimated_energy_j"]
                if info["reward_breakdown"]["min_finger_force_n"] >= SUCCESS_FORCE_N:
                    consecutive_hold_steps += 1
                else:
                    consecutive_hold_steps = 0
                success = success or consecutive_hold_steps >= SUCCESS_HOLD_STEPS

            rows.append((
                self.num_timesteps, self.energy_weight, self.train_seed, episode, int(success), mechanical_work_j,
            ))

        with self.history_path.open("a", encoding="utf-8", newline="") as history:
            csv.writer(history).writerows(rows)
        self.last_eval_step = self.num_timesteps


def train(args: argparse.Namespace) -> None:
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    render_mode = "human" if args.render_training else None
    training_env = make_env(args.model, render_mode=render_mode)
    training_env.reward_cfg.weights.w_energy = args.energy_weight
    with Monitor(training_env, filename=str(log_dir / "monitor")) as env, make_env(
        args.model, max_steps=EVALUATION_STEPS, terminate_on_miss=False,
    ) as eval_env:
        if args.check_env:
            check_env(training_env, warn=True)
        model = PPO(
            policy="MlpPolicy",
            env=env,
            verbose=1,
            device=args.device,
            seed=args.seed,
        )
        callbacks = [
            BestModelSaveCallback(log_dir=log_dir, verbose=1),
            EvaluationHistoryCallback(
                eval_env, log_dir / "evaluation_history.csv", args.eval_interval, args.energy_weight, args.seed,
            ),
        ]
        model.learn(total_timesteps=args.timesteps, callback=callbacks)
        model.save(log_dir / "finger_robot_ppo_final")
