
"""Train the high-level communication request policy.

DQN selects the communication request.
The existing MPC planner selects the driving action.
LaneChangeEnv executes both decisions and calculates the reward.
"""

from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv

from lane_change_env import LaneChangeEnv
from planner import (
    flatten_observation,
    random_shooting_mpc,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

TRAFFIC_DENSITIES = ("low", "medium", "high")

TOTAL_TIMESTEPS = 50_000
LEARNING_RATE = 1e-4
BUFFER_SIZE = 50_000
LEARNING_STARTS = 1_000
BATCH_SIZE = 64
GAMMA = 0.99

EXPLORATION_FRACTION = 0.30
EXPLORATION_FINAL_EPS = 0.05

SEED = 42

CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
MODEL_NAME = "request_policy"


# --------------------------------------------------
# Driving planner adapter
# --------------------------------------------------

class MPCDrivingPlanner:
    """Adapter for the existing random-shooting MPC planner."""

    def __init__(
        self,
        model,
        input_mean,
        input_std,
        target_mean,
        target_std,
        seed=42,
    ):
        self.model = model
        self.input_mean = input_mean
        self.input_std = input_std
        self.target_mean = target_mean
        self.target_std = target_std

        self.seed = seed
        self.step_count = 0

    def select_drive_action(
        self,
        observation,
        request_action,
    ):
        """Choose a driving action after message preview."""

        drive_action, predicted_return, sequence = (
            random_shooting_mpc(
                observation=observation,
                model=self.model,
                input_mean=self.input_mean,
                input_std=self.input_std,
                target_mean=self.target_mean,
                target_std=self.target_std,
                request_action=request_action,
                seed=self.seed + self.step_count,
            )
        )

        self.step_count += 1

        return drive_action


# --------------------------------------------------
# Request-policy training environment
# --------------------------------------------------

class RequestTrainingEnv(gym.Env):
    """Expose communication requests as the RL action space."""

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        traffic_density,
        planner,
        communication_cost=0.05,
        render_mode="rgb_array",
    ):
        super().__init__()

        self.env = LaneChangeEnv(
            traffic_density=traffic_density,
            communication_cost=communication_cost,
            render_mode=render_mode,
        )

        self.planner = planner

        # The request policy chooses only communication.
        self.action_space = spaces.Discrete(3)

        # Reuse the original dictionary observation.
        self.observation_space = self.env.observation_space

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        observation, info = self.env.reset(
            seed=seed,
            options=options,
        )

        return observation, info

    def step(self, request_action):
        request_action = int(request_action)

        if request_action not in (0, 1, 2):
            raise ValueError("Invalid request action")

        # Stage 1: preview the requested communication.
        preview = self.env.preview_observation(
            request_action
        )

        # Stage 2: planner chooses the driving action.
        planner_observation = flatten_observation(
            preview
        )

        drive_action = self.planner.select_drive_action(
            planner_observation,
            request_action,
        )

        # Stage 3: execute both decisions exactly once.
        observation, reward, terminated, truncated, info = (
            self.env.step(
                {
                    "drive": drive_action,
                    "request": request_action,
                }
            )
        )

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


# --------------------------------------------------
# DQN training
# --------------------------------------------------

def train_request_policy(
    planner_factory,
    total_timesteps=TOTAL_TIMESTEPS,
    densities=TRAFFIC_DENSITIES,
    seed=SEED,
    save_path=None,
):
    """Train DQN using the existing driving planner.

    planner_factory(seed) must return an initialized MPCDrivingPlanner.
    """

    if save_path is None:
        save_path = CHECKPOINT_DIR / MODEL_NAME

    save_path = Path(save_path)
    save_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Create one environment for each traffic density.
    def make_env(density, env_seed):
        def initialize():
            planner = planner_factory(env_seed)

            return RequestTrainingEnv(
                traffic_density=density,
                planner=planner,
                communication_cost=0.05,
            )

        return initialize

    env = DummyVecEnv(
        [
            make_env(density, seed + index)
            for index, density in enumerate(densities)
        ]
    )

    try:
        model = DQN(
            policy="MultiInputPolicy",
            env=env,
            learning_rate=LEARNING_RATE,
            buffer_size=BUFFER_SIZE,
            learning_starts=LEARNING_STARTS,
            batch_size=BATCH_SIZE,
            gamma=GAMMA,
            exploration_fraction=EXPLORATION_FRACTION,
            exploration_final_eps=EXPLORATION_FINAL_EPS,
            train_freq=4,
            gradient_steps=1,
            seed=seed,
            verbose=1,
            tensorboard_log="./logs/request_policy/",
        )

        print("Starting request-policy training...")

        model.learn(
            total_timesteps=total_timesteps,
            progress_bar=True,
        )

        model.save(str(save_path))

        print("Training complete.")
        print(f"Model saved to: {save_path}")

        return model

    finally:
        env.close()
