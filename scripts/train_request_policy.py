"""Train the high-level communication/request policy.

The request policy is trained as a one-action Gymnasium environment wrapped
around ``LaneChangeEnv``.  On every step the wrapper performs the intended
two-stage controller flow:

    request action -> preview message -> driving planner -> env.step()

The reward returned to PPO/DQN is the environment reward unchanged.  In
particular, the communication cost is not subtracted here a second time.

The default heuristic driving planner makes this script runnable before the
world-model checkpoint is available.  Once the world model is available, use
``--planner mpc`` and provide a checkpoint plus normalization statistics.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from communication import preview_observation
from lane_change_env import LaneChangeEnv
from planner import random_shooting_mpc
from request_policy import (
    REQUEST_NONE,
    flatten_observation,
    valid_requests,
)


class HeuristicDrivingPlanner:
    """Small deterministic planner used when no world model is available.

    This is a smoke-test planner, not the final driving controller.  It gives
    the request policy a meaningful closed-loop signal while the model-based
    planner/checkpoint is still being prepared.
    """

    def __init__(self, minimum_gap=10.0):
        self.minimum_gap = float(minimum_gap)

    def select_drive_action(self, observation, request_action):
        local = np.asarray(observation["local"], dtype=np.float32)
        message = np.asarray(observation["message"], dtype=np.float32)
        received = bool(observation["message_received"])

        # Once the target lane is reached, maintain speed until termination.
        if local[1] >= 1.0:
            return 0

        # A requested neighbor prediction that trends downward is a useful
        # reason to brake before attempting the lane change.
        if received and message[4] < message[2] - 0.5:
            return 2

        if local[2] >= self.minimum_gap and local[3] >= self.minimum_gap:
            return 3

        # Wait for a safer gap.  Braking is preferable to accelerating when a
        # lane-change gap is currently unsafe.
        return 2


class MPCDrivingPlanner:
    """Adapter around the existing random-shooting MPC planner."""

    def __init__(
        self,
        model,
        input_mean,
        input_std,
        target_mean,
        target_std,
        horizon=5,
        num_sequences=100,
        discount=0.99,
        seed=42,
    ):
        self.model = model
        self.input_mean = np.asarray(input_mean, dtype=np.float32)
        self.input_std = np.maximum(
            np.asarray(input_std, dtype=np.float32),
            1e-6,
        )
        self.target_mean = np.asarray(target_mean, dtype=np.float32)
        self.target_std = np.asarray(target_std, dtype=np.float32)
        self.horizon = int(horizon)
        self.num_sequences = int(num_sequences)
        self.discount = float(discount)
        self.seed = int(seed)
        self.calls = 0

    def select_drive_action(self, observation, request_action):
        action, _, _ = random_shooting_mpc(
            observation=flatten_observation(observation),
            model=self.model,
            input_mean=self.input_mean,
            input_std=self.input_std,
            target_mean=self.target_mean,
            target_std=self.target_std,
            request_action=int(request_action),
            horizon=self.horizon,
            num_sequences=self.num_sequences,
            discount=self.discount,
            seed=self.seed + self.calls,
        )
        self.calls += 1
        return int(action)


class RequestPolicyEnv(gym.Env):
    """Expose only the request decision as a Gymnasium environment action."""

    def __init__(
        self,
        traffic_density,
        driving_planner,
        communication_cost=0.05,
        max_steps=15,
        seed=42,
    ):
        super().__init__()
        self.base_env = LaneChangeEnv(
            traffic_density=traffic_density,
            communication_cost=communication_cost,
            render_mode="rgb_array",
        )
        self.driving_planner = driving_planner
        self.max_steps = int(max_steps)
        self.seed = int(seed)
        self.step_count = 0
        self.current_observation = None

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(12,),
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = self.seed
        super().reset(seed=seed)
        observation, info = self.base_env.reset(seed=seed, options=options)
        self.current_observation = observation
        self.step_count = 0
        return flatten_observation(observation), info

    def step(self, action):
        if self.current_observation is None:
            raise RuntimeError("reset() must be called before step()")

        requested_action = int(np.asarray(action).reshape(-1)[0])
        if requested_action not in (0, 1, 2):
            raise ValueError("Request action must be 0, 1, or 2")

        # Invalid requests (for example, asking for a missing rear vehicle)
        # become no-request.  This keeps the policy from paying for a message
        # that cannot be received while preserving the fixed action space.
        allowed_requests = valid_requests(self.current_observation)
        request_action = (
            requested_action
            if requested_action in allowed_requests
            else REQUEST_NONE
        )

        # Preview is non-mutating and does not charge the communication cost.
        planner_observation = preview_observation(
            self.base_env,
            request_action,
        )
        drive_action = self.driving_planner.select_drive_action(
            planner_observation,
            request_action,
        )

        next_observation, reward, terminated, truncated, info = (
            self.base_env.step(
                {
                    "drive": int(drive_action),
                    "request": int(request_action),
                }
            )
        )

        self.step_count += 1
        if self.step_count >= self.max_steps and not terminated:
            truncated = True

        info = dict(info)
        info.update(
            {
                "policy_request_action": requested_action,
                "executed_request_action": request_action,
                "request_was_valid": requested_action == request_action,
                "planner_drive_action": int(drive_action),
            }
        )
        self.current_observation = next_observation

        # Do not modify reward here: LaneChangeEnv already includes the
        # communication cost exactly once.
        return (
            flatten_observation(next_observation),
            float(reward),
            bool(terminated),
            bool(truncated),
            info,
        )

    def close(self):
        self.base_env.close()


def _torch_load(path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        # Compatibility with older PyTorch versions.
        return torch.load(path, map_location="cpu")


def _normalization_from_mapping(mapping):
    required = ("input_mean", "input_std", "target_mean", "target_std")
    missing = [key for key in required if key not in mapping]
    if missing:
        raise ValueError(
            "World-model checkpoint is missing normalization keys: "
            + ", ".join(missing)
        )
    return tuple(np.asarray(mapping[key], dtype=np.float32) for key in required)


def load_mpc_artifacts(model_path, normalization_path=None):
    """Load a serialized ``torch.nn.Module`` and its normalization arrays."""
    import torch

    checkpoint = _torch_load(model_path)
    model = checkpoint if isinstance(checkpoint, torch.nn.Module) else None

    if model is None and isinstance(checkpoint, dict):
        for key in ("model", "world_model"):
            if isinstance(checkpoint.get(key), torch.nn.Module):
                model = checkpoint[key]
                break

    if model is None:
        raise ValueError(
            "The checkpoint must contain a serialized torch.nn.Module. "
            "A state_dict alone needs the original world-model class to be "
            "reconstructed before request-policy training."
        )

    if normalization_path is None and isinstance(checkpoint, dict):
        try:
            normalization = _normalization_from_mapping(checkpoint)
        except ValueError:
            normalization = None
    else:
        normalization = None

    if normalization is None and normalization_path is not None:
        if str(normalization_path).endswith(".npz"):
            with np.load(normalization_path) as arrays:
                normalization = _normalization_from_mapping(arrays)
        else:
            normalization = _normalization_from_mapping(
                _torch_load(normalization_path)
            )

    if normalization is None:
        raise ValueError(
            "Normalization statistics were not found. Provide a file with "
            "input_mean, input_std, target_mean, and target_std."
        )

    model.eval()
    return model, normalization


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train the high-level request/communication policy."
    )
    parser.add_argument(
        "--traffic-density",
        choices=("low", "medium", "high"),
        default="medium",
    )
    parser.add_argument("--communication-cost", type=float, default=0.05)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--timesteps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--planner",
        choices=("heuristic", "mpc"),
        default="heuristic",
        help="Use heuristic for a smoke test or MPC with a world model.",
    )
    parser.add_argument("--world-model", type=Path)
    parser.add_argument("--normalization", type=Path)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--num-sequences", type=int, default=100)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--algorithm",
        choices=("ppo", "dqn"),
        default="ppo",
    )
    return parser
