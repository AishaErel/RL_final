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
