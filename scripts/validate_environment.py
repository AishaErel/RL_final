from pathlib import Path
import sys
import importlib.util
import csv
from datetime import datetime


# Locate the project root
project_root = Path(__file__).resolve().parents[1]

# Always use the project environment, not an accidental duplicate copy.
# The environment file is in the same folder as this script.
environment_file = Path(__file__).resolve().parent / "lane_change_env.py"

if not environment_file.exists():
    raise FileNotFoundError(
        f"Could not find {environment_file}"
    )
sys.path.insert(0, str(environment_file.parent))

# Import LaneChangeEnv directly
spec = importlib.util.spec_from_file_location(
    "lane_change_env",
    environment_file,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

LaneChangeEnv = module.LaneChangeEnv


DENSITIES = ["low", "medium", "high"]
COMMUNICATION_CONDITIONS = {
    "no_communication": 0,
    "ask_front": 1,
    "ask_rear": 2,
}

SEEDS = [0, 1, 2]
EPISODES_PER_SEED = 10
MAX_STEPS = 15


def run_episode(traffic_density, request_action, seed):
    env = LaneChangeEnv(
        traffic_density=traffic_density,
        communication_cost=0.05,
        render_mode="rgb_array",
    )

    observation, info = env.reset(seed=seed)

    total_reward = 0.0
    steps = 0
    success = False
    collision = False

    for step in range(MAX_STEPS):
        # Stage 1: select and preview the communication request.
        preview_message, preview_received = (
            env.preview_message(request_action)
        )

        # Stage 2: choose the driving action after the request stage.
        # Maintain speed for two steps, then attempt a lane change.
        if step < 2:
            drive_action = 0
        else:
            drive_action = 3

        action = {
            "drive": drive_action,
            "request": request_action,
        }

        observation, reward, terminated, truncated, info = env.step(
            action
        )

        total_reward += reward
        steps += 1

        success = bool(info["success"])
        collision = bool(info["collision"])

        if terminated or truncated:
            break

    env.close()

    return {
        "success": success,
        "collision": collision,
        "reward": total_reward,
        "steps": steps,
    }

