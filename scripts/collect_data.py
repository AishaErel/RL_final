from pathlib import Path
import sys
import importlib.util

import numpy as np


project_root = Path(__file__).resolve().parents[1]
environment_file = Path(__file__).resolve().parent / "lane_change_env.py"

if not environment_file.exists():
    raise FileNotFoundError(f"Could not find {environment_file}")

sys.path.insert(0, str(environment_file.parent))

spec = importlib.util.spec_from_file_location(
    "lane_change_env",
    environment_file,
)

if spec is None or spec.loader is None:
    raise ImportError(f"Could not load {environment_file}")

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
LaneChangeEnv = module.LaneChangeEnv


def flatten_observation(observation):
    return np.concatenate(
        [
            np.asarray(observation["local"], dtype=np.float32),
            np.asarray(observation["message"], dtype=np.float32),
            np.asarray(
                [observation["message_received"]],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)


def main():
    densities = ["low", "medium", "high"]
    episodes_per_density = 30
    max_steps = 15

    observations = []
    actions = []
    next_observations = []
    rewards = []
    terminated_values = []
    density_values = []

    density_to_id = {
        "low": 0,
        "medium": 1,
        "high": 2,
    }

    for density in densities:
        print(f"Collecting data for density: {density}")

        env = LaneChangeEnv(
            traffic_density=density,
            communication_cost=0.05,
            render_mode="rgb_array",
        )

        for episode in range(episodes_per_density):
            seed = density_to_id[density] * 1000 + episode
            rng = np.random.default_rng(seed)
            observation, info = env.reset(seed=seed)

            for step in range(max_steps):
                valid_requests = [0]
                local_observation = observation["local"]

                if local_observation[2] < 100.0:
                    valid_requests.append(1)

                if local_observation[3] < 100.0:
                    valid_requests.append(2)

                request_action = int(rng.choice(valid_requests))

                decision_observation = env.preview_observation(
                    request_action
                )

                drive_action = int(rng.integers(0, 4))

                next_observation, reward, terminated, truncated, info = (
                    env.step(
                        {
                            "drive": drive_action,
                            "request": request_action,
