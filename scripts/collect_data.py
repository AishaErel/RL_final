from pathlib import Path
import sys
import importlib.util

import numpy as np


# The project root is one level above the scripts folder.
project_root = Path(__file__).resolve().parents[1]

# lane_change_env.py is stored beside this script.
environment_file = Path(__file__).resolve().parent / "lane_change_env.py"

if not environment_file.exists():
    raise FileNotFoundError(
        f"Could not find environment file: {environment_file}"
    )

# Allow lane_change_env.py to import neighbors.py from the same folder.
sys.path.insert(0, str(environment_file.parent))

# Load LaneChangeEnv from the project source file.
spec = importlib.util.spec_from_file_location(
    "lane_change_env",
    environment_file,
)

if spec is None or spec.loader is None:
    raise ImportError(
        f"Could not load environment module from {environment_file}"
    )

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
LaneChangeEnv = module.LaneChangeEnv


def flatten_observation(observation):
    """Convert the dictionary observation into a 12-value vector."""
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

        try:
            for episode in range(episodes_per_density):
                seed = density_to_id[density] * 1000 + episode
                rng = np.random.default_rng(seed)

                observation, info = env.reset(seed=seed)

                for step in range(max_steps):
                    # Stage 1: choose only a request that can be answered.
                    valid_requests = [0]
                    local_observation = observation["local"]

                    if local_observation[2] < 100.0:
                        valid_requests.append(1)  # front vehicle

                    if local_observation[3] < 100.0:
                        valid_requests.append(2)  # rear vehicle
