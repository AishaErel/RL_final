from pathlib import Path
import sys
import importlib.util
import numpy as np


# The environment file is in the same folder as this script.
project_root = Path(__file__).resolve().parents[1]
environment_file = Path(__file__).resolve().parent / "lane_change_env.py"

if not environment_file.exists():
    raise FileNotFoundError(
        f"Could not find {environment_file}"
    )

sys.path.insert(0, str(environment_file.parent))
# Load LaneChangeEnv
spec = importlib.util.spec_from_file_location(
    "lane_change_env",
    environment_file,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

LaneChangeEnv = module.LaneChangeEnv


def flatten_observation(observation):
    return np.concatenate(
        [
            observation["local"],
            observation["message"],
            np.array(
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
                # Stage 1: choose a valid communication request.
                valid_requests = [0]
                
                local_observation = observation["local"]
                
                if local_observation[2] < 100.0:
                    valid_requests.append(1)  # front vehicle exists
                
                if local_observation[3] < 100.0:
                    valid_requests.append(2)  # rear vehicle exists
                
                request_action = int(
                    rng.choice(valid_requests)
                )
                
                # Preview the requested message before choosing the driving action.
                # This does not move the environment or charge communication cost.
                decision_observation = env.preview_observation(request_action)
                
                # Stage 2: choose the driving action.
                drive_action = int(
                    env.action_space["drive"].sample()
                )
                
