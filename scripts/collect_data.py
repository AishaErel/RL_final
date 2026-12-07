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

                    request_action = int(
                        rng.choice(valid_requests)
                    )

                    # Preview the message before choosing the driving action.
                    # This does not advance the environment or charge cost.
                    decision_observation = env.preview_observation(
                        request_action
                    )

                    # Stage 2: choose a driving action.
                    drive_action = int(
                        rng.integers(0, 4)
                    )

                    action = {
                        "drive": drive_action,
                        "request": request_action,
                    }

                    (
                        next_observation,
                        reward,
                        terminated,
                        truncated,
                        info,
                    ) = env.step(action)

                    # The model input must include the previewed message.
                    observations.append(
                        flatten_observation(decision_observation)
                    )

                    actions.append(
                        [drive_action, request_action]
                    )

                    next_observations.append(
                        flatten_observation(next_observation)
                    )

                    rewards.append(float(reward))
                    terminated_values.append(
                        float(terminated or truncated)
                    )
                    density_values.append(
                        density_to_id[density]
                    )

                    observation = next_observation

                    if terminated or truncated:
                        break
        finally:
            env.close()

    data_directory = project_root / "data"
    data_directory.mkdir(exist_ok=True)

    output_file = data_directory / "transitions.npz"

    np.savez_compressed(
        output_file,
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        next_observations=np.asarray(
            next_observations,
            dtype=np.float32,
        ),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminated=np.asarray(
            terminated_values,
            dtype=np.float32,
        ),
        densities=np.asarray(
            density_values,
            dtype=np.int64,
        ),
    )

    print("Data collection complete.")
    print(f"Saved {len(observations)} transitions.")
    print(f"Saved file: {output_file}")


if __name__ == "__main__":
    main()
