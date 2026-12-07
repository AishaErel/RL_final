"""Evaluate request policies under identical lane-change conditions.

This module evaluates fixed communication baselines and a trained RL request
policy while using the same MPC driving planner, seeds, traffic densities, and
episode settings.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def make_planner(
    seed,
    MPCDrivingPlanner,
    model,
    input_mean,
    input_std,
    target_mean,
    target_std,
    horizon=5,
    num_sequences=100,
):
    return MPCDrivingPlanner(
        model,
        input_mean,
        input_std,
        target_mean,
        target_std,
        horizon=horizon,
        num_sequences=num_sequences,
        seed=seed,
    )


def evaluate_strategy(
    strategy_name,
    request_selector,
    make_env,
    density="low",
    episodes=30,
    seed_start=1000,
):
    """Evaluate one request strategy and return summary metrics."""
    rewards = []
    successes = []
    collisions = []
    steps_list = []
    request_attempts = []
    messages_received = []
    invalid_requests = []
    communication_costs = []

    for episode in range(episodes):
        seed = seed_start + episode
        env = make_env(seed, density)
        observation, info = env.reset(seed=seed)

        total_reward = 0.0
        total_steps = 0
        total_requests = 0
        total_messages = 0
        total_invalid = 0
        total_cost = 0.0
        success = False
        collision = False

        while True:
            request_action = int(request_selector(observation))

            (
                next_observation,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(request_action)

            executed_action = int(
                info.get("executed_request_action", request_action)
            )

            total_reward += float(reward)
            total_steps += 1
            total_requests += int(executed_action != 0)
            total_messages += int(next_observation[-1] != 0)
            total_invalid += int(
                not info.get("request_was_valid", True)
            )
            total_cost += float(
                info.get("communication_cost", 0.0)
            )

            success = bool(info.get("success", False))
            collision = bool(info.get("collision", False))
            observation = next_observation

            if terminated or truncated:
                break

        env.close()

        rewards.append(total_reward)
        successes.append(success)
        collisions.append(collision)
        steps_list.append(total_steps)
        request_attempts.append(total_requests)
        messages_received.append(total_messages)
        invalid_requests.append(total_invalid)
        communication_costs.append(total_cost)

    return {
        "strategy": strategy_name,
        "density": density,
        "episodes": int(episodes),
        "average_reward": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "success_rate": float(np.mean(successes)),
        "collision_rate": float(np.mean(collisions)),
        "average_steps": float(np.mean(steps_list)),
        "average_requests": float(np.mean(request_attempts)),
        "average_messages": float(np.mean(messages_received)),
        "average_invalid_requests": float(np.mean(invalid_requests)),
        "average_communication_cost": float(
            np.mean(communication_costs)
        ),
    }


def run_evaluation(
    rl_model,
    make_env,
    episodes=30,
    densities=("low", "medium", "high"),
    seed_start=1000,
    output_path=None,
):
    """Evaluate all required baselines and the trained RL policy."""
    random_generator = np.random.default_rng(42)

    def valid_requests(observation):
        local = np.asarray(observation, dtype=np.float32)[:6]
        choices = [0]
        if local[2] < 100.0:
            choices.append(1)
        if local[3] < 100.0:
            choices.append(2)
        return choices

    strategies = {
        "no_communication": lambda observation: 0,
        "ask_front": lambda observation: 1,
        "ask_rear": lambda observation: 2,
        "full_communication": lambda observation: (
            1 if 1 in valid_requests(observation)
            else 2 if 2 in valid_requests(observation)
            else 0
        ),
        "random_request": lambda observation: int(
            random_generator.choice(valid_requests(observation))
        ),
        "rl_request_policy": lambda observation: int(
            np.asarray(
                rl_model.predict(
                    observation,
                    deterministic=True,
                )[0]
            ).item()
        ),
    }

    all_results = []

    for density in densities:
        for name, selector in strategies.items():
            print(f"Evaluating {name} under {density} traffic...")

            result = evaluate_strategy(
                strategy_name=name,
                request_selector=selector,
                make_env=make_env,
                density=density,
                episodes=episodes,
                seed_start=seed_start,
            )
            all_results.append(result)

    results_df = pd.DataFrame(all_results)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(output_path, index=False)
        print(f"Saved evaluation results to: {output_path}")

    return results_df
