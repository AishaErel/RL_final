"""Driving planner for the hierarchical communication architecture.

The request policy chooses communication first. This module then chooses only
the driving action after the requested message has been added to the
observation.
"""

import numpy as np
import torch


def flatten_observation(observation):
    """Convert the environment's dictionary observation to a 12-value vector."""
    return np.concatenate(
        [
            observation["local"],
            observation["message"],
            np.asarray(
                [observation["message_received"]],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)


def predict_next_state(
    model,
    observation,
    drive_action,
    request_action,
    input_mean,
    input_std,
    target_mean,
    target_std,
):
    """Predict the next observation, reward, and termination flag.

    The world-model input is the current observation plus the pair
    [drive_action, request_action]. The request has already been previewed by
    the environment before the planner is called.
    """
    observation = np.asarray(observation, dtype=np.float32).reshape(-1)
    action = np.asarray(
        [drive_action, request_action],
        dtype=np.float32,
    )

    model_input = np.concatenate([observation, action])
    normalized_input = (model_input - input_mean) / input_std

    model_device = next(model.parameters()).device
    input_tensor = torch.tensor(
        normalized_input,
        dtype=torch.float32,
        device=model_device,
    ).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        normalized_prediction = (
            model(input_tensor).squeeze(0).cpu().numpy()
        )

    prediction = normalized_prediction * target_std + target_mean

    # The current model target is:
    # 12 next-observation values, reward, and termination probability.
    next_observation = prediction[:-2]
    reward = float(prediction[-2])
    terminated = bool(prediction[-1] >= 0.5)

    return next_observation, reward, terminated


def random_shooting_mpc(
    observation,
    model,
    input_mean,
    input_std,
    target_mean,
    target_std,
    request_action,
    driving_actions=(0, 1, 2, 3),
    horizon=5,
    num_sequences=100,
    discount=0.99,
    seed=42,
):
    """Choose a driving action after communication has been previewed.

    The request policy owns the current request. Therefore, the first imagined
    action uses request_action. Future imagined steps use no request until a
    future request policy is called in the real environment.
    """
    rng = np.random.default_rng(seed)
    driving_actions = np.asarray(driving_actions, dtype=np.int64)

    best_return = -np.inf
    best_sequence = None

    for _ in range(num_sequences):
        candidate_sequence = rng.choice(
            driving_actions,
            size=horizon,
        )
        simulated_observation = np.asarray(
            observation,
            dtype=np.float32,
        ).copy()
        predicted_return = 0.0

        for step, candidate_drive_action in enumerate(
            candidate_sequence
        ):
            imagined_request = (
                request_action if step == 0 else 0
            )

            (
                simulated_observation,
                predicted_reward,
                predicted_terminated,
            ) = predict_next_state(
                model,
                simulated_observation,
                int(candidate_drive_action),
                imagined_request,
                input_mean,
                input_std,
                target_mean,
                target_std,
            )

            predicted_return += (
                discount ** step
            ) * predicted_reward

            if predicted_terminated:
                break

        if predicted_return > best_return:
            best_return = predicted_return
            best_sequence = candidate_sequence.copy()

    return int(best_sequence[0]), best_return, best_sequence
