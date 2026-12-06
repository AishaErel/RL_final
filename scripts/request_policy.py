"""Request-policy interfaces for Member 2.

The request policy makes only the high-level communication decision. It does
not choose the driving action.
"""

import numpy as np


REQUEST_NONE = 0
REQUEST_FRONT = 1
REQUEST_REAR = 2
NO_VEHICLE_GAP = 100.0


def flatten_observation(observation):
    """Convert a dict observation into the vector used by the RL policy."""
    if isinstance(observation, dict):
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

    vector = np.asarray(observation, dtype=np.float32).reshape(-1)
    if vector.size != 12:
        raise ValueError(
            "Expected a dict observation or a 12-value flattened observation."
        )
    return vector


def _local_values(observation):
    if isinstance(observation, dict):
        local = np.asarray(observation["local"], dtype=np.float32).reshape(-1)
    else:
        local = flatten_observation(observation)[:6]
    if local.size < 4:
        raise ValueError("Observation does not contain front and rear gaps.")
    return local


def valid_requests(observation, no_vehicle_gap=NO_VEHICLE_GAP):
    """Return requests that are meaningful in the current observation.

    A gap of 100.0 is the environment's default value when no nearby vehicle
    is detected in that direction.
    """
    local = _local_values(observation)
    front_gap = local[2]
    rear_gap = local[3]

    requests = [REQUEST_NONE]

    if front_gap < no_vehicle_gap:
        requests.append(REQUEST_FRONT)

    if rear_gap < no_vehicle_gap:
        requests.append(REQUEST_REAR)

    return requests


class RequestPolicy:
    """Base interface that Member 2's RL policy will implement."""

    def select_request(self, observation):
        """Return 0, 1, or 2 for the current observation."""
        raise NotImplementedError


class NoCommunicationPolicy(RequestPolicy):
    """Baseline that never communicates."""

    def select_request(self, observation):
        return REQUEST_NONE


class RandomRequestPolicy(RequestPolicy):
    """Baseline that randomly selects a valid request."""

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def select_request(self, observation):
        choices = valid_requests(observation)
        return int(self.rng.choice(choices))


class FullCommunicationPolicy(RequestPolicy):
    """Communicate whenever a neighbor is available.

    The environment permits one request per step, so this baseline asks the
    front vehicle when possible and otherwise asks the rear vehicle.  It is a
    true always-communicate baseline without previewing or charging two
    messages in one environment step.
    """

    def select_request(self, observation):
        choices = valid_requests(observation)
        if REQUEST_FRONT in choices:
            return REQUEST_FRONT
        if REQUEST_REAR in choices:
            return REQUEST_REAR
        return REQUEST_NONE


class RLRequestPolicy(RequestPolicy):
    """Request policy backed by a trained discrete RL model."""

    def __init__(self, model=None, flatten_input=True):
        self.model = model
        self.flatten_input = flatten_input

    def select_request(self, observation):
        if self.model is None:
            raise RuntimeError(
                "RLRequestPolicy requires a trained model."
            )

        model_observation = (
            flatten_observation(observation)
            if self.flatten_input
            else observation
        )
        prediction = self.model.predict(
            model_observation,
            deterministic=True,
        )

        # Stable-Baselines3 returns (action, state).
        if isinstance(prediction, tuple):
            prediction = prediction[0]

        prediction = np.asarray(prediction)

        if prediction.size != 1:
            raise ValueError(
                "Expected exactly one request action."
            )

        action = int(prediction.item())

        if action not in (
            REQUEST_NONE,
            REQUEST_FRONT,
            REQUEST_REAR,
        ):
            raise ValueError(
                f"Model returned invalid request action: {action}"
            )

        # Do not request information from a nonexistent neighbor.
        if action not in valid_requests(observation):
            return REQUEST_NONE

        return action
