"""Request-policy interfaces for Member 2.

The request policy makes only the high-level communication decision. It does
not choose the driving action.
"""

import numpy as np


REQUEST_NONE = 0
REQUEST_FRONT = 1
REQUEST_REAR = 2


def valid_requests(observation, no_vehicle_gap=100.0):
    """Return requests that are meaningful in the current observation.

    A gap of 100.0 is the environment's default value when no nearby vehicle
    is detected in that direction.
    """
    local = np.asarray(observation["local"])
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


class RLRequestPolicy(RequestPolicy):
    """Request policy backed by a trained discrete RL model."""

    def __init__(self, model=None):
        self.model = model

    def select_request(self, observation):
        if self.model is None:
            raise RuntimeError(
                "RLRequestPolicy requires a trained model."
            )

        prediction = self.model.predict(
            observation,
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
