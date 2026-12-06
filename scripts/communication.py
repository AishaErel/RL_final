from dataclasses import dataclass
from typing import Any

import numpy as np


REQUEST_NONE = 0
REQUEST_FRONT = 1
REQUEST_REAR = 2

MESSAGE_SIZE = 5
DEFAULT_COMMUNICATION_COST = 0.05


@dataclass
class CommunicationResult:
    request_action: int
    message: np.ndarray
    received: bool
    cost: float


def validate_request_action(request_action: int) -> int:
    """Normalize and validate a request action.

    The environment has a single request slot per decision step.  Keeping the
    validation here gives the training code, baselines, and evaluator one
    shared definition of the request protocol.
    """
    request_action = int(request_action)
    if request_action not in (
        REQUEST_NONE,
        REQUEST_FRONT,
        REQUEST_REAR,
    ):
        raise ValueError(
            "request_action must be 0 (none), 1 (front), or 2 (rear)"
        )
    return request_action


def request_cost(request_action: int, communication_cost: float) -> float:
    """Return the cost that ``env.step`` will charge for this request.

    This is an accounting helper only.  It does not mutate the environment;
    the actual cost is applied exactly once by ``LaneChangeEnv.step``.
    """
    request_action = validate_request_action(request_action)
    if request_action == REQUEST_NONE:
        return 0.0
    return float(communication_cost)


def get_message(environment, request_action) -> CommunicationResult:
    """
    Preview the message associated with a communication request.

    Returns:
        CommunicationResult containing the request, message,
        whether a message was received, and its communication cost.
    """

    request_action = validate_request_action(request_action)

    message, received = environment.preview_message(request_action)
    message = np.asarray(message, dtype=np.float32).reshape(-1)
    if message.shape != (MESSAGE_SIZE,):
        raise ValueError(
            f"Expected a {MESSAGE_SIZE}-value message, got {message.shape}"
        )

    cost = request_cost(
        request_action,
        float(environment.communication_cost),
    )

    return CommunicationResult(
        request_action=request_action,
        message=message,
        received=bool(received),
        cost=cost,
    )


def preview_observation(environment: Any, request_action: int) -> dict:
    """Build the observation visible to the driving planner after a preview."""
    result = get_message(environment, request_action)
    return {
        "local": np.asarray(
            environment._get_local_observation(),
            dtype=np.float32,
        ),
        "message": result.message,
        "message_received": int(result.received),
    }
