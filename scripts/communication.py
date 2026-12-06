from dataclasses import dataclass

import numpy as np


REQUEST_NONE = 0
REQUEST_FRONT = 1
REQUEST_REAR = 2

MESSAGE_SIZE = 5


@dataclass
class CommunicationResult:
    request_action: int
    message: np.ndarray
    received: bool
    cost: float


def get_message(environment, request_action) -> CommunicationResult:
    """
    Preview the message associated with a communication request.

    Returns:
        CommunicationResult containing the request, message,
        whether a message was received, and its communication cost.
    """

    request_action = int(request_action)

    if request_action not in (
        REQUEST_NONE,
        REQUEST_FRONT,
        REQUEST_REAR,
    ):
        raise ValueError("Invalid request action")

    message, received = environment.preview_message(request_action)

    cost = (
        float(environment.communication_cost)
        if request_action != REQUEST_NONE
        else 0.0
    )

    return CommunicationResult(
        request_action=request_action,
        message=np.asarray(message, dtype=np.float32),
        received=bool(received),
        cost=cost,
    )