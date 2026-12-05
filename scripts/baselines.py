"""Communication baselines for the final comparison."""

import numpy as np

from request_policy import (
    NoCommunicationPolicy,
    RandomRequestPolicy,
)


def no_communication_policy():
    """Return the no-communication baseline policy."""
    return NoCommunicationPolicy()


def random_request_policy(seed=42):
    """Return the random-request baseline policy."""
    return RandomRequestPolicy(seed=seed)


def full_communication_messages(env):
    """Preview both messages for an oracle/full-information baseline.

    The current environment normally permits one request per step. This helper
    previews both messages without advancing the environment. The evaluator
    must define how the planner consumes both messages and charge the intended
    full-communication cost.
    """
    front_message, front_received = env.preview_message(1)
    rear_message, rear_received = env.preview_message(2)

    return {
        "front_message": front_message,
        "front_received": front_received,
        "rear_message": rear_message,
        "rear_received": rear_received,
    }
