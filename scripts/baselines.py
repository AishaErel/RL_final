"""Communication baselines for the final comparison."""

import numpy as np

from request_policy import (
    FullCommunicationPolicy,
    NoCommunicationPolicy,
    RandomRequestPolicy,
)


def no_communication_policy():
    """Return the no-communication baseline policy."""
    return NoCommunicationPolicy()


def random_request_policy(seed=42):
    """Return the random-request baseline policy."""
    return RandomRequestPolicy(seed=seed)


def full_communication_policy():
    """Return the one-request-per-step full-communication baseline."""
    return FullCommunicationPolicy()


def full_communication_messages(env):
    """Preview both messages for an oracle/full-information baseline.

    This legacy helper is retained for inspection/debugging.  It is not the
    full-communication baseline used for evaluation because the environment
    executes one request per step and charges one request cost.
    """
    front_message, front_received = env.preview_message(1)
    rear_message, rear_received = env.preview_message(2)

    return {
        "front_message": front_message,
        "front_received": front_received,
        "rear_message": rear_message,
        "rear_received": rear_received,
    }
