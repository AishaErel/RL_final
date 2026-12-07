"""Communication baselines for the final request-policy comparison.

All policies return one request action per decision step:

    0 = no request
    1 = ask the front vehicle
    2 = ask the rear vehicle

The driving planner remains responsible for selecting the driving action.
"""

from request_policy import (
    FullCommunicationPolicy,
    NoCommunicationPolicy,
    RandomRequestPolicy,
    RLRequestPolicy,
)


def no_communication_policy():
    """Always choose request 0."""
    return NoCommunicationPolicy()


def random_request_policy(seed=42):
    """Randomly choose one of the currently valid request actions."""
    return RandomRequestPolicy(seed=seed)


def full_communication_policy():
    """Request one available neighbor on every possible step."""
    return FullCommunicationPolicy()


def rl_request_policy(model):
    """Use a trained Stable-Baselines3 model to choose requests."""
    return RLRequestPolicy(
        model=model,
        flatten_input=True,
    )


def build_baseline_policies(rl_model=None, seed=42):
    """Build all policies used in the final evaluation.

    Args:
        rl_model: Trained PPO request policy. If omitted, only fixed baselines
            are returned.
        seed: Seed for the random-request baseline.
    """
    policies = {
        "no_communication": no_communication_policy(),
        "full_communication": full_communication_policy(),
        "random_request": random_request_policy(seed=seed),
    }

    if rl_model is not None:
        policies["rl_request_policy"] = rl_request_policy(rl_model)

    return policies


def full_communication_messages(env):
    """Inspect both possible messages without advancing the environment.

    This helper is for debugging/oracle inspection only. The actual full
    communication baseline requests at most one neighbor per step.
    """
    front_message, front_received = env.preview_message(1)
    rear_message, rear_received = env.preview_message(2)

    return {
        "front_message": front_message,
        "front_received": front_received,
        "rear_message": rear_message,
        "rear_received": rear_received,
    }
