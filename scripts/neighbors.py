"""Hidden scripted behavior for non-ego vehicles.

The ego vehicle observes current local state only. Future speeds are exposed
through a message only after the request stage asks for a neighbor's reply.
"""

import numpy as np


class NeighborBehaviorModel:
    """Assign and execute maintain, accelerate, or brake behaviors."""

    BEHAVIORS = ("maintain", "accelerate", "brake")

    def __init__(self, acceleration=2.0, braking=3.0,
                 maximum_speed=30.0, time_step=1.0):
        self.acceleration = acceleration
        self.braking = braking
        self.maximum_speed = maximum_speed
        self.time_step = time_step
        self.random_generator = np.random.default_rng()
        self.vehicle_behaviors = {}

    def reset(self, vehicles, ego_vehicle, seed=None):
        """Assign one hidden behavior to every non-ego vehicle."""
        if seed is not None:
            self.random_generator = np.random.default_rng(seed)
        self.vehicle_behaviors = {}
        for vehicle in vehicles:
            if vehicle is not ego_vehicle:
                self.vehicle_behaviors[id(vehicle)] = self.random_generator.choice(
                    self.BEHAVIORS
                )

    def get_behavior(self, vehicle):
        """Return the hidden behavior, defaulting to maintain."""
        return self.vehicle_behaviors.get(id(vehicle), "maintain")

    def update(self, vehicles, ego_vehicle):
        """Advance neighboring speeds by one environment time step."""
        for vehicle in vehicles:
            if vehicle is ego_vehicle:
                continue
            behavior = self.get_behavior(vehicle)
            if behavior == "accelerate":
                vehicle.speed = min(
                    vehicle.speed + self.acceleration * self.time_step,
                    self.maximum_speed,
                )
            elif behavior == "brake":
                vehicle.speed = max(
                    vehicle.speed - self.braking * self.time_step,
                    0.0,
                )

    def predicted_speeds(self, vehicle, horizon=3):
        """Return hidden behavior's predicted speeds for message creation."""
        behavior = self.get_behavior(vehicle)
        predictions = []
        for step in range(1, horizon + 1):
            if behavior == "accelerate":
                speed = vehicle.speed + self.acceleration * self.time_step * step
            elif behavior == "brake":
                speed = vehicle.speed - self.braking * self.time_step * step
            else:
                speed = vehicle.speed
            predictions.append(float(np.clip(speed, 0.0, self.maximum_speed)))
        return predictions

    def create_message(self, vehicle, ego_vehicle):
        """Create position, relative-speed, and three-step speed predictions."""
        predictions = self.predicted_speeds(vehicle, horizon=3)
        return np.asarray(
            [
                vehicle.position[0] - ego_vehicle.position[0],
                vehicle.speed - ego_vehicle.speed,
                *predictions,
            ],
            dtype=np.float32,
        )
