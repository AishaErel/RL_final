import gymnasium as gym
from gymnasium import spaces
import numpy as np
import highway_env

from neighbors import NeighborBehaviorModel


class LaneChangeEnv(gym.Env):
    """Two-stage lane-change environment with balanced request scenarios."""

    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(self, traffic_density="medium", communication_cost=0.05,
                 render_mode="rgb_array"):
        super().__init__()

        density_settings = {
            "low": {"vehicles_count": 10, "vehicles_density": 0.5},
            "medium": {"vehicles_count": 25, "vehicles_density": 1.0},
            "high": {"vehicles_count": 50, "vehicles_density": 1.5},
        }
        if traffic_density not in density_settings:
            raise ValueError("traffic_density must be 'low', 'medium', or 'high'")

        self.traffic_density = traffic_density
        self.communication_cost = communication_cost
        self.render_mode = render_mode
        self.neighbor_model = NeighborBehaviorModel()

        config = {
            "lanes_count": 2,
            "vehicles_count": density_settings[traffic_density]["vehicles_count"],
            "vehicles_density": density_settings[traffic_density]["vehicles_density"],
            "initial_lane_id": 0,
            "duration": 40,
            "offroad_terminal": True,
        }
        self.base_env = gym.make("highway-v0", config=config,
                                 render_mode=render_mode)

        # drive: 0 maintain, 1 accelerate, 2 brake, 3 change lane
        # request: 0 none, 1 front, 2 rear
        self.action_space = spaces.Dict({
            "drive": spaces.Discrete(4),
            "request": spaces.Discrete(3),
        })

        self.observation_space = spaces.Dict({
            "local": spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32),
            "message": spaces.Box(-np.inf, np.inf, shape=(5,), dtype=np.float32),
            "message_received": spaces.Discrete(2),
        })

        self.start_lane = 0
        self.target_lane = 1
        self.minimum_gap = 10.0
        self.scenario_name = "unknown"

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        _, info = self.base_env.reset(seed=seed)

        self.start_lane = 0
        self.target_lane = 1

        # Make the request-policy training data include all useful cases.
        self._configure_request_scenario(seed)

        self.neighbor_model.reset(
            vehicles=self.base_env.unwrapped.road.vehicles,
            ego_vehicle=self.base_env.unwrapped.vehicle,
            seed=seed,
        )

        observation = {
            "local": self._get_local_observation(),
            "message": np.zeros(5, dtype=np.float32),
            "message_received": 0,
        }
        info["request_scenario"] = self.scenario_name
        return observation, info

    def _configure_request_scenario(self, seed):
        """Create one of four target-lane information scenarios.

        The scenario is selected deterministically from the episode seed:
        no neighbor, front only, rear only, or front and rear.
        """
        rng = np.random.default_rng(seed)
        scenario_id = int(rng.integers(0, 4))
        self.scenario_name = [
            "none", "front_only", "rear_only", "front_and_rear"
        ][scenario_id]

        road = self.base_env.unwrapped.road
        ego = self.base_env.unwrapped.vehicle
        vehicles = [v for v in road.vehicles if v is not ego]
        if not vehicles:
            return

        target_lane_index = (*ego.lane_index[:2], self.target_lane)
        start_lane_index = (*ego.lane_index[:2], self.start_lane)
        target_lane = road.network.get_lane(target_lane_index)
        ego_x = float(ego.position[0])

        # First remove all existing target-lane vehicles from the target lane.
        # This prevents naturally spawned vehicles from changing the intended
        # scenario type.
        for vehicle in vehicles:
            if vehicle.lane_index[2] == self.target_lane:
                self._place_vehicle(vehicle, target_lane=None,
                                    lane_index=start_lane_index,
                                    x=float(vehicle.position[0]))

        # Use varied gaps so communication can matter. A fixed 35-meter gap
        # makes every lane change nearly automatic, even in high traffic.
        possible_gaps = np.array([12.0, 16.0, 22.0, 30.0], dtype=np.float32)

        if self.scenario_name in ("front_only", "front_and_rear"):
            front_vehicle = vehicles[0]
            front_gap = float(rng.choice(possible_gaps))
            self._place_vehicle(front_vehicle, target_lane, target_lane_index,
                                ego_x + front_gap)
            front_vehicle.speed = float(ego.speed)

        if self.scenario_name in ("rear_only", "front_and_rear"):
            rear_vehicle = vehicles[1] if self.scenario_name == "front_and_rear" else vehicles[0]
            rear_gap = float(rng.choice(possible_gaps))
            self._place_vehicle(rear_vehicle, target_lane, target_lane_index,
                                ego_x - rear_gap)
            rear_vehicle.speed = float(ego.speed)

    def _place_vehicle(self, vehicle, target_lane, lane_index, x):
        """Move a vehicle to a lane while preserving a valid lane pose."""
        road = self.base_env.unwrapped.road
        lane = target_lane or road.network.get_lane(lane_index)
        vehicle.lane_index = lane_index
        vehicle.position = lane.position(x, 0.0)
        vehicle.heading = lane.heading_at(x)

    def step(self, action):
        drive_action = int(action["drive"])
        requested_request_action = int(action["request"])

        if requested_request_action not in (0, 1, 2):
            raise ValueError("Invalid request action")

        # Invalid requests become no-request and do not incur a cost.
        if requested_request_action == 1:
            request_is_valid = self._find_neighbor("front") is not None
        elif requested_request_action == 2:
            request_is_valid = self._find_neighbor("rear") is not None
        else:
            request_is_valid = True

        request_action = (
            requested_request_action if request_is_valid else 0
        )

        if request_action == 0:
            message = np.zeros(5, dtype=np.float32)
            message_received = 0
        elif request_action == 1:
            message, found = self._get_neighbor_message("front")
            message_received = int(found)
        elif request_action == 2:
            message, found = self._get_neighbor_message("rear")
            message_received = int(found)
        else:
            raise ValueError("Invalid request action")

        local_before = self._get_local_observation()
        front_gap, rear_gap = local_before[2], local_before[3]
        unsafe_lane_change = (
            drive_action == 3
            and (front_gap < self.minimum_gap or rear_gap < self.minimum_gap)
        )

        highway_action = self._convert_drive_action(drive_action)
        _, _, base_terminated, base_truncated, info = self.base_env.step(highway_action)
        self.neighbor_model.update(
            vehicles=self.base_env.unwrapped.road.vehicles,
            ego_vehicle=self.base_env.unwrapped.vehicle,
        )

        ego = self.base_env.unwrapped.vehicle
        current_lane = ego.lane_index[2]
        collision = bool(ego.crashed)
        success = current_lane == self.target_lane and not collision

        reward = -0.01
        if drive_action == 1:
            reward += 0.01
        if unsafe_lane_change:
            reward -= 2.0
        if collision:
            reward -= 10.0
        if success:
            reward += 10.0
        if request_action != 0:
            reward -= self.communication_cost

        terminated = bool(base_terminated or collision or success)
        truncated = bool(base_truncated)
        observation = {
            "local": self._get_local_observation(),
            "message": message,
            "message_received": message_received,
        }
        info.update({
            "success": success,
            "collision": collision,
            "current_lane": current_lane,
            "front_gap": float(front_gap),
            "rear_gap": float(rear_gap),
            "traffic_density": self.traffic_density,
            "request_scenario": self.scenario_name,
            "drive_action": drive_action,
            "request_action": request_action,
            "requested_request_action": requested_request_action,
            "executed_request_action": request_action,
            "request_was_valid": request_is_valid,
            "communication_cost": self.communication_cost if request_action else 0.0,
        })
        return observation, reward, terminated, truncated, info

    def _convert_drive_action(self, drive_action):
        indexes = self.base_env.unwrapped.action_type.actions_indexes
        if drive_action == 0:
            return indexes["IDLE"]
        if drive_action == 1:
            return indexes["FASTER"]
        if drive_action == 2:
            return indexes["SLOWER"]
        if drive_action == 3:
            return indexes["LANE_RIGHT"]
        raise ValueError("Invalid driving action")

    def _get_local_observation(self):
        ego = self.base_env.unwrapped.vehicle
        ego_speed = ego.speed
        current_lane = ego.lane_index[2]
        ego_x = ego.position[0]
        front_gap, rear_gap = 100.0, 100.0
        front_relative_speed, rear_relative_speed = 0.0, 0.0

        for vehicle in self.base_env.unwrapped.road.vehicles:
            if vehicle is ego or vehicle.lane_index[2] != self.target_lane:
                continue
            gap = vehicle.position[0] - ego_x
            relative_speed = vehicle.speed - ego.speed
            if gap > 0 and gap < front_gap:
                front_gap, front_relative_speed = gap, relative_speed
            elif gap < 0 and abs(gap) < rear_gap:
                rear_gap, rear_relative_speed = abs(gap), relative_speed

        return np.array([
            ego_speed, float(current_lane), front_gap, rear_gap,
            front_relative_speed, rear_relative_speed,
        ], dtype=np.float32)

    def _find_neighbor(self, neighbor_type):
        ego = self.base_env.unwrapped.vehicle
        ego_x = ego.position[0]
        closest, smallest_gap = None, float("inf")
        for vehicle in self.base_env.unwrapped.road.vehicles:
            if vehicle is ego or vehicle.lane_index[2] != self.target_lane:
                continue
            gap = vehicle.position[0] - ego_x
            valid = gap > 0 if neighbor_type == "front" else gap < 0
            if valid and abs(gap) < smallest_gap:
                closest, smallest_gap = vehicle, abs(gap)
        return closest

    def _get_neighbor_message(self, neighbor_type):
        neighbor = self._find_neighbor(neighbor_type)
        if neighbor is None:
            return np.zeros(5, dtype=np.float32), False
        return self.neighbor_model.create_message(
            vehicle=neighbor, ego_vehicle=self.base_env.unwrapped.vehicle
        ), True

    def preview_message(self, request_action):
        request_action = int(request_action)
        if request_action == 0:
            return np.zeros(5, dtype=np.float32), 0
        if request_action == 1:
            message, found = self._get_neighbor_message("front")
            return message, int(found)
        if request_action == 2:
            message, found = self._get_neighbor_message("rear")
            return message, int(found)
        raise ValueError("Invalid request action")

    def preview_observation(self, request_action):
        message, received = self.preview_message(request_action)
        return {
            "local": self._get_local_observation(),
            "message": message,
            "message_received": received,
        }

    def render(self):
        return self.base_env.render()

    def close(self):
        self.base_env.close()
