# Selective Vehicle-to-Vehicle Communication for Lane-Change Planning

This project studies whether an RL request policy can learn **when to request
information** and **which neighboring vehicle to ask** during a lane change.
The system uses a hierarchical model-based reinforcement-learning design.

## Project architecture

The system has two decisions:

1. **High-level request policy:** chooses no request, the front vehicle, or the rear vehicle.
2. **Driving planner:** receives the requested message and chooses the ego vehicle's driving action.

The request policy does not directly drive the vehicle. The MPC driving planner
does not decide whether communication is needed.

## Repository structure

### Environment code

| File | Purpose |
|---|---|
| `scripts/lane_change_env.py` | Main HighwayEnv-based lane-change environment. Handles vehicles, traffic densities, local observations, messages, rewards, collisions, success, and communication costs. |
| `scripts/neighbors.py` | Defines hidden scripted neighbor behaviors: maintain speed, accelerate, and brake. |
| `scripts/communication.py` | Implements message previewing and communication-cost accounting. |
| `scripts/test_lane_change.py` | Basic environment smoke test. |
| `scripts/validate_environment.py` | Tests the environment across traffic densities and request conditions. |

The environment provides four request scenarios:

- no target-lane neighbor;
- front neighbor only;
- rear neighbor only;
- front and rear neighbors.

The compact message contains:

```text
relative position
relative speed
predicted speed at t+1
predicted speed at t+2
predicted speed at t+3
```

## Agent code

| File | Purpose |
|---|---|
| `scripts/planner.py` | Implements world-model prediction and random-shooting MPC. |
| `scripts/request_policy.py` | Defines request actions and request-policy interfaces. |
| `scripts/train_request_policy.py` | Connects the PPO request policy, message preview, and MPC driving planner. |
| `scripts/baselines.py` | Stores baseline request strategies, including no communication, full communication, and random request. |
| `scripts/evaluate.py` | Runs the RL policy and baseline comparisons under identical conditions. |

### Request actions

```text
0 = no communication
1 = ask the target-lane front vehicle
2 = ask the target-lane rear vehicle
```

### Two-stage interaction

```text
current observation
    -> request policy chooses a request
    -> environment previews the requested message
    -> MPC planner chooses the driving action
    -> environment advances one step and charges communication cost once
```

## Data and trained models

| File | Purpose |
|---|---|
| `data/transitions.npz` | Collected transitions containing observations, action pairs, next observations, rewards, termination flags, and traffic-density IDs. |
| `world_model_normalized.pt` | Trained world-model checkpoint containing neural-network weights, input/output sizes, and normalization statistics. |
| `request_policy_ppo.zip` | Trained PPO request-policy checkpoint. |
| `results/request_policy_comparison.csv` | Evaluation results for the RL policy and required baselines. |

The world model learns:

```text
current observation + [driving action, request action]
    -> next observation + reward + termination prediction
```

The model output contains 14 values:

```text
12 next-observation values + reward + termination flag
```

## Baselines

The final evaluation compares:

- **No communication:** always chooses request `0`.
- **Full communication:** requests an available neighbor whenever possible.
- **Random request:** randomly chooses a valid request.
- **RL request policy:** PPO chooses request `0`, `1`, or `2`.

Every method should use the same traffic densities, seeds, episode count,
communication cost, maximum episode length, and MPC driving planner.

## Reproduction workflow

From the repository root:

```bash
# 1. Validate the environment
python scripts/validate_environment.py

# 2. Collect transitions
python scripts/collect_data.py

# 3. Train the world model
# Run the world-model training notebook or training script.

# 4. Train the PPO request policy
# Run scripts/train_request_policy.py with the trained world model.

# 5. Evaluate all request strategies
python scripts/evaluate.py
```
