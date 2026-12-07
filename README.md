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
| Google Colab notebook | Trains the world model and PPO request policy, runs the baseline comparisons, and creates the final evaluation tables. |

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
| Google Colab result tables | Store the comparison results for the RL policy and communication strategies. |

The world model learns:

```text
current observation + [driving action, request action]
    -> next observation + reward + termination prediction
```

The model output contains 14 values:

```text
12 next-observation values + reward + termination flag
```

## Baselines and evaluation

The final comparison is performed in Google Colab using notebook cells. The
following strategies are evaluated with the same MPC planner, seeds, traffic
densities, episode count, communication cost, and episode length:

- **No communication:** always chooses request `0`.
- **Full communication:** requests an available neighbor whenever possible.
- **Random request:** randomly chooses a valid request.
- **RL request policy:** PPO chooses request `0`, `1`, or `2`.

The notebook records average reward, success rate, collision rate, average
requests, average messages, invalid requests, communication cost, and average
episode length. These tables are used directly for the report.

## Google Colab workflow

The experiments are run in Google Colab. The notebook workflow is:

```bash
# 1. Pull or open the project in Colab
%cd /content/rl_final_clean

# 2. Validate the environment
python scripts/validate_environment.py

# 3. Collect transitions
python scripts/collect_data.py

# 4. Load and normalize transitions.npz
# Run the world-model preparation cells.

# 5. Train the world model
# Run the world-model training cell and save the checkpoint.

# 6. Train the PPO request policy
# Create the MPC planner and run PPO training in Colab.

# 7. Evaluate the strategies in Colab
# Run the notebook cells for no communication, ask front, ask rear,
# full communication, random request, and the RL request policy.

# 8. Display and save the final results table
# Use the resulting pandas table in the report.
```

## Completed implementation checklist

- [x] The environment includes no-neighbor, front-only, rear-only, and front-and-rear scenarios.
- [x] Rear requests produce messages when a rear vehicle is available.
- [x] The world model is trained using the final transition dataset.
- [x] The PPO request policy is trained using the final world model and MPC planner.
- [x] No-communication, full-communication, random-request, and RL-request methods are evaluated in Google Colab.
- [x] Evaluation uses consistent traffic densities, seeds, communication costs, and episode settings.
- [x] Final comparison tables are generated and saved from the Google Colab notebook.
- [x] Model checkpoints and normalization statistics are saved for reproducibility.


