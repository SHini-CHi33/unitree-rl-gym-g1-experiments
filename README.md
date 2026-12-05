# Unitree G1 RL Experiments

Personal G1 locomotion experiments based on [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym).

This repository records two related but distinct pieces of work:

1. **PPO reward ablation:** a one-factor experiment changing the G1 action-rate reward scale from -0.01 to -0.02.
2. **MuJoCo Sim2Sim command tracking:** a modified deployment loop that switches forward-velocity commands, measures body-frame base velocity, and logs command/response pairs to CSV.

The companion source-reading notes are maintained in [unitree-rl-gym-study](https://github.com/SHini-CHi33/unitree-rl-gym-study), especially Day 12 (baseline and TensorBoard metrics) and Day 13 (action-rate ablation and MuJoCo closed-loop experiment).

## Repository status

This is the first publication of the experiment code and method documentation. The original local CSV, plot image, TensorBoard event files, checkpoints, and videos have not yet been copied from the WSL workspace. No metric values or experimental conclusions are fabricated here.

## Experiments

### 1. G1 action-rate reward ablation

| Group | action_rate | Local run directory |
|---|---:|---|
| Baseline | -0.01 | logs/g1/Nov20_17-12-34_day11_baseline |
| Experiment | -0.02 | logs/g1/Nov20_18-21-59_day12_actionrate_002 |

The local inventory showed model_1000.pt and TensorBoard event files for both runs. Seed, environment count, code revision, and all training overrides still need verification.

See experiments/g1/reward_ablation/action_rate/README.md.

### 2. G1 MuJoCo command tracking

The local deployment modification adds:
- a 12-second simulation-time stop condition;
- a forward-velocity command schedule of 0.3 → 0.5 → 0.3 m/s at 4-second intervals;
- conversion of world-frame base linear velocity to the robot body frame;
- CSV logging of simulation time, commanded forward velocity, and measured body-frame forward velocity.

The checked-in deployment script is a cleaned, portable reconstruction of the behavior inspected in the local WSL code. The local YAML contained an absolute /root path; this repository uses a project-root placeholder instead.

See experiments/g1/mujoco_command_tracking/README.md.

## Upstream source and attribution

- Upstream: https://github.com/unitreerobotics/unitree_rl_gym
- Reference baseline commit used for the initial comparison: fb7514ad38fd7d0bb7761beda6c244befa61f9d6
- Upstream license: BSD 3-Clause; see THIRD_PARTY_LICENSES/UNITREE_RL_GYM_LICENSE.txt.

This is an independent experiment record, not an official Unitree repository. Modified or adapted upstream-derived code is identified in the relevant file and documentation. The G1 training config was compared against the selected baseline and showed no diff in the inspected working copy; it is not presented as an original contribution.

## Safety and scope

The current work concerns simulation only. Do not transfer the configuration to a physical robot without hardware-specific validation, limits, emergency-stop procedures, and qualified supervision.

## Next steps for full reproducibility

1. Copy the original g1_velocity_log.csv and g1_velocity_tracking.png into the MuJoCo experiment folders.
2. Export scalar data from both TensorBoard runs and add the comparison to the reward-ablation folder.
3. Record exact Python, PyTorch, MuJoCo, Isaac Gym, and RSL-RL versions, plus the actual seed and CLI arguments.
4. Replace machine-specific paths with config-relative or command-line paths.
