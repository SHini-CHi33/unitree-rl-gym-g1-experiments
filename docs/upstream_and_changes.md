# Upstream baseline and personal changes

## Reference source

- Repository: https://github.com/unitreerobotics/unitree_rl_gym
- Reference commit: fb7514ad38fd7d0bb7761beda6c244befa61f9d6
- The baseline was cloned separately under ~/Projects/unitree-rl-gym-upstream-baseline. The original working directory ~/unitree_rl_gym was left untouched.

## File-by-file comparison

### deploy/deploy_mujoco/deploy_mujoco.py

The inspected local version adds or changes:

1. Imports csv and os.
2. Builds the YAML config path using os.path.join.
3. Adds a CSV writer with columns sim_time, cmd_vx, and actual_vx.
4. Stops according to simulation time (counter * simulation_dt), rather than only wall-clock duration.
5. Changes the forward command according to simulation time: before 4 seconds = 0.3 m/s; 4 to 8 seconds = 0.5 m/s; from 8 seconds onward = 0.3 m/s.
6. Reads the free-joint translational velocity and rotates it from world frame into body frame before recording actual_vx.
7. Records one row at each policy update.

The published experiment script is a cleaned portable reconstruction of the inspected local behavior. Compare it with the local WSL file before replacing or merging it into the original project.

### deploy/deploy_mujoco/configs/g1.yaml

The local config diff showed:
- policy path changed from the upstream pre-trained policy to the user's exported G1 policy;
- simulation duration changed from 60.0 to 12.0 seconds.

The absolute local path was replaced in this repository by {LEGGED_GYM_ROOT_DIR}/logs/g1/exported/policies/policy_lstm_1.pt.

### legged_gym/envs/g1/g1_config.py

No diff was observed against the selected baseline in the inspected working copy. The file is not claimed as a personal modification.

The Day 13 action-rate experiment used a separate experimental setting (action_rate = -0.02) compared with the baseline (-0.01). The main working config was later restored to -0.01; the two values are documented as experiment snapshots, not as a persistent change to the G1 config.

## Important reproducibility caveat

The selected upstream reference commit is a comparison baseline, not proof that the original local source directory was byte-for-byte created from that commit. The local directory had no .git metadata. This baseline was chosen because its relevant G1 and MuJoCo files match the inspected official implementation. Keep this caveat in project descriptions.
