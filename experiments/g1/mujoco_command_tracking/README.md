# G1 MuJoCo Sim2Sim command tracking

## Goal

Evaluate a trained G1 locomotion policy in MuJoCo under a time-varying forward-velocity command, and record commanded and measured body-frame forward velocities.

## Command schedule

| Simulation time | Command [vx, vy, wz] |
|---|---|
| 0–4 s | [0.3, 0.0, 0.0] |
| 4–8 s | [0.5, 0.0, 0.0] |
| 8–12 s | [0.3, 0.0, 0.0] |

The command is updated immediately before policy inference. Velocity is recorded at each policy-update instant, before the policy has acted on that newly supplied command.

## Timing

- MuJoCo physics step: 0.002 s (500 Hz).
- Policy update interval: 0.002 * 10 = 0.02 s (50 Hz).
- PD torque control is evaluated every physics step.
- Policy inference is evaluated every ten physics steps.

## Run

Run from the Unitree RL Gym source root after installing its dependencies and exporting a compatible G1 TorchScript policy.

~~~bash
python /path/to/unitree-rl-gym-g1-experiments/experiments/g1/mujoco_command_tracking/deploy_mujoco.py g1.yaml
~~~

The script resolves g1.yaml under the upstream source tree's deploy/deploy_mujoco/configs directory because LEGGED_GYM_ROOT_DIR is imported from the Unitree source package. Copy configs/g1.yaml into that upstream config directory, or adjust config-path handling to point at this repository's config folder. Ensure policy_path resolves to the exported TorchScript policy.

The run writes g1_velocity_log.csv to the Unitree source root, matching the local experiment behavior.

## Plot

Copy the CSV into this experiment directory at data/g1_velocity_log.csv, then run:

~~~bash
python scripts/plot_velocity.py data/g1_velocity_log.csv
~~~

Or specify paths explicitly:

~~~bash
python scripts/plot_velocity.py data/g1_velocity_log.csv --output figures/g1_velocity_tracking.png --no-show
~~~

## Metrics for subsequent analysis

For samples in a selected interval, compute velocity tracking error:

e_t = v_t_cmd - v_t_actual

RMSE_v = sqrt((1/N) * sum(e_t^2)).

Report metrics separately for each command segment and over the full run. Consider rise time, settling time, overshoot, and steady-state error around the 4 s and 8 s transitions.

## Current result status

The local workspace contains g1_velocity_log.csv and g1_velocity_tracking.png, but those original files have not yet been added to this GitHub repository. The actual plot and numeric metrics must be copied from the local run; no synthetic curve is included here.

## Important caveats

- Compare command and measured velocity in the same coordinate frame. This script transforms free-joint world-frame linear velocity into the body frame.
- The CSV is sampled at policy updates, not at every 500 Hz physics step.
- The local script opened the CSV in write mode, so each run overwrites the previous g1_velocity_log.csv. Archive each run under a unique name before running again.
- This is simulation work only, not a validated physical-robot deployment.
