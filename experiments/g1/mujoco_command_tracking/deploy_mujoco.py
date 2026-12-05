"""G1 MuJoCo Sim2Sim deployment with command schedule and velocity logging.

Adapted from Unitree RL Gym's deploy/deploy_mujoco/deploy_mujoco.py.
Reference upstream commit: fb7514ad38fd7d0bb7761beda6c244befa61f9d6.

Personal experiment additions:
- switch forward velocity command at 4 s and 8 s;
- log command and measured body-frame forward velocity to CSV;
- stop using simulation time rather than wall-clock duration.
"""

import argparse
import csv
import os
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch
import yaml

from legged_gym import LEGGED_GYM_ROOT_DIR


def get_gravity_orientation(quaternion):
    qw, qx, qy, qz = quaternion
    gravity_orientation = np.zeros(3, dtype=np.float32)
    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)
    return gravity_orientation


def pd_control(target_q, q, kp, target_dq, dq, kd):
    """Calculate joint torques from position and velocity errors."""
    return (target_q - q) * kp + (target_dq - dq) * kd


def command_at_time(sim_time):
    """Return the forward-velocity command used in the local experiment."""
    if sim_time < 4.0:
        return np.array([0.3, 0.0, 0.0], dtype=np.float32)
    if sim_time < 8.0:
        return np.array([0.5, 0.0, 0.0], dtype=np.float32)
    return np.array([0.3, 0.0, 0.0], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config_file",
        type=str,
        help="YAML config filename inside deploy/deploy_mujoco/configs",
    )
    args = parser.parse_args()

    config_path = os.path.join(
        LEGGED_GYM_ROOT_DIR,
        "deploy",
        "deploy_mujoco",
        "configs",
        args.config_file,
    )
    with open(config_path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    policy_path = config["policy_path"].replace(
        "{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR
    )
    xml_path = config["xml_path"].replace(
        "{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR
    )

    simulation_duration = float(config["simulation_duration"])
    simulation_dt = float(config["simulation_dt"])
    control_decimation = int(config["control_decimation"])

    kps = np.asarray(config["kps"], dtype=np.float32)
    kds = np.asarray(config["kds"], dtype=np.float32)
    default_angles = np.asarray(config["default_angles"], dtype=np.float32)

    ang_vel_scale = float(config["ang_vel_scale"])
    dof_pos_scale = float(config["dof_pos_scale"])
    dof_vel_scale = float(config["dof_vel_scale"])
    action_scale = float(config["action_scale"])
    cmd_scale = np.asarray(config["cmd_scale"], dtype=np.float32)

    num_actions = int(config["num_actions"])
    num_obs = int(config["num_obs"])
    cmd = np.asarray(config["cmd_init"], dtype=np.float32)

    if control_decimation <= 0 or simulation_dt <= 0 or simulation_duration <= 0:
        raise ValueError("simulation_dt, simulation_duration, and control_decimation must be positive")
    if len(default_angles) != num_actions:
        raise ValueError("default_angles length must equal num_actions")
    if len(kps) != num_actions or len(kds) != num_actions:
        raise ValueError("kps and kds length must equal num_actions")
    if num_obs < 9 + 3 * num_actions + 2:
        raise ValueError("num_obs is too small for the configured observation layout")
    if not os.path.isfile(policy_path):
        raise FileNotFoundError(f"Policy file not found: {policy_path}")
    if not os.path.isfile(xml_path):
        raise FileNotFoundError(f"MuJoCo XML file not found: {xml_path}")

    action = np.zeros(num_actions, dtype=np.float32)
    target_dof_pos = default_angles.copy()
    obs = np.zeros(num_obs, dtype=np.float32)
    counter = 0

    log_path = os.path.join(LEGGED_GYM_ROOT_DIR, "g1_velocity_log.csv")

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    model.opt.timestep = simulation_dt

    print(f"Loading policy: {policy_path}")
    policy = torch.jit.load(policy_path, map_location="cpu")
    policy.eval()
    print("Policy loaded successfully.")
    print(f"Writing velocity log to: {log_path}")

    with open(log_path, "w", newline="", encoding="utf-8") as log_file:
        log_writer = csv.writer(log_file)
        log_writer.writerow(["sim_time", "cmd_vx", "actual_vx"])

        with mujoco.viewer.launch_passive(model, data) as viewer:
            print("MuJoCo simulation started.")
            while (
                viewer.is_running()
                and counter * simulation_dt < simulation_duration
            ):
                step_start = time.time()

                # Low-level PD control runs at the physics frequency.
                tau = pd_control(
                    target_dof_pos,
                    data.qpos[7:],
                    kps,
                    np.zeros_like(kds),
                    data.qvel[6:],
                    kds,
                )
                data.ctrl[:] = tau
                mujoco.mj_step(model, data)
                counter += 1

                # High-level policy runs once per control_decimation steps.
                if counter % control_decimation == 0:
                    sim_time = counter * simulation_dt
                    cmd = command_at_time(sim_time)

                    qj = data.qpos[7:].copy()
                    dqj = data.qvel[6:].copy()
                    quat = data.qpos[3:7].copy()
                    omega = data.qvel[3:6].copy()

                    qj = (qj - default_angles) * dof_pos_scale
                    dqj = dqj * dof_vel_scale
                    gravity_orientation = get_gravity_orientation(quat)
                    omega = omega * ang_vel_scale

                    period = 0.8
                    phase = (sim_time % period) / period
                    sin_phase = np.sin(2 * np.pi * phase)
                    cos_phase = np.cos(2 * np.pi * phase)

                    # Convert free-joint linear velocity from world frame to body frame.
                    base_vel_world = data.qvel[:3].copy()
                    rotation = np.empty(9, dtype=np.float64)
                    mujoco.mju_quat2Mat(rotation, quat)
                    rotation = rotation.reshape(3, 3)
                    base_vel_body = rotation.T @ base_vel_world
                    actual_vx = float(base_vel_body[0])

                    # Log at the policy-update instant, before the new action is applied.
                    log_writer.writerow([sim_time, float(cmd[0]), actual_vx])
                    log_file.flush()

                    # Build the 47-D observation used by the G1 policy.
                    obs[:3] = omega
                    obs[3:6] = gravity_orientation
                    obs[6:9] = cmd * cmd_scale
                    obs[9 : 9 + num_actions] = qj
                    obs[9 + num_actions : 9 + 2 * num_actions] = dqj
                    obs[9 + 2 * num_actions : 9 + 3 * num_actions] = action
                    obs[
                        9 + 3 * num_actions : 9 + 3 * num_actions + 2
                    ] = np.array([sin_phase, cos_phase], dtype=np.float32)

                    obs_tensor = torch.from_numpy(obs).unsqueeze(0)
                    with torch.no_grad():
                        action = policy(obs_tensor).detach().cpu().numpy().squeeze()

                    action = np.asarray(action, dtype=np.float32).reshape(-1)
                    if action.size != num_actions:
                        raise RuntimeError(
                            f"Policy returned {action.size} actions; expected {num_actions}"
                        )
                    target_dof_pos = action * action_scale + default_angles

                viewer.sync()

                # Wall-clock pacing only; the stop condition above uses simulation time.
                time_until_next_step = simulation_dt - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)

    print("Simulation finished.")


if __name__ == "__main__":
    main()
