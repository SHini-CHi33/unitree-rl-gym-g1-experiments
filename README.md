# Unitree G1 PPO Reward Ablation & MuJoCo Sim2Sim

**A source-guided G1 locomotion project: study how a reward-weight change affects PPO training, then inspect closed-loop command tracking in MuJoCo.**

[English](README.md) · [中文](README_zh.md) · [Source-reading notes](https://github.com/SHini-CHi33/unitree-rl-gym-study)

This repository records personal modifications and experiments based on [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym). It connects code-level understanding with two practical investigations:

1. **PPO reward ablation:** a one-factor experiment changing the G1 action-rate reward scale from `-0.01` to `-0.02`.
2. **MuJoCo Sim2Sim command tracking:** a deployment-loop modification that applies a time-varying forward-velocity command, measures body-frame base velocity, and logs the response for analysis.

It is an independent experiment repository, not an official Unitree implementation or a replacement for the upstream project.

---

## Results at a glance

### MuJoCo velocity-tracking run

The checked-in CSV contains **600 samples** over 12 seconds, sampled once per policy update (0.02 s). The command schedule was 0.3 → 0.5 → 0.3 m/s.

| Simulation interval | Forward command | Samples | Mean measured velocity | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| 0–4 s | 0.3 m/s | 199 | 0.2665 m/s | 0.0434 m/s | 0.0752 m/s |
| 4–8 s | 0.5 m/s | 200 | 0.4369 m/s | 0.0652 m/s | 0.0800 m/s |
| 8–12 s | 0.3 m/s | 201 | 0.3106 m/s | 0.0317 m/s | 0.0512 m/s |
| **Full run** | **0.3 / 0.5 / 0.3 m/s** | **600** | **0.3381 m/s*** | **0.0467 m/s** | **0.0699 m/s** |

\*The full-run mean measured velocity spans two different command levels, so it is descriptive only; segment-level errors are more meaningful.

These values are recalculated from the committed raw CSV. The initial segment includes startup transient behavior. The middle segment has a positive tracking error on average, while the final segment returns closer to the 0.3 m/s command. This is one simulation run, not a multi-seed or repeated-episode robustness study.

**Original measured curve (not a synthetic illustration):**

![G1 velocity tracking: commanded vs measured body-frame forward velocity](experiments/g1/mujoco_command_tracking/figures/g1_velocity_tracking.png)

[Raw CSV](experiments/g1/mujoco_command_tracking/data/g1_velocity_log.csv) · [Plot script](experiments/g1/mujoco_command_tracking/scripts/plot_velocity.py) · [MuJoCo experiment details](experiments/g1/mujoco_command_tracking/README.md)

### PPO action-rate reward ablation

| Group | `action_rate` scale | Local training run |
|---|---:|---|
| Baseline | `-0.01` | `Nov20_17-12-34_day11_baseline` |
| Experiment | `-0.02` | `Nov20_18-21-59_day12_actionrate_002` |

The local workspace inventory showed a `model_1000.pt` checkpoint and TensorBoard event file for each run. The scalar comparison and raw action-difference analysis have **not yet been published**, and exact equality of seed, environment count, source revision, and all training overrides still needs to be verified. Therefore, this README does not claim that the stronger penalty improved smoothness, stability, or tracking.

[Experiment design and parameter snapshots](experiments/g1/reward_ablation/action_rate/README.md)

---

## 1. Research questions

### Reward shaping and action smoothness

The G1 action-rate term penalizes changes between consecutive policy actions:

```python
sum((actions - last_actions) ** 2)
```

The reward contribution is scaled by the configured reward weight and the environment time step. Changing the scale from `-0.01` to `-0.02` doubles the penalty magnitude for the same action difference.

The hypothesis is that a stronger penalty may encourage smoother policy outputs, but it may also make the controller less responsive to changing velocity commands. The experiment is designed to inspect this trade-off, not to assume that the modified setting is better.

A key interpretation detail: `Episode/rew_action_rate` is already a scaled reward contribution. A more negative value does not, by itself, prove that the raw action difference became larger. A direct smoothness comparison requires logging a measure such as the mean squared L2 change between consecutive actions:

```python
smoothness = torch.mean(torch.sum((actions - last_actions) ** 2, dim=-1))
```

### Closed-loop command tracking

The MuJoCo experiment changes the forward-velocity command at fixed simulation times and records the robot's measured body-frame forward velocity. This makes the policy's response inspectable as a time series rather than relying only on a viewer recording.

---

## 2. Control and evaluation pipeline

```text
Velocity command
      |
      v
47-D observation
      |
      v
G1 recurrent policy (12-D action)
      |
      v
Joint target = default angle + 0.25 * action
      |
      v
PD controller (physics-step rate)
      |
      v
MuJoCo dynamics
      |
      v
New robot state
      |
      +---- world-frame base velocity
                    |
                    v
             body-frame conversion
                    |
                    v
             CSV measurement
                    |
                    +---- next policy observation
```

Recorded timing configuration:

| Component | Setting | Frequency |
|---|---:|---:|
| MuJoCo physics step | 0.002 s | 500 Hz |
| Policy update interval | 0.002 × 10 = 0.02 s | 50 Hz |
| PD torque update | Every physics step | 500 Hz |
| Velocity log | Every policy update | 50 Hz |

The measured free-joint translational velocity is converted from the world frame to the robot body frame before comparing its forward component with the forward command.

---

## 3. Personal code changes

| File | Change | Purpose |
|---|---|---|
| `deploy_mujoco.py` | Simulation-time termination, command schedule, body-frame velocity measurement, CSV logging | Make command response measurable |
| `configs/g1.yaml` | 12-second experiment duration and exported G1 policy path | Configure the local experiment without a machine-specific absolute path |
| `plot_velocity.py` | CSV validation and reproducible figure generation | Recreate the command-vs-velocity plot |

The published deployment script is a **cleaned, portable reconstruction** based on the local WSL file inspected during this project. It is not claimed to be a byte-for-byte copy of that local file. The original working project remains at `/root/unitree_rl_gym`.

The inspected `legged_gym/envs/g1/g1_config.py` showed no diff against the selected reference baseline, so it is not presented as an original code contribution. The `-0.02` action-rate value is preserved as an experiment snapshot rather than as a permanent edit to the baseline config.

---

## 4. Repository structure

```text
.
├── README.md
├── README_zh.md
├── docs/
│   ├── environment.md
│   └── upstream_and_changes.md
├── THIRD_PARTY_LICENSES/
│   └── UNITREE_RL_GYM_LICENSE.txt
└── experiments/
    └── g1/
        ├── reward_ablation/
        │   └── action_rate/
        │       ├── README.md
        │       └── config_snapshots/
        └── mujoco_command_tracking/
            ├── README.md
            ├── deploy_mujoco.py
            ├── configs/g1.yaml
            ├── data/g1_velocity_log.csv
            ├── figures/g1_velocity_tracking.png
            └── scripts/plot_velocity.py
```

---

## 5. Reproduce the MuJoCo experiment

The deployment script imports `legged_gym` from the upstream Unitree RL Gym source tree. Run it in an environment where that source tree and the required Isaac Gym / MuJoCo dependencies are available.

Example for the local WSL layout:

```bash
cd /root/unitree_rl_gym

PYTHONPATH=/root/unitree_rl_gym \
python /root/Projects/unitree-rl-gym-g1-experiments/experiments/g1/mujoco_command_tracking/deploy_mujoco.py g1.yaml
```

The experiment config is loaded from this repository's own `configs/` folder. Its default policy path expects the exported TorchScript policy at:

```text
/root/unitree_rl_gym/logs/g1/exported/policies/policy_lstm_1.pt
```

Edit `configs/g1.yaml` if your exported policy is stored elsewhere. The referenced XML model is resolved through `LEGGED_GYM_ROOT_DIR`.

Recreate the plot from the committed CSV:

```bash
python experiments/g1/mujoco_command_tracking/scripts/plot_velocity.py \
  experiments/g1/mujoco_command_tracking/data/g1_velocity_log.csv \
  --output experiments/g1/mujoco_command_tracking/figures/g1_velocity_tracking.png \
  --no-show
```

For the PPO training ablation, the original local TensorBoard event files and checkpoints are not committed. The run identifiers and parameter snapshots are recorded, but scalar curves should be exported from the original training environment before claiming a quantitative comparison.

---

## 6. Limitations and reproducibility notes

- The MuJoCo velocity metrics describe one 12-second simulation run. They do not establish robustness across random seeds, initial states, or disturbances.
- The CSV is sampled at 50 Hz (policy update instants), not at the 500 Hz physics rate.
- The first 0–4 s segment contains startup transient behavior.
- The action-rate ablation has two identified local training runs, but its scalar comparison and direct raw-action smoothness measurement are still pending.
- The original local source directory had no `.git` metadata. The selected upstream reference commit is a comparison baseline, not proof that the complete local source tree was byte-identical to that commit.
- Exact dependency versions and all training CLI overrides are listed as pending in [docs/environment.md](docs/environment.md).

No large model checkpoints, virtual environments, private credentials, or full training logs are included.

---

## 7. Upstream source and license

- Upstream project: [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)
- Reference commit used for file comparison: `fb7514ad38fd7d0bb7761beda6c244befa61f9d6`
- Upstream license: BSD 3-Clause; the required notice is preserved in [THIRD_PARTY_LICENSES/UNITREE_RL_GYM_LICENSE.txt](THIRD_PARTY_LICENSES/UNITREE_RL_GYM_LICENSE.txt).

This repository is independently maintained and is not endorsed by Unitree Robotics.

## Related work

- [Unitree G1 source-reading and study platform](https://github.com/SHini-CHi33/unitree-rl-gym-study)
- [π0.5 LoRA fine-tuning and LIBERO closed-loop evaluation](https://github.com/SHini-CHi33/pi05-libero-closed-loop)
- [RL Insight Lab](https://github.com/SHini-CHi33/RL-insight-lab)
- [Personal website](https://shini-chi33.github.io/)

---

**Project principle:** Read the code → formulate one testable hypothesis → change one factor → measure behavior → report both evidence and limitations.
