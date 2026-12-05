# G1 reward ablation: action-rate penalty

## Research question

Does increasing the action-rate penalty change the learned policy's smoothness, and what trade-off does it create with commanded-velocity tracking?

## Hypothesis

Increasing the magnitude of the negative action-rate reward scale may discourage large differences between consecutive policy actions. If the penalty becomes too strong, it may also reduce responsiveness to changes in the velocity command.

The hypothesis is not that the stronger penalty must improve locomotion. The purpose is to test the trade-off.

## One-factor change

~~~python
# Baseline
action_rate = -0.01

# Experiment
action_rate = -0.02
~~~

The reward term is based on the squared action difference:

~~~python
sum((actions - last_actions) ** 2)
~~~

The weighted reward contribution also includes the configured reward scale and environment time step. Therefore, Episode/rew_action_rate becoming more negative does not by itself prove that raw action changes increased.

## Local runs identified

| Group | Local run folder | Inventory evidence |
|---|---|---|
| Baseline | logs/g1/Nov20_17-12-34_day11_baseline | model_1000.pt and TensorBoard event file |
| Experiment | logs/g1/Nov20_18-21-59_day12_actionrate_002 | model_1000.pt and TensorBoard event file |

The local run inventory establishes that separate run artifacts exist. It does not yet establish that all training conditions were identical.

## Metrics to compare

| Metric | What it tells us |
|---|---|
| Train/mean_reward | Overall reward under each reward definition |
| Train/mean_episode_length | Episode duration / early termination behavior |
| Episode/rew_tracking_lin_vel | Velocity tracking reward contribution |
| Episode/rew_action_rate | Scaled action-rate reward contribution; interpret carefully |
| Loss/value_function | Critic fitting behavior |
| Loss/surrogate | PPO policy objective behavior |
| mean((a_t - a_{t-1})^2) | Direct smoothness measure; requires raw action logging |

For a fair comparison, record and verify the repository revision, seed, number of environments, maximum iterations, command distribution, and all other configuration overrides. Prefer multiple seeds before making a strong causal claim.

## Current conclusion

No numerical comparison is published yet. The TensorBoard scalar export is pending; do not claim that -0.02 improved smoothness, stability, or tracking until the metrics and raw action-change measure support that conclusion.

## Connection to source-reading notes

- Day 12: baseline training and TensorBoard metric interpretation.
- Day 13: action-rate one-factor experiment and command-tracking analysis.

Notes: https://github.com/SHini-CHi33/unitree-rl-gym-study/tree/main/content/%E5%AE%87%E6%A0%91%E6%9C%BA%E5%99%A8%E4%BA%BA%E4%BB%93%E5%BA%93%E5%AD%A6%E4%B9%A0
