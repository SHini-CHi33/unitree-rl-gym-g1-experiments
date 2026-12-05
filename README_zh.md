# Unitree G1：PPO 奖励消融与 MuJoCo Sim2Sim 闭环验证

**从源码精读出发，研究 G1 PPO 奖励权重变化，并将策略接入 MuJoCo，通过速度指令切换和真实速度记录分析闭环行为。**

[English](README.md) · [中文](README_zh.md) · [源码精读与学习平台](https://github.com/SHini-CHi33/unitree-rl-gym-study)

本仓库记录基于 [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym) 开展的个人修改与实验，包含两项相关但相互独立的工作：

1. **PPO 奖励单因素实验：** 将 G1 的 \`action_rate\` 奖励权重从 \`-0.01\` 改为 \`-0.02\`，研究动作平滑性与速度跟踪之间的权衡。
2. **MuJoCo Sim2Sim 闭环速度跟踪：** 修改部署循环，按仿真时间切换前进速度指令，将机身线速度转换到机器人坐标系，并把指令与实际速度记录到 CSV。

这是独立的实验记录仓库，不是宇树官方实现，也不替代上游训练工程。

---

## 实验结果概览

### MuJoCo 速度跟踪

仓库中的原始 CSV 包含 **600 个采样点**，覆盖 12 秒仿真时间；策略每 0.02 秒更新一次并记录一组数据。实验采用分段速度指令：0.3 → 0.5 → 0.3 m/s。

| 仿真区间 | 前进速度指令 | 样本数 | 实际速度均值 | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| 0–4 s | 0.3 m/s | 199 | 0.2665 m/s | 0.0434 m/s | 0.0752 m/s |
| 4–8 s | 0.5 m/s | 200 | 0.4369 m/s | 0.0652 m/s | 0.0800 m/s |
| 8–12 s | 0.3 m/s | 201 | 0.3106 m/s | 0.0317 m/s | 0.0512 m/s |
| **全程** | **0.3 / 0.5 / 0.3 m/s** | **600** | **0.3381 m/s*** | **0.0467 m/s** | **0.0699 m/s** |

\*全程平均速度跨越两个不同的指令水平，主要作为描述性统计；分段误差更有解释意义。

以上数值由仓库中的原始 CSV 重新计算得到。第一个区间包含启动瞬态；第二个区间的实际速度均值低于目标速度；最后一个区间回到 0.3 m/s 指令后，误差有所减小。这是单次仿真结果，不代表多随机种子或多初始状态下的鲁棒性结论。

**真实实验曲线：**

![G1 目标速度与机体坐标系实际前进速度](experiments/g1/mujoco_command_tracking/figures/g1_velocity_tracking.png)

[原始 CSV](experiments/g1/mujoco_command_tracking/data/g1_velocity_log.csv) · [曲线绘制脚本](experiments/g1/mujoco_command_tracking/scripts/plot_velocity.py) · [MuJoCo 实验说明](experiments/g1/mujoco_command_tracking/README.md)

### PPO Action Rate 奖励单因素实验

| 实验组 | \`action_rate\` 权重 | 本地训练目录 |
|---|---:|---|
| Baseline | \`-0.01\` | \`Nov20_17-12-34_day11_baseline\` |
| Experiment | \`-0.02\` | \`Nov20_18-21-59_day12_actionrate_002\` |

本地文件盘点发现，两组训练目录均包含 \`model_1000.pt\` 和 TensorBoard event 文件。当前仓库尚未发布两组标量曲线对比和原始 Action 差值统计；随机种子、并行环境数、源码版本及其他训练参数也仍需核对。因此，现阶段不声称加大惩罚后动作一定更平滑、机器人一定更稳定或速度跟踪一定更好。

[实验设计与参数快照](experiments/g1/reward_ablation/action_rate/README.md)

---

## 一、研究问题

### 奖励权重与动作平滑性

G1 的 Action Rate 项惩罚相邻策略时间步之间的动作变化：

\`\`\`python
sum((actions - last_actions) ** 2)
\`\`\`

该项对总奖励的贡献还会乘以配置中的奖励权重和环境时间步。因此，将权重从 \`-0.01\` 改为 \`-0.02\`，意味着在相同动作变化下，惩罚强度增加一倍。

实验假设是：更强的动作变化惩罚可能使策略输出更加平缓，但也可能让控制器对速度指令变化不够敏感。实验目的在于验证这种权衡，而不是预设修改后一定更好。

需要特别注意：\`Episode/rew_action_rate\` 已经包含奖励缩放。该值变得更负，并不能单独证明原始动作变化更大。若要直接比较平滑性，需要记录类似下面的指标：

\[
\operatorname{mean}\left(\|a_t-a_{t-1}\|_2^2\right)
\]

### 闭环速度指令跟踪

MuJoCo 实验在固定仿真时刻改变前进速度指令，并记录机器人机体坐标系下的实际前进速度。这样可以用时间序列分析策略响应，而不仅仅依赖仿真视频。

---

## 二、控制与评估链路

\`\`\`text
速度指令 Command
       |
       v
47 维 Observation
       |
       v
G1 循环策略（12 维 Action）
       |
       v
关节目标角度 = 默认角度 + 0.25 × Action
       |
       v
PD Controller（物理步频率）
       |
       v
MuJoCo 动力学仿真
       |
       v
机器人新状态
       |
       +---- 世界坐标系下的机身线速度
                         |
                         v
                  转换到机体坐标系
                         |
                         v
                    CSV 记录
                         |
                         +---- 下一次策略输入
\`\`\`

实验采用的时间尺度：

| 模块 | 参数 | 频率 |
|---|---:|---:|
| MuJoCo 物理步长 | 0.002 s | 500 Hz |
| 策略更新间隔 | 0.002 × 10 = 0.02 s | 50 Hz |
| PD 力矩计算 | 每个物理步 | 500 Hz |
| 速度数据记录 | 每次策略更新 | 50 Hz |

MuJoCo Free Joint 的平移速度在世界坐标系下。代码通过旋转矩阵将其转换到机体坐标系，再提取前向分量，与前向速度指令进行比较。

---

## 三、个人代码修改

| 文件 | 修改内容 | 目的 |
|---|---|---|
| \`deploy_mujoco.py\` | 按仿真时间结束、分段速度指令、机体坐标系速度测量、CSV 记录 | 量化策略的指令响应 |
| \`configs/g1.yaml\` | 设置 12 秒实验时长，使用导出的 G1 策略路径 | 固化本次实验配置，避免本机绝对路径 |
| \`plot_velocity.py\` | CSV 检查和可复现绘图 | 从原始数据生成跟踪曲线 |

当前仓库中的部署脚本是依据本地 WSL 文件整理出的**可移植版本**，不声称与本机原文件逐字节一致。原始工程仍保留在 \`/root/unitree_rl_gym\`。

经过对照，当前检查的 \`legged_gym/envs/g1/g1_config.py\` 与选定的官方基准没有差异，因此不将其列为个人原创修改。实验中的 \`-0.02\` 作为独立参数快照保存，原始配置恢复为 \`-0.01\`。

---

## 四、仓库结构

\`\`\`text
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
\`\`\`

---

## 五、复现 MuJoCo 实验

部署脚本从 Unitree RL Gym 上游源码中导入 \`legged_gym\`，因此需要在安装好相应 Isaac Gym、MuJoCo 依赖的环境中运行。

以下命令对应当前 WSL 目录布局：

\`\`\`bash
cd /root/unitree_rl_gym

PYTHONPATH=/root/unitree_rl_gym \\
python /root/Projects/unitree-rl-gym-g1-experiments/experiments/g1/mujoco_command_tracking/deploy_mujoco.py g1.yaml
\`\`\`

脚本会从本仓库的 \`configs/\` 目录读取配置。默认策略路径要求导出的 TorchScript 策略位于：

\`\`\`text
/root/unitree_rl_gym/logs/g1/exported/policies/policy_lstm_1.pt
\`\`\`

如果策略保存位置不同，请修改 \`configs/g1.yaml\`。机器人 XML 模型路径通过 \`LEGGED_GYM_ROOT_DIR\` 解析。

从仓库中的 CSV 重新生成曲线：

\`\`\`bash
python experiments/g1/mujoco_command_tracking/scripts/plot_velocity.py \\
  experiments/g1/mujoco_command_tracking/data/g1_velocity_log.csv \\
  --output experiments/g1/mujoco_command_tracking/figures/g1_velocity_tracking.png \\
  --no-show
\`\`\`

PPO 单因素实验的原始 TensorBoard event 文件和 checkpoint 暂未放入仓库。当前保留的是实验说明和参数快照；正式发布定量对比前，需要从原训练环境导出标量曲线。

---

## 六、局限与可复现性说明

- MuJoCo 速度指标来自一次 12 秒仿真，不代表多个随机种子、初始状态或外部扰动下的鲁棒性。
- CSV 按策略更新频率 50 Hz 采样，并非 500 Hz 物理步的完整状态记录。
- 0–4 s 区间包含机器人启动阶段的瞬态响应。
- Action Rate 实验已找到两组本地训练记录，但标量曲线对比和直接的原始动作平滑性测量仍待补充。
- 原始本地源码目录没有 \`.git\` 元数据。所选官方 commit 用于文件差异比较，不代表已经证明整个本地源码目录与该 commit 完全一致。
- Python、PyTorch、MuJoCo、Isaac Gym、RSL-RL 的精确版本及训练命令行参数仍需补充，见 [docs/environment.md](docs/environment.md)。

仓库不包含大型模型权重、虚拟环境、私人凭据或完整训练日志。

---

## 七、上游来源与许可证

- 上游项目：[unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)
- 文件对照基准版本：\`fb7514ad38fd7d0bb7761beda6c244befa61f9d6\`
- 上游许可证：BSD 3-Clause，已在 [THIRD_PARTY_LICENSES/UNITREE_RL_GYM_LICENSE.txt](THIRD_PARTY_LICENSES/UNITREE_RL_GYM_LICENSE.txt) 中保留声明。

本仓库独立维护，不代表宇树科技官方立场或背书。

## 相关项目

- [Unitree G1 源码精读与学习平台](https://github.com/SHini-CHi33/unitree-rl-gym-study)
- [π0.5 LoRA 微调与 LIBERO 闭环评测](https://github.com/SHini-CHi33/pi05-libero-closed-loop)
- [RL Insight Lab](https://github.com/SHini-CHi33/RL-insight-lab)
- [个人主页](https://shini-chi33.github.io/)

---

**项目方法：** 阅读源码 → 提出可检验假设 → 单因素修改 → 测量行为 → 同时报告证据与局限。
