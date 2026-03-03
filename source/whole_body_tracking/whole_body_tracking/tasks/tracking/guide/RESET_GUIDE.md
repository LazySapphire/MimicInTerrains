# Reset Guide

本文档说明当前项目在训练/推理中如何重置环境状态，包括地形、参考动作帧与机器人状态。

## 1. Reset 触发入口
常见触发途径：
- 回合终止（termination 条件满足）。
- NaNGuard 检测到非视觉输入或动作输出异常（详见 `NAN_GUIDE.md`）。

## 2. Reset 执行流程（高层）
1. 环境层调用 `env.reset(env_ids)`。
2. `EventManager` 以 `mode="reset"` 执行配置中的 reset 事件。
3. 各类 Manager（commands / actions / observations）刷新内部状态。

> 说明：项目当前使用自定义 `EventCfg`，reset 事件由其显式配置。

> 说明：NaN 异常由 termination 机制触发 reset（并在训练循环中对异常 step 做 `nan_to_num` 处理）。

## 3. 重置地形（Terrain）
- 当前使用 `BalancedTerrainImporter` 初始化地形分配。
- 新增 reset 事件：
  - 对非 flat 环境，在每次 reset 时随机采样一个**非平面**地形块（列）与等级（行）。
  - flat 环境保持在 flat 地形上，不参与重采样。
- 实现位置：
  - `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/events.py`
  - 事件配置：`source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py`

## 3.1 课程地形机制（Curriculum）
- 训练开始只开放最低等级（level=0）。
- 当 `Episode_Termination/time_out > 0.5` 且最近 `500` 个 learning iteration 内未升级时，地形等级 +1。
- 升级不再由固定迭代间隔直接触发，而是由训练表现 + 冷却窗口共同决定。
- reset 时仅在已开放等级范围内随机采样非平面地形。
- 课程等级变化会打印日志（learning iteration、新等级、time_out 值、cooldown）。

实现位置：
- 课程项配置：`source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py`
- 课程逻辑：`source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/curriculums.py`
- 依赖训练器每个 iteration 注入 `learning_iteration` 与最近 episode 的 `Episode_Termination/time_out`：
  - `source/whole_body_tracking/whole_body_tracking/utils/my_on_policy_runner.py`

## 4. 重置参考动作帧（Motion Time Step）
`MotionCommand.reset()` 会触发命令重采样：
- `motion_random_start=True`：reset 后会重新采样参考动作时间戳（支持自适应采样）。
- `motion_random_start=False`：reset 后固定回 `_motion_start_index`。

实现位置：
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py`
- `IsaacLab` 命令基类：`/home/hypnos/IsaacLab/source/isaaclab/isaaclab/managers/command_manager.py`

## 5. 重置机器人状态（Robot State）
机器人初始姿态与速度在 reset 时由 `IsaacLab` 事件系统与资产默认状态共同决定。
当前项目的 reset 事件中不直接改写机器人初始状态，但会在启动阶段执行若干随机化：
- 刚体材质随机化（`randomize_rigid_body_material`）
- 关节默认角度扰动（`randomize_joint_default_pos`）
- COM 随机化（`randomize_rigid_body_com`）

对应配置见：
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py`（`EventCfg`）

## 6. 相关参考
- NaN 处理策略：`source/whole_body_tracking/whole_body_tracking/tasks/tracking/guide/NAN_GUIDE.md`
- 地形系统说明：`source/whole_body_tracking/whole_body_tracking/tasks/tracking/guide/TERRAIN_GUIDE.md`

## 7. 备注与潜在注意事项
- 课程升级由训练循环驱动（按 learning iteration 触发），与环境是否 reset 无关。
- 若使用非标准训练入口，请确保设置 `env.learning_iteration` 并调用 `curriculum_manager.compute()`，否则课程不会推进。
- 若地形配置中不包含 `"flat"` 子地形，非平面随机化会将所有环境视为非平面处理。
- `adapt_ref_height` 场景下，reset 初始化高度必须基于本次重采样结果，不能依赖 reset 当下的 `robot.data`（该时刻可能尚未 `sim.forward()`，仍是旧地形状态）。
