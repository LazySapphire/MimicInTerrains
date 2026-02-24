# 视觉输入（高程图）说明（历史方案）

> 更新说明：当前项目已新增“深度视觉 actor + 高程图 critic 特权”的主方案。  
> 请优先参考：`source/whole_body_tracking/whole_body_tracking/tasks/tracking/guide/DEPTH_VISION_GUIDE.md`。  
> 本文档保留用于记录旧版“heightmap 作为视觉输入”的实现细节。

本文档汇总高程图观测与其在策略中的卷积处理方式，便于后续调参与维护。

## 索引

- 1. 高程图观测定义：范围、分辨率与查询逻辑
- 2. 观测项接入：独立观测组与运行时拼接
- 3. 策略侧卷积编码：CNN 结构与拼接策略
- 4. 配置入口：环境开关与策略参数
- 5. 导出与保存：pt/onnx 是否包含视觉编码器
- 6. Debug 可视化：环境 0 的红色点云

## 1. 高程图观测定义

- **几何范围**：以机器人前向方向上距离 `C`（默认 1.0m）处的点为中心，采样边长 `L`（默认 1.5m）的正方形区域。
- **方向对齐**：正方形边平行/垂直于机器人前向向量（仅使用 yaw，忽略 roll/pitch）。
- **分辨率**：默认 `18 x 18`，输出为扁平化的 `324` 维向量。
- **高度查询路径**：复用 `MotionCommand._terrain_heights_at_xy()`，优先走 heightfield / 缓存，回退到 raycast。
- **缓存精度**：地形高度缓存分辨率已提升到 `1cm`（更尖锐的地形变化）。
- **高度语义**：当前输出为 `pelvis_z - ground_z` 的相对高度差图（pelvis 在地面上方时为正值，负值被截断为 0）。
- **越界与失败回退**：若查询失败或越界，回退到环境原点高度。
- **更新频率**：与控制周期一致（每个控制步计算一次，高频调用会复用缓存）。

对应实现：
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/observations.py`
  - `terrain_heightmap()`

## 2. 观测项接入

高程图作为 **独立观测组** 接入（避免在 policy 观测中切片）：
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py`
  - `ObservationsCfg.HeightmapCfg.terrain_heightmap`
  - 默认参数：
    - `forward_distance = 1.0`
    - `length = 1.5`
    - `resolution = 18`

运行时会将该组加入 policy 观测集合：
- `source/whole_body_tracking/whole_body_tracking/utils/my_on_policy_runner.py`
  - `_configure_heightmap_policy()` 会把 `heightmap` 组追加到 `obs_groups["policy"]`
  - 若 `visual_heightmap_use_task_mode=False`，则按策略配置决定是否追加，并做一致性校验

> 说明：policy 的输入拼接顺序由 `obs_groups["policy"]` 决定，
> 因此无需手动维护高程图在扁平 obs 中的切片位置。

## 3. 策略侧卷积编码

为高程图增加卷积编码器并输出 64 维向量，作为 policy 输入的一部分：
- `source/whole_body_tracking/whole_body_tracking/utils/heightmap_actor_critic.py`
  - `HeightmapActorCritic`：自定义策略网络
  - `HeightmapEncoder`：卷积编码器
  - 默认结构：
    - `channels = [16, 16]`
    - `kernel_sizes = [3, 3]`
    - `strides = [1, 1]`
    - `output_size = 64`

**拼接策略**：
- 高程图组先经 `HeightmapEncoder` 输出 64 维向量。
- 再与其它 policy 观测组拼接，输入 Actor MLP。

**critic 侧处理**：
- 若 critic 也包含 `heightmap` 观测组，则直接使用扁平化 heightmap 输入（不做 CNN 编码）。

**模式控制**：
- 当 `visual_heightmap_mode="zero"` 时，policy 端启用 `heightmap_force_zero_embedding`：
  - 编码器仍参与前向与导出，但输出向量被置零，梯度为 0，参数不更新。

## 4. 配置入口

默认使用带高程图编码器的策略配置：
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py`
  - `HeightmapActorCriticCfg`
  - 可调参数：
    - `heightmap_size`
    - `heightmap_output_size`
    - `heightmap_channels`
    - `heightmap_kernel_sizes`
    - `heightmap_strides`
    - `heightmap_force_zero_embedding`

视觉高程图模式在环境配置中控制：
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/terrain_env_cfg.py`
  - `visual_heightmap_mode = "off" | "zero" | "on"`
  - 含义：
    - `off`: 直接移除高程图观测组（policy 不接收该视觉输入）。
    - `zero`: 高程图观测项用全零占位（`mdp.zero_observation`），policy 端输出全零 embedding，编码器梯度为 0、参数不更新。
    - `on`: 正常计算高程图并编码参与训练。

视觉模式由任务还是策略配置决定：
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py`
  - `visual_heightmap_use_task_mode = True | False`（默认 True）
  - 含义：
    - `True`: 由任务的 `visual_heightmap_mode` 驱动策略侧开关（追加/移除组、置零 embedding、同步维度）。
    - `False`: 由策略配置（policy config）决定是否启用视觉；仅做一致性校验，不覆盖策略参数。
  - 典型用法：
    - 平地预训练：`visual_heightmap_use_task_mode=True` 且 `visual_heightmap_mode="zero"`。
    - 粗糙地形继续训练：保持默认 `True`，切换任务到 rough 即自动启用视觉。
    - 想让策略自己决定是否置零：设置 `visual_heightmap_use_task_mode=False`，并在策略配置中手动设置
      `heightmap_force_zero_embedding=True/False`。

## 5. 导出与保存

- **训练保存的 `model_*.pt`**：包含完整策略网络参数，视觉启用时会包含编码器（`off` 模式不包含）。
- **`play.py` 导出的 ONNX**：通过自定义导出器将视觉编码器与 Actor 一并导出（`off` 模式不包含；`zero` 模式仍包含编码器）。
  - `source/whole_body_tracking/whole_body_tracking/utils/exporter.py`

## 6. Debug 可视化

在启用 IsaacLab 窗口（GUI）时，可视化 env0 的高程图采样点：
- **表现形式**：每个采样点用红色小球显示，形成与高程图一致的点云。
- **触发条件**：仅在 `env.sim.has_gui()` 为 True 时更新（Headless 模式不会绘制）。
- **运行时开关**：`scripts/rsl_rl/train.py` 与 `scripts/rsl_rl/play.py` 会在 `--headless` 时自动关闭 debug_vis，GUI 运行则保持开启。
- **注意事项**：`visual_heightmap_mode` 为 `off/zero` 时不会执行高程图采样，因此无可视化输出。
- **实现位置**：
  - `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/observations.py`
    - `_debug_visualize_heightmap()` / `_get_heightmap_debug_visualizer()`
  - `source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py`
    - `ObservationsCfg.HeightmapCfg.terrain_heightmap.params`
- **可调参数**：
  - `debug_vis`：是否启用绘制
  - `debug_env_id`：渲染的环境编号（默认 0）
  - `debug_radius`：小球半径（默认 0.02）
