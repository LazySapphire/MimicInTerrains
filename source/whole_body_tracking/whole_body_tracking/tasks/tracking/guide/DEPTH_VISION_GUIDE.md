# 深度视觉训练改造说明（actor 深度 / critic 特权地形）

本文档描述本次在 `MimicInTerrains` 中落地的深度视觉方案，目标是：

- actor 使用“单帧深度图”作为视觉输入；
- critic 保留“地形特权信息（heightmap）”输入，以保证训练稳定性；
- 深度相机参数与处理流程对齐 instinctlab（去掉历史帧）。

---

## 1. 总体设计

### 1.1 观测分工

- `policy`（actor 主体）：本体状态等低维观测；
 - `depth_head` / `depth_back`（actor 视觉）：头/背单帧深度图，经各自 CNN 编码后与 `policy` 拼接；
- `critic`（critic 主体）：原有特权状态；
- `heightmap`（critic 特权地形）：保持原有地形高程图逻辑，不给 actor 用。

最终通过 runner 自动配置为：

 - actor 组：`["policy", "depth_head", "depth_back"]`
- critic 组：`["critic", "heightmap"]`

### 1.2 深度相机策略

采用 grouped raycast 深度相机（`GroupedRayCasterCameraCfg`），并显式将机器人自身 mesh 纳入射线碰撞集合，以支持动态自遮挡：

- `mesh_prim_paths=["/World/ground/", "/World/envs/env_.*/Robot/(?!.*torso_link).*"]`

这样会保留一定自遮挡效果，更接近真实机载深度传感器的视野表现。

---

## 2. 深度相机参数（对齐 instinctlab Parkour）

在 `tracking_env_cfg.py` 中新增 `scene.depth_camera_head` / `scene.depth_camera_back`，关键参数：

**头部相机**
- 挂载：`torso_link`
- 位姿：
  - `pos=(0.0487988662332928, 0.01, 0.4378029937970051)`
  - `rot=(0.9135367613482678, 0.004363309284746571, 0.4067366430758002, 0.0)`
  - `convention="world"`
- FOV 与分辨率：
  - `fovx=89.51°`
  - `fovy=58.29°`
  - `width=32, height=18`
- 输出：`distance_to_image_plane`
- 距离范围：`[1.2, 2.0]（头部）/ [0.8, 1.6]（背部）`
- clipping：`depth_clipping_behavior="max"`
- 更新周期：与控制周期一致（`sim.dt * decimation`）
- debug 可视化：GUI 运行保持开启，`--headless` 时由训练/推理脚本自动关闭。

**背部相机**
- 挂载：`torso_link`
- 位姿：
  - `pos=(-0.09, -0.01, 0.0235)`
  - `rot=(-0.924, 0.0, 0.383, 0.0)`
  - `convention="world"`
- 其余参数与头部相机一致

---

## 3. 深度处理链（单帧，无历史）

`mdp.depth_image()` 的处理顺序为：

1. 读取 `distance_to_image_plane`；
2. 无效值处理与裁剪（对齐 `max` clipping 行为）：
   - `nan/inf` 映射到 `depth_max`
   - 小于 `depth_min` 的值映射到 `depth_min`
   - clamp 到 `[depth_min, depth_max]`
3. `depth_normalization`：按 `[1.2, 2.0]`（头部）/ `[0.8, 1.6]`（背部）归一化到 `[0,1]`；
4. flatten 输出（默认 `18x32=576` 维）。

> 说明：为避免裁剪后再 resize 造成 4x raycast 开销，当前通过**调整相机内参**
> 直接“看向”原图的中间下部 1/4 区域（等效裁剪），输出仍保持 `18x32`。

> 本次明确不保留历史帧（不做 stack / delay）。

---

## 4. 策略网络改造

新增 `DepthVisionActorCritic`（actor 双深度编码器 + critic 直接使用扁平 heightmap）：

- 文件：`source/whole_body_tracking/whole_body_tracking/utils/depth_vision_actor_critic.py`
- 核心：`DepthImageEncoder` + `DepthEmbedding`
- 默认深度编码器参数：
  - `depth_channels=[16, 32, 32]`
  - `depth_kernel_sizes=[5, 3, 3]`
  - `depth_strides=[2, 2, 1]`
  - `depth_output_size=64`
- 头/背深度编码器独立（不共享权重）。

critic 侧 heightmap **不做 CNN 编码**，直接使用扁平化输入拼接进入 critic MLP。

深度卷积网络结构：

- channels: `[16, 32, 32]`
- kernels: `[5, 3, 3]`
- strides: `[2, 2, 1]`
- embedding: 深度 `64`
- padding: Same（k=5→pad=2；k=3→pad=1）
- 每层：`Conv -> Norm -> ReLU`

高度图语义：

- 输出为 `pelvis_z - ground_z`，负值截断为 0

---

## 5. 训练配置与 runner 对齐

### 5.1 策略配置

- `rsl_rl_ppo_cfg.py` 新增 `DepthVisionActorCriticCfg`
- 默认 `class_name="DepthVisionActorCritic"`

### 5.2 任务模式开关

`terrain_env_cfg.py` 新增：

- `visual_depth_mode: "off" | "on"`

语义：

- `off`：移除 `depth_head/depth_back` 观测组并关闭两路深度相机；
- `on`：正常采集与处理深度图。

### 5.3 runner 自动分组

`my_on_policy_runner.py` 新增 `_configure_depth_vision_policy()`：

- 自动将 actor 配置为 depth 输入；
  - 从 policy 组移除 `heightmap`
  - 加入 `depth_head` 与 `depth_back`
- 自动将 critic 配置为地形特权输入；
  - 保留/加入 `heightmap`
- 自动对齐 `depth_head_size` / `depth_back_size` 与实际环境观测维度。
- 自动对齐 `heightmap_size`。
  
如需调整 critic 对 heightmap 的处理方式，请直接修改策略实现（当前为“扁平化直接输入”）。

---

## 6. ONNX 导出兼容

`exporter.py` 新增 `_OnnxDepthActorWrapper`：

- 导出时会在 forward 内执行 depth embedding；
- 确保离线推理路径与训练路径一致（组切分、编码、归一化一致）。

---

## 7. 已修改文件清单

- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py`
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/observations.py`
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/terrain_env_cfg.py`
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py`
- `source/whole_body_tracking/whole_body_tracking/utils/depth_vision_actor_critic.py`（新增）
- `source/whole_body_tracking/whole_body_tracking/utils/my_on_policy_runner.py`
- `source/whole_body_tracking/whole_body_tracking/utils/exporter.py`
- `source/whole_body_tracking/whole_body_tracking/utils/depth_video_recorder.py`
- `scripts/rsl_rl/train.py`
- `scripts/rsl_rl/play.py`
- `scripts/train.sh`
- `scripts/play.sh`

---

## 8. 深度视频录制（env0）

新增 `--depth_video` 开关：

- 训练：`scripts/rsl_rl/train.py --depth_video`
- 推理：`scripts/rsl_rl/play.py --depth_video`

录制内容为 env0 的两路深度图（头/背），保存路径：

```
<log_dir>/depth_videos/
```

其中 `<log_dir>` 即模型目录（训练 run 目录或 play 的模型目录）。

---

## 9. 备注

- 本次改造依赖本项目内置的 `GroupedRayCasterCameraCfg`（移植自 instinctlab grouped raycaster）。
- 由于当前开发环境未安装 IsaacLab，未执行端到端仿真验证；建议在你的训练机先做一轮 2~5k iterations 的烟囱测试确认吞吐和显存。
