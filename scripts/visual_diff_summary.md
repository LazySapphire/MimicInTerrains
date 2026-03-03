# MimicInTerrains 视觉相关差异总结（当前版本 vs 稳定备份）

## 1) 对比范围

- 当前版本根目录: `MimicInTerrains/`
- 稳定备份根目录: `../mimic_terrains_stable_bk/`
- 重点文件:
  - `source/whole_body_tracking/whole_body_tracking/utils/depth_vision_actor_critic.py`
  - `source/whole_body_tracking/whole_body_tracking/utils/heightmap_actor_critic.py`
  - `source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py`
  - `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/observations.py`
  - `source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py`

---

## 2) 网络结构与输入输出差异

### 2.1 `DepthVisionActorCritic` 对比

| 项目 | 当前版本 | 稳定备份 |
|---|---|---|
| Actor 输入 | `obs_groups["policy"]` 拼接；`depth_head/depth_back` 先经 `DepthEmbedding` 编码再拼接 | 相同 |
| Actor 深度编码 | Conv2d + BatchNorm2d + 激活 + FC | 相同 |
| Actor 输出 | `state_dependent_std=True` 时输出 `[N,2,num_actions]`（mean+std/log_std）；否则 `[N,num_actions]`（mean） | 相同 |
| Critic 输入 | 直接拼接 `obs_groups["critic"]` 原始 1D 观测；`heightmap` 不做 CNN 编码 | `heightmap` 在 critic 侧会做 `DepthEmbedding` 编码后再拼接 |
| Critic `heightmap` 参数 | 仅校验 `heightmap_size` 维度一致，不定义 `heightmap_image_shape/output_size/channels/...` | 有完整 `heightmap_image_shape/output_size/channels/kernel_sizes/strides` 参数 |

结论: 当前版本把 `DepthVisionActorCritic` 的 critic 从“高度图编码输入”改为“高度图扁平直接输入”。

### 2.2 `HeightmapActorCritic` 对比

| 项目 | 当前版本 | 稳定备份 |
|---|---|---|
| Actor 输入 | `obs_groups["policy"]` 中 `heightmap` 经 `HeightmapEmbedding` 编码后拼接 | 相同 |
| Heightmap 编码 | Conv2d(无 padding) + 激活 + FC | 相同 |
| `heightmap_force_zero_embedding` | 支持，输出强制置零 | 相同 |
| Critic 输入 | 直接拼接 `obs_groups["critic"]` 原始 1D 观测，不编码 heightmap | 相同 |
| 默认 `heightmap_output_size` | `64` | `32` |
| 额外校验 | 增加 actor/critic 中 `heightmap` 维度一致性检查 | 无该检查 |

---

## 3) 深度图参数与预处理差异

### 3.1 传感器与采样参数

| 项目 | 当前版本 | 稳定备份 |
|---|---|---|
| 深度图分辨率 | `DEPTH_IMAGE_WIDTH=32`, `DEPTH_IMAGE_HEIGHT=18` | 相同 |
| 视场角 | `DEPTH_FOVX_DEG=89.51`, `DEPTH_FOVY_DEG=58.29` | 相同 |
| 裁剪 ROI | `DEPTH_CROP_REGION=(H//2, 0, W//4, W//4)` | 相同 |
| 裁剪实现方式 | 通过 `_build_cropped_pinhole_pattern` 改等效内参（不是后处理裁剪） | 相同 |
| 相机深度裁剪 | `depth_clipping_behavior="max"`, `min_distance=0.1`, `max_distance=2.5` | 相同 |

### 3.2 `mdp.depth_image()` 预处理链路

默认链路两版本一致:

1. `nan_to_num`
2. `depth_range` 截断
3. 可选 `crop_region`
4. 可选 `resize_shape`（双线性）
5. 可选高斯模糊
6. 可选归一化到 `[0,1]`
7. 可选 flatten

关键差异如下:

| 项目 | 当前版本 | 稳定备份 |
|---|---|---|
| 头部 ObsTerm `depth_range` | `(1.2, 2.0)` | `(0.3, 2.5)` |
| 背部 ObsTerm `depth_range` | `(0.8, 1.6)` | `(0.3, 2.5)` |
| `depth < depth_min` 处理 | 置为 `depth_min` | 置为 `depth_max` |
| NaN/Inf 处理 | `nan/posinf->depth_max`, `neginf->depth_min` | 相同 |

---

## 4) 高度图参数与预处理差异

### 4.1 高度图采样参数（任务观测）

| 项目 | 当前版本 | 稳定备份 |
|---|---|---|
| 采样中心偏移 | `forward_distance=0.0` | 相同 |
| 采样区域边长 | `length=1.0` | 相同 |
| 分辨率 | `resolution=18` | 相同 |
| 输出维度 | `18*18=324`（扁平化） | 相同 |

### 4.2 `mdp.terrain_heightmap()` 处理逻辑

共同点:

- 在机器人朝向定义的方形区域采样地形高度。
- 输出定义为 `pelvis_z - ground_z`。
- 负值 `clamp(min=0.0)`。
- 控制步内使用缓存，避免重复计算。

差异:

| 项目 | 当前版本 | 稳定备份 |
|---|---|---|
| 地形采样失败值判定 | `~torch.isfinite(heights)` | `torch.isinf(heights)` |
| 最终数值兜底 | 增加 `nan_to_num`（NaN/Inf -> 0） | 无此兜底 |

---

## 5) 训练配置默认值差异（`rsl_rl_ppo_cfg.py`）

| 项目 | 当前版本 | 稳定备份 |
|---|---|---|
| `HeightmapActorCriticCfg.heightmap_output_size` | `64` | `32` |
| `DepthVisionActorCriticCfg.heightmap_image_shape` | 无（不再需要） | `(18, 18)` |
| `DepthVisionActorCriticCfg.heightmap_output_size` | 无（不再需要） | `64` |
| `DepthVisionActorCriticCfg.heightmap_channels/kernels/strides` | 无（不再需要） | `[16,32,32] / [5,3,3] / [2,2,1]` |
| `G1RoughPPORunnerCfg.max_iterations` | `25000 + 1` | `30000 + 1` |

---

## 6) 总结

- 深度策略主变化: 当前版本删除了 `DepthVisionActorCritic` 中 critic 侧的 `heightmap` CNN 编码，改为直接使用扁平特权高度图。
- 深度观测主变化: 当前版本将头/背相机的 `depth_range` 分别收窄，并把“过近值处理”从“置为最远”改为“置为最近”。
- 高度图主变化: 当前版本增强了 NaN/Inf 鲁棒性与维度一致性检查；`HeightmapActorCritic` 默认 embedding 维度从 `32` 提升到 `64`。
