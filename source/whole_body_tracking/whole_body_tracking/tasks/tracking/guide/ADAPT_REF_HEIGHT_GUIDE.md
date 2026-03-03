# 参考轨迹高度自适应（adapt_ref_height）说明

本文档总结 `adapt_ref_height` 功能的设计、公式与参数配置，风格参考 `TERRAIN_GUIDE.md`。

## 1. 配置入口与整体流程

**主要配置位置**
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py`
  - `MotionCommandCfg` 中的开关与参数：`adapt_ref_height`、CP/脚部/传感器设置等。
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/terrain_env_cfg.py`
  - Rough 环境默认启用 `adapt_ref_height`，Flat 环境关闭。

**主要运行逻辑**
- `commands.py` 的 `MotionCommand._update_command()` 在每个环境步更新参考轨迹。
- 若 `adapt_ref_height=True`：
  - 每个环境步更新“参考地形高度与高度残差”。
  - 残差用于更新参考轨迹的高度偏置（替代原始地形高度投影）。

## 2. 关键公式与计算步骤

### 2.1 质心与 Capture Point (CP)

- 质心位置与速度：对所有 body 的 CoM 做质量加权。
- CP 公式：

```
r_cp_xy = r_com_xy + (alpha / omega) * v_com_xy
omega = sqrt(g / z_c)
z_c = clip(z_com - z_terr_ref, z_min, z_max)
```

### 2.2 支撑权重（基于垂直接触力）

```
lambda_R = c + (1 - 2c) * FzR / (FzL + FzR + epsilon)
lambda_L = 1 - lambda_R
```

### 2.3 距离权重（基于 CP 距离）

```
d_R = |p_R_xy - r_cp_xy|, d_L = |p_L_xy - r_cp_xy|
s_R = 1 / (d_R + d0), s_L = 1 / (d_L + d0)
w_R_dist = c + (1 - 2c) * s_R / (s_L + s_R + epsilon)
w_L_dist = 1 - w_R_dist
```

### 2.4 权重融合

```
w_R = eta * w_sup_R + (1 - eta) * w_dist_R
w_L = 1 - w_R
```

### 2.5 脚投影高度（高度图邻域平面拟合）

- 以脚投影点为中心，半径 r 内采样 N 个点。
- 平面模型：`z = A x + B y + C`，最小二乘解：

```
theta = (X^T X + lambda I)^-1 X^T h
z_j = A x_j + B y_j + C
```

### 2.6 参考地形高度与残差

```
z_terr_ref = w_R * z_R + w_L * z_L
delta_h = z_terr_ref - z_nom
```

### 2.7 残差低通

```
H_f(t) = H_f(t-dt) + gamma * (delta_h - H_f(t-dt))
```

### 2.8 参考轨迹高度修正

- 启用 `adapt_ref_height` 时：
  - **使用残差作为唯一高度偏置**更新参考轨迹高度。
  - 不再叠加 anchor 的投影地形高度，避免突变与二次偏置。
- 环境 reset 时：
  - 将 `z_terr_ref` 初始化为本次重采样命令写入的地形高度（`_ground_height_current`），保证与当前 reset 地形一致。
  - 残差初始化为 `z_terr_ref - z_nom`。

## 3. 参数默认值

**CP 与高度相关**
- `capture_point_alpha`: 1.0
- `capture_point_gravity`: 9.81
- `capture_point_z_min`: 0.35
- `capture_point_z_max`: 1.0
- `capture_point_nominal_terrain_height (z_nom)`: 0.0

**支撑/距离权重**
- `DEFAULT_SINGLE_SUPPORT_MIN_WEIGHT (c)`: 0.1
- `DEFAULT_MIN_DISTANCE (d0)`: 0.05
- `DEFAULT_MIN_DISTANCE_WEIGHT (c)`: 0.1
- `DEFAULT_SUPPORT_DISTANCE_BLEND (eta)`: 0.7
- `DEFAULT_EPSILON`: 1e-3

**平面拟合**
- `DEFAULT_PLANE_FIT_RADIUS (r)`: 0.05
- `DEFAULT_PLANE_FIT_SAMPLES (N)`: 10
- `DEFAULT_PLANE_FIT_REG (lambda)`: 1e-6

**残差低通**
- `DEFAULT_HEIGHT_RESIDUAL_GAMMA`: 0.8

**脚与传感器**
- `adapt_ref_height_contact_sensor`: `"contact_forces"`
- `adapt_ref_height_left_foot_body_name`: `"left_ankle_roll_link"`
- `adapt_ref_height_right_foot_body_name`: `"right_ankle_roll_link"`

## 4. 关键接口与函数

**核心模块**
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/adapt_ref_height.py`
  - `get_foot_contact_forces_z`
  - `get_foot_positions_xy`
  - `compute_foot_support_weights`
  - `compute_distance_weights`
  - `compute_fused_weights`
  - `fit_plane_heights_at_xy`
  - `compute_reference_height_and_residual`
  - `lowpass_height_residual`

**主流程**
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py`
  - `_update_adapt_ref_height()`：计算 CP、权重、参考高度与残差
  - `_update_ground_heights()`：应用残差更新参考轨迹高度
  - `_resample_command()`：应用残差修正重采样 root 高度

## 5. 使用注意事项

1. **地形高度查询统一入口**  
   平面拟合高度使用 `MotionCommand._terrain_heights_at_xy()`，优先走 heightfield/缓存，再回退 raycast。

2. **reset 一致性**  
   reset 时应优先使用本次 `_resample_command()` 计算得到的地形高度初始化 `z_terr_ref`，避免读取未 `sim.forward()` 的机器人旧状态导致高度错位。

3. **高度偏置互斥**  
   启用 `adapt_ref_height` 后，仅使用残差作为高度偏置，不再叠加 anchor 的投影高度。

4. **非有限值兜底**  
   如果 `z_l/z_r` 或 `z_ref/delta_h` 出现 NaN/Inf，则该环境的高度残差会被标记为无效（`_height_residual_valid=False`），
   并回退为零残差使用，避免将非有限值传播到 `anchor_pos_w`。
