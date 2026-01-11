# GUIDE_adapt_ref_height

This document tracks the step-by-step design for the "adapt reference height" feature.

## Goal
- Compute CoM (center of mass) XY position and XY velocity.
- Use Capture Point (CP) during each command cycle (motion resample).
- Enable for Rough config, disable for Flat config.

## Step 1 (done)
- CoM XY is computed from per-body CoM positions weighted by per-body mass.
- Per-body masses are cached per environment and refreshed on resample when needed.
- CoM XY velocity uses mass-weighted `body_com_vel_w` (instantaneous COM velocity).
- CP formula: `r_cp_xy = r_com_xy + (alpha / omega) * v_com_xy`.
- `omega = sqrt(g / z_c)`, where `z_c = clip(z_com - z_terr_ref, z_min, z_max)`.
- Defaults: `z_min = 0.35`, `z_max = 1.0`, `z_terr_ref` default 0 until updated later.

## Step 2 (done)
- Added foot support weight computation based on vertical contact forces.
- Formula:
  - `lambda_r = c + (1 - 2c) * FzR / (FzL + FzR + epsilon)`
  - `lambda_l = 1 - lambda_r`
- Defaults: `epsilon = 0.001`, `single_support_min_weight (c) = 0.1`.
- Default foot body names: `left_ankle_roll_link`, `right_ankle_roll_link`.
- Forces use `ContactSensor.data.net_forces_w` (world frame) and take Z component.

## Step 3 (done)
- Added distance-based weights from foot XY positions to CP.
- Formula:
  - `d_R = |p_R_xy - r_cp_xy|`, `d_L = |p_L_xy - r_cp_xy|`
  - `s_R = 1 / (d_R + d0)`, `s_L = 1 / (d_L + d0)`
  - `w_R = c + (1 - 2c) * s_R / (s_L + s_R + epsilon)`
  - `w_L = 1 - w_R`
- Defaults: `d0 = 0.05`, `min_distance_weight (c) = 0.1`.
- Foot positions come from `asset.data.body_pos_w` and use XY components.

## Step 4 (done)
- Added fusion weights between support and distance terms.
- Formula:
  - `w_R = eta * w_sup_R + (1 - eta) * w_dist_R`
  - `w_L = 1 - w_R`
- Default: `eta = 0.7`.

## Step 5 (done)
- Added local plane fit for foot projection height from terrain height map.
- Sampling: fixed-radius offsets around the foot projection point.
- Plane model: `z = A x + B y + C`, solved by least squares with small regularization.
- Defaults: `radius = 0.05`, `num_samples = 10`, `reg = 1e-6`.

## Step 6 (done)
- Added weighted reference terrain height and height residual.
- Formula:
  - `z_terr_ref = w_R * z_R + w_L * z_L`
  - `delta_h = z_terr_ref - z_nom`
- Default: `z_nom = 0`.
- Added first-order low-pass filter for height residual:
  - `H_f(t) = H_f(t-dt) + gamma * (delta_h - H_f(t-dt))`
  - Default: `gamma = 0.8` (fixed).

## Step 7 (done)
- Apply filtered height residual to sampled reference trajectory height.
- Implementation: when adapt_ref_height is enabled, use height residual as the only height offset.
- On reset, initialize `z_terr_ref` from the anchor-projected terrain height (not 0) to keep consistency.

## Full Plan and Status
- Step 1: compute CP from CoM. (done)
- Step 2: compute support weights from foot contact forces. (done)
- Step 3: compute distance weights from foot XY distance to CP. (done)
- Step 4: fuse weights by a chosen rule. (done)
- Step 5: compute per-foot reference terrain height from foot ground-projection. (done)
- Step 6: weight heights to get a single reference height residual. (done)
- Step 7: apply height residual to reference trajectory. (done)

## Code Touchpoints
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py`
  - Stores body masses per env and computes CoM + CP at resample.
  - New config flags for adapt_ref_height/CP params.
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/adapt_ref_height.py`
  - `compute_foot_support_weights` provides lambda_L/lambda_R.
  - `get_foot_contact_forces_z` reads foot Fz from contact sensor.
  - `compute_distance_weights` provides distance-based weights.
  - `get_foot_positions_xy` reads foot XY positions from the robot.
  - `fit_plane_heights_at_xy` fits local plane heights from the height map.
  - `compute_reference_height_and_residual` outputs reference height and residual.
  - `lowpass_height_residual` provides filtered residual.
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/terrain_env_cfg.py`
  - Rough: enable CP and set `capture_point_height`.
  - Flat: disable CP.
