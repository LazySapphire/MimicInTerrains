# NaN Handling Guide

This document describes how the project detects, guards, and recovers from NaN/Inf during training and inference.

## 1. Runtime NaN Guard (Primary Safety Net)
Training and inference wrap the VecEnv with a NaN guard:
- `scripts/rsl_rl/train.py`: `NaNSafeVecEnvWrapper`
- `scripts/rsl_rl/play.py`: `NaNSafeVecEnvWrapper`
- Implementation: `source/whole_body_tracking/whole_body_tracking/utils/nan_safe_env.py`

Behavior summary:
- If actions contain NaN/Inf: log the event, optionally zero the actions, and mark those envs for termination.
- If non-visual observations or rewards contain NaN/Inf: log the event and mark those envs for termination.
- If visual-only observations (depth/heightmap) contain NaN/Inf: log a warning, zero them via `nan_to_num`, and continue running.
- If NaN action/input events exceed thresholds: optionally raise an error to surface the root cause.
Note: termination is now handled through the regular termination pipeline (see `TerminationsCfg`), not direct resets inside the wrapper.

Config via environment variables (see `NaNGuardConfig.from_env()` for defaults):
- `WBT_NAN_RAISE`: raise on excess NaN events (default off)
- `WBT_NAN_RESET`: reset env on NaN/Inf
- `WBT_NAN_ZERO_ACTION`: zero actions when NaN/Inf appears
- `WBT_NAN_MAX_TOTAL`: max total NaN events
- `WBT_NAN_MAX_WINDOW`: max NaN reset events per window
- `WBT_NAN_WINDOW_STEPS`: window length in steps
- `WBT_NAN_LOG_EVERY`: logging frequency
- `WBT_NAN_LOG_POS_MAX`: max number of non-finite indices to log per tensor

Logging:
- Console warnings with step counts and env ids.
- `nan_guard.log` under `log_dir` with detailed first-event summaries.
- First-event summaries also include the indices of non-finite entries per tensor (capped by `WBT_NAN_LOG_POS_MAX`).
- Training loop will sanitize non-finite step data and attach `nan_drop_mask` to `extras` for logging.

## 2. Policy-Side Numerical Guards
When building `Normal(mean, std)`, policy code sanitizes `mean/std` with `nan_to_num` and clamping:
- `source/whole_body_tracking/whole_body_tracking/utils/heightmap_actor_critic.py`
- `source/whole_body_tracking/whole_body_tracking/utils/depth_vision_actor_critic.py`

## 3. Observation-Side Guards
- Depth observations: `depth_image()` maps NaN/Inf to the configured `depth_range` bounds. Source: `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/observations.py`.
- Terrain heightmap (critic privileged input): `terrain_heightmap()` replaces invalid values and applies `nan_to_num(..., nan=0.0, posinf=0.0, neginf=0.0)` to ensure critic inputs stay finite. Source: `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/observations.py`.

## 4. Terrain NaN/Inf Risk
Terrain height queries `_terrain_heights_at_xy()` can return non-finite values (e.g., cache/raycast misses or invalid heightfield data).
Current handling:
- Any **non-finite** terrain height (NaN/Inf) is treated as a miss and replaced by `env_origins` or anchor height.
- `terrain_heightmap()` applies a final `nan_to_num` so critic inputs remain finite.
- `adapt_ref_height` marks residuals invalid if the fitted terrain heights are non-finite, preventing propagation.

References:
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py`
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/terrain_utils.py`
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/guide/TERRAIN_GUIDE.md`

## 5. Summary
- Action NaN/Inf and non-visual input NaN/Inf trigger per-env termination (enabled by default).
- Repeated NaN/Inf within thresholds will terminate training to expose the root cause.
- Visual-only input NaN/Inf are zeroed and training continues.
- Depth and terrain inputs are sanitized before reaching the policy/critic.

## 6. Debugging Checklist
- Inspect `nan_guard.log` for the first-event summary (actions vs obs vs rewards).
- If `obs.critic` has non-finite values, first verify terrain-related inputs are finite and that `adapt_ref_height` is not propagating bad residuals.
- If needed, temporarily relax `WBT_NAN_*` limits to gather more diagnostics (not recommended long-term).
