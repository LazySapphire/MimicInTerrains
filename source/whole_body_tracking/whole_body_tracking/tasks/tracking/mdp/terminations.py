from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
from whole_body_tracking.tasks.tracking.mdp.rewards import _get_body_indexes
from whole_body_tracking.tasks.tracking.mdp.terrain_utils import get_flat_env_mask, get_flat_terrain_columns


def bad_anchor_pos(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return torch.norm(command.anchor_pos_w - command.robot_anchor_pos_w, dim=1) > threshold


def bad_anchor_pos_z_only(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return torch.abs(command.anchor_pos_w[:, -1] - command.robot_anchor_pos_w[:, -1]) > threshold


def bad_anchor_ori(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str, threshold: float
) -> torch.Tensor:
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    command: MotionCommand = env.command_manager.get_term(command_name)
    motion_projected_gravity_b = math_utils.quat_apply_inverse(command.anchor_quat_w, asset.data.GRAVITY_VEC_W)

    robot_projected_gravity_b = math_utils.quat_apply_inverse(command.robot_anchor_quat_w, asset.data.GRAVITY_VEC_W)

    return (motion_projected_gravity_b[:, 2] - robot_projected_gravity_b[:, 2]).abs() > threshold


def bad_motion_body_pos(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    body_indexes = _get_body_indexes(command, body_names)
    error = torch.norm(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes], dim=-1)
    return torch.any(error > threshold, dim=-1)


def bad_motion_body_pos_z_only(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    body_indexes = _get_body_indexes(command, body_names)
    error = torch.abs(command.body_pos_relative_w[:, body_indexes, -1] - command.robot_body_pos_w[:, body_indexes, -1])
    return torch.any(error > threshold, dim=-1)


def left_flat_terrain(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, flat_terrain_name: str = "flat"
) -> torch.Tensor:
    """当分配到 flat 地形的机器人进入非 flat 区域时终止。"""
    terrain = getattr(env.scene, "terrain", None)
    if terrain is None or terrain.cfg.terrain_generator is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    flat_cols = get_flat_terrain_columns(terrain, flat_terrain_name)
    if len(flat_cols) == 0:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    flat_env_mask = get_flat_env_mask(terrain, flat_cols)
    if flat_env_mask.numel() == 0:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    asset: Articulation | RigidObject = env.scene[asset_cfg.name]
    root_pos_w = asset.data.root_pos_w

    # 根据地形网格计算当前所在的行列索引
    size_x, size_y = terrain.cfg.terrain_generator.size
    num_rows = terrain.cfg.terrain_generator.num_rows
    num_cols = terrain.cfg.terrain_generator.num_cols
    row = torch.floor((root_pos_w[:, 0] + size_x * num_rows * 0.5) / size_x).to(torch.long)
    col = torch.floor((root_pos_w[:, 1] + size_y * num_cols * 0.5) / size_y).to(torch.long)

    in_bounds = (row >= 0) & (row < num_rows) & (col >= 0) & (col < num_cols)
    flat_cols_tensor = torch.tensor(flat_cols, device=root_pos_w.device, dtype=torch.long)
    col_is_flat = torch.isin(col, flat_cols_tensor)

    on_flat = in_bounds & col_is_flat
    # 只对分配到 flat 的环境生效
    return flat_env_mask & (~on_flat)


def nan_nonvisual_or_action(
    env: ManagerBasedRLEnv,
    policy_group: str = "policy",
    critic_group: str = "critic",
) -> torch.Tensor:
    """Terminate envs if non-visual observations or actions contain NaN/Inf."""
    device = env.device

    def _nonfinite_mask_from_tensor(tensor: torch.Tensor) -> torch.Tensor | None:
        if tensor.numel() == 0:
            return None
        if tensor.dim() == 0:
            return ~torch.isfinite(tensor).unsqueeze(0)
        if tensor.dim() == 1:
            return ~torch.isfinite(tensor)
        flat = tensor.view(tensor.shape[0], -1)
        return ~torch.isfinite(flat).all(dim=1)

    def _nonfinite_mask(data) -> torch.Tensor | None:
        if torch.is_tensor(data):
            return _nonfinite_mask_from_tensor(data)
        if isinstance(data, dict) or hasattr(data, "items"):
            mask = None
            for _, value in data.items():
                if not torch.is_tensor(value):
                    continue
                value_mask = _nonfinite_mask_from_tensor(value)
                if value_mask is None:
                    continue
                mask = value_mask if mask is None else (mask | value_mask)
            return mask
        return None

    nan_mask = None

    # 1) action NaN/Inf (from wrapper if available, otherwise from action_manager)
    action_mask = getattr(env, "_nan_action_mask", None)
    if torch.is_tensor(action_mask):
        nan_mask = action_mask.to(device)
        env._nan_action_mask = None
    else:
        actions = getattr(getattr(env, "action_manager", None), "_action", None)
        if torch.is_tensor(actions):
            action_mask = _nonfinite_mask_from_tensor(actions)
            if action_mask is not None:
                nan_mask = action_mask if nan_mask is None else (nan_mask | action_mask)

    # 2) non-visual observations (policy/critic groups)
    if hasattr(env, "observation_manager"):
        obs_manager = env.observation_manager
        for group in (policy_group, critic_group):
            if group not in obs_manager.active_terms:
                continue
            group_obs = obs_manager.compute_group(group)
            group_mask = _nonfinite_mask(group_obs)
            if group_mask is None:
                continue
            nan_mask = group_mask if nan_mask is None else (nan_mask | group_mask)

    if nan_mask is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=device)
    return nan_mask.to(dtype=torch.bool, device=device)
