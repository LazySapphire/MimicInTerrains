from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import matrix_from_quat, quat_apply, subtract_frame_transforms, yaw_quat

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def robot_anchor_ori_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)


def robot_anchor_lin_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, :3].view(env.num_envs, -1)


def robot_anchor_ang_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, 3:6].view(env.num_envs, -1)


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)


def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )

    return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)


def zero_observation(env: ManagerBasedEnv, dim: int) -> torch.Tensor:
    """返回固定维度的全零观测，用于占位或屏蔽特定输入。"""
    if dim <= 0:
        raise ValueError("dim must be positive.")
    return torch.zeros(env.num_envs, dim, device=env.device)


def terrain_heightmap(
    env: ManagerBasedEnv,
    command_name: str,
    forward_distance: float = 1.0,
    length: float = 1.5,
    resolution: int = 32,
) -> torch.Tensor:
    """获取机器人前向方形区域内的地形信息. """
    command: MotionCommand = env.command_manager.get_term(command_name)

    anchor_pos_w = command.robot_anchor_pos_w
    anchor_quat_w = command.robot_anchor_quat_w
    heading_quat = yaw_quat(anchor_quat_w)
    forward_ref = anchor_pos_w.new_tensor([1.0, 0.0, 0.0]).unsqueeze(0)
    forward_dir = quat_apply(heading_quat, forward_ref.expand(env.num_envs, -1))
    forward_xy = forward_dir[:, :2]
    forward_xy = forward_xy / (torch.norm(forward_xy, dim=1, keepdim=True) + 1.0e-6)
    right_xy = torch.stack([-forward_xy[:, 1], forward_xy[:, 0]], dim=1)

    center_xy = anchor_pos_w[:, :2] + forward_xy * float(forward_distance)

    points_per_axis = max(int(resolution), 1)
    half_size = 0.5 * float(length)
    coords = torch.linspace(
        -half_size, half_size, points_per_axis, device=anchor_pos_w.device, dtype=anchor_pos_w.dtype
    )
    grid_fwd, grid_right = torch.meshgrid(coords, coords, indexing="ij")
    grid_local = torch.stack([grid_fwd.reshape(-1), grid_right.reshape(-1)], dim=1)

    points_xy = (
        center_xy[:, None, :]
        + forward_xy[:, None, :] * grid_local[None, :, 0:1]
        + right_xy[:, None, :] * grid_local[None, :, 1:2]
    )
    points_xy = points_xy.reshape(-1, 2)

    # 调取地形信息检索接口
    heights = command._terrain_heights_at_xy(points_xy)
    points_per_env = grid_local.shape[0]
    if heights is None:
        fallback_z = getattr(env.scene, "env_origins", None)
        if fallback_z is None:
            fallback = anchor_pos_w[:, 2]
        else:
            fallback = fallback_z[:, 2]
        heights = fallback.repeat_interleave(points_per_env)
    else:
        misses = torch.isinf(heights)
        if torch.any(misses):
            fallback_z = getattr(env.scene, "env_origins", None)
            if fallback_z is None:
                fallback = anchor_pos_w[:, 2]
            else:
                fallback = fallback_z[:, 2]
            fallback = fallback.repeat_interleave(points_per_env)
            heights = heights.clone()
            heights[misses] = fallback[misses]

    return heights.view(env.num_envs, -1)
