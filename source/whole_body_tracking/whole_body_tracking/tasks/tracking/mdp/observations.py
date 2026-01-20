from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import SPHERE_MARKER_CFG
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


def _get_heightmap_debug_visualizer(env: ManagerBasedEnv, radius: float) -> VisualizationMarkers:
    """创建或复用高程图可视化器（红色小球）。"""
    visualizer = getattr(env, "_heightmap_debug_visualizer", None)
    if visualizer is not None:
        return visualizer
    cfg = SPHERE_MARKER_CFG.replace(prim_path="/Visuals/Heightmap/points")
    # 调整球体半径，避免遮挡过多视觉内容。
    cfg.markers["sphere"].radius = float(radius)
    # 明确设为红色（与默认一致，避免外部配置覆盖）。
    cfg.markers["sphere"].visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0))
    visualizer = VisualizationMarkers(cfg)
    setattr(env, "_heightmap_debug_visualizer", visualizer)
    return visualizer


def _debug_visualize_heightmap(
    env: ManagerBasedEnv,
    points_xy_per_env: torch.Tensor,
    heights_per_env: torch.Tensor,
    debug_env_id: int,
    radius: float,
) -> None:
    """仅在 GUI 模式下，对指定环境的高程图点云进行可视化。"""
    if debug_env_id < 0 or debug_env_id >= env.num_envs:
        return
    visualizer = _get_heightmap_debug_visualizer(env, radius)
    # 仅渲染 env0 的点：将 (x, y, z) 组合成点云。
    points_xy = points_xy_per_env[debug_env_id]
    heights = heights_per_env[debug_env_id]
    translations = torch.stack([points_xy[:, 0], points_xy[:, 1], heights], dim=1)
    visualizer.visualize(translations=translations)


def terrain_heightmap(
    env: ManagerBasedEnv,
    command_name: str,
    forward_distance: float = 1.0,
    length: float = 1.5,
    resolution: int = 32,
    debug_vis: bool = True,
    debug_env_id: int = 0,
    debug_radius: float = 0.02,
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

    # 生成每个环境对应的采样点坐标 (num_envs, points, 2)。
    points_xy_per_env = (
        center_xy[:, None, :]
        + forward_xy[:, None, :] * grid_local[None, :, 0:1]
        + right_xy[:, None, :] * grid_local[None, :, 1:2]
    )
    points_xy = points_xy_per_env.reshape(-1, 2)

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

    heights_per_env = heights.view(env.num_envs, -1)
    if debug_vis and env.sim.has_gui():
        _debug_visualize_heightmap(env, points_xy_per_env, heights_per_env, debug_env_id, debug_radius)

    return heights_per_env
