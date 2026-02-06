from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.managers import SceneEntityCfg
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


def _build_gaussian_kernel2d(
    kernel_size: int,
    sigma: float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """构建 2D 高斯卷积核，供深度图平滑使用。"""
    if kernel_size <= 1:
        raise ValueError("kernel_size must be greater than 1 for gaussian blur.")
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd.")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive.")

    radius = kernel_size // 2
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel_1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d / kernel_2d.sum()
    return kernel_2d.view(1, 1, kernel_size, kernel_size)


def _crop_depth(
    depth: torch.Tensor,
    crop_region: tuple[int, int, int, int],
) -> torch.Tensor:
    """按 (top, bottom, left, right) 裁剪深度图。"""
    top, bottom, left, right = (int(v) for v in crop_region)
    h, w = depth.shape[-2], depth.shape[-1]
    if top < 0 or bottom < 0 or left < 0 or right < 0:
        raise ValueError("crop_region must be non-negative.")
    if top + bottom >= h or left + right >= w:
        raise ValueError("crop_region is larger than image size.")
    h_end = h - bottom if bottom > 0 else h
    w_end = w - right if right > 0 else w
    return depth[:, top:h_end, left:w_end]


def depth_image(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("depth_camera_head"),
    data_type: str = "distance_to_image_plane",
    crop_region: tuple[int, int, int, int] = (0, 0, 0, 0),
    resize_shape: tuple[int, int] | None = None,
    gaussian_blur_kernel_size: int = 1,
    gaussian_blur_sigma: float = 1.0,
    depth_range: tuple[float, float] = (0.3, 2.5),
    normalize: bool = True,
    flatten_output: bool = True,
) -> torch.Tensor:
    """读取并处理单帧深度图，默认输出扁平向量供策略编码器使用。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    # RayCasterCamera 输出形状：(N, H, W, 1)
    depth = sensor.data.output[data_type].clone().squeeze(-1)

    depth_min, depth_max = float(depth_range[0]), float(depth_range[1])
    if depth_max <= depth_min:
        raise ValueError("depth_range must satisfy max > min.")

    # 与 instinctlab depth_clipping_behavior='max' 对齐：无效值映射到 max。
    depth = torch.nan_to_num(depth, nan=depth_max, posinf=depth_max, neginf=depth_min)
    # 近距离截止：将低于 depth_min 的值视为无效（映射到 max，后续可被模糊平滑）。
    depth = torch.where(depth < depth_min, depth_max, depth)
    depth = torch.clamp(depth, min=depth_min, max=depth_max)

    # 1) crop_and_resize（默认不裁剪、不 resize）
    if crop_region != (0, 0, 0, 0):
        depth = _crop_depth(depth, crop_region)
    if resize_shape is not None:
        target_h, target_w = int(resize_shape[0]), int(resize_shape[1])
        if target_h <= 0 or target_w <= 0:
            raise ValueError("resize_shape must be positive.")
        depth = F.interpolate(
            depth.unsqueeze(1),
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

    # 2) gaussian_blur（默认关闭）
    if gaussian_blur_kernel_size > 1:
        kernel = _build_gaussian_kernel2d(
            gaussian_blur_kernel_size,
            gaussian_blur_sigma,
            dtype=depth.dtype,
            device=depth.device,
        )
        padding = gaussian_blur_kernel_size // 2
        depth = F.conv2d(depth.unsqueeze(1), kernel, padding=padding).squeeze(1)

    # 3) depth_normalization
    if normalize:
        depth = (depth - depth_min) / (depth_max - depth_min + 1.0e-6)
        depth = torch.clamp(depth, 0.0, 1.0)

    if flatten_output:
        return depth.reshape(depth.shape[0], -1)
    return depth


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

    # 将高度图转为“pelvis 相对地面高度”的差值图：
    # 输出 = pelvis_z - ground_z（pelvis 在地面上方时为正值）。
    pelvis_z = None
    try:
        if "pelvis_link" in command.cfg.body_names:
            pelvis_index = command.cfg.body_names.index("pelvis_link")
        else:
            pelvis_index = command.cfg.body_names.index("pelvis")
        pelvis_z = command.robot_body_pos_w[:, pelvis_index, 2]
    except Exception:
        pelvis_z = None
    if pelvis_z is None:
        # 若 pelvis 未配置，退回到 robot anchor 的 z。
        pelvis_z = command.robot_anchor_pos_w[:, 2]

    heights_relative = pelvis_z.view(env.num_envs, 1) - heights_per_env
    # 极少数情况下可能出现负值，统一截断为 0。
    heights_relative = torch.clamp(heights_relative, min=0.0)

    if debug_vis and env.sim.has_gui():
        # Debug 可视化使用绝对高度，避免视觉错位。
        _debug_visualize_heightmap(env, points_xy_per_env, heights_per_env, debug_env_id, debug_radius)

    return heights_relative
