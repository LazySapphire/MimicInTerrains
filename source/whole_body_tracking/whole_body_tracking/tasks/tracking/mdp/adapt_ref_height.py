from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING, Callable

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.assets import Articulation

# -------- 统一默认参数配置（用于高度调整功能）--------
# 单脚支撑时的最小权重系数 c（用于支撑权重）。
DEFAULT_SINGLE_SUPPORT_MIN_WEIGHT = 0.1
# 距离权重的最小距离约束 d0（避免距离过小导致权重过大）。
DEFAULT_MIN_DISTANCE = 0.05
# 距离权重的最小权重系数 c（用于距离权重）。
DEFAULT_MIN_DISTANCE_WEIGHT = 0.1
# 支撑权重与距离权重的融合系数 eta（越大越偏向支撑权重）。
DEFAULT_SUPPORT_DISTANCE_BLEND = 0.7
# 平面拟合的采样半径 r（脚投影点周围邻域）。
DEFAULT_PLANE_FIT_RADIUS = 0.05
# 平面拟合的采样点数量 N。
DEFAULT_PLANE_FIT_SAMPLES = 10
# 平面拟合的正则化系数 lambda（数值稳定项）。
DEFAULT_PLANE_FIT_REG = 1.0e-6
# 基础地形高度 z_nom（默认使用 0）。
DEFAULT_NOMINAL_TERRAIN_HEIGHT = 0.0
# 高度残差一阶低通滤波系数 gamma（固定值）。
DEFAULT_HEIGHT_RESIDUAL_GAMMA = 0.5
# 数值稳定项 epsilon（防止分母为零）。
DEFAULT_EPSILON = 1.0e-3

LEFT_ANKLE_ROLL_LINK = "left_ankle_roll_link"
RIGHT_ANKLE_ROLL_LINK = "right_ankle_roll_link"


def _resolve_foot_body_ids(
    contact_sensor: ContactSensor, left_foot_body_name: str, right_foot_body_name: str
) -> tuple[int, int]:
    cache = getattr(contact_sensor, "_adapt_ref_height_body_id_cache", None)
    cache_key = (left_foot_body_name, right_foot_body_name)
    if isinstance(cache, dict) and cache_key in cache:
        return cache[cache_key]

    body_ids, _ = contact_sensor.find_bodies([left_foot_body_name, right_foot_body_name], preserve_order=True)
    if len(body_ids) != 2:
        raise ValueError(
            f"Expected two foot bodies but got {len(body_ids)} for names "
            f"{left_foot_body_name}, {right_foot_body_name}."
        )

    if not isinstance(cache, dict):
        cache = {}
    cache[cache_key] = (body_ids[0], body_ids[1])
    contact_sensor._adapt_ref_height_body_id_cache = cache
    return cache[cache_key]


def _resolve_robot_foot_body_ids(
    asset: Articulation, left_foot_body_name: str, right_foot_body_name: str
) -> tuple[int, int]:
    cache = getattr(asset, "_adapt_ref_height_body_id_cache", None)
    cache_key = (left_foot_body_name, right_foot_body_name)
    if isinstance(cache, dict) and cache_key in cache:
        return cache[cache_key]

    body_ids, _ = asset.find_bodies([left_foot_body_name, right_foot_body_name], preserve_order=True)
    if len(body_ids) != 2:
        raise ValueError(
            f"Expected two foot bodies but got {len(body_ids)} for names "
            f"{left_foot_body_name}, {right_foot_body_name}."
        )

    if not isinstance(cache, dict):
        cache = {}
    cache[cache_key] = (body_ids[0], body_ids[1])
    asset._adapt_ref_height_body_id_cache = cache
    return cache[cache_key]


def _get_sampling_offsets(
    num_samples: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    cache = getattr(_get_sampling_offsets, "_cache", None)
    cache_key = (num_samples, device, dtype)
    if isinstance(cache, dict) and cache_key in cache:
        return cache[cache_key]

    if num_samples <= 1:
        offsets = torch.zeros((1, 2), device=device, dtype=dtype)
    else:
        angles = torch.linspace(0.0, 2.0 * math.pi, num_samples, device=device, dtype=dtype)[:-1]
        ring = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
        offsets = torch.zeros((num_samples, 2), device=device, dtype=dtype)
        offsets[0] = 0.0
        offsets[1:] = ring

    if not isinstance(cache, dict):
        cache = {}
    cache[cache_key] = offsets
    _get_sampling_offsets._cache = cache  # type: ignore[attr-defined]
    return offsets


def get_foot_contact_forces_z(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    left_foot_body_name: str = LEFT_ANKLE_ROLL_LINK,
    right_foot_body_name: str = RIGHT_ANKLE_ROLL_LINK,
    env_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-env vertical contact forces for left/right foot bodies."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    left_id, right_id = _resolve_foot_body_ids(contact_sensor, left_foot_body_name, right_foot_body_name)
    net_forces_w = contact_sensor.data.net_forces_w
    if env_ids is not None:
        net_forces_w = net_forces_w[env_ids]
    return net_forces_w[:, left_id, 2], net_forces_w[:, right_id, 2]


def get_foot_positions_xy(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    left_foot_body_name: str = LEFT_ANKLE_ROLL_LINK,
    right_foot_body_name: str = RIGHT_ANKLE_ROLL_LINK,
    env_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-env foot XY positions in world frame."""
    asset = env.scene[asset_cfg.name]
    left_id, right_id = _resolve_robot_foot_body_ids(asset, left_foot_body_name, right_foot_body_name)
    body_pos_w = asset.data.body_pos_w
    if env_ids is not None:
        body_pos_w = body_pos_w[env_ids]
    return body_pos_w[:, left_id, :2], body_pos_w[:, right_id, :2]


def fit_plane_heights_at_xy(
    height_query_fn: Callable[[torch.Tensor], torch.Tensor | None],
    xy: torch.Tensor,
    *,
    radius: float = DEFAULT_PLANE_FIT_RADIUS,
    num_samples: int = DEFAULT_PLANE_FIT_SAMPLES,
    reg: float = DEFAULT_PLANE_FIT_REG,
) -> torch.Tensor | None:
    """在给定 XY 位置上拟合局部平面，并返回平面高度."""
    if num_samples < 3:
        return height_query_fn(xy)

    offsets = _get_sampling_offsets(num_samples, xy.device, xy.dtype)
    sample_xy = xy[:, None, :] + radius * offsets[None, :, :]
    flat_xy = sample_xy.reshape(-1, 2)

    heights = height_query_fn(flat_xy)
    if heights is None:
        return None
    if heights.dim() != 1:
        heights = heights.view(-1)
    heights = heights.view(xy.shape[0], num_samples)

    if not torch.isfinite(heights).all():
        center_heights = height_query_fn(xy)
        if center_heights is None:
            return None
        if center_heights.dim() != 1:
            center_heights = center_heights.view(-1)
        heights = torch.where(torch.isfinite(heights), heights, center_heights[:, None])

    ones = torch.ones((xy.shape[0], num_samples, 1), device=xy.device, dtype=xy.dtype)
    X = torch.cat([sample_xy, ones], dim=-1)
    Xt = X.transpose(1, 2)
    XtX = Xt @ X
    XtH = Xt @ heights.unsqueeze(-1)
    if reg > 0.0:
        reg_eye = reg * torch.eye(3, device=xy.device, dtype=xy.dtype).unsqueeze(0)
        XtX = XtX + reg_eye
    theta = torch.linalg.solve(XtX, XtH).squeeze(-1)

    A = theta[:, 0]
    B = theta[:, 1]
    C = theta[:, 2]
    return A * xy[:, 0] + B * xy[:, 1] + C


def compute_foot_plane_heights_from_robot(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    height_query_fn: Callable[[torch.Tensor], torch.Tensor | None],
    *,
    left_foot_body_name: str = LEFT_ANKLE_ROLL_LINK,
    right_foot_body_name: str = RIGHT_ANKLE_ROLL_LINK,
    radius: float = DEFAULT_PLANE_FIT_RADIUS,
    num_samples: int = DEFAULT_PLANE_FIT_SAMPLES,
    reg: float = DEFAULT_PLANE_FIT_REG,
    env_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """根据足部投影点拟合平面，返回左右脚参考高度."""
    foot_pos_l_xy, foot_pos_r_xy = get_foot_positions_xy(
        env,
        asset_cfg,
        left_foot_body_name=left_foot_body_name,
        right_foot_body_name=right_foot_body_name,
        env_ids=env_ids,
    )
    z_l = fit_plane_heights_at_xy(
        height_query_fn,
        foot_pos_l_xy,
        radius=radius,
        num_samples=num_samples,
        reg=reg,
    )
    z_r = fit_plane_heights_at_xy(
        height_query_fn,
        foot_pos_r_xy,
        radius=radius,
        num_samples=num_samples,
        reg=reg,
    )
    return z_l, z_r


def compute_foot_support_weights(
    force_z_l: torch.Tensor,
    force_z_r: torch.Tensor,
    *,
    single_support_min_weight: float = DEFAULT_SINGLE_SUPPORT_MIN_WEIGHT,
    epsilon: float = DEFAULT_EPSILON,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute left/right foot support weights from vertical contact forces."""
    denom = force_z_l + force_z_r + epsilon
    lambda_r = single_support_min_weight + (1.0 - 2.0 * single_support_min_weight) * (force_z_r / denom)
    lambda_l = 1.0 - lambda_r
    return lambda_l, lambda_r


def compute_distance_weights(
    foot_pos_l_xy: torch.Tensor,
    foot_pos_r_xy: torch.Tensor,
    cp_xy: torch.Tensor,
    *,
    min_distance: float = DEFAULT_MIN_DISTANCE,
    min_distance_weight: float = DEFAULT_MIN_DISTANCE_WEIGHT,
    epsilon: float = DEFAULT_EPSILON,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute distance weights from foot XY positions and capture point."""
    d_r = torch.norm(foot_pos_r_xy - cp_xy, dim=-1)
    d_l = torch.norm(foot_pos_l_xy - cp_xy, dim=-1)
    s_r = 1.0 / (d_r + min_distance)
    s_l = 1.0 / (d_l + min_distance)
    w_r = min_distance_weight + (1.0 - 2.0 * min_distance_weight) * (s_r / (s_l + s_r + epsilon))
    w_l = 1.0 - w_r
    return w_l, w_r


def compute_foot_support_weights_from_sensor(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    *,
    left_foot_body_name: str = LEFT_ANKLE_ROLL_LINK,
    right_foot_body_name: str = RIGHT_ANKLE_ROLL_LINK,
    single_support_min_weight: float = DEFAULT_SINGLE_SUPPORT_MIN_WEIGHT,
    epsilon: float = DEFAULT_EPSILON,
    env_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute support weights from the contact sensor and foot body names."""
    force_z_l, force_z_r = get_foot_contact_forces_z(
        env,
        sensor_cfg,
        left_foot_body_name=left_foot_body_name,
        right_foot_body_name=right_foot_body_name,
        env_ids=env_ids,
    )
    return compute_foot_support_weights(
        force_z_l, force_z_r, single_support_min_weight=single_support_min_weight, epsilon=epsilon
    )


def compute_distance_weights_from_robot(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    cp_xy: torch.Tensor,
    *,
    left_foot_body_name: str = LEFT_ANKLE_ROLL_LINK,
    right_foot_body_name: str = RIGHT_ANKLE_ROLL_LINK,
    min_distance: float = DEFAULT_MIN_DISTANCE,
    min_distance_weight: float = DEFAULT_MIN_DISTANCE_WEIGHT,
    epsilon: float = DEFAULT_EPSILON,
    env_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute distance weights using robot foot XY positions and capture point."""
    foot_pos_l_xy, foot_pos_r_xy = get_foot_positions_xy(
        env,
        asset_cfg,
        left_foot_body_name=left_foot_body_name,
        right_foot_body_name=right_foot_body_name,
        env_ids=env_ids,
    )
    return compute_distance_weights(
        foot_pos_l_xy,
        foot_pos_r_xy,
        cp_xy,
        min_distance=min_distance,
        min_distance_weight=min_distance_weight,
        epsilon=epsilon,
    )


def compute_fused_weights(
    support_weight_l: torch.Tensor,
    support_weight_r: torch.Tensor,
    distance_weight_l: torch.Tensor,
    distance_weight_r: torch.Tensor,
    *,
    support_distance_blend: float = DEFAULT_SUPPORT_DISTANCE_BLEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合支撑权重与距离权重，得到最终左右脚权重。"""
    weight_r = support_distance_blend * support_weight_r + (1.0 - support_distance_blend) * distance_weight_r
    weight_l = 1.0 - weight_r
    return weight_l, weight_r


def compute_reference_height_and_residual(
    height_l: torch.Tensor | None,
    height_r: torch.Tensor | None,
    weight_l: torch.Tensor,
    weight_r: torch.Tensor,
    *,
    nominal_height: float = DEFAULT_NOMINAL_TERRAIN_HEIGHT,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """按左右脚权重融合地形高度，并计算高度残差。"""
    if height_l is None or height_r is None:
        return None, None
    z_ref = weight_r * height_r + weight_l * height_l
    delta_h = z_ref - nominal_height
    return z_ref, delta_h


def lowpass_height_residual(
    delta_h: torch.Tensor | None,
    prev_filtered: torch.Tensor | None,
    *,
    gamma: float = DEFAULT_HEIGHT_RESIDUAL_GAMMA,
) -> torch.Tensor | None:
    """对高度残差进行一阶低通滤波。"""
    if delta_h is None:
        return None
    if prev_filtered is None:
        return delta_h
    return prev_filtered + gamma * (delta_h - prev_filtered)
