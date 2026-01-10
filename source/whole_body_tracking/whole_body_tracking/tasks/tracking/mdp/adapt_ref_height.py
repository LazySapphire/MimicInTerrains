from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.assets import Articulation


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


def get_foot_contact_forces_z(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    left_foot_body_name: str = "left_ankle_roll_link",
    right_foot_body_name: str = "right_ankle_roll_link",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-env vertical contact forces for left/right foot bodies."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    left_id, right_id = _resolve_foot_body_ids(contact_sensor, left_foot_body_name, right_foot_body_name)
    net_forces_w = contact_sensor.data.net_forces_w
    return net_forces_w[:, left_id, 2], net_forces_w[:, right_id, 2]


def get_foot_positions_xy(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    left_foot_body_name: str = "left_ankle_roll_link",
    right_foot_body_name: str = "right_ankle_roll_link",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-env foot XY positions in world frame."""
    asset = env.scene[asset_cfg.name]
    left_id, right_id = _resolve_robot_foot_body_ids(asset, left_foot_body_name, right_foot_body_name)
    body_pos_w = asset.data.body_pos_w
    return body_pos_w[:, left_id, :2], body_pos_w[:, right_id, :2]


def compute_foot_support_weights(
    force_z_l: torch.Tensor,
    force_z_r: torch.Tensor,
    *,
    single_support_min_weight: float = 0.1,
    epsilon: float = 1.0e-3,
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
    min_distance: float = 0.05,
    min_distance_weight: float = 0.1,
    epsilon: float = 1.0e-3,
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
    left_foot_body_name: str = "left_ankle_roll_link",
    right_foot_body_name: str = "right_ankle_roll_link",
    single_support_min_weight: float = 0.1,
    epsilon: float = 1.0e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute support weights from the contact sensor and foot body names."""
    force_z_l, force_z_r = get_foot_contact_forces_z(
        env,
        sensor_cfg,
        left_foot_body_name=left_foot_body_name,
        right_foot_body_name=right_foot_body_name,
    )
    return compute_foot_support_weights(
        force_z_l, force_z_r, single_support_min_weight=single_support_min_weight, epsilon=epsilon
    )


def compute_distance_weights_from_robot(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    cp_xy: torch.Tensor,
    *,
    left_foot_body_name: str = "left_ankle_roll_link",
    right_foot_body_name: str = "right_ankle_roll_link",
    min_distance: float = 0.05,
    min_distance_weight: float = 0.1,
    epsilon: float = 1.0e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute distance weights using robot foot XY positions and capture point."""
    foot_pos_l_xy, foot_pos_r_xy = get_foot_positions_xy(
        env,
        asset_cfg,
        left_foot_body_name=left_foot_body_name,
        right_foot_body_name=right_foot_body_name,
    )
    return compute_distance_weights(
        foot_pos_l_xy,
        foot_pos_r_xy,
        cp_xy,
        min_distance=min_distance,
        min_distance_weight=min_distance_weight,
        epsilon=epsilon,
    )
