from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg

from .terrain_utils import get_flat_env_mask, get_flat_terrain_columns

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """
    Randomize the joint default positions which may be different from URDF due to calibration errors.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # save nominal value for export
    asset.data.default_joint_pos_nominal = torch.clone(asset.data.default_joint_pos[0])

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    # resolve joint indices
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)  # for optimization purposes
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    if pos_distribution_params is not None:
        pos = asset.data.default_joint_pos.to(asset.device).clone()
        pos = _randomize_prop_by_op(
            pos, pos_distribution_params, env_ids, joint_ids, operation=operation, distribution=distribution
        )[env_ids][:, joint_ids]

        if env_ids != slice(None) and joint_ids != slice(None):
            env_ids = env_ids[:, None]
        asset.data.default_joint_pos[env_ids, joint_ids] = pos
        # update the offset in action since it is not updated automatically
        env.action_manager.get_term("joint_pos")._offset[env_ids, joint_ids] = pos


def randomize_rigid_body_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    """Randomize the center of mass (CoM) of rigid bodies by adding a random value sampled from the given ranges.

    .. note::
        This function uses CPU tensors to assign the CoM. It is recommended to use this function
        only during the initialization of the environment.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    # resolve body indices
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    # sample random CoM values
    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu").unsqueeze(1)

    # get the current com of the bodies (num_assets, num_bodies)
    coms = asset.root_physx_view.get_coms().clone()

    # Randomize the com in range
    coms[:, body_ids, :3] += rand_samples

    # Set the new coms
    asset.root_physx_view.set_coms(coms, env_ids)


def randomize_nonflat_terrain_on_reset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    flat_terrain_name: str = "flat",
):
    """Randomize non-flat envs to a uniformly sampled non-flat terrain tile on reset."""
    terrain = getattr(env.scene, "terrain", None)
    if terrain is None or getattr(terrain, "terrain_origins", None) is None:
        return
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=env.device)
    if env_ids.numel() == 0:
        return

    terrain_origins = terrain.terrain_origins
    num_rows, num_cols = terrain_origins.shape[:2]
    if num_rows == 0 or num_cols == 0:
        return

    flat_cols = get_flat_terrain_columns(terrain, flat_terrain_name)
    if len(flat_cols) >= num_cols:
        return
    nonflat_cols = [col for col in range(num_cols) if col not in flat_cols]
    if len(nonflat_cols) == 0:
        return

    env_ids = env_ids.to(terrain.env_origins.device)
    flat_mask = get_flat_env_mask(terrain, flat_cols)
    if flat_mask.numel() == 0:
        return
    nonflat_env_ids = env_ids[~flat_mask[env_ids]]
    if nonflat_env_ids.numel() == 0:
        return

    max_init_level = terrain.cfg.max_init_terrain_level
    if max_init_level is None:
        max_init_level = num_rows - 1
    else:
        max_init_level = min(int(max_init_level), num_rows - 1)
    if max_init_level < 0:
        return

    cols_tensor = torch.tensor(nonflat_cols, device=terrain.env_origins.device, dtype=torch.long)
    rand_cols = cols_tensor[torch.randint(0, len(nonflat_cols), (len(nonflat_env_ids),), device=terrain.env_origins.device)]
    rand_rows = torch.randint(0, max_init_level + 1, (len(nonflat_env_ids),), device=terrain.env_origins.device)

    terrain.terrain_types[nonflat_env_ids] = rand_cols
    terrain.terrain_levels[nonflat_env_ids] = rand_rows
    terrain.env_origins[nonflat_env_ids] = terrain_origins[rand_rows, rand_cols]
