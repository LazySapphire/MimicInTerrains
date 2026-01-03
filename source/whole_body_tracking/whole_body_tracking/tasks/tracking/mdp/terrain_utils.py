from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.terrains import TerrainImporter


def _compute_terrain_type_names(terrain: TerrainImporter) -> list[str]:
    """根据地形占比与列数，生成每一列对应的地形名称列表。"""
    cached = getattr(terrain, "_terrain_type_names", None)
    if isinstance(cached, list):
        return cached

    generator_cfg = terrain.cfg.terrain_generator
    if generator_cfg is None:
        return []

    terrain_names = list(generator_cfg.sub_terrains.keys())
    proportions = [cfg.proportion for cfg in generator_cfg.sub_terrains.values()]
    total = sum(proportions)
    if total <= 0.0 or len(terrain_names) == 0:
        return []

    proportions = [p / total for p in proportions]
    cumulative = []
    running = 0.0
    for p in proportions:
        running += p
        cumulative.append(running)

    type_names = []
    for col in range(generator_cfg.num_cols):
        ratio = col / generator_cfg.num_cols + 0.001
        sub_index = len(cumulative) - 1
        for idx, bound in enumerate(cumulative):
            if ratio < bound:
                sub_index = idx
                break
        type_names.append(terrain_names[sub_index])

    terrain._terrain_type_names = type_names
    return type_names


def get_flat_terrain_columns(terrain: TerrainImporter, flat_terrain_name: str = "flat") -> list[int]:
    """返回被标记为 flat 的地形列索引列表。"""
    cached_name = getattr(terrain, "_flat_terrain_name", None)
    cached_cols = getattr(terrain, "_flat_terrain_columns", None)
    if cached_name == flat_terrain_name and isinstance(cached_cols, list):
        return cached_cols

    type_names = _compute_terrain_type_names(terrain)
    flat_cols = [idx for idx, name in enumerate(type_names) if name == flat_terrain_name]

    terrain._flat_terrain_name = flat_terrain_name
    terrain._flat_terrain_columns = flat_cols
    return flat_cols


def get_flat_env_mask(terrain: TerrainImporter, flat_cols: list[int]) -> torch.Tensor:
    """返回环境是否被分配到 flat 地形的布尔掩码。"""
    if not hasattr(terrain, "terrain_types"):
        return torch.zeros(0, dtype=torch.bool)
    if len(flat_cols) == 0:
        return torch.zeros_like(terrain.terrain_types, dtype=torch.bool)

    flat_cols_tensor = torch.tensor(flat_cols, device=terrain.terrain_types.device, dtype=torch.long)
    return torch.isin(terrain.terrain_types, flat_cols_tensor)
