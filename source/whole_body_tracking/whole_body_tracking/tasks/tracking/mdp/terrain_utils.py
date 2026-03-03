from __future__ import annotations

from collections.abc import Callable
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


def compute_terrain_bounds(terrain: TerrainImporter) -> tuple[float, float, float, float] | None:
    """Compute terrain bounds in world coordinates for cache sampling."""
    generator_cfg = getattr(terrain.cfg, "terrain_generator", None)
    if generator_cfg is not None:
        size_x = generator_cfg.size[0] * generator_cfg.num_rows
        size_y = generator_cfg.size[1] * generator_cfg.num_cols
        border = generator_cfg.border_width
        min_x = -size_x * 0.5 - border
        max_x = size_x * 0.5 + border
        min_y = -size_y * 0.5 - border
        max_y = size_y * 0.5 + border
        return (float(min_x), float(max_x), float(min_y), float(max_y))

    if terrain.env_origins is None:
        return None
    origins = terrain.env_origins
    min_x = origins[:, 0].min().item()
    max_x = origins[:, 0].max().item()
    min_y = origins[:, 1].min().item()
    max_y = origins[:, 1].max().item()
    spacing = getattr(terrain.cfg, "env_spacing", None)
    if spacing is not None:
        pad = 0.5 * float(spacing)
        min_x -= pad
        max_x += pad
        min_y -= pad
        max_y += pad
    return (float(min_x), float(max_x), float(min_y), float(max_y))


def query_height_cache(cache: dict[str, torch.Tensor | float | int], xy: torch.Tensor) -> torch.Tensor:
    """Query cached heightfield with bilinear interpolation."""
    heights = cache["heights"]
    assert isinstance(heights, torch.Tensor)
    res = float(cache["resolution"])
    inv_res = float(cache.get("inv_resolution", 1.0 / res))
    min_x = float(cache["min_x"])
    min_y = float(cache["min_y"])
    size_x = int(cache.get("size_x", heights.shape[1]))
    size_y = int(cache.get("size_y", heights.shape[0]))

    ix = (xy[:, 0] - min_x) * inv_res
    iy = (xy[:, 1] - min_y) * inv_res
    max_ix = float(size_x - 1)
    max_iy = float(size_y - 1)
    finite = torch.isfinite(ix) & torch.isfinite(iy)
    valid = finite & (ix >= 0.0) & (iy >= 0.0) & (ix <= max_ix) & (iy <= max_iy)

    h = torch.full((xy.shape[0],), float("inf"), device=xy.device, dtype=heights.dtype)
    if not torch.any(valid):
        return h

    valid_ids = valid.nonzero(as_tuple=False).squeeze(-1)
    vix = ix[valid_ids]
    viy = iy[valid_ids]

    x0 = torch.floor(vix).long().clamp(0, size_x - 1)
    y0 = torch.floor(viy).long().clamp(0, size_y - 1)
    x1 = (x0 + 1).clamp(0, size_x - 1)
    y1 = (y0 + 1).clamp(0, size_y - 1)

    h00 = heights[y0, x0]
    h10 = heights[y0, x1]
    h01 = heights[y1, x0]
    h11 = heights[y1, x1]

    wx = (vix - x0.to(vix.dtype)).clamp(0.0, 1.0)
    wy = (viy - y0.to(viy.dtype)).clamp(0.0, 1.0)
    h0 = h00 * (1.0 - wx) + h10 * wx
    h1 = h01 * (1.0 - wx) + h11 * wx
    h[valid_ids] = h0 * (1.0 - wy) + h1 * wy
    return h


class HeightCache:
    """静态地形高度缓存。

    使用说明：
    - 初始化时传入网格分辨率（米）与射线起始高度。
    - 每次调用 `get_heights` 会在首次访问时构建缓存，之后使用双线性插值返回高度。
    - 若缓存不可用或被禁用，则返回 None，由上层逻辑决定回退策略。

    注意事项：
    - 仅适用于“地形静态且无悬空结构”的场景；地形变化后需调用 reset 重新构建。
    - `resolution` 越小精度越高，但内存占用与构建时间线性上升。
    - 查询范围外的坐标返回 `inf`，上层应进行兜底处理。
    - `raycast_fn` 与 `get_mesh_fn` 需保证与环境坐标系一致。
    """

    def __init__(
        self,
        resolution: float | None,
        ray_start: float,
        device: str,
        chunk_size: int = 250_000,
    ):
        self._resolution = resolution
        self._ray_start = ray_start
        self._device = device
        self._chunk_size = chunk_size
        self._cache: dict[str, torch.Tensor | float | int] | None = None
        self._available: bool | None = None

    def reset(self) -> None:
        """清理缓存状态，下一次查询会重新构建。"""
        self._cache = None
        self._available = None

    def get_heights(
        self,
        terrain: TerrainImporter,
        xy: torch.Tensor,
        get_mesh_fn: Callable[[], object | None],
        raycast_fn: Callable[
            [torch.Tensor, torch.Tensor, object],
            tuple[torch.Tensor, object | None, object | None, object | None],
        ],
        *,
        heightfield_query_fn: Callable[[torch.Tensor], torch.Tensor | None] | None = None,
    ) -> torch.Tensor | None:
        """获取输入 XY 坐标的地面高度（若缓存可用）。"""
        if self._resolution is None or self._resolution <= 0.0:
            return None
        if self._available is False:
            return None
        if self._cache is None:
            if not self._build_cache(terrain, get_mesh_fn, raycast_fn, heightfield_query_fn=heightfield_query_fn):
                self._available = False
                return None
        return query_height_cache(self._cache, xy)

    def _build_cache(
        self,
        terrain: TerrainImporter,
        get_mesh_fn: Callable[[], object | None],
        raycast_fn: Callable[
            [torch.Tensor, torch.Tensor, object],
            tuple[torch.Tensor, object | None, object | None, object | None],
        ],
        *,
        heightfield_query_fn: Callable[[torch.Tensor], torch.Tensor | None] | None = None,
    ) -> bool:
        bounds = compute_terrain_bounds(terrain)
        if bounds is None:
            return False
        min_x, max_x, min_y, max_y = bounds

        resolution = float(self._resolution)
        xs = torch.arange(min_x, max_x + resolution, resolution, device=self._device)
        ys = torch.arange(min_y, max_y + resolution, resolution, device=self._device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        grid_xy = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)

        heights = torch.full((grid_xy.shape[0],), float("inf"), device=self._device)
        if heightfield_query_fn is not None:
            try:
                hf_heights = heightfield_query_fn(grid_xy)
            except Exception:
                hf_heights = None
            if hf_heights is not None:
                if hf_heights.dim() != 1:
                    hf_heights = hf_heights.view(-1)
                if hf_heights.shape[0] == grid_xy.shape[0]:
                    hf_heights = hf_heights.to(self._device)
                    finite = torch.isfinite(hf_heights)
                    if finite.any():
                        heights[finite] = hf_heights[finite]

        missing = ~torch.isfinite(heights)
        if missing.any():
            mesh = get_mesh_fn()
            if mesh is None:
                if not torch.isfinite(heights).any():
                    return False
            else:
                missing_ids = missing.nonzero(as_tuple=False).squeeze(-1)
                for start in range(0, missing_ids.shape[0], self._chunk_size):
                    end = min(start + self._chunk_size, missing_ids.shape[0])
                    chunk_ids = missing_ids[start:end]
                    chunk_xy = grid_xy[chunk_ids]
                    ray_starts = torch.zeros((chunk_xy.shape[0], 3), device=self._device)
                    ray_starts[:, :2] = chunk_xy
                    ray_starts[:, 2] = self._ray_start
                    ray_dirs = torch.zeros_like(ray_starts)
                    ray_dirs[:, 2] = -1.0
                    ray_hits = raycast_fn(ray_starts, ray_dirs, mesh)[0]
                    heights[chunk_ids] = ray_hits[:, 2]

        nonfinite = ~torch.isfinite(heights)
        if nonfinite.any():
            heights[nonfinite] = float("inf")

        if not torch.isfinite(heights).any():
            return False

        heights = heights.view(len(ys), len(xs))
        self._cache = {
            "min_x": float(min_x),
            "min_y": float(min_y),
            "resolution": float(resolution),
            "inv_resolution": float(1.0 / resolution),
            "size_x": int(len(xs)),
            "size_y": int(len(ys)),
            "heights": heights,
        }
        self._available = True
        return True
