from __future__ import annotations

import torch

from isaaclab.terrains import TerrainImporter


class BalancedTerrainImporter(TerrainImporter):
    """先按地形类型占比分配，再在类型内按等级顺序分配环境。"""

    def _compute_env_origins_curriculum(self, num_envs: int, origins: torch.Tensor) -> torch.Tensor:
        """先按地形类型占比分配，再在类型内按等级顺序分配。"""
        # 提取地形矩阵行列数量
        num_rows, num_cols = origins.shape[:2]
        # 计算可用的最大初始地形等级
        if self.cfg.max_init_terrain_level is None:
            max_init_level = num_rows - 1
        else:
            max_init_level = min(self.cfg.max_init_terrain_level, num_rows - 1)
        # 保存可用的最大地形等级
        self.max_terrain_level = num_rows

        # 处理环境数量为 0 的边界情况
        if num_envs <= 0:
            self.terrain_levels = torch.zeros(0, dtype=torch.long, device=self.device)
            self.terrain_types = torch.zeros(0, dtype=torch.long, device=self.device)
            return torch.zeros((0, 3), device=self.device)

        # 参与分配的地形块总数 = 地形类型列数 * 课程等级行数
        num_levels = max_init_level + 1
        num_tiles = num_cols * num_levels
        if num_tiles <= 0:
            raise ValueError("No terrain tiles available to assign environments.")

        terrain_generator_cfg = self.cfg.terrain_generator
        if terrain_generator_cfg is None:
            raise ValueError("Terrain generator config is required for curriculum-based terrain assignment.")

        terrain_levels = torch.empty(num_envs, device=self.device, dtype=torch.long)
        terrain_types = torch.empty(num_envs, device=self.device, dtype=torch.long)

        # 计算每列对应的地形类型索引（与 terrain_generator 的列分配方式一致）
        proportions = torch.tensor(
            [sub_cfg.proportion for sub_cfg in terrain_generator_cfg.sub_terrains.values()],
            dtype=torch.float,
        )
        total = torch.sum(proportions).item()
        if total <= 0.0:
            raise ValueError("Sum of sub-terrain proportions must be positive.")
        proportions = proportions / total
        cumulative = torch.cumsum(proportions, dim=0).cpu().numpy().tolist()

        column_types = []
        for col in range(num_cols):
            ratio = col / num_cols + 0.001
            type_index = len(cumulative) - 1
            for idx, bound in enumerate(cumulative):
                if ratio < bound:
                    type_index = idx
                    break
            column_types.append(type_index)

        # 统计每种地形占用的列索引
        type_to_cols: dict[int, list[int]] = {idx: [] for idx in range(len(cumulative))}
        for col, type_index in enumerate(column_types):
            type_to_cols[type_index].append(col)

        # 先按地形类型占比分配环境数量
        type_tile_counts = {idx: len(cols) * num_levels for idx, cols in type_to_cols.items()}
        total_tiles = sum(type_tile_counts.values())
        if total_tiles <= 0:
            raise ValueError("No terrain tiles available to assign environments.")

        type_env_counts = {idx: 0 for idx in type_to_cols.keys()}
        allocated = 0
        for idx in type_env_counts.keys():
            count = int(num_envs * type_tile_counts[idx] // total_tiles)
            type_env_counts[idx] = count
            allocated += count

        remainder = num_envs - allocated
        for idx in type_env_counts.keys():
            if remainder <= 0:
                break
            if type_tile_counts[idx] == 0:
                continue
            type_env_counts[idx] += 1
            remainder -= 1

        # 在每种地形内部，按等级优先顺序分配到具体地形块
        env_start = 0
        for type_index, cols in type_to_cols.items():
            if len(cols) == 0:
                continue
            type_envs = type_env_counts[type_index]
            if type_envs <= 0:
                continue

            type_tiles = []
            for row in range(num_levels):
                for col in cols:
                    type_tiles.append((row, col))

            tiles_count = len(type_tiles)
            base_count = type_envs // tiles_count
            remainder = type_envs % tiles_count

            for tile_index, (row, col) in enumerate(type_tiles):
                count = base_count + (1 if tile_index < remainder else 0)
                if count == 0:
                    continue
                env_end = env_start + count
                terrain_levels[env_start:env_end] = row
                terrain_types[env_start:env_end] = col
                env_start = env_end

        self.terrain_levels = terrain_levels
        self.terrain_types = terrain_types
        return origins[terrain_levels, terrain_types]
