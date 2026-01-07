# 地形相关说明（配置、处理、使用与接口）

本文档总结当前目录下地形相关的配置与代码路径，便于后续维护与优化。

## 1. 配置入口与整体流程

**主要配置文件**
- `../tracking_env_cfg.py`
  - 通过 `TerrainImporterCfg` 构建地形（`terrain_type="generator"`）。
  - 通过 `ROUGH_TERRAINS_CFG` 组合多个子地形（mesh/hf 混合）。
  - 通过 `TERRAIN_HEIGHT_CACHE_RESOLUTION` 控制高度缓存精度（单位：米，默认 `0.05`）。

**主要运行逻辑**
- `commands.py` 的 `MotionCommand` 负责在每步更新中查询地面高度：
  - `_update_command()` → `_update_ground_heights()` → `_terrain_heights_at_xy()`
  - 重采样时 `_resample_command()` 会根据地形高度修正根节点 Z 轴位置。

## 2. 子地形类型（mesh vs heightfield）

在 `../tracking_env_cfg.py` 的 `sub_terrains` 中：

**Mesh 类型**
- `MeshPlaneTerrainCfg`（flat）
- `MeshPyramidStairsTerrainCfg`（pyramid_stairs）
- `MeshRandomGridTerrainCfg`（boxes）
- `MeshInvertedPyramidStairsTerrainCfg`（pyramid_stairs_inv）

**Heightfield 类型**
- `HfInvertedPyramidSlopedTerrainCfg`
- `HfPyramidSlopedTerrainCfg`
- `HfRandomUniformTerrainCfg`

注意：当前地形是混合类型，因此“纯 heightfield 查询”未必覆盖所有子地形。

## 3. 地面高度获取模式

`commands.py` 的 `MotionCommandCfg` 中包含：

```python
terrain_height_mode: str = "auto"  # "heightfield" | "raycast" | "auto" | "none"
terrain_height_ray_start: float = 100.0
terrain_height_cache_resolution: float | None = 0.05
```

`_terrain_heights_at_xy()` 的实际策略：

1. **heightfield**（优先级最高）  
   - 通过 `terrain.get_height_at_xy / get_heights_at_xy / get_height` 等接口获取高度。
   - 若接口存在并成功返回，则直接使用。

2. **height cache（静态缓存）**  
   - 在 `auto/heightfield` 模式下，如果 heightfield 不可用，则使用缓存。
   - 缓存首次建立时通过 raycast 生成整张高度图，以后查询采用双线性插值。

3. **raycast（回退）**  
   - heightfield 与缓存不可用时使用。
   - 对每个查询点发射射线，取与 mesh 的最近交点高度。

4. **none**  
   - 直接返回 None（不做高度修正）。

## 4. 高度缓存（HeightCache）

封装于 `terrain_utils.py`：

```python
class HeightCache:
    # 静态地形高度缓存（栅格化 + 双线性插值）
```

**使用方式**
- `MotionCommand` 在初始化时创建：
  - `self._height_cache = HeightCache(resolution, ray_start, device)`
- 每次查询：
  - `self._height_cache.get_heights(terrain, xy, self._get_terrain_warp_mesh, raycast_mesh)`

**注意事项**
- 仅适用于**静态地形**且**无悬空结构**（每个 XY 只有单值高度）。
- 分辨率越小精度越高，但内存与构建耗时越大。
- 若坐标超出缓存覆盖范围，返回 `inf`，上层会用 env 原点高度兜底。

## 5. 关键函数与接口位置

**地形高度查询主流程**
- `commands.py`:
  - `MotionCommand._terrain_heights_at_xy()`  
  - `MotionCommand._update_ground_heights()`  
  - `MotionCommand._resample_command()`

**缓存相关**
- `terrain_utils.py`:
  - `HeightCache`（缓存构建与查询）
  - `compute_terrain_bounds()`（估算地形边界）
  - `query_height_cache()`（双线性插值）

**地形类型辅助**
- `terrain_utils.py`:
  - `get_flat_terrain_columns()`
  - `get_flat_env_mask()`

## 6. 性能建议

1. 只要地形静态、无悬空结构，**优先使用缓存**，速度显著快于逐步 raycast。
2. `terrain_height_cache_resolution` 常用取值：
   - `0.1`：速度快、精度一般
   - `0.05`：平衡精度和速度（默认）
   - `0.02`：精度高、内存消耗大
3. 如果地形能提供 heightfield API，**heightfield 仍是最快路径**。

## 7. 常见问题（FAQ）

**Q: 缓存什么时候不可用？**  
- 分辨率为 `None` 或 `<=0`  
- 无法推断地形边界  
- 找不到可用于 raycast 的 mesh/plane prim  
- heightfield 已可用（缓存路径被跳过）

**Q: 缓存会自动刷新吗？**  
不会。当前地形视为静态，如需更新请在地形变更后调用 `HeightCache.reset()`。

**Q: raycast 路径在哪？**  
`commands.py` → `_terrain_heights_at_xy()` → `_get_terrain_warp_mesh()` → `raycast_mesh()`。
