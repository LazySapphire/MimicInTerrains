from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Any, cast

import cv2
import numpy as np
import mujoco as _mujoco  # type: ignore

from sim2sim.config import Config, DepthCameraCfg

mujoco = cast(Any, _mujoco)


@dataclass(frozen=True)
class StairConfig:
    """阶梯地形参数（用于生成 HField）。"""

    num_rings: int = 6
    step_height: float = 0.075
    step_depth: float = 0.5
    inner_size: float = 1.5
    hfield_nrow: int = 0
    hfield_ncol: int = 0
    hfield_samples_per_step: int = 32
    center_x: float = 0.0
    center_y: float = 0.0
    base_z: float = 0.0
    rgba: tuple[float, float, float, float] = (0.2, 0.2, 0.2, 1.0)


class StairTerrain:
    """使用 MuJoCo HField 生成同心阶梯地形。"""

    HFIELD_NAME = "stair_hfield"
    GEOM_NAME = "stair_hfield"

    def __init__(self, cfg: StairConfig):
        self.cfg = cfg

    def add_to_root(self, root: ET.Element) -> None:
        """向 MJCF 根节点插入 hfield 资产和对应的地形几何体。"""
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")

        # 移除旧的 hfield 资产，避免重复定义。
        for hfield in list(asset.findall("hfield")):
            if hfield.get("name") == self.HFIELD_NAME:
                asset.remove(hfield)

        worldbodies = root.findall("worldbody")
        if not worldbodies:
            raise ValueError("No <worldbody> found in MJCF.")
        worldbody = worldbodies[-1]

        # 移除旧的地形 geom，避免重复叠加。
        for geom in list(worldbody.findall("geom")):
            if geom.get("name") == self.GEOM_NAME:
                worldbody.remove(geom)

        data, size, nrow, ncol = self._build_hfield_data()
        hfield = ET.SubElement(
            asset,
            "hfield",
            {
                "name": self.HFIELD_NAME,
                "nrow": str(nrow),
                "ncol": str(ncol),
                "size": size,
            },
        )
        hfield.text = data

        # 通过 hfield geom 将高度场加入世界。
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": self.GEOM_NAME,
                "type": "hfield",
                "hfield": self.HFIELD_NAME,
                "pos": f"{self.cfg.center_x:.6f} {self.cfg.center_y:.6f} 0",
                "rgba": f"{self.cfg.rgba[0]} {self.cfg.rgba[1]} "
                f"{self.cfg.rgba[2]} {self.cfg.rgba[3]}",
                "contype": "1",
                "conaffinity": "1",
            },
        )

    def _build_hfield_data(self) -> tuple[str, str, int, int]:
        """构建 hfield 的高度数据与 size 参数。"""
        total_size = self.cfg.inner_size + 2.0 * self.cfg.num_rings * self.cfg.step_depth
        # 若未显式指定 nrow/ncol，则根据台阶深度和采样密度推导。
        if self.cfg.hfield_nrow > 1 and self.cfg.hfield_ncol > 1:
            nrow = int(self.cfg.hfield_nrow)
            ncol = int(self.cfg.hfield_ncol)
        else:
            samples_per_step = max(4, int(self.cfg.hfield_samples_per_step))
            step_depth = max(1e-6, float(self.cfg.step_depth))
            cell_size = step_depth / samples_per_step
            n = max(2, int(round(total_size / cell_size)) + 1)
            nrow = n
            ncol = n

        half_extent = 0.5 * total_size
        z0 = self.cfg.base_z
        z1 = self.cfg.step_height * self.cfg.num_rings
        if z1 <= 0.0:
            z1 = 1.0
        # size 的 base 参数必须为正值，避免 MuJoCo 报错。
        base_param = z0 if z0 > 0.0 else 1e-6

        dy = (2.0 * half_extent) / (nrow - 1)
        dx = (2.0 * half_extent) / (ncol - 1)

        values: list[str] = []
        for i in range(nrow):
            y = self.cfg.center_y - half_extent + i * dy
            for j in range(ncol):
                x = self.cfg.center_x - half_extent + j * dx
                height = self.height_at(x, y)
                # MuJoCo hfield 使用 0..1 归一化高度值。
                value = (height - z0) / z1
                if value < 0.0:
                    value = 0.0
                elif value > 1.0:
                    value = 1.0
                values.append(f"{value:.6f}")

        # MuJoCo hfield size: size_x size_y size_z base
        # size_x/size_y 是半尺寸，size_z 是最大高度缩放。
        size = f"{half_extent:.6f} {half_extent:.6f} {z1:.6f} {base_param:.6f}"
        return " ".join(values), size, nrow, ncol

    def height_at(self, x: float, y: float) -> float:
        """给定 (x, y) 返回阶梯地形的真实高度。"""
        dx = abs(x - self.cfg.center_x)
        dy = abs(y - self.cfg.center_y)
        half = self.cfg.inner_size * 0.5
        if max(dx, dy) <= half:
            return self.cfg.base_z
        ring = int((max(dx, dy) - half) // self.cfg.step_depth) + 1
        if ring > self.cfg.num_rings:
            ring = self.cfg.num_rings
        return self.cfg.base_z + ring * self.cfg.step_height


def _vec_str(values: tuple[float, ...]) -> str:
    # 将数值元组格式化为 MJCF 需要的空格分隔字符串。
    return " ".join(str(v) for v in values)


def _add_camera(body: ET.Element, cfg: DepthCameraCfg) -> None:
    # 删除同名相机后重新插入，确保参数一致。
    for cam in list(body.findall("camera")):
        if cam.get("name") == cfg.name:
            body.remove(cam)
    ET.SubElement(
        body,
        "camera",
        {
            "name": cfg.name,
            "mode": cfg.mode,
            "pos": _vec_str(cfg.pos),
            "quat": _vec_str(cfg.quat),
            "fovy": str(cfg.fovy),
            "orthographic": cfg.orthographic,
            "resolution": cfg.resolution_str(),
        },
    )


def _insert_cameras(root: ET.Element, cfg: Config, cameras: Iterable[DepthCameraCfg]) -> None:
    """将相机插入到指定的父 body（通常为 torso_link）。"""
    parent = root.find(f".//body[@name='{cfg.camera_parent_body}']")
    if parent is None:
        return
    for camera in cameras:
        _add_camera(parent, camera)


def _set_floor_below(worldbody: ET.Element, floor_name: str, z: float) -> None:
    """将默认 floor 平面下移并禁用碰撞，避免与自定义地形重叠。"""
    for geom in worldbody.iter("geom"):
        if geom.get("name") == floor_name and geom.get("type") == "plane":
            geom.set("pos", f"0 0 {z}")
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
            geom.set("rgba", "0 0 0 0")
            return


def _apply_stair_terrain(
    root: ET.Element,
    base_z: float,
    samples_per_step: int,
    hfield_name: str,
    geom_name: str,
) -> Path:
    """生成阶梯 hfield，并将其插入 MJCF；返回临时 PNG 路径。"""
    cfg = StairConfig(base_z=base_z, hfield_samples_per_step=samples_per_step)
    terrain = StairTerrain(cfg)
    terrain.HFIELD_NAME = hfield_name
    terrain.GEOM_NAME = geom_name
    terrain.add_to_root(root)

    hfield = root.find(f".//hfield[@name='{terrain.HFIELD_NAME}']")
    if hfield is None:
        raise ValueError("Failed to locate hfield asset after insertion.")
    nrow = int(hfield.get("nrow", "0"))
    ncol = int(hfield.get("ncol", "0"))
    if nrow <= 0 or ncol <= 0:
        raise ValueError("Invalid hfield dimensions.")

    data = (hfield.text or "").strip().split()
    if len(data) != nrow * ncol:
        raise ValueError(f"Hfield data length mismatch: {len(data)} vs {nrow}x{ncol}")

    # MuJoCo 要求 hfield 使用图像文件；这里将高度值归一化后写入 PNG。
    heightmap = np.asarray(data, dtype=np.float32).reshape((nrow, ncol))
    heightmap = np.clip(heightmap, 0.0, 1.0)
    img = (heightmap * 255.0).astype(np.uint8)

    temp_handle = tempfile.NamedTemporaryFile("wb", suffix=".png", delete=False)
    temp_path = Path(temp_handle.name)
    temp_handle.close()
    if not cv2.imwrite(str(temp_path), img):
        raise ValueError(f"Failed to write heightmap image: {temp_path}")

    hfield.set("file", str(temp_path))
    hfield.text = None
    return temp_path


def build_model(
    terrain: str,
    cfg: Config,
    stair_base_z: float,
    stair_samples_per_step: int,
) -> mujoco.MjModel:  # type: ignore
    """构建 MuJoCo 模型，并按需注入地形与相机。"""
    tree = ET.parse(cfg.robot_xml_path)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str(cfg.mesh_dir))

    _insert_cameras(root, cfg, (cfg.head_camera, cfg.back_camera))

    heightmap_path: Path | None = None
    if terrain == "stair":
        worldbodies = root.findall("worldbody")
        if not worldbodies:
            raise ValueError("No <worldbody> found in MJCF.")
        worldbody = worldbodies[-1]
        _set_floor_below(worldbody, cfg.floor_geom_name, cfg.floor_disable_z)
        heightmap_path = _apply_stair_terrain(
            root,
            stair_base_z,
            stair_samples_per_step,
            cfg.stair_hfield_name,
            cfg.floor_geom_name,
        )

    xml_string = ET.tostring(root, encoding="unicode")
    if terrain != "stair":
        return mujoco.MjModel.from_xml_string(xml_string)

    temp_xml: str | None = None
    try:
        # 使用临时 xml 文件加载模型，以便 hfield 引用的 png 能被正确解析。
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as handle:
            handle.write(xml_string)
            temp_xml = handle.name
        return mujoco.MjModel.from_xml_path(temp_xml)
    finally:
        if temp_xml is not None:
            Path(temp_xml).unlink(missing_ok=True)
        if heightmap_path is not None:
            heightmap_path.unlink(missing_ok=True)
