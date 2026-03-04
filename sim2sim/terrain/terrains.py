from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Iterable, cast

import mujoco as _mujoco  # type: ignore

from sim2sim.config import Config, DepthCameraCfg

mujoco = cast(Any, _mujoco)


@dataclass(frozen=True)
class StairConfig:
    """box 阶梯地形参数（参考 sim2sim/terrain/stair.xml）。"""

    num_rings: int = 5
    step_height: float = 0.15
    step_depth: float = 1.0
    inner_size: float = 1.5
    use_center_block: bool = False
    center_height: float = 0.15
    center_x: float = 0.0
    center_y: float = 0.0
    base_z: float = 0.0
    center_rgba: tuple[float, float, float, float] = (0.20, 0.50, 0.90, 1.0)
    ring_rgba: tuple[tuple[float, float, float, float], ...] = (
        (0.86, 0.42, 0.24, 1.0),
        (0.82, 0.46, 0.24, 1.0),
        (0.78, 0.50, 0.24, 1.0),
        (0.74, 0.54, 0.24, 1.0),
        (0.70, 0.58, 0.24, 1.0),
    )
    geom_name_prefix: str = "stair"


class StairTerrain:
    """使用 box 几何体生成同心环形阶梯地形。"""

    def __init__(self, cfg: StairConfig):
        self.cfg = cfg

    def _rgba_str(self, rgba: tuple[float, float, float, float]) -> str:
        return " ".join(str(v) for v in rgba)

    def _add_box(
        self,
        worldbody: ET.Element,
        name: str,
        pos: tuple[float, float, float],
        size: tuple[float, float, float],
        rgba: tuple[float, float, float, float],
    ) -> None:
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": name,
                "type": "box",
                "pos": _vec_str(pos),
                "size": _vec_str(size),
                "rgba": self._rgba_str(rgba),
                "contype": "1",
                "conaffinity": "1",
            },
        )

    def add_to_root(self, root: ET.Element) -> tuple[str, ...]:
        """向 MJCF worldbody 注入 box 阶梯，并返回注入的 geom 名称。"""
        worldbodies = root.findall("worldbody")
        if not worldbodies:
            raise ValueError("No <worldbody> found in MJCF.")
        worldbody = worldbodies[-1]

        prefix = self.cfg.geom_name_prefix
        for geom in list(worldbody.findall("geom")):
            name = geom.get("name") or ""
            if name.startswith(f"{prefix}_"):
                worldbody.remove(geom)

        names: list[str] = []

        inner_half = max(1.0e-6, 0.5 * float(self.cfg.inner_size))
        center_height = float(self.cfg.center_height) if self.cfg.use_center_block else 0.0
        if self.cfg.use_center_block:
            center_half_z = max(1.0e-6, 0.5 * center_height)
            center_name = f"{prefix}_center_block"
            self._add_box(
                worldbody,
                center_name,
                (
                    float(self.cfg.center_x),
                    float(self.cfg.center_y),
                    float(self.cfg.base_z) + center_half_z,
                ),
                (inner_half, inner_half, center_half_z),
                self.cfg.center_rgba,
            )
            names.append(center_name)

        for ring in range(1, max(1, int(self.cfg.num_rings)) + 1):
            prev_half = inner_half + (ring - 1) * float(self.cfg.step_depth)
            outer_half = inner_half + ring * float(self.cfg.step_depth)
            strip_half = 0.5 * float(self.cfg.step_depth)

            # 让每一圈 box 都从 base_z 起始，顶面形成阶梯递增。
            ring_top = center_height + ring * float(self.cfg.step_height)
            ring_half_z = max(1.0e-6, 0.5 * ring_top)
            z_center = float(self.cfg.base_z) + ring_half_z

            color_idx = min(ring - 1, len(self.cfg.ring_rgba) - 1)
            color = self.cfg.ring_rgba[color_idx]

            top_name = f"{prefix}_ring{ring}_top"
            bottom_name = f"{prefix}_ring{ring}_bottom"
            left_name = f"{prefix}_ring{ring}_left"
            right_name = f"{prefix}_ring{ring}_right"

            self._add_box(
                worldbody,
                top_name,
                (
                    float(self.cfg.center_x),
                    float(self.cfg.center_y) + prev_half + strip_half,
                    z_center,
                ),
                (outer_half, strip_half, ring_half_z),
                color,
            )
            self._add_box(
                worldbody,
                bottom_name,
                (
                    float(self.cfg.center_x),
                    float(self.cfg.center_y) - prev_half - strip_half,
                    z_center,
                ),
                (outer_half, strip_half, ring_half_z),
                color,
            )
            self._add_box(
                worldbody,
                left_name,
                (
                    float(self.cfg.center_x) - prev_half - strip_half,
                    float(self.cfg.center_y),
                    z_center,
                ),
                (strip_half, prev_half, ring_half_z),
                color,
            )
            self._add_box(
                worldbody,
                right_name,
                (
                    float(self.cfg.center_x) + prev_half + strip_half,
                    float(self.cfg.center_y),
                    z_center,
                ),
                (strip_half, prev_half, ring_half_z),
                color,
            )
            names.extend((top_name, bottom_name, left_name, right_name))

        return tuple(names)


def _vec_str(values: tuple[float, ...]) -> str:
    return " ".join(str(v) for v in values)


def _add_camera(body: ET.Element, cfg: DepthCameraCfg) -> None:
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
    parent = root.find(f".//body[@name='{cfg.camera_parent_body}']")
    if parent is None:
        return
    for camera in cameras:
        _add_camera(parent, camera)


def _apply_stair_terrain(root: ET.Element, cfg: Config, base_z: float) -> tuple[str, ...]:
    terrain = StairTerrain(
        StairConfig(
            num_rings=int(cfg.stair_num_rings),
            step_height=float(cfg.stair_step_height),
            step_depth=float(cfg.stair_step_depth),
            inner_size=float(cfg.stair_inner_size),
            use_center_block=bool(cfg.stair_use_center_block),
            center_height=float(cfg.stair_center_height),
            base_z=float(base_z),
        )
    )
    return terrain.add_to_root(root)


def _set_stair_contact_params(root: ET.Element, cfg: Config, stair_geom_names: tuple[str, ...]) -> None:
    floor_solref = _vec_str(cfg.stair_floor_solref)
    floor_solimp = _vec_str(cfg.stair_floor_solimp)
    floor_margin = str(cfg.stair_floor_margin)
    pair_condim = str(max(1, int(cfg.stair_pair_condim)))

    # floor 与 stair box geom 都使用统一接触参数。
    target_geom_names = set(stair_geom_names)
    target_geom_names.add(cfg.floor_geom_name)
    for geom in root.findall(".//geom"):
        name = geom.get("name")
        if name not in target_geom_names:
            continue
        geom.set("solref", floor_solref)
        geom.set("solimp", floor_solimp)
        geom.set("margin", floor_margin)
        geom.set("condim", pair_condim)
        geom.set("contype", "1")
        geom.set("conaffinity", "1")

    pair_solref = _vec_str(cfg.stair_pair_solref)
    pair_solimp = _vec_str(cfg.stair_pair_solimp)
    pair_margin = str(cfg.stair_pair_margin)
    for pair in root.findall(".//contact/pair"):
        geom1 = pair.get("geom1")
        geom2 = pair.get("geom2")
        if geom1 == cfg.floor_geom_name or geom2 == cfg.floor_geom_name:
            pair.set("condim", pair_condim)
            pair.set("solref", pair_solref)
            pair.set("solimp", pair_solimp)
            pair.set("margin", pair_margin)


def _set_stair_solver_opts(model: mujoco.MjModel, cfg: Config) -> None:  # type: ignore
    model.opt.iterations = max(int(model.opt.iterations), int(cfg.stair_solver_iterations))
    model.opt.ls_iterations = max(int(model.opt.ls_iterations), int(cfg.stair_solver_ls_iterations))


def build_model(
    terrain: str,
    cfg: Config,
    stair_base_z: float,
    stair_samples_per_step: int,
) -> mujoco.MjModel:  # type: ignore
    """构建 MuJoCo 模型，并按需注入地形与相机。"""
    # stair_samples_per_step 为旧 hfield 接口参数，保留仅为兼容现有调用。
    _ = stair_samples_per_step

    tree = ET.parse(cfg.robot_xml_path)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str(cfg.mesh_dir))

    _insert_cameras(root, cfg, (cfg.head_camera, cfg.back_camera))

    stair_geom_names: tuple[str, ...] = ()
    if terrain == "stair":
        stair_geom_names = _apply_stair_terrain(root, cfg, stair_base_z)
        _set_stair_contact_params(root, cfg, stair_geom_names)

    xml_string = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml_string)
    if terrain == "stair":
        _set_stair_solver_opts(model, cfg)
    return model
