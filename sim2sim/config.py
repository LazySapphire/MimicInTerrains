from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# 统一配置入口：所有“常量参数”都收敛到 Config 类中，便于集中查看与修改。

REPO_ROOT = Path(__file__).resolve().parents[1]
ROBOT_XML_PATH = (
    REPO_ROOT
    / "source/whole_body_tracking/whole_body_tracking/assets/unitree_description/mjcf/g1_extra_cam.xml"
)
MESH_DIR = (ROBOT_XML_PATH.parent / "../meshes/g1").resolve()


@dataclass(frozen=True)
class DepthCameraCfg:
    """深度相机配置（用于 MJCF camera 与渲染器）。"""

    name: str
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    depth_min: float
    depth_max: float
    fovy: float = 58.29
    width: int = 18
    height: int = 32
    mode: str = "fixed"
    orthographic: str = "false"

    def resolution_str(self) -> str:
        # MuJoCo 的 camera resolution 字符串格式为 "height width"；
        # 这里交换顺序以保持对外接口仍按 width/height 直觉使用。
        return f"{self.height} {self.width}"


@dataclass(frozen=True)
class DotConfig:
    """地面可视化圆点的采样配置。"""

    x_span: float = 1.2
    y_span: float = 1.2
    nx: int = 21
    ny: int = 21
    radius: float = 0.015
    height_offset: float = 0.01


@dataclass(frozen=True)
class Config:
    """项目级配置容器：所有常量参数集中管理。"""

    # 路径
    repo_root: Path = REPO_ROOT
    robot_xml_path: Path = ROBOT_XML_PATH
    mesh_dir: Path = MESH_DIR

    # MJCF 结构
    camera_parent_body: str = "torso_link"
    floor_geom_name: str = "floor"
    stair_hfield_name: str = "floor_hfield"
    stair_geom_prefix: str = "stair_"
    floor_disable_z: float = -10.0

    # 相机配置
    # 相机姿态为(1,0,0,0)时, 参考世界标准三轴, 其图宽为y轴向, 高为x轴向, 
    head_camera: DepthCameraCfg = DepthCameraCfg(
        name="depth_head",
        pos=(0.06, 0.01, 0.43),
        # quat=(0.653, -0.271, -0.271, 0.653),  # 视角倒悬
        quat=(0.653, 0.271, -0.271, -0.653),
        depth_min=1.2,
        depth_max=2.0,
        width=32,
        height=18,
    )
    back_camera: DepthCameraCfg = DepthCameraCfg(
        name="depth_back",
        pos=(-0.09, -0.01, 0.0235),
        # quat=(0.653, -0.271, 0.271, -0.653),  # 视角倒悬
        quat=(0.653, 0.271, 0.271, 0.653),
        depth_min=0.8,
        depth_max=1.6,
        width=32,
        height=18,
    )

    # 点云/圆点渲染
    dot_cfg: DotConfig = DotConfig()
    head_rgba: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0)
    back_rgba: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
    near_rgba: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    far_rgba: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 1.0)

    # 深度显示
    depth_render_scale: int = 2
    depth_window_scale: int = 16

    # 仿真时间与控制频率
    # sim_timestep=0.005 -> 200Hz 仿真
    # decimation=4 -> 50Hz 控制/动作更新
    sim_timestep: float = 0.005
    decimation: int = 4
    init_base_pos: tuple[float, float, float] = (0.0, 0.0, 0.793)
    init_base_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    init_qpos_overrides: tuple[tuple[int, float], ...] = (
        (23, 1.57),
        (25, 1.57),
        (30, -1.57),
        (32, 1.57),
    )

    # 动作文件播放
    motion_fps: float = 50.0
    default_motion_path: str | None = "dataset/ref_motion/dance1_subject2.npz"
    # default_policy_path: str | None = "sim2sim/models/0228_depth_flat.onnx"
    default_policy_path: str | None = "sim2sim/models/0303_depth_stair_37.onnx"
    policy_use_pd: bool = True
    policy_kp_scale: float = 1.0
    policy_kd_scale: float = 1.0
    policy_torque_limit_scale: float = 1.0
    mj2lab = [
        0, 6, 12,
        1, 7, 13,
        2, 8, 14,
        3, 9    , 15, 22,
        4, 10   , 16, 23,
        5, 11   , 17, 24,
                  18, 25,
                  19, 26,
                  20, 27,
                  21, 28
    ]

    # Demo 固定运行参数
    default_terrain: str = "stair"  # ["floor", "stair"]
    default_stair_base_z: float = 1e-3
    # 兼容旧接口保留；box 阶梯模式下该参数不再参与地形构建。
    default_stair_samples_per_step: int = 32
    # box 阶梯几何参数（参考 sim2sim/terrain/stair.xml）。
    stair_num_rings: int = 5
    stair_inner_size: float = 1.5
    stair_step_depth: float = 1.0
    stair_step_height: float = 0.15
    stair_use_center_block: bool = False
    stair_center_height: float = 0.15
    # stair 模式下，覆盖 foot-floor pair 的接触参数。
    stair_pair_condim: int = 4
    stair_pair_solref: tuple[float, float] = (0.01, 1.0)
    stair_pair_solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
    stair_pair_margin: float = 0.0
    # stair 模式下，覆盖 floor 与 box 台阶 geom 的接触参数。
    stair_floor_solref: tuple[float, float] = (0.02, 1.0)
    stair_floor_solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
    stair_floor_margin: float = 0.0
    # stair 模式下提升求解器迭代，减少粗糙接触下的数值振荡。
    stair_solver_iterations: int = 100
    stair_solver_ls_iterations: int = 50


CONFIG = Config()
