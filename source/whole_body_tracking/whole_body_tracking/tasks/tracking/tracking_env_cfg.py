from __future__ import annotations

from dataclasses import MISSING
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
import isaaclab.terrains as terrain_gen

from whole_body_tracking.sensors import GroupedRayCasterCameraCfg

##
# Pre-defined configs
##
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

import whole_body_tracking.tasks.tracking.mdp as mdp
from whole_body_tracking.tasks.tracking.balanced_terrain_importer import BalancedTerrainImporter

##
# Scene definition
##

VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}

# 地形高度缓存精度（米），用于地面高度快速查询。
# 提升到 1cm，有利于更尖锐的地形变化（训练阶段影响较小）。
TERRAIN_HEIGHT_CACHE_RESOLUTION = 0.01

# 不同地形的数量占比
PROPOTION_TERRAIN_FLAT      = 0.25
PROPOTION_TERRAIN_UNEVEN    = 0.125
PROPOTION_TERRAIN_BOXES     = 0.125
PROPOTION_TERRAIN_SLOPE     = 0.125
PROPOTION_TERRAIN_SLOPE_INV = 0.125
PROPOTION_TERRAIN_STAIR     = 0.125
PROPOTION_TERRAIN_STAIR_INV = 0.125

# 深度相机参数（原始分辨率 + 裁剪 ROI 但不增 ray 数）
DEPTH_IMAGE_WIDTH = 32
DEPTH_IMAGE_HEIGHT = 18
DEPTH_FOVX_DEG = 89.51
DEPTH_FOVY_DEG = 58.29
# ROI：原始图像中间下部 1/4（裁掉 top=1/2, left/right=1/4）
DEPTH_CROP_REGION = (DEPTH_IMAGE_HEIGHT // 2, 0, DEPTH_IMAGE_WIDTH // 4, DEPTH_IMAGE_WIDTH // 4)


def _build_cropped_pinhole_pattern(
    *,
    fovx_deg: float,
    fovy_deg: float,
    width: int,
    height: int,
    crop_region: tuple[int, int, int, int],
) -> patterns.PinholeCameraPatternCfg:
    """用裁剪 ROI 的等效内参替代后处理裁剪，避免额外 raycast 开销。

    crop_region: (top, bottom, left, right) in pixels, defined on the original image.
    """
    top, bottom, left, right = (int(v) for v in crop_region)
    crop_w = int(width) - left - right
    crop_h = int(height) - top - bottom
    if crop_w <= 0 or crop_h <= 0:
        raise ValueError("Invalid crop_region: resulting width/height must be positive.")
    # 原始内参（默认 principal point 在中心）
    fx = (width / 2.0) / math.tan(math.radians(fovx_deg) / 2.0)
    fy = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    cx = width / 2.0
    cy = height / 2.0
    # 裁剪后再 resize 回原分辨率的等效内参
    sx = width / float(crop_w)
    sy = height / float(crop_h)
    fx2 = fx * sx
    fy2 = fy * sy
    cx2 = (cx - left) * sx
    cy2 = (cy - top) * sy
    intrinsic = [fx2, 0.0, cx2, 0.0, fy2, cy2, 0.0, 0.0, 1.0]
    return patterns.PinholeCameraPatternCfg.from_intrinsic_matrix(
        intrinsic_matrix=intrinsic,
        width=width,
        height=height,
        focal_length=1.0,
    )

# G1 网格名称与 link 名不一致时的辅助映射（用于 grouped ray caster 合并 mesh）。
G1_AUX_MESH_AND_LINK_NAMES = {
    "torso_link_rev_1_0": None,
    "waist_yaw_link_rev_1_0": "waist_yaw_link",
    "waist_roll_link_rev_1_0": "waist_roll_link",
    "head_link": "head_link",
    "left_rubber_hand": "left_rubber_hand",
    "right_rubber_hand": "right_rubber_hand",
}

ROUGH_TERRAINS_STAIRS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(10.0, 10.0),  # 一块地形的长宽(m)
    border_width=2.0, # 地形矩阵周围的边界(平地)的距离
    num_rows=8,     # 地形块数量 N行 地形等级数量
    num_cols=20,    # 地形块数量 N列 地形在全体地形中的占比总数基数
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    curriculum=True,
    sub_terrains={
        # 平地
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.2),

        # 凸台楼梯
        "pyramid_stairs_1": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.45 , platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_2": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.4 , platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_3": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.366 , platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_4": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.333 , platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_5": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.3 , platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_6": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.266 , platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_7": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.233 , platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_8": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.2 , platform_width=1.5, border_width=1.0, holes=False,
        ),

        # 下凹楼梯
        "pyramid_stairs_inv_1": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.45, platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv_2": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.4, platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv_3": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.366, platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv_4": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.333, platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv_5": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.3, platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv_6": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.266, platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv_7": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.233, platform_width=1.5, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv_8": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.05,
            step_height_range=(0.05, 0.15), step_width=0.2, platform_width=1.5, border_width=1.0, holes=False,
        ),
    },
)

ROUGH_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(10.0, 10.0),  # 一块地形的长宽(m)
    border_width=5.0, # 地形矩阵周围的边界(平地)的距离
    num_rows=8,     # 地形块数量 N行 地形等级数量
    num_cols=16,    # 地形块数量 N列 地形在全体地形中的占比总数基数
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    curriculum=True,
    sub_terrains={
        # 平地
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=PROPOTION_TERRAIN_FLAT),

        # 凸台楼梯
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=PROPOTION_TERRAIN_STAIR,
            step_height_range=(0.05, 0.15),
            step_width=0.5,
            platform_width=1.5,
            border_width=1.0,
            holes=False,
        ),

        # 凹凸不平的像素地面
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=PROPOTION_TERRAIN_BOXES, 
            grid_width=0.45, 
            grid_height_range=(0.05, 0.1), 
            platform_width=1.5,
        ),

        # 下凹斜坡
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=PROPOTION_TERRAIN_SLOPE_INV, 
            slope_range=(0.0, 0.25),
            platform_width=1.5,
            border_width=1.0
        ),

        # 凸台斜坡
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=PROPOTION_TERRAIN_SLOPE, 
            slope_range=(0.0, 0.25), 
            platform_width=1.5,
            border_width=1.0
        ),

        # 凹凸不平的小坡地面
        "uneven": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=PROPOTION_TERRAIN_UNEVEN, 
            noise_range=(0.01, 0.06), noise_step=0.01, border_width=1.0
            # noise_range=(0.02, 0.10), noise_step=0.02, border_width=0.25  # normal
        ),

        # 下凹楼梯
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=PROPOTION_TERRAIN_STAIR_INV,
            step_height_range=(0.05, 0.1),
            step_width=0.5,
            platform_width=1.5,
            border_width=1.0,
            holes=False,
        ),
    },
)



PLAY_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(10.0, 10.0),
    border_width=5.0,
    num_rows=2,
    num_cols=2,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    curriculum=True,
    sub_terrains={
        # 下凹楼梯
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=PROPOTION_TERRAIN_STAIR_INV,
            step_height_range=(0.05, 0.15),
            step_width=0.5,
            platform_width=1.5,
            border_width=1.0,
            holes=False,
        ),

        # 凸台楼梯
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=PROPOTION_TERRAIN_STAIR,
            step_height_range=(0.05, 0.15),
            step_width=0.5,
            platform_width=1.5,
            border_width=1.0,
            holes=False,
        ),

        # # 凹凸不平的像素地面
        # "boxes": terrain_gen.MeshRandomGridTerrainCfg(
        #     proportion=PROPOTION_TERRAIN_BOXES, 
        #     grid_width=0.45, 
        #     grid_height_range=(0.05, 0.1), 
        #     platform_width=1.5,
        # ),
    },
)


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",  # "plane", "generator"
        class_type=BalancedTerrainImporter,
        terrain_generator=ROUGH_TERRAINS_STAIRS_CFG,  # None, ROUGH_TERRAINS_CFG, ROUGH_TERRAINS_STAIRS_CFG
        max_init_terrain_level=ROUGH_TERRAINS_STAIRS_CFG.num_rows - 1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            # # 白色砖石地面
            # mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            # 灰色砖石地面
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
    )

    # robots
    robot: ArticulationCfg = MISSING # pyright: ignore[reportAssignmentType]

    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    # 头部深度相机（raycast depth + 单帧）。
    # mesh_prim_paths 必须是全局路径（以 "/" 开头）。此处用 env regex 明确指向所有环境下的机器人。
    depth_camera_head = GroupedRayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        mesh_prim_paths=[
            "/World/ground/",
            "/World/envs/env_.*/Robot/(?!.*torso_link).*",
        ],
        offset=GroupedRayCasterCameraCfg.OffsetCfg(
            pos=(0.0488, 0.01, 0.4378),
            rot=(0.9135367613482678, 0.004363309284746571, 0.4067366430758002, 0.0),
            convention="world",
        ),
        attach_yaw_only=False,
        pattern_cfg=_build_cropped_pinhole_pattern(
            fovx_deg=DEPTH_FOVX_DEG,
            fovy_deg=DEPTH_FOVY_DEG,
            width=DEPTH_IMAGE_WIDTH,
            height=DEPTH_IMAGE_HEIGHT,
            crop_region=DEPTH_CROP_REGION,
        ),
        data_types=["distance_to_image_plane"],
        # update_period 会在 TrackingEnvCfg.__post_init__ 中对齐到控制周期
        update_period=0.02,
        debug_vis=False,
        depth_clipping_behavior="max",
        aux_mesh_and_link_names=G1_AUX_MESH_AND_LINK_NAMES,
        min_distance=0.1,
        max_distance=2.5,
    )
    # 背部深度相机：挂载 torso_link，参数与头部相机一致，位姿不同。
    depth_camera_back = GroupedRayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        mesh_prim_paths=[
            "/World/ground/",
            "/World/envs/env_.*/Robot/(?!.*torso_link).*",
        ],
        offset=GroupedRayCasterCameraCfg.OffsetCfg(
            pos=(-0.0375, -0.01, 0.0235),
            rot=(0.0, -0.383, 0.0, 0.924),
            convention="world",
        ),
        attach_yaw_only=False,
        pattern_cfg=_build_cropped_pinhole_pattern(
            fovx_deg=DEPTH_FOVX_DEG,
            fovy_deg=DEPTH_FOVY_DEG,
            width=DEPTH_IMAGE_WIDTH,
            height=DEPTH_IMAGE_HEIGHT,
            crop_region=DEPTH_CROP_REGION,
        ),
        data_types=["distance_to_image_plane"],
        # update_period 会在 TrackingEnvCfg.__post_init__ 中对齐到控制周期
        update_period=0.02,
        debug_vis=False,
        depth_clipping_behavior="max",
        aux_mesh_and_link_names=G1_AUX_MESH_AND_LINK_NAMES,
        min_distance=0.1,
        max_distance=2.5,
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
        force_threshold=10.0,
        debug_vis=True,
    )


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    motion = mdp.MotionCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        show_robot_debug_vis=False,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
        terrain_height_cache_resolution=TERRAIN_HEIGHT_CACHE_RESOLUTION,
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], use_default_offset=True)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_anchor_pos_b = ObsTerm(
            func=mdp.motion_anchor_pos_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.25, n_max=0.25)
        )
        motion_anchor_ori_b = ObsTerm(
            func=mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"})
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"})
        body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})
        body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)

    @configclass
    class HeightmapCfg(ObsGroup):
        """视觉高程图观测（独立组，避免主策略 obs 切片）。"""

        terrain_heightmap = ObsTerm(
            func=mdp.terrain_heightmap,
            # 以机器人前向 C 为中心, 构建边长为 L 的方形视觉区域, 分辨率为 N
            params={
                "command_name": "motion",
                "forward_distance": 0.0,  # 1.0,
                "length": 1.0,
                "resolution": 18,
                # Debug 可视化：在 GUI 模式下对 env0 的采样点画红色小球。
                "debug_vis": True,
                "debug_env_id": 0,
                "debug_radius": 0.01,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class DepthHeadCfg(ObsGroup):
        """头部深度视觉观测（单帧）。"""

        depth_image = ObsTerm(
            func=mdp.depth_image,
            # 单帧深度预处理：
            # normalize -> flatten（不做裁剪、模糊、resize）
            params={
                "sensor_cfg": SceneEntityCfg("depth_camera_head"),
                "data_type": "distance_to_image_plane",
                "depth_range": (1.2, 2.0),
                "normalize": True,
                "flatten_output": True,
                "debug_vis": True,
                "debug_env_id": 0,
                "debug_stride": 2,
                "debug_radius": 0.01,
                "debug_frame_vis": True,
                "debug_frame_scale": 0.2,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class DepthBackCfg(ObsGroup):
        """背部深度视觉观测（单帧）。"""

        depth_image = ObsTerm(
            func=mdp.depth_image,
            params={
                "sensor_cfg": SceneEntityCfg("depth_camera_back"),
                "data_type": "distance_to_image_plane",
                "depth_range": (0.8, 1.6),
                "normalize": True,
                "flatten_output": True,
                "debug_vis": True,
                "debug_env_id": 0,
                "debug_stride": 2,
                "debug_radius": 0.01,
                "debug_frame_vis": True,
                "debug_frame_scale": 0.2,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()
    heightmap: HeightmapCfg = HeightmapCfg()
    depth_head: DepthHeadCfg = DepthHeadCfg()
    depth_back: DepthBackCfg = DepthBackCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # reset
    randomize_nonflat_terrain = EventTerm(
        func=mdp.randomize_nonflat_terrain_on_reset,
        mode="reset",
        params={"flat_terrain_name": "flat"},
    )

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,  # pyright: ignore[reportArgumentType]
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )

    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )

    # sacle_joint_parameters = EventTerm(
    #     func=mdp.randomize_joint_parameters, # pyright: ignore[reportArgumentType]
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
    #         "friction_distribution_params": (0.9, 1.1),
    #         "armature_distribution_params": (0.9, 1.1),
    #         "operation": "scale",
    #     },
    # )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(3.0, 10.0),
        params={"velocity_range": VELOCITY_RANGE},
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0},
    )
    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-1)
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
                ],
            ),
            "threshold": 1.0,
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    nan_nonvisual_or_action = DoneTerm(func=mdp.nan_nonvisual_or_action)
    anchor_pos = DoneTerm(
        func=mdp.bad_anchor_pos_z_only,
        params={"command_name": "motion", "threshold": 0.25},
    )
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori,
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8},
    )
    ee_body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={
            "command_name": "motion",
            "threshold": 0.25,
            "body_names": [
                "left_ankle_roll_link",
                "right_ankle_roll_link",
                "left_wrist_yaw_link",
                "right_wrist_yaw_link",
            ],
        },
    )
    # flat 地形的环境离开 flat 区域后直接终止重置
    left_flat_terrain = DoneTerm(
        func=mdp.left_flat_terrain,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "flat_terrain_name": "flat",
        },
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_level = CurrTerm(
        func=mdp.terrain_level_curriculum,
        params={
            "timeout_threshold": 0.5,
            "cooldown_iters": 500,
            "initial_level": 0,
            "max_level": ROUGH_TERRAINS_STAIRS_CFG.num_rows - 1,
        },
    )


##
# Environment configuration
##


@configclass
class TrackingEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # 视觉开关优先级（高程图与深度共用）：
    # - True: 由任务配置（visual_heightmap_mode / visual_depth_mode）驱动视觉启用（默认）。
    # - False: 由策略配置决定（如 depth_head_size / depth_back_size）。
    visual_heightmap_use_task_mode: bool = True
    # Scene settings
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 10.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # 深度相机更新周期与控制周期对齐（控制周期 = sim.dt * decimation）。
        control_period = float(self.sim.dt * self.decimation)
        if getattr(self.scene, "depth_camera_head", None) is not None:
            self.scene.depth_camera_head.update_period = control_period  # type: ignore[union-attr]
        if getattr(self.scene, "depth_camera_back", None) is not None:
            self.scene.depth_camera_back.update_period = control_period  # type: ignore[union-attr]
        # viewer settings
        self.viewer.eye = (-1.5, -1.5, 1.5) # 镜头初始化位置
        self.viewer.lookat = (0.0, 0.0, 1.0)

        # ? 可视化镜头跟随 robot 的 root
        # self.viewer.origin_type = "asset_root"
        # self.viewer.asset_name = "robot"

        # ? 可视化镜头自由移动, 初始化到指定环境
        self.viewer.origin_type = "env"  # "asset_root"
        self.viewer.env_index = 0
