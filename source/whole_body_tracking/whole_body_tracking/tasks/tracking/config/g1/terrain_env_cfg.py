from isaaclab.utils import configclass
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.terrains import TerrainImporter

from whole_body_tracking.robots.g1 import G1_ACTION_SCALE, G1_CYLINDER_CFG
from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import LOW_FREQ_SCALE
from whole_body_tracking.tasks.tracking import mdp
from whole_body_tracking.tasks.tracking.tracking_env_cfg import PLAY_TERRAINS_CFG, TrackingEnvCfg


@configclass
class G1RoughEnvCfg(TrackingEnvCfg):
    # 视觉高程图开关："off" | "zero" | "on"
    visual_heightmap_mode: str = "on"
    # 深度视觉开关："off" | "on"
    visual_depth_mode: str = "on"

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")   # pyright: ignore[reportAttributeAccessIssue]
        self.actions.joint_pos.scale = G1_ACTION_SCALE
        self.commands.motion.anchor_body_name = "torso_link"
        self.commands.motion.body_names = [
            "pelvis",
            "left_hip_roll_link",
            "left_knee_link",
            "left_ankle_roll_link",
            "right_hip_roll_link",
            "right_knee_link",
            "right_ankle_roll_link",
            "torso_link",
            "left_shoulder_roll_link",
            "left_elbow_link",
            "left_wrist_yaw_link",
            "right_shoulder_roll_link",
            "right_elbow_link",
            "right_wrist_yaw_link",
        ]
        self.commands.motion.terrain_height_mode = "auto"
        self.commands.motion.adapt_ref_height = True
        self.commands.motion.capture_point_height = G1_CYLINDER_CFG.init_state.pos[2]
        # 根据配置控制高程图观测的启用方式。
        mode = getattr(self, "visual_heightmap_mode", "on")
        if mode == "off":
            # 彻底关闭该观测组。
            self.observations.heightmap = None  # type: ignore
        elif mode == "zero":
            # 用全零占位，避免地形查询，保持观测维度不变。
            heightmap_term = getattr(self.observations.heightmap, "terrain_heightmap", None)
            if heightmap_term is not None:
                resolution = heightmap_term.params.get("resolution", 32)
            else:
                resolution = 32
            self.observations.heightmap.terrain_heightmap = ObsTerm(  # type: ignore
                func=mdp.zero_observation,
                params={"dim": int(resolution) * int(resolution)},
            )
        elif mode == "on":
            # 正常使用地形高程图（默认配置已在 TrackingEnvCfg 中设置）。
            pass
        else:
            raise ValueError(f"Invalid visual_heightmap_mode: {mode}. Use 'off', 'zero', or 'on'.")

        # 根据配置控制深度视觉观测组。
        depth_mode = getattr(self, "visual_depth_mode", "on")
        if depth_mode == "off":
            # 彻底关闭深度观测组；同时关闭对应相机传感器避免额外开销。
            self.observations.depth_head = None  # type: ignore
            self.observations.depth_back = None  # type: ignore
            self.scene.depth_camera_head = None  # type: ignore
            self.scene.depth_camera_back = None  # type: ignore
        elif depth_mode == "on":
            pass
        else:
            raise ValueError(f"Invalid visual_depth_mode: {depth_mode}. Use 'off' or 'on'.")


@configclass
class G1RoughWoStateEstimationEnvCfg(G1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None   # type: ignore
        self.observations.policy.base_lin_vel = None   # type: ignore



@configclass
class G1FlatEnvCfg(G1RoughEnvCfg):
    visual_heightmap_mode: str = "on"
    visual_depth_mode: str = "on"

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.class_type = TerrainImporter
        self.scene.terrain.terrain_generator = None
        self.commands.motion.terrain_height_mode = "none"
        self.commands.motion.adapt_ref_height = False


@configclass
class G1FlatWoStateEstimationEnvCfg(G1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None   # type: ignore
        self.observations.policy.base_lin_vel = None   # type: ignore


@configclass
class G1PlayWoStateEstimationEnvCfg(G1RoughWoStateEstimationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = PLAY_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = PLAY_TERRAINS_CFG.num_rows - 1



# @configclass
# class G1FlatLowFreqEnvCfg(G1FlatEnvCfg):
#     def __post_init__(self):
#         super().__post_init__()
#         self.decimation = round(self.decimation / LOW_FREQ_SCALE)
#         self.rewards.action_rate_l2.weight *= LOW_FREQ_SCALE
