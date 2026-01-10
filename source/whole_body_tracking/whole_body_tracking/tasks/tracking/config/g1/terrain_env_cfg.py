from isaaclab.utils import configclass
from isaaclab.terrains import TerrainImporter

from whole_body_tracking.robots.g1 import G1_ACTION_SCALE, G1_CYLINDER_CFG
from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import LOW_FREQ_SCALE
from whole_body_tracking.tasks.tracking.tracking_env_cfg import TrackingEnvCfg


@configclass
class G1RoughEnvCfg(TrackingEnvCfg):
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

@configclass
class G1RoughWoStateEstimationEnvCfg(G1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None   # type: ignore
        self.observations.policy.base_lin_vel = None   # type: ignore



@configclass
class G1FlatEnvCfg(G1RoughEnvCfg):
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



# @configclass
# class G1FlatLowFreqEnvCfg(G1FlatEnvCfg):
#     def __post_init__(self):
#         super().__post_init__()
#         self.decimation = round(self.decimation / LOW_FREQ_SCALE)
#         self.rewards.action_rate_l2.weight *= LOW_FREQ_SCALE
