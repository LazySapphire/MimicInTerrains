from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class HeightmapActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = "HeightmapActorCritic"
    # 高程图长度（扁平化长度），默认 32x32。
    heightmap_size: int = 32 * 32
    # CNN 输出的嵌入向量长度，最终进入 policy MLP。
    heightmap_output_size: int = 32
    # 卷积通道/核/步长配置。
    heightmap_channels: list[int] = [16, 16]
    heightmap_kernel_sizes: list[int] = [3, 3]
    heightmap_strides: list[int] = [1, 1]
    # 强制输出全零视觉 embedding（保留编码器结构但梯度为 0）。
    heightmap_force_zero_embedding: bool = False


@configclass
class DepthVisionActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = "DepthVisionActorCritic"
    # 单帧深度图扁平长度（默认 36x64）；会在 runner 中自动与环境观测维度对齐。
    depth_head_size: int = 36 * 64
    depth_back_size: int = 36 * 64
    # 深度图原始尺寸（H, W），用于恢复到 Conv2d 输入。
    depth_image_shape: tuple[int, int] = (36, 64)
    # 统一使用：channels=[16,32,32], kernels=[5,3,3], strides=[2,2,1], embedding=64
    depth_output_size: int = 64
    depth_channels: list[int] = [16, 32, 32]
    depth_kernel_sizes: list[int] = [5, 3, 3]
    depth_strides: list[int] = [2, 2, 1]
    # 特权高度图（critic）使用同样的卷积参数
    heightmap_size: int = 32 * 32
    heightmap_image_shape: tuple[int, int] = (32, 32)
    heightmap_output_size: int = 64
    heightmap_channels: list[int] = [16, 32, 32]
    heightmap_kernel_sizes: list[int] = [5, 3, 3]
    heightmap_strides: list[int] = [2, 2, 1]


@configclass
class G1RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000 + 50
    save_interval = 2500
    experiment_name = "g1_rough"
    empirical_normalization = True
    policy = DepthVisionActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class G1FlatPPORunnerCfg(G1RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "g1_flat"

LOW_FREQ_SCALE = 0.5


# @configclass
# class G1FlatLowFreqPPORunnerCfg(G1RoughPPORunnerCfg):
#     def __post_init__(self):
#         super().__post_init__()
#         self.num_steps_per_env = round(self.num_steps_per_env * LOW_FREQ_SCALE)
#         self.algorithm.gamma = self.algorithm.gamma ** (1 / LOW_FREQ_SCALE)
#         self.algorithm.lam = self.algorithm.lam ** (1 / LOW_FREQ_SCALE)
