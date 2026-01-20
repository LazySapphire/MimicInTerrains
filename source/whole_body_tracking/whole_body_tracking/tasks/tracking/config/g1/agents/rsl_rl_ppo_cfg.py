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
class G1RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000 + 50
    save_interval = 2500
    experiment_name = "g1_rough"
    empirical_normalization = True
    policy = HeightmapActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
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
