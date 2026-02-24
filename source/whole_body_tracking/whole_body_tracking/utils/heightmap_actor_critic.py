from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from torch.distributions import Normal

from rsl_rl.networks import EmpiricalNormalization, MLP
from rsl_rl.utils import resolve_nn_activation


def _conv_out_dim(size: int, kernel: int, stride: int, padding: int = 0, dilation: int = 1) -> int:
    # 计算卷积输出尺寸（和 PyTorch Conv2d 的公式一致）。
    return math.floor((size + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1)


class HeightmapEncoder(nn.Module):
    def __init__(
        self,
        heightmap_size: int,
        output_size: int,
        channels: Sequence[int],
        kernel_sizes: Sequence[int],
        strides: Sequence[int],
        activation: str,
    ):
        super().__init__()
        if heightmap_size <= 0:
            raise ValueError("heightmap_size must be positive.")
        if len(channels) == 0 or len(channels) != len(kernel_sizes) or len(channels) != len(strides):
            raise ValueError("channels, kernel_sizes, strides must be non-empty and have the same length.")

        # 高程图是正方形，heightmap_size 应该是边长的平方。
        side = int(math.sqrt(heightmap_size))
        if side * side != heightmap_size:
            raise ValueError("heightmap_size must form a square heightmap.")
        self._side = side

        # 构建 Conv2d 堆栈，并显式推导输出尺寸，用于后续 FC 层。
        act = resolve_nn_activation(activation)
        layers: list[nn.Module] = []
        in_ch = 1
        out_h = side
        out_w = side
        for out_ch, k, s in zip(channels, kernel_sizes, strides):
            # 注意：此处 padding=0，若需要保持尺寸可在配置中调整并同步修改计算逻辑。
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=int(k), stride=int(s), padding=0))
            layers.append(act)
            out_h = _conv_out_dim(out_h, int(k), int(s))
            out_w = _conv_out_dim(out_w, int(k), int(s))
            in_ch = out_ch
        if out_h <= 0 or out_w <= 0:
            raise ValueError("Invalid conv configuration leads to non-positive spatial size.")

        self.conv = nn.Sequential(*layers)
        # 将卷积特征压到指定输出维度（作为 policy 的视觉向量）。
        self.fc = nn.Linear(in_ch * out_h * out_w, int(output_size))

    def forward(self, heightmap_flat: torch.Tensor) -> torch.Tensor:
        # 输入为扁平化高程图 (N, H*W)，先 reshape 再过卷积。
        x = heightmap_flat.view(-1, 1, self._side, self._side)
        x = self.conv(x)
        x = x.view(x.shape[0], -1)
        return self.fc(x)


class HeightmapEmbedding(nn.Module):
    def __init__(
        self,
        heightmap_size: int,
        output_size: int,
        channels: Sequence[int],
        kernel_sizes: Sequence[int],
        strides: Sequence[int],
        force_zero_embedding: bool,
        activation: str,
    ):
        super().__init__()
        self.force_zero_embedding = bool(force_zero_embedding)
        # 使用专用编码器把高程图压缩为小维度向量。
        self.heightmap_size = int(heightmap_size)
        self.encoder = HeightmapEncoder(
            heightmap_size=self.heightmap_size,
            output_size=output_size,
            channels=channels,
            kernel_sizes=kernel_sizes,
            strides=strides,
            activation=activation,
        )

    def forward(self, heightmap_flat: torch.Tensor) -> torch.Tensor:
        # 若 force_zero_embedding=True，则仍执行编码器前向，但在输出端置零，
        # 以保留模型结构（便于导出）且确保编码器梯度为 0。
        if self.heightmap_size <= 0:
            raise ValueError("heightmap_size must be positive when embedding is used.")
        heightmap_embed = self.encoder(heightmap_flat)
        if self.force_zero_embedding:
            # 置零模式下输出全零，确保无梯度回传到编码器。
            heightmap_embed = heightmap_embed * 0.0
        return heightmap_embed


class HeightmapActorCritic(nn.Module):
    """兼容新版 rsl_rl 的 ActorCritic 接口，附加高程图编码逻辑。"""

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        actor_hidden_dims: tuple[int] | list[int] = (256, 256, 256),   # pyright: ignore[reportArgumentType]
        critic_hidden_dims: tuple[int] | list[int] = (256, 256, 256),  # pyright: ignore[reportArgumentType]
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        state_dependent_std: bool = False,
        min_std: float = 0.018,
        max_std: float = 2.72,
        log_std_min: float = -4.0,
        log_std_max: float = 1.0,
        heightmap_size: int = 0,
        heightmap_output_size: int = 64,
        heightmap_channels: Sequence[int] = (16, 16),
        heightmap_kernel_sizes: Sequence[int] = (3, 3),
        heightmap_strides: Sequence[int] = (1, 1),
        # 强制输出全零视觉 embedding（保留编码器结构但梯度为 0）。
        heightmap_force_zero_embedding: bool = False,
        **kwargs: dict[str, Any],
    ) -> None:
        if kwargs:
            print(
                "HeightmapActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs])
            )
        super().__init__()

        # 保存 observation group 配置，供 get_actor_obs / get_critic_obs 使用。
        self.obs_groups = obs_groups
        self.state_dependent_std = state_dependent_std
        self.noise_std_type = noise_std_type
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        if self.min_std <= 0.0:
            raise ValueError("min_std must be positive.")
        if self.max_std <= self.min_std:
            raise ValueError("max_std must be greater than min_std.")
        if self.log_std_max <= self.log_std_min:
            raise ValueError("log_std_max must be greater than log_std_min.")

        # 计算 actor/critic 的原始观测维度（基于 obs_groups 拼接结果）。
        raw_actor_dims: dict[str, int] = {}
        num_actor_obs = 0
        for obs_group in obs_groups["policy"]:
            assert len(obs[obs_group].shape) == 2, "HeightmapActorCritic 只支持 1D 观测输入。"
            dim = obs[obs_group].shape[-1]
            raw_actor_dims[obs_group] = dim
            num_actor_obs += dim

        num_critic_obs = 0
        for obs_group in obs_groups["critic"]:
            assert len(obs[obs_group].shape) == 2, "HeightmapActorCritic 只支持 1D 观测输入。"
            num_critic_obs += obs[obs_group].shape[-1]

        # 仅对 "heightmap" 观测组应用高程图编码（避免切片操作）。
        self.heightmap_group_name = "heightmap"
        self.heightmap_embedding: HeightmapEmbedding | None = None
        self._heightmap_enabled = False

        if heightmap_size > 0:
            if self.heightmap_group_name not in raw_actor_dims:
                raise ValueError(
                    "HeightmapActorCritic expects 'heightmap' in obs_groups['policy'] when heightmap is enabled."
                )
            raw_heightmap_dim = raw_actor_dims[self.heightmap_group_name]
            if int(heightmap_size) != int(raw_heightmap_dim):
                raise ValueError("heightmap_size does not match heightmap observation dimension.")
            if self.heightmap_group_name in obs_groups["critic"]:
                raw_heightmap_dim_critic = int(obs[self.heightmap_group_name].shape[-1])
                if int(raw_heightmap_dim_critic) != int(raw_heightmap_dim):
                    raise ValueError("heightmap observation dimension mismatch between actor and critic groups.")

            self.heightmap_embedding = HeightmapEmbedding(
                heightmap_size=heightmap_size,
                output_size=heightmap_output_size,
                channels=heightmap_channels,
                kernel_sizes=heightmap_kernel_sizes,
                strides=heightmap_strides,
                force_zero_embedding=heightmap_force_zero_embedding,
                activation=activation,
            )

            # 将 heightmap group 替换为 embedding 后的维度。
            num_actor_obs = num_actor_obs - raw_heightmap_dim + int(heightmap_output_size)
            if num_actor_obs <= 0:
                raise ValueError("Invalid heightmap configuration results in non-positive policy dimension.")
            self._heightmap_enabled = True
        elif self.heightmap_group_name in raw_actor_dims:
            # 禁用高度图但仍配置了 heightmap group，会导致维度不一致。
            raise ValueError("heightmap_size=0 but 'heightmap' group is still included in policy obs_groups.")

        # Actor 网络（输入为拼接后的 actor obs）。
        if self.state_dependent_std:
            self.actor = MLP(num_actor_obs, [2, num_actions], actor_hidden_dims, activation)
        else:
            self.actor = MLP(num_actor_obs, num_actions, actor_hidden_dims, activation)
        print(f"Actor MLP: {self.actor}")

        # Actor 归一化（作用于高程图替换后的 actor obs）。
        self.actor_obs_normalization = actor_obs_normalization
        if actor_obs_normalization:
            self.actor_obs_normalizer = EmpiricalNormalization(num_actor_obs)
        else:
            self.actor_obs_normalizer = torch.nn.Identity()

        # Critic 网络保持原样（不做高程图编码）。
        self.critic = MLP(num_critic_obs, 1, critic_hidden_dims, activation)
        print(f"Critic MLP: {self.critic}")

        self.critic_obs_normalization = critic_obs_normalization
        if critic_obs_normalization:
            self.critic_obs_normalizer = EmpiricalNormalization(num_critic_obs)
        else:
            self.critic_obs_normalizer = torch.nn.Identity()

        # 初始化动作噪声参数。
        if self.state_dependent_std:
            torch.nn.init.zeros_(self.actor[-2].weight[num_actions:])
            if self.noise_std_type == "scalar":
                torch.nn.init.constant_(self.actor[-2].bias[num_actions:], init_noise_std)
            elif self.noise_std_type == "log":
                torch.nn.init.constant_(
                    self.actor[-2].bias[num_actions:], torch.log(torch.tensor(init_noise_std + 1e-7))
                )
            else:
                raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        else:
            if self.noise_std_type == "scalar":
                self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
            elif self.noise_std_type == "log":
                self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
            else:
                raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        self.distribution = None
        Normal.set_default_validate_args(False)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass

    def forward(self) -> None:
        raise NotImplementedError

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    def _update_distribution(self, obs: torch.Tensor) -> None:
        if self.state_dependent_std:
            mean_and_std = self.actor(obs)
            if self.noise_std_type == "scalar":
                mean, std = torch.unbind(mean_and_std, dim=-2)
                std = F.softplus(std)
                std = std.clamp(min=self.min_std, max=self.max_std)
            elif self.noise_std_type == "log":
                mean, log_std = torch.unbind(mean_and_std, dim=-2)
                log_std = log_std.clamp(min=self.log_std_min, max=self.log_std_max)
                std = torch.exp(log_std)
            else:
                raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        else:
            mean = self.actor(obs)
            if self.noise_std_type == "scalar":
                base_std = F.softplus(self.std).clamp(min=self.min_std, max=self.max_std)
                std = base_std.expand_as(mean)
            elif self.noise_std_type == "log":
                log_std = self.log_std.clamp(min=self.log_std_min, max=self.log_std_max)
                std = torch.exp(log_std).expand_as(mean)
            else:
                raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        # Guard against NaN/Inf to avoid invalid Normal parameters.
        if not torch.isfinite(mean).all():
            mean = torch.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)
        if not torch.isfinite(std).all():
            std = torch.nan_to_num(std, nan=self.min_std, posinf=self.max_std, neginf=self.min_std)
        std = std.clamp(min=self.min_std, max=self.max_std)
        self.distribution = Normal(mean, std)

    def act(self, obs: TensorDict, **kwargs: dict[str, Any]) -> torch.Tensor:
        obs = self.get_actor_obs(obs)
        obs = self.actor_obs_normalizer(obs)
        self._update_distribution(obs)
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        obs = self.get_actor_obs(obs)
        obs = self.actor_obs_normalizer(obs)
        if self.state_dependent_std:
            return self.actor(obs)[..., 0, :]
        return self.actor(obs)

    def evaluate(self, obs: TensorDict, **kwargs: dict[str, Any]) -> torch.Tensor:
        obs = self.get_critic_obs(obs)
        obs = self.critic_obs_normalizer(obs)
        return self.critic(obs)

    def get_actor_obs(self, obs: TensorDict) -> torch.Tensor:
        # 对 heightmap 组进行编码，其它组保持原样。
        obs_list: list[torch.Tensor] = []
        for obs_group in self.obs_groups["policy"]:
            if obs_group == self.heightmap_group_name and self._heightmap_enabled:
                assert self.heightmap_embedding is not None
                obs_list.append(self.heightmap_embedding(obs[obs_group]))
            else:
                obs_list.append(obs[obs_group])
        return torch.cat(obs_list, dim=-1)

    def get_critic_obs(self, obs: TensorDict) -> torch.Tensor:
        obs_list = [obs[obs_group] for obs_group in self.obs_groups["critic"]]
        return torch.cat(obs_list, dim=-1)

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        if self.actor_obs_normalization:
            actor_obs = self.get_actor_obs(obs)
            self.actor_obs_normalizer.update(actor_obs)
        if self.critic_obs_normalization:
            critic_obs = self.get_critic_obs(obs)
            self.critic_obs_normalizer.update(critic_obs)

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> bool:
        super().load_state_dict(state_dict, strict=strict)
        return True
