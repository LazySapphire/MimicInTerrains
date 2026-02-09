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
    # 计算卷积输出尺寸（与 PyTorch Conv2d 公式一致）。
    return math.floor((size + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1)


class DepthImageEncoder(nn.Module):
    """将单帧深度图（扁平输入）编码为低维视觉特征。"""

    def __init__(
        self,
        depth_size: int,
        depth_image_shape: tuple[int, int],
        output_size: int,
        channels: Sequence[int],
        kernel_sizes: Sequence[int],
        strides: Sequence[int],
        activation: str,
    ):
        super().__init__()
        if depth_size <= 0:
            raise ValueError("depth_size must be positive.")
        if len(depth_image_shape) != 2:
            raise ValueError("depth_image_shape must be (H, W).")
        if len(channels) == 0 or len(channels) != len(kernel_sizes) or len(channels) != len(strides):
            raise ValueError("channels, kernel_sizes, strides must be non-empty and have the same length.")

        h, w = int(depth_image_shape[0]), int(depth_image_shape[1])
        if h <= 0 or w <= 0:
            raise ValueError("depth_image_shape must be positive.")
        if h * w != int(depth_size):
            raise ValueError("depth_size must equal depth_image_shape[0] * depth_image_shape[1].")
        self._height = h
        self._width = w

        act = resolve_nn_activation(activation)
        layers: list[nn.Module] = []
        in_ch = 1
        out_h = h
        out_w = w
        for out_ch, k, s in zip(channels, kernel_sizes, strides):
            # Same padding: k=5 -> pad=2, k=3 -> pad=1
            pad = int(k) // 2
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=int(k), stride=int(s), padding=pad))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(act)
            out_h = _conv_out_dim(out_h, int(k), int(s), padding=pad)
            out_w = _conv_out_dim(out_w, int(k), int(s), padding=pad)
            in_ch = out_ch
        if out_h <= 0 or out_w <= 0:
            raise ValueError("Invalid depth conv configuration leads to non-positive spatial size.")

        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(in_ch * out_h * out_w, int(output_size))

    def forward(self, depth_flat: torch.Tensor) -> torch.Tensor:
        x = depth_flat.view(-1, 1, self._height, self._width)
        x = self.conv(x)
        x = x.view(x.shape[0], -1)
        return self.fc(x)


class DepthEmbedding(nn.Module):
    """深度视觉 embedding 模块（单相机）。"""

    def __init__(
        self,
        depth_size: int,
        depth_image_shape: tuple[int, int],
        output_size: int,
        channels: Sequence[int],
        kernel_sizes: Sequence[int],
        strides: Sequence[int],
        activation: str,
    ):
        super().__init__()
        self.depth_size = int(depth_size)
        self.encoder = DepthImageEncoder(
            depth_size=self.depth_size,
            depth_image_shape=depth_image_shape,
            output_size=output_size,
            channels=channels,
            kernel_sizes=kernel_sizes,
            strides=strides,
            activation=activation,
        )

    def forward(self, depth_flat: torch.Tensor) -> torch.Tensor:
        if self.depth_size <= 0:
            raise ValueError("depth_size must be positive when embedding is used.")
        return self.encoder(depth_flat)


class DepthVisionActorCritic(nn.Module):
    """Actor 用双深度相机视觉，Critic 保持特权状态/高程图输入。"""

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
        activation: str = "relu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        state_dependent_std: bool = False,
        min_std: float = 0.018,
        max_std: float = 2.72,
        log_std_min: float = -4.0,
        log_std_max: float = 1.0,
        depth_head_size: int = 0,
        depth_back_size: int = 0,
        depth_image_shape: tuple[int, int] = (36, 64),
        depth_output_size: int = 64,
        depth_channels: Sequence[int] = (16, 32, 32),
        depth_kernel_sizes: Sequence[int] = (5, 3, 3),
        depth_strides: Sequence[int] = (2, 2, 1),
        heightmap_size: int = 0,
        heightmap_image_shape: tuple[int, int] = (32, 32),
        heightmap_output_size: int = 64,
        heightmap_channels: Sequence[int] = (16, 32, 32),
        heightmap_kernel_sizes: Sequence[int] = (5, 3, 3),
        heightmap_strides: Sequence[int] = (2, 2, 1),
        **kwargs: dict[str, Any],
    ) -> None:
        if kwargs:
            print(
                "DepthVisionActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs])
            )
        super().__init__()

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

        raw_actor_dims: dict[str, int] = {}
        num_actor_obs = 0
        for obs_group in obs_groups["policy"]:
            assert len(obs[obs_group].shape) == 2, "DepthVisionActorCritic 只支持 1D 观测输入。"
            dim = int(obs[obs_group].shape[-1])
            raw_actor_dims[obs_group] = dim
            num_actor_obs += dim

        num_critic_obs = 0
        for obs_group in obs_groups["critic"]:
            assert len(obs[obs_group].shape) == 2, "DepthVisionActorCritic 只支持 1D 观测输入。"
            num_critic_obs += int(obs[obs_group].shape[-1])

        # 固定使用两个深度相机分组：depth_head 与 depth_back。
        self.depth_head_group_name = "depth_head"
        self.depth_back_group_name = "depth_back"
        self.depth_head_embedding: DepthEmbedding | None = None
        self.depth_back_embedding: DepthEmbedding | None = None
        self._depth_head_enabled = False
        self._depth_back_enabled = False

        if depth_head_size > 0:
            if self.depth_head_group_name not in raw_actor_dims:
                raise ValueError(
                    f"DepthVisionActorCritic expects '{self.depth_head_group_name}' in obs_groups['policy'] "
                    "when head depth is enabled."
                )
            raw_depth_dim = raw_actor_dims[self.depth_head_group_name]
            if int(depth_head_size) != int(raw_depth_dim):
                raise ValueError("depth_head_size does not match head depth observation dimension.")
            self.depth_head_embedding = DepthEmbedding(
                depth_size=depth_head_size,
                depth_image_shape=depth_image_shape,
                output_size=depth_output_size,
                channels=depth_channels,
                kernel_sizes=depth_kernel_sizes,
                strides=depth_strides,
                activation=activation,
            )
            num_actor_obs = num_actor_obs - raw_depth_dim + int(depth_output_size)
            self._depth_head_enabled = True
        elif self.depth_head_group_name in raw_actor_dims:
            raise ValueError(
                f"depth_head_size=0 but '{self.depth_head_group_name}' group is still included in policy obs_groups."
            )

        if depth_back_size > 0:
            if self.depth_back_group_name not in raw_actor_dims:
                raise ValueError(
                    f"DepthVisionActorCritic expects '{self.depth_back_group_name}' in obs_groups['policy'] "
                    "when back depth is enabled."
                )
            raw_depth_dim = raw_actor_dims[self.depth_back_group_name]
            if int(depth_back_size) != int(raw_depth_dim):
                raise ValueError("depth_back_size does not match back depth observation dimension.")
            self.depth_back_embedding = DepthEmbedding(
                depth_size=depth_back_size,
                depth_image_shape=depth_image_shape,
                output_size=depth_output_size,
                channels=depth_channels,
                kernel_sizes=depth_kernel_sizes,
                strides=depth_strides,
                activation=activation,
            )
            num_actor_obs = num_actor_obs - raw_depth_dim + int(depth_output_size)
            self._depth_back_enabled = True
        elif self.depth_back_group_name in raw_actor_dims:
            raise ValueError(
                f"depth_back_size=0 but '{self.depth_back_group_name}' group is still included in policy obs_groups."
            )

        if num_actor_obs <= 0:
            raise ValueError("Invalid depth configuration results in non-positive policy dimension.")

        # Critic 侧的特权高度图编码器（与深度网络同结构参数）。
        self.heightmap_group_name = "heightmap"
        self.heightmap_embedding: DepthEmbedding | None = None
        self._heightmap_enabled = False
        if heightmap_size > 0:
            if self.heightmap_group_name not in raw_actor_dims:
                # heightmap 仅用于 critic，因此不在 actor obs_groups 中也可以。
                pass
            if self.heightmap_group_name not in obs_groups["critic"]:
                raise ValueError("heightmap must be included in critic obs_groups when heightmap_size > 0.")
            self.heightmap_embedding = DepthEmbedding(
                depth_size=heightmap_size,
                depth_image_shape=heightmap_image_shape,
                output_size=heightmap_output_size,
                channels=heightmap_channels,
                kernel_sizes=heightmap_kernel_sizes,
                strides=heightmap_strides,
                activation=activation,
            )
            # critic 输入维度替换为 embedding 维度
            raw_heightmap_dim = int(obs[self.heightmap_group_name].shape[-1])
            num_critic_obs = num_critic_obs - raw_heightmap_dim + int(heightmap_output_size)
            if num_critic_obs <= 0:
                raise ValueError("Invalid heightmap configuration results in non-positive critic dimension.")
            self._heightmap_enabled = True

        if self.state_dependent_std:
            self.actor = MLP(num_actor_obs, [2, num_actions], actor_hidden_dims, activation)
        else:
            self.actor = MLP(num_actor_obs, num_actions, actor_hidden_dims, activation)
        print(f"Actor MLP: {self.actor}")

        self.actor_obs_normalization = actor_obs_normalization
        if actor_obs_normalization:
            self.actor_obs_normalizer = EmpiricalNormalization(num_actor_obs)
        else:
            self.actor_obs_normalizer = torch.nn.Identity()

        self.critic = MLP(num_critic_obs, 1, critic_hidden_dims, activation)
        print(f"Critic MLP: {self.critic}")

        self.critic_obs_normalization = critic_obs_normalization
        if critic_obs_normalization:
            self.critic_obs_normalizer = EmpiricalNormalization(num_critic_obs)
        else:
            self.critic_obs_normalizer = torch.nn.Identity()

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
        obs_list: list[torch.Tensor] = []
        for obs_group in self.obs_groups["policy"]:
            if obs_group == self.depth_head_group_name and self._depth_head_enabled:
                assert self.depth_head_embedding is not None
                obs_list.append(self.depth_head_embedding(obs[obs_group]))
            elif obs_group == self.depth_back_group_name and self._depth_back_enabled:
                assert self.depth_back_embedding is not None
                obs_list.append(self.depth_back_embedding(obs[obs_group]))
            else:
                obs_list.append(obs[obs_group])
        return torch.cat(obs_list, dim=-1)

    def get_critic_obs(self, obs: TensorDict) -> torch.Tensor:
        obs_list: list[torch.Tensor] = []
        for obs_group in self.obs_groups["critic"]:
            if obs_group == self.heightmap_group_name and self._heightmap_enabled:
                assert self.heightmap_embedding is not None
                obs_list.append(self.heightmap_embedding(obs[obs_group]))
            else:
                obs_list.append(obs[obs_group])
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
