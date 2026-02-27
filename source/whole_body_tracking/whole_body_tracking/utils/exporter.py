# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import copy
import os
import torch

import onnx

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_rl.rsl_rl.exporter import _OnnxPolicyExporter

from whole_body_tracking.tasks.tracking.mdp import MotionCommand
from whole_body_tracking.utils.depth_vision_actor_critic import DepthEmbedding, DepthVisionActorCritic
from whole_body_tracking.utils.heightmap_actor_critic import HeightmapActorCritic, HeightmapEmbedding


def get_env_observations(env: ManagerBasedRLEnv):
    if hasattr(env, "get_observations"):
        return env.get_observations()
    unwrapped = getattr(env, "unwrapped", env)
    if hasattr(unwrapped, "observation_manager"):
        return unwrapped.observation_manager.compute()
    if hasattr(unwrapped, "_get_observations"):
        return unwrapped._get_observations()
    raise AttributeError("Environment does not expose an observation getter.")


def export_motion_policy_as_onnx(
    env: ManagerBasedRLEnv,
    actor_critic: object,
    path: str,
    normalizer: object | None = None,
    filename="policy.onnx",
    verbose=False,
    include_motion_data: bool = False,
):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    policy_exporter = _OnnxMotionPolicyExporter(env, actor_critic, normalizer, verbose, include_motion_data)
    policy_exporter.export(path, filename)


class _OnnxMotionPolicyExporter(_OnnxPolicyExporter):
    def __init__(self, env: ManagerBasedRLEnv, actor_critic, normalizer=None, verbose=False, include_motion_data=False):
        super().__init__(actor_critic, normalizer, verbose)
        self.include_motion_data = include_motion_data
        if include_motion_data:
            cmd: MotionCommand = env.command_manager.get_term("motion")
            self.joint_pos = cmd.motion.joint_pos.to("cpu")
            self.joint_vel = cmd.motion.joint_vel.to("cpu")
            self.body_pos_w = cmd.motion.body_pos_w.to("cpu")
            self.body_quat_w = cmd.motion.body_quat_w.to("cpu")
            self.body_lin_vel_w = cmd.motion.body_lin_vel_w.to("cpu")
            self.body_ang_vel_w = cmd.motion.body_ang_vel_w.to("cpu")
            self.time_step_total = self.joint_pos.shape[0]
        else:
            self.joint_pos = None
            self.joint_vel = None
            self.body_pos_w = None
            self.body_quat_w = None
            self.body_lin_vel_w = None
            self.body_ang_vel_w = None
            self.time_step_total = 1
        self._obs_dim = None

        # 若是带视觉编码的策略，则替换为包含编码器的导出 wrapper。
        if isinstance(actor_critic, HeightmapActorCritic) and actor_critic._heightmap_enabled:  # type: ignore[attr-defined]
            self.actor = _OnnxHeightmapActorWrapper(env, actor_critic, normalizer)
            self.normalizer = torch.nn.Identity()
            self._obs_dim = self.actor.obs_dim
        elif isinstance(actor_critic, DepthVisionActorCritic) and (
            actor_critic._depth_head_enabled or actor_critic._depth_back_enabled  # type: ignore[attr-defined]
        ):
            self.actor = _OnnxDepthActorWrapper(env, actor_critic, normalizer)
            self.normalizer = torch.nn.Identity()
            self._obs_dim = self.actor.obs_dim

    def forward(self, x, time_step=None):
        actions = self.actor(self.normalizer(x))
        if not self.include_motion_data:
            return actions
        if time_step is None:
            raise ValueError("time_step must be provided when include_motion_data is True.")
        time_step_clamped = torch.clamp(time_step.long().squeeze(-1), max=self.time_step_total - 1)
        return (
            actions,
            self.joint_pos[time_step_clamped],
            self.joint_vel[time_step_clamped],
            self.body_pos_w[time_step_clamped],
            self.body_quat_w[time_step_clamped],
            self.body_lin_vel_w[time_step_clamped],
            self.body_ang_vel_w[time_step_clamped],
        )

    def export(self, path, filename):
        self.to("cpu")
        if self._obs_dim is None:
            obs_dim = self.actor[0].in_features
        else:
            obs_dim = self._obs_dim
        obs = torch.zeros(1, obs_dim)
        time_step = torch.zeros(1, 1)
        if self.include_motion_data:
            inputs = (obs, time_step)
            input_names = ["obs", "time_step"]
            output_names = [
                "actions",
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            ]
        else:
            inputs = (obs,)
            input_names = ["obs"]
            output_names = ["actions"]
        torch.onnx.export(
            self,
            inputs,
            os.path.join(path, filename),
            export_params=True,
            opset_version=11,
            verbose=self.verbose,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes={},
        )


class _OnnxHeightmapActorWrapper(torch.nn.Module):
    """ONNX 导出用的 wrapper：在前向中包含高程图编码器。"""

    def __init__(self, env: ManagerBasedRLEnv, actor_critic: HeightmapActorCritic, normalizer=None):
        super().__init__()
        # 复制 Actor 与编码器，避免修改原模型状态。
        self.actor = copy.deepcopy(actor_critic.actor)
        self.heightmap_embedding: HeightmapEmbedding = copy.deepcopy(actor_critic.heightmap_embedding)
        self.obs_groups = actor_critic.obs_groups
        self.heightmap_group_name = actor_critic.heightmap_group_name

        # 解析 policy 组中每个 group 的维度，用于扁平输入切分。
        obs = get_env_observations(env)
        self._group_dims: dict[str, int] = {}
        for group in self.obs_groups["policy"]:
            if group not in obs:
                raise ValueError(f"Observation group '{group}' not found for ONNX export.")
            self._group_dims[group] = int(obs[group].shape[-1])

        # 总输入维度（policy 组拼接后的维度）。
        self.obs_dim = sum(self._group_dims.values())

        # 观测归一化（优先使用传入 normalizer，其次使用 policy 自带的 normalizer）。
        if normalizer is not None:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = copy.deepcopy(actor_critic.actor_obs_normalizer)

    def forward(self, obs_flat: torch.Tensor) -> torch.Tensor:
        # 将扁平输入拆分为各观测组，并对 heightmap 组进行编码。
        obs_list: list[torch.Tensor] = []
        cursor = 0
        for group in self.obs_groups["policy"]:
            dim = self._group_dims[group]
            group_obs = obs_flat[:, cursor : cursor + dim]
            cursor += dim
            if group == self.heightmap_group_name:
                group_obs = self.heightmap_embedding(group_obs)
            obs_list.append(group_obs)
        actor_obs = torch.cat(obs_list, dim=-1)
        actor_obs = self.normalizer(actor_obs)
        return self.actor(actor_obs)


class _OnnxDepthActorWrapper(torch.nn.Module):
    """ONNX 导出用的 wrapper：在前向中包含深度编码器。"""

    def __init__(self, env: ManagerBasedRLEnv, actor_critic: DepthVisionActorCritic, normalizer=None):
        super().__init__()
        self.actor = copy.deepcopy(actor_critic.actor)
        self.depth_head_embedding: DepthEmbedding | None = None
        self.depth_back_embedding: DepthEmbedding | None = None
        if actor_critic.depth_head_embedding is not None:
            self.depth_head_embedding = copy.deepcopy(actor_critic.depth_head_embedding)
        if actor_critic.depth_back_embedding is not None:
            self.depth_back_embedding = copy.deepcopy(actor_critic.depth_back_embedding)
        self.obs_groups = actor_critic.obs_groups
        self.depth_head_group_name = actor_critic.depth_head_group_name
        self.depth_back_group_name = actor_critic.depth_back_group_name

        obs = get_env_observations(env)
        self._group_dims: dict[str, int] = {}
        for group in self.obs_groups["policy"]:
            if group not in obs:
                raise ValueError(f"Observation group '{group}' not found for ONNX export.")
            self._group_dims[group] = int(obs[group].shape[-1])
        self.obs_dim = sum(self._group_dims.values())

        if normalizer is not None:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = copy.deepcopy(actor_critic.actor_obs_normalizer)

    def forward(self, obs_flat: torch.Tensor) -> torch.Tensor:
        obs_list: list[torch.Tensor] = []
        cursor = 0
        for group in self.obs_groups["policy"]:
            dim = self._group_dims[group]
            group_obs = obs_flat[:, cursor : cursor + dim]
            cursor += dim
            if group == self.depth_head_group_name and self.depth_head_embedding is not None:
                group_obs = self.depth_head_embedding(group_obs)
            elif group == self.depth_back_group_name and self.depth_back_embedding is not None:
                group_obs = self.depth_back_embedding(group_obs)
            obs_list.append(group_obs)
        actor_obs = torch.cat(obs_list, dim=-1)
        actor_obs = self.normalizer(actor_obs)
        return self.actor(actor_obs)


def list_to_csv_str(arr, *, decimals: int = 3, delimiter: str = ",") -> str:
    fmt = f"{{:.{decimals}f}}"
    return delimiter.join(
        fmt.format(x) if isinstance(x, (int, float)) else str(x) for x in arr  # numbers → format, strings → as-is
    )


def attach_onnx_metadata(env: ManagerBasedRLEnv, run_path: str, path: str, filename="policy.onnx") -> None:
    onnx_path = os.path.join(path, filename)

    observation_names = env.observation_manager.active_terms["policy"]
    observation_history_lengths: list[int] = []

    if env.observation_manager.cfg.policy.history_length is not None:
        observation_history_lengths = [env.observation_manager.cfg.policy.history_length] * len(observation_names)
    else:
        for name in observation_names:
            term_cfg = env.observation_manager.cfg.policy.to_dict()[name]
            history_length = term_cfg["history_length"]
            observation_history_lengths.append(1 if history_length == 0 else history_length)

    metadata = {
        "run_path": run_path,
        "joint_names": env.scene["robot"].data.joint_names,
        "joint_stiffness": env.scene["robot"].data.joint_stiffness[0].cpu().tolist(),
        "joint_damping": env.scene["robot"].data.joint_damping[0].cpu().tolist(),
        "default_joint_pos": env.scene["robot"].data.default_joint_pos_nominal.cpu().tolist(),
        "command_names": env.command_manager.active_terms,
        "observation_names": observation_names,
        "observation_history_lengths": observation_history_lengths,
        "action_scale": env.action_manager.get_term("joint_pos")._scale[0].cpu().tolist(),
        "anchor_body_name": env.command_manager.get_term("motion").cfg.anchor_body_name,
        "body_names": env.command_manager.get_term("motion").cfg.body_names,
    }

    model = onnx.load(onnx_path)

    for k, v in metadata.items():
        entry = onnx.StringStringEntryProto()
        entry.key = k
        entry.value = list_to_csv_str(v) if isinstance(v, list) else str(v)
        model.metadata_props.append(entry)

    onnx.save(model, onnx_path)
