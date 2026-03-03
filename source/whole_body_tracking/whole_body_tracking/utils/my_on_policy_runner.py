import copy
import os
import time
from collections import deque

import torch

from rsl_rl.env import VecEnv
from rsl_rl.runners import on_policy_runner as rsl_on_policy_runner
from rsl_rl.runners.on_policy_runner import OnPolicyRunner

from isaaclab_rl.rsl_rl import export_policy_as_onnx

import wandb
from whole_body_tracking.utils.depth_vision_actor_critic import DepthVisionActorCritic
from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx, get_env_observations
from whole_body_tracking.utils.heightmap_actor_critic import HeightmapActorCritic

# 将自定义策略类注册到 rsl_rl 的 runner 命名空间，确保 class_name 可被 eval 找到。
rsl_on_policy_runner.HeightmapActorCritic = HeightmapActorCritic
rsl_on_policy_runner.DepthVisionActorCritic = DepthVisionActorCritic


def _nonfinite_mask_from_tensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if not torch.is_tensor(tensor):
        return None
    if tensor.numel() == 0:
        return None
    if tensor.dim() == 0:
        return ~torch.isfinite(tensor).unsqueeze(0)
    if tensor.dim() == 1:
        return ~torch.isfinite(tensor)
    flat = tensor.view(tensor.shape[0], -1)
    return ~torch.isfinite(flat).all(dim=1)


def _nonfinite_mask_from_data(data) -> torch.Tensor | None:
    if torch.is_tensor(data):
        return _nonfinite_mask_from_tensor(data)
    if isinstance(data, dict) or hasattr(data, "items"):
        mask = None
        for _, value in data.items():
            if not torch.is_tensor(value):
                continue
            value_mask = _nonfinite_mask_from_tensor(value)
            if value_mask is None:
                continue
            mask = value_mask if mask is None else (mask | value_mask)
        return mask
    return None


def _nan_to_num_data(data):
    if torch.is_tensor(data):
        return torch.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if isinstance(data, dict) or hasattr(data, "items"):
        for key, value in data.items():
            if torch.is_tensor(value):
                data[key] = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        return data
    return data


def _merge_nonfinite_masks(*masks: torch.Tensor | None) -> torch.Tensor | None:
    merged = None
    for mask in masks:
        if mask is None:
            continue
        merged = mask if merged is None else (merged | mask)
    return merged


def _to_float_scalar(value) -> float | None:
    if torch.is_tensor(value):
        if value.numel() == 0:
            return None
        return float(value.detach().float().mean().item())
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_episode_timeout_rate(ep_infos: list[dict]) -> float | None:
    """Extract mean Episode_Termination/time_out from collected episode infos."""
    values: list[float] = []
    keys = ("Episode_Termination/time_out", "Termination/time_out", "time_out")
    for info in ep_infos:
        if not isinstance(info, dict):
            continue
        timeout_value = None
        for key in keys:
            if key in info:
                timeout_value = info[key]
                break
        if timeout_value is None:
            continue
        value = _to_float_scalar(timeout_value)
        if value is not None:
            values.append(value)
    if len(values) == 0:
        return None
    return float(sum(values) / len(values))


def _resolve_visual_heightmap_mode(env) -> str:
    """从 env.cfg 读取视觉高程图模式，默认返回 'on'。"""
    cfg = getattr(env.unwrapped, "cfg", None)
    if cfg is None:
        return "on"
    return getattr(cfg, "visual_heightmap_mode", "on")


def _resolve_visual_depth_mode(env) -> str:
    """从 env.cfg 读取深度视觉模式，默认返回 'on'。"""
    cfg = getattr(env.unwrapped, "cfg", None)
    if cfg is None:
        return "on"
    return getattr(cfg, "visual_depth_mode", "on")


def _use_task_visual_heightmap_mode(env) -> bool:
    """决定是否用任务配置驱动视觉策略开关，默认 True。"""
    cfg = getattr(env.unwrapped, "cfg", None)
    if cfg is None:
        return True
    # True: 由任务 visual_heightmap_mode 决定是否启用视觉/置零。
    # False: 由策略配置决定（例如 heightmap_force_zero_embedding）。
    return getattr(cfg, "visual_heightmap_use_task_mode", True)


def _configure_heightmap_policy_from_policy_cfg(env, cfg: dict) -> dict:
    """保持策略配置不变，只做必要的 obs_groups 对齐与一致性检查。"""
    policy_cfg = cfg.get("policy", {})
    heightmap_size = int(policy_cfg.get("heightmap_size", 0) or 0)

    obs_groups_cfg = cfg.get("obs_groups", {})
    policy_groups = obs_groups_cfg.get("policy", ["policy"])

    # 仅根据策略配置决定是否接入 heightmap 组：
    # - heightmap_size > 0: 使用视觉（是否置零由 heightmap_force_zero_embedding 决定）
    # - heightmap_size == 0: 不使用视觉
    if heightmap_size > 0:
        if "heightmap" not in policy_groups:
            policy_groups = list(policy_groups) + ["heightmap"]
        obs_groups_cfg["policy"] = policy_groups
        cfg["obs_groups"] = obs_groups_cfg

        obs = get_env_observations(env)
        if "heightmap" not in obs:
            raise ValueError(
                "heightmap_size > 0 but env has no 'heightmap' observation. "
                "Enable it in the task or set visual_heightmap_use_task_mode=True."
            )
        obs_size = int(obs["heightmap"].shape[-1])
        if heightmap_size not in (0, obs_size):
            raise ValueError("heightmap_size does not match heightmap observation dimension.")
    else:
        # 不使用视觉时移除 policy 组的 heightmap 项，避免维度不一致。
        if "policy" in obs_groups_cfg:
            obs_groups_cfg["policy"] = [g for g in obs_groups_cfg["policy"] if g != "heightmap"]
        cfg["obs_groups"] = obs_groups_cfg

    return cfg


def _configure_heightmap_policy(env, train_cfg: dict) -> dict:
    """根据视觉模式配置 obs_groups 与 heightmap 参数。"""
    cfg = copy.deepcopy(train_cfg)
    policy_cfg = cfg.get("policy", {})
    if policy_cfg.get("class_name") != "HeightmapActorCritic":
        return cfg

    if not _use_task_visual_heightmap_mode(env):
        # 策略配置优先：不覆盖 heightmap_force_zero_embedding 等参数。
        return _configure_heightmap_policy_from_policy_cfg(env, cfg)

    mode = _resolve_visual_heightmap_mode(env)
    if mode == "zero":
        # zero 模式下输出全零 embedding：编码器仍参与前向/导出，但梯度为 0。
        policy_cfg["heightmap_force_zero_embedding"] = True
    else:
        policy_cfg["heightmap_force_zero_embedding"] = False

    if mode == "off":
        # 关闭模式：禁用视觉输入，防止错误切片。
        policy_cfg["heightmap_size"] = 0
        # 同时移除 policy 中的 heightmap group。
        obs_groups_cfg = cfg.get("obs_groups", {})
        if "policy" in obs_groups_cfg:
            obs_groups_cfg["policy"] = [g for g in obs_groups_cfg["policy"] if g != "heightmap"]
        cfg["obs_groups"] = obs_groups_cfg
        return cfg
    if mode not in ("on", "zero"):
        raise ValueError(f"Invalid visual_heightmap_mode: {mode}. Use 'off', 'zero', or 'on'.")

    # 开启或置零模式下，确保 heightmap group 进入 policy obs_groups。
    # obs_groups 决定 policy 输入拼接顺序。
    obs_groups_cfg = cfg.get("obs_groups", {})
    policy_groups = obs_groups_cfg.get("policy", ["policy"])
    if "heightmap" not in policy_groups:
        policy_groups = list(policy_groups) + ["heightmap"]  # 显式追加可避免手动切片维护
    obs_groups_cfg["policy"] = policy_groups
    cfg["obs_groups"] = obs_groups_cfg

    # 从环境观测中读取 heightmap 维度，写回配置以避免不一致。
    obs = get_env_observations(env)
    if "heightmap" not in obs:
        raise ValueError("heightmap group not found in observations.")
    heightmap_size = int(obs["heightmap"].shape[-1])
    if "heightmap_size" in policy_cfg and policy_cfg["heightmap_size"] not in (0, heightmap_size):
        raise ValueError("heightmap_size does not match heightmap observation dimension.")
    policy_cfg["heightmap_size"] = heightmap_size
    return cfg


def _configure_depth_vision_policy(env, train_cfg: dict) -> dict:
    """配置深度视觉策略：actor 用 depth，critic 保留地形特权 heightmap。"""
    cfg = copy.deepcopy(train_cfg)
    policy_cfg = cfg.get("policy", {})
    if policy_cfg.get("class_name") != "DepthVisionActorCritic":
        return cfg

    depth_mode = _resolve_visual_depth_mode(env)
    heightmap_mode = _resolve_visual_heightmap_mode(env)

    obs = get_env_observations(env)
    obs_groups_cfg = cfg.get("obs_groups", {})
    policy_groups = list(obs_groups_cfg.get("policy", ["policy"]))
    critic_groups = list(obs_groups_cfg.get("critic", ["critic"]))

    # actor 只吃深度视觉，不吃地形特权 heightmap。
    policy_groups = [g for g in policy_groups if g != "heightmap"]

    if depth_mode == "off":
        policy_cfg["depth_head_size"] = 0
        policy_cfg["depth_back_size"] = 0
        policy_groups = [g for g in policy_groups if g not in ("depth_head", "depth_back")]
    elif depth_mode == "on":
        # 确保头/背深度组进入 actor obs_groups
        if "depth_head" not in policy_groups:
            policy_groups.append("depth_head")
        if "depth_back" not in policy_groups:
            policy_groups.append("depth_back")
        if "depth_head" not in obs or "depth_back" not in obs:
            raise ValueError(
                "depth_head/depth_back group not found in observations. Please enable depth observation in task config."
            )
        depth_head_size = int(obs["depth_head"].shape[-1])
        depth_back_size = int(obs["depth_back"].shape[-1])
        if "depth_head_size" in policy_cfg and int(policy_cfg["depth_head_size"]) not in (0, depth_head_size):
            raise ValueError("depth_head_size does not match head depth observation dimension.")
        if "depth_back_size" in policy_cfg and int(policy_cfg["depth_back_size"]) not in (0, depth_back_size):
            raise ValueError("depth_back_size does not match back depth observation dimension.")
        policy_cfg["depth_head_size"] = depth_head_size
        policy_cfg["depth_back_size"] = depth_back_size
        # 自动同步 depth_image_shape，避免与环境 resize_shape 不一致。
        env_cfg = getattr(env.unwrapped, "cfg", None)
        if env_cfg is not None and getattr(env_cfg.observations, "depth_head", None) is not None:
            params = env_cfg.observations.depth_head.depth_image.params
            resize_shape = params.get("resize_shape", None)
            if resize_shape is not None:
                policy_cfg["depth_image_shape"] = tuple(resize_shape)
            else:
                camera_cfg = getattr(getattr(env_cfg, "scene", None), "depth_camera_head", None)
                pattern_cfg = getattr(camera_cfg, "pattern_cfg", None) if camera_cfg is not None else None
                if pattern_cfg is not None:
                    policy_cfg["depth_image_shape"] = (int(pattern_cfg.height), int(pattern_cfg.width))
    else:
        raise ValueError(f"Invalid visual_depth_mode: {depth_mode}. Use 'off' or 'on'.")

    # critic 继续使用地形特权输入（heightmap），提升价值函数训练稳定性。
    if heightmap_mode in ("on", "zero"):
        if "heightmap" not in obs:
            raise ValueError("heightmap group not found in observations.")
        if "heightmap" not in critic_groups:
            critic_groups.append("heightmap")
        # 同步 heightmap_size
        heightmap_size = int(obs["heightmap"].shape[-1])
        if "heightmap_size" in policy_cfg and int(policy_cfg["heightmap_size"]) not in (0, heightmap_size):
            raise ValueError("heightmap_size does not match heightmap observation dimension.")
        policy_cfg["heightmap_size"] = heightmap_size
    elif heightmap_mode == "off":
        critic_groups = [g for g in critic_groups if g != "heightmap"]
    else:
        raise ValueError(f"Invalid visual_heightmap_mode: {heightmap_mode}. Use 'off', 'zero', or 'on'.")

    obs_groups_cfg["policy"] = policy_groups
    obs_groups_cfg["critic"] = critic_groups
    cfg["obs_groups"] = obs_groups_cfg
    return cfg


class MyOnPolicyRunner(OnPolicyRunner):
    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)
        if self.logger_type in ["wandb"]:
            policy_path = path.split("model")[0]
            filename = policy_path.split("/")[-2] + ".onnx"
            export_policy_as_onnx(self.alg.policy, normalizer=self.obs_normalizer, path=policy_path, filename=filename)
            attach_onnx_metadata(self.env.unwrapped, wandb.run.name, path=policy_path, filename=filename)
            wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))


class MotionOnPolicyRunner(OnPolicyRunner):
    def __init__(
        self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu", registry_name: str = None
    ):
        # 在构建 ActorCritic 之前，先同步视觉模式与 policy 配置/obs_groups。
        train_cfg = _configure_depth_vision_policy(env, train_cfg)
        train_cfg = _configure_heightmap_policy(env, train_cfg)
        super().__init__(env, train_cfg, log_dir, device)
        self.registry_name = registry_name

    def _update_curriculum_for_iteration(self, iteration: int, timeout_rate: float | None = None) -> None:
        env = getattr(self.env, "unwrapped", None)
        if env is None:
            env = self.env
        if hasattr(env, "curriculum_manager"):
            setattr(env, "learning_iteration", int(iteration))
            setattr(env, "episode_timeout_rate", timeout_rate)
            env.curriculum_manager.compute(env_ids=None)

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        # Initialize writer
        self._prepare_logging_writer()

        # Randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # Start learning
        obs = self.env.get_observations().to(self.device)
        self.train_mode()  # switch to train mode (for dropout for example)

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)
            irewbuffer = deque(maxlen=100)
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        warned_nonfinite_obs = False
        warned_nonfinite_actions = False
        warned_nonfinite_step = False
        episode_timeout_rate: float | None = None
        for it in range(start_iter, tot_iter):
            self._update_curriculum_for_iteration(it, timeout_rate=episode_timeout_rate)
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    obs_nonfinite_mask = _nonfinite_mask_from_data(obs)
                    if obs_nonfinite_mask is not None and obs_nonfinite_mask.any():
                        if not warned_nonfinite_obs:
                            print("[WARN] Non-finite observations detected before policy act. Sanitizing to zeros.")
                            warned_nonfinite_obs = True
                        obs = _nan_to_num_data(obs)
                    # Sample actions
                    actions = self.alg.act(obs)
                    if not torch.isfinite(actions).all():
                        if not warned_nonfinite_actions:
                            print("[WARN] Non-finite actions detected from policy. Sanitizing transitions.")
                            warned_nonfinite_actions = True
                        actions = torch.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0)
                        # overwrite stored transition tensors to avoid NaN in buffers
                        self.alg.transition.actions = actions
                        for name in ("actions_log_prob", "action_mean", "action_sigma", "values"):
                            tensor = getattr(self.alg.transition, name, None)
                            if torch.is_tensor(tensor):
                                setattr(
                                    self.alg.transition,
                                    name,
                                    torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0),
                                )
                    # Step the environment
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    # sanitize and mark termination for any non-finite outputs
                    nonfinite_mask = _merge_nonfinite_masks(
                        _nonfinite_mask_from_data(rewards),
                        _nonfinite_mask_from_data(dones),
                        _nonfinite_mask_from_data(actions),
                        _nonfinite_mask_from_data(getattr(self.alg.transition, "values", None)),
                        _nonfinite_mask_from_data(getattr(self.alg.transition, "actions_log_prob", None)),
                        _nonfinite_mask_from_data(getattr(self.alg.transition, "action_mean", None)),
                        _nonfinite_mask_from_data(getattr(self.alg.transition, "action_sigma", None)),
                        _nonfinite_mask_from_data(getattr(self.alg.transition, "observations", None)),
                        _nonfinite_mask_from_data(obs),
                    )
                    if nonfinite_mask is not None and nonfinite_mask.any():
                        if not warned_nonfinite_step:
                            print("[WARN] Non-finite step data detected; zeroing and marking done to skip buffer.")
                            warned_nonfinite_step = True
                        obs = _nan_to_num_data(obs)
                        rewards = _nan_to_num_data(rewards)
                        dones = dones.clone()
                        dones[nonfinite_mask] = 1
                        if isinstance(extras, dict):
                            extras = dict(extras)
                            extras["nan_drop_mask"] = nonfinite_mask
                        # overwrite transition tensors for bad envs
                        if isinstance(self.alg.transition.observations, dict) or hasattr(self.alg.transition.observations, "items"):
                            for key, value in self.alg.transition.observations.items():
                                if torch.is_tensor(value):
                                    value[nonfinite_mask] = 0.0
                        elif torch.is_tensor(self.alg.transition.observations):
                            self.alg.transition.observations[nonfinite_mask] = 0.0
                        if torch.is_tensor(self.alg.transition.actions):
                            self.alg.transition.actions[nonfinite_mask] = 0.0
                        for name in ("actions_log_prob", "action_mean", "action_sigma", "values"):
                            tensor = getattr(self.alg.transition, name, None)
                            if torch.is_tensor(tensor):
                                tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
                                tensor[nonfinite_mask] = 0.0
                                setattr(self.alg.transition, name, tensor)
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    # Process the step
                    self.alg.process_env_step(obs, rewards, dones, extras)
                    # Extract intrinsic rewards (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None
                    # Book keeping
                    if self.log_dir is not None:
                        if "episode" in extras:
                            ep_infos.append(extras["episode"])
                        elif "log" in extras:
                            ep_infos.append(extras["log"])
                        # Update rewards
                        if self.alg.rnd:
                            cur_ereward_sum += rewards
                            cur_ireward_sum += intrinsic_rewards
                            cur_reward_sum += rewards + intrinsic_rewards
                        else:
                            cur_reward_sum += rewards
                        # Update episode length
                        cur_episode_length += 1
                        # Clear data for completed episodes
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        if self.alg.rnd:
                            erewbuffer.extend(cur_ereward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            irewbuffer.extend(cur_ireward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            cur_ereward_sum[new_ids] = 0
                            cur_ireward_sum[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                # Compute returns
                self.alg.compute_returns(obs)

            # Update policy
            loss_dict = self.alg.update()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            episode_timeout_rate = _extract_episode_timeout_rate(ep_infos)

            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                # Obtain all the diff files
                git_file_paths = rsl_on_policy_runner.store_code_state(self.log_dir, self.git_status_repos)
                # If possible store them to wandb or neptune
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)
        if self.logger_type in ["wandb"]:
            policy_path = path.split("model")[0]
            filename = policy_path.split("/")[-2] + ".onnx"
            export_motion_policy_as_onnx(
                self.env.unwrapped, self.alg.policy, normalizer=self.obs_normalizer, path=policy_path, filename=filename
            )
            attach_onnx_metadata(self.env.unwrapped, wandb.run.name, path=policy_path, filename=filename)
            wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))

            # link the artifact registry to this run
            if self.registry_name is not None:
                wandb.run.use_artifact(self.registry_name)
                self.registry_name = None
