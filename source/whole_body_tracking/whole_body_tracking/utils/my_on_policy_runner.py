import copy
import os

from rsl_rl.env import VecEnv
from rsl_rl.runners import on_policy_runner as rsl_on_policy_runner
from rsl_rl.runners.on_policy_runner import OnPolicyRunner

from isaaclab_rl.rsl_rl import export_policy_as_onnx

import wandb
from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx, get_env_observations
from whole_body_tracking.utils.heightmap_actor_critic import HeightmapActorCritic

# 将自定义策略类注册到 rsl_rl 的 runner 命名空间，确保 class_name 可被 eval 找到。
rsl_on_policy_runner.HeightmapActorCritic = HeightmapActorCritic


def _resolve_visual_heightmap_mode(env) -> str:
    """从 env.cfg 读取视觉高程图模式，默认返回 'on'。"""
    cfg = getattr(env.unwrapped, "cfg", None)
    if cfg is None:
        return "on"
    return getattr(cfg, "visual_heightmap_mode", "on")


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
        train_cfg = _configure_heightmap_policy(env, train_cfg)
        super().__init__(env, train_cfg, log_dir, device)
        self.registry_name = registry_name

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
