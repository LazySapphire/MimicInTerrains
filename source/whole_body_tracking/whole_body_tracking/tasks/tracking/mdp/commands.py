from __future__ import annotations

import math
import numpy as np
import os
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import omni
from pxr import UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh
from whole_body_tracking.tasks.tracking.mdp.adapt_ref_height import (
    compute_distance_weights,
    compute_foot_plane_heights_from_robot,
    compute_foot_support_weights,
    compute_fused_weights,
    compute_reference_height_and_residual,
    get_foot_contact_forces_z,
    get_foot_positions_xy,
    lowpass_height_residual,
)
from whole_body_tracking.tasks.tracking.mdp.terrain_utils import HeightCache

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class MotionLoader:
    def __init__(self, motion_file: str, body_indexes: Sequence[int], device: str = "cpu"):
        # 负责加载离线动作数据，并将需要的关节/刚体子集投影到指定 device 上。
        assert os.path.isfile(motion_file), f"Invalid file path: {motion_file}"
        data = np.load(motion_file)
        # 统一将 numpy 数据转成 torch tensor，便于后续与环境状态对齐计算。
        self.fps = data["fps"]
        self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
        self.joint_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
        self._body_pos_w = torch.tensor(data["body_pos_w"], dtype=torch.float32, device=device)
        self._body_quat_w = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)
        self._body_lin_vel_w = torch.tensor(data["body_lin_vel_w"], dtype=torch.float32, device=device)
        self._body_ang_vel_w = torch.tensor(data["body_ang_vel_w"], dtype=torch.float32, device=device)
        # 只保留机器人需要跟踪的 body 索引，减少后续索引开销。
        self._body_indexes = body_indexes
        self.time_step_total = self.joint_pos.shape[0]

    @property
    def body_pos_w(self) -> torch.Tensor:
        # 返回裁剪后的 body 位置序列（世界坐标）。
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        # 返回裁剪后的 body 姿态序列（世界坐标）。
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        # 返回裁剪后的 body 线速度序列（世界坐标）。
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        # 返回裁剪后的 body 角速度序列（世界坐标）。
        return self._body_ang_vel_w[:, self._body_indexes]


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        # 获取机器人实体与锚点索引：锚点用于对齐 motion 与 robot 的坐标系。
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )

        # 加载动作数据，并初始化当前时间步和缓存的相对位姿。
        self.motion = MotionLoader(self.cfg.motion_file, self.body_indexes, device=self.device)
        self._motion_start_index, self._motion_end_index = self._resolve_motion_window()
        self._motion_window_length = max(self._motion_end_index - self._motion_start_index, 1)
        if not self.cfg.motion_random_start:
            self.time_steps = torch.full(
                (self.num_envs,), self._motion_start_index, dtype=torch.long, device=self.device
            )
        else:
            self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        # 自适应采样的时间分箱与核平滑配置，用于偏向失败区间采样。
        control_hz = 1 / (env.cfg.decimation * env.cfg.sim.dt)
        self.bin_count = int(self._motion_window_length // control_hz) + 1
        self.bin_failed_count = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self._current_bin_failed = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)], device=self.device
        )
        self.kernel = self.kernel / self.kernel.sum()

        # 评估指标缓冲区：跟踪锚点/全身/关节误差和采样分布信息。
        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)

        # 记录 motion 原点在 XY 平面上的偏移，用于把动作放置到每个环境原点附近。
        self._motion_xy_offset = torch.zeros(self.num_envs, 2, device=self.device)
        self._motion_xy_offset[:] = self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index][:, :2]

        # 记录地面高度基准与当前值，用于把 motion 与地形对齐。
        env_origin_z = self._env.scene.env_origins[:, 2]
        self._ground_height_base = env_origin_z.clone()
        self._ground_height_current = env_origin_z.clone()
        self._heightfield_query_fn = None
        self._heightfield_query_mode = None
        self._height_cache = HeightCache(
            resolution=self.cfg.terrain_height_cache_resolution,
            ray_start=self.cfg.terrain_height_ray_start,
            device=self.device,
        )
        # 控制步计数与 heightmap 缓存（确保每个控制步只计算一次 heightmap）。
        self._control_step_count = 0
        self._heightmap_cache = None
        self._heightmap_cache_step = -1
        self._body_masses = torch.zeros(self.num_envs, self.robot.num_bodies, device=self.device)
        self._body_mass_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._com_pos_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self._com_vel_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self._capture_point_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self._com_pos_z = torch.zeros(self.num_envs, device=self.device)
        self._capture_point_omega = torch.zeros(self.num_envs, device=self.device)
        self._terrain_ref_height = torch.full(
            (self.num_envs,),
            self.cfg.capture_point_nominal_terrain_height,
            device=self.device,
        )
        self._all_env_ids = torch.arange(self.num_envs, device=self.device)
        self._height_residual_filtered = torch.zeros(self.num_envs, device=self.device)
        self._height_residual_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._adapt_ref_height_sensor_cfg = SceneEntityCfg(self.cfg.adapt_ref_height_contact_sensor)
        self._adapt_ref_height_asset_cfg = SceneEntityCfg(self.cfg.asset_name)

    def _resolve_motion_window(self) -> tuple[int, int]:
        # 将 motion 起始帧与片段长度约束到合法窗口 [start, end)。
        total = int(self.motion.time_step_total)
        if total <= 0:
            raise ValueError("Motion file has no frames.")

        start = int(self.cfg.motion_index_bias)
        if start < 0:
            print(f"[WARN] motion_index_bias={start} is invalid. Clamped to 0.")
            start = 0
        if start >= total:
            clamped = total - 1
            print(f"[WARN] motion_index_bias={start} exceeds frame count ({total}). Clamped to {clamped}.")
            start = clamped

        if self.cfg.motion_length is None:
            end = total
        else:
            length = int(self.cfg.motion_length)
            if length <= 0:
                raise ValueError(f"motion_length must be > 0, got {length}.")
            end = min(start + length, total)
            if start + length > total:
                print(
                    f"[WARN] motion_length={length} from start={start} exceeds frame count ({total}). "
                    f"Clamped to {end - start}."
                )
        return start, end

    @property
    def command(self) -> torch.Tensor:  # TODO Consider again if this is the best observation
        # command 由目标关节位置和速度拼接，供策略端使用。
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        # 当前时间步的目标关节位置。
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        # 当前时间步的目标关节速度。
        return self.motion.joint_vel[self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        # motion 的 body 位置需要平移到当前环境原点，并加上地面高度偏移。
        body_pos = self.motion.body_pos_w[self.time_steps].clone()
        xy_shift = self._env.scene.env_origins[:, :2] - self._motion_xy_offset
        body_pos[..., :2] += xy_shift[:, None, :]
        body_pos[..., 2] += self._ground_height_current[:, None]
        return body_pos

    @property
    def body_quat_w(self) -> torch.Tensor:
        # 当前时间步的目标 body 姿态（世界坐标）。
        return self.motion.body_quat_w[self.time_steps]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        # 当前时间步的目标 body 线速度（世界坐标）。
        return self.motion.body_lin_vel_w[self.time_steps]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        # 当前时间步的目标 body 角速度（世界坐标）。
        return self.motion.body_ang_vel_w[self.time_steps]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        # motion 的锚点位置（世界坐标）。
        return self.body_pos_w[:, self.motion_anchor_body_index]

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        # motion 的锚点姿态（世界坐标）。
        return self.motion.body_quat_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        # motion 的锚点线速度（世界坐标）。
        return self.motion.body_lin_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        # motion 的锚点角速度（世界坐标）。
        return self.motion.body_ang_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        # 当前机器人关节位置（来自仿真状态）。
        return self.robot.data.joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        # 当前机器人关节速度（来自仿真状态）。
        return self.robot.data.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        # 当前机器人 body 位置（裁剪到 body_indexes）。
        return self.robot.data.body_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        # 当前机器人 body 姿态（裁剪到 body_indexes）。
        return self.robot.data.body_quat_w[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        # 当前机器人 body 线速度（裁剪到 body_indexes）。
        return self.robot.data.body_lin_vel_w[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        # 当前机器人 body 角速度（裁剪到 body_indexes）。
        return self.robot.data.body_ang_vel_w[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        # 当前机器人锚点位置。
        return self.robot.data.body_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        # 当前机器人锚点姿态。
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        # 当前机器人锚点线速度。
        return self.robot.data.body_lin_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        # 当前机器人锚点角速度。
        return self.robot.data.body_ang_vel_w[:, self.robot_anchor_body_index]

    @property
    def com_pos_xy(self) -> torch.Tensor:
        # 机器人质心水平位置（世界坐标）。
        return self._com_pos_xy

    @property
    def com_vel_xy(self) -> torch.Tensor:
        # 机器人质心水平速度（世界坐标）。
        return self._com_vel_xy

    @property
    def capture_point_xy(self) -> torch.Tensor:
        # 捕获点 (CP) 水平位置（世界坐标）。
        return self._capture_point_xy

    def _refresh_body_masses(self, env_ids: torch.Tensor) -> None:
        # 从 PhysX 读取 body 质量并缓存（按环境存储）。
        masses = self.robot.root_physx_view.get_masses()
        if not isinstance(masses, torch.Tensor):
            masses = torch.tensor(masses)
        if masses.device != self.device:
            masses = masses.to(self.device)
        self._body_masses[env_ids] = masses[env_ids]
        self._body_mass_valid[env_ids] = True

    def _update_adapt_ref_height(self, env_ids: torch.Tensor) -> None:
        # 在命令重采样时计算 COM、Capture Point 及参考高度残差。
        if not self.cfg.adapt_ref_height:
            return
        if env_ids.numel() == 0:
            return
        env_ids = env_ids.to(self.device)

        missing = ~self._body_mass_valid[env_ids]
        if missing.any():
            self._refresh_body_masses(env_ids[missing])

        body_com_pos_w = self.robot.data.body_com_pos_w[env_ids]
        body_com_vel_w = self.robot.data.body_com_vel_w[env_ids]
        masses = self._body_masses[env_ids]
        total_mass = masses.sum(dim=1, keepdim=True).clamp(min=1.0e-6)
        com_pos = (body_com_pos_w * masses[..., None]).sum(dim=1) / total_mass
        com_vel = (body_com_vel_w[..., :3] * masses[..., None]).sum(dim=1) / total_mass

        com_pos_xy = com_pos[:, :2]
        com_vel_xy = com_vel[:, :2]
        com_pos_z = com_pos[:, 2]
        self._com_pos_xy[env_ids] = com_pos_xy
        self._com_vel_xy[env_ids] = com_vel_xy
        self._com_pos_z[env_ids] = com_pos_z

        # 动态计算 z_c 与 omega（基于当前 CoM 高度与参考地形高度）。
        z_c = com_pos_z - self._terrain_ref_height[env_ids]
        z_c = torch.clamp(z_c, min=self.cfg.capture_point_z_min, max=self.cfg.capture_point_z_max)
        omega = torch.sqrt(self.cfg.capture_point_gravity / z_c)
        self._capture_point_omega[env_ids] = omega
        scale = (self.cfg.capture_point_alpha / omega).unsqueeze(-1)
        self._capture_point_xy[env_ids] = com_pos_xy + scale * com_vel_xy

        # 支撑/距离权重融合 -> 参考地形高度 -> 高度残差（一阶低通）。
        force_z_l, force_z_r = get_foot_contact_forces_z(
            self._env,
            self._adapt_ref_height_sensor_cfg,
            left_foot_body_name=self.cfg.adapt_ref_height_left_foot_body_name,
            right_foot_body_name=self.cfg.adapt_ref_height_right_foot_body_name,
            env_ids=env_ids,
        )
        weight_sup_l, weight_sup_r = compute_foot_support_weights(force_z_l, force_z_r)

        foot_pos_l_xy, foot_pos_r_xy = get_foot_positions_xy(
            self._env,
            self._adapt_ref_height_asset_cfg,
            left_foot_body_name=self.cfg.adapt_ref_height_left_foot_body_name,
            right_foot_body_name=self.cfg.adapt_ref_height_right_foot_body_name,
            env_ids=env_ids,
        )
        cp_xy = self._capture_point_xy[env_ids]
        weight_dist_l, weight_dist_r = compute_distance_weights(foot_pos_l_xy, foot_pos_r_xy, cp_xy)

        weight_l, weight_r = compute_fused_weights(weight_sup_l, weight_sup_r, weight_dist_l, weight_dist_r)

        z_l, z_r = compute_foot_plane_heights_from_robot(
            self._env,
            self._adapt_ref_height_asset_cfg,
            self._terrain_heights_at_xy,
            left_foot_body_name=self.cfg.adapt_ref_height_left_foot_body_name,
            right_foot_body_name=self.cfg.adapt_ref_height_right_foot_body_name,
            env_ids=env_ids,
        )
        if z_l is None or z_r is None:
            # Height query unavailable: disable residual usage for these envs.
            self._height_residual_valid[env_ids] = False
            return

        z_ref, delta_h = compute_reference_height_and_residual(
            z_l,
            z_r,
            weight_l,
            weight_r,
            nominal_height=self.cfg.capture_point_nominal_terrain_height,
        )
        if z_ref is None or delta_h is None:
            self._height_residual_valid[env_ids] = False
            return

        finite = torch.isfinite(z_ref) & torch.isfinite(delta_h)
        if finite.any():
            env_ids_valid = env_ids[finite]
            z_ref_valid = z_ref[finite]
            delta_h_valid = delta_h[finite]
            self._terrain_ref_height[env_ids_valid] = z_ref_valid
            prev_filtered = self._height_residual_filtered[env_ids_valid]
            filtered = lowpass_height_residual(delta_h_valid, prev_filtered)
            valid_prev = self._height_residual_valid[env_ids_valid]
            filtered = torch.where(valid_prev, filtered, delta_h_valid)
            self._height_residual_filtered[env_ids_valid] = filtered
            self._height_residual_valid[env_ids_valid] = True

        if (~finite).any():
            env_ids_bad = env_ids[~finite]
            self._height_residual_filtered[env_ids_bad] = 0.0
            self._height_residual_valid[env_ids_bad] = False

    def _update_metrics(self):
        # 计算目标 motion 与当前机器人状态的误差指标。
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(
            dim=-1
        )

        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(
            dim=-1
        )

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        # 统一 env 索引，避免在 reset 期间混用 slice/tensor 导致状态不一致。
        if env_ids is None:
            env_ids_tensor = self._all_env_ids
            env_ids_index: slice | torch.Tensor = slice(None)
        else:
            env_ids_tensor = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
            env_ids_index = env_ids_tensor

        # 先清理高度残差状态，防止 super().reset() 的 _resample_command 使用上个 episode 的残差。
        self._height_residual_filtered[env_ids_index] = 0.0
        self._height_residual_valid[env_ids_index] = False
        self._terrain_ref_height[env_ids_index] = self.cfg.capture_point_nominal_terrain_height

        # 重置缓存，确保随机域下的质量数据不会串用。
        extras = super().reset(env_ids_tensor)
        # 清理 heightmap 缓存，避免 reset 后复用旧数据。
        self._heightmap_cache = None
        self._heightmap_cache_step = -1
        self._body_mass_valid[env_ids_index] = False

        if self.cfg.adapt_ref_height:
            # reset 后优先使用本次 _resample_command 已写入的地形高度，避免读取未 forward 的 robot 状态。
            terrain_heights = self._ground_height_current[env_ids_index].clone()
            misses = ~torch.isfinite(terrain_heights)
            if misses.any():
                fallback = self._env.scene.env_origins[env_ids_index, 2]
                terrain_heights[misses] = fallback[misses]
            self._terrain_ref_height[env_ids_index] = terrain_heights
            self._height_residual_filtered[env_ids_index] = (
                terrain_heights - self.cfg.capture_point_nominal_terrain_height
            )
            self._height_residual_valid[env_ids_index] = True
        else:
            self._terrain_ref_height[env_ids_index] = self.cfg.capture_point_nominal_terrain_height
        return extras

    def _adaptive_sampling(self, env_ids: Sequence[int]):
        # 根据失败统计更新采样分布，并为指定 env 采样新的时间步。
        episode_failed = self._env.termination_manager.terminated[env_ids]  # pyright: ignore[reportAttributeAccessIssue]
        if torch.any(episode_failed):
            # 将终止发生的时间步映射到 bin，累计失败频次。
            relative_steps = torch.clamp(self.time_steps - self._motion_start_index, 0, self._motion_window_length - 1)
            current_bin_index = torch.clamp(
                (relative_steps * self.bin_count) // max(self._motion_window_length, 1), 0, self.bin_count - 1
            )
            fail_bins = current_bin_index[env_ids][episode_failed]
            self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)

        # 结合历史失败统计与均匀分布，形成采样概率并进行平滑。
        sampling_probabilities = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
        sampling_probabilities = torch.nn.functional.pad(
            sampling_probabilities.unsqueeze(0).unsqueeze(0),
            (0, self.cfg.adaptive_kernel_size - 1),  # Non-causal kernel
            mode="replicate",
        )
        sampling_probabilities = torch.nn.functional.conv1d(sampling_probabilities, self.kernel.view(1, 1, -1)).view(-1)

        sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()

        sampled_bins = torch.multinomial(sampling_probabilities, len(env_ids), replacement=True)

        # 从采样的 bin 内均匀选择具体时间步，确保覆盖整个动作片段。
        self.time_steps[env_ids] = (
            (sampled_bins + sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device))
            / self.bin_count
            * (self._motion_window_length - 1)
        ).long()
        self.time_steps[env_ids] += self._motion_start_index

        # 记录采样分布的熵与 Top-1 信息，用于监控自适应采样效果。
        H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
        H_norm = H / math.log(self.bin_count) if self.bin_count > 1 else torch.zeros((), device=self.device)
        pmax, imax = sampling_probabilities.max(dim=0)
        self.metrics["sampling_entropy"][:] = H_norm
        self.metrics["sampling_top1_prob"][:] = pmax
        self.metrics["sampling_top1_bin"][:] = imax.float() / self.bin_count

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        env_ids_tensor = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if not self.cfg.motion_random_start:
            self.time_steps[env_ids_tensor] = self._motion_start_index
        # 失败自适应采样新的 motion 时间步。
        else:
            self._adaptive_sampling(env_ids)

        # 更新 motion 的 XY 偏移，使新的片段对齐当前 env 原点。
        motion_anchor_pos = self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index]
        self._motion_xy_offset[env_ids_tensor] = motion_anchor_pos[env_ids_tensor, :2]

        # 读取根节点状态并添加随机扰动（位姿、速度）以增强鲁棒性。
        root_pos = self.motion.body_pos_w[self.time_steps, 0][env_ids_tensor].clone()
        root_ori = self.motion.body_quat_w[self.time_steps, 0][env_ids_tensor].clone()
        root_lin_vel = self.motion.body_lin_vel_w[self.time_steps, 0][env_ids_tensor].clone()
        root_ang_vel = self.motion.body_ang_vel_w[self.time_steps, 0][env_ids_tensor].clone()

        if self.cfg.motion_random_start:
            range_list = [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
            ranges = torch.tensor(range_list, device=self.device)
            rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
            root_pos += rand_samples[:, 0:3]
            orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
            root_ori = quat_mul(orientations_delta, root_ori)
            range_list = [
                self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]
            ]
            ranges = torch.tensor(range_list, device=self.device)
            rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
            root_lin_vel += rand_samples[:, :3]
            root_ang_vel += rand_samples[:, 3:]

        # 将 root 平移到当前环境原点，并根据地形高度进行 Z 轴修正。
        xy_shift = self._env.scene.env_origins[env_ids_tensor, :2] - self._motion_xy_offset[env_ids_tensor]
        root_pos[:, :2] += xy_shift
        if self.cfg.adapt_ref_height:
            residual = self._height_residual_filtered[env_ids_tensor]
            valid = self._height_residual_valid[env_ids_tensor]
            terrain_heights = torch.zeros_like(residual)
            terrain_heights[valid] = residual[valid]
            invalid = ~valid
            if invalid.any():
                terrain_heights_invalid = self._terrain_heights_at_xy(root_pos[invalid, :2])
                if terrain_heights_invalid is None:
                    terrain_heights_invalid = self._env.scene.env_origins[env_ids_tensor[invalid], 2].clone()
                else:
                    misses = ~torch.isfinite(terrain_heights_invalid)
                    if misses.any():
                        terrain_heights_invalid = terrain_heights_invalid.clone()
                        terrain_heights_invalid[misses] = self._env.scene.env_origins[env_ids_tensor[invalid], 2][
                            misses
                        ]
                terrain_heights[invalid] = terrain_heights_invalid
        else:
            terrain_heights = self._terrain_heights_at_xy(root_pos[:, :2])
            if terrain_heights is None:
                terrain_heights = self._env.scene.env_origins[env_ids_tensor, 2].clone()
            else:
                misses = ~torch.isfinite(terrain_heights)
                if misses.any():
                    terrain_heights = terrain_heights.clone()
                    terrain_heights[misses] = self._env.scene.env_origins[env_ids_tensor, 2][misses]
        root_pos[:, 2] += terrain_heights

        self._ground_height_current[env_ids_tensor] = terrain_heights
        self._ground_height_base[env_ids_tensor] = terrain_heights

        # 对关节目标做小幅扰动，并在软限制范围内裁剪后写入仿真。
        joint_pos = self.joint_pos.clone()
        joint_vel = self.joint_vel.clone()

        if self.cfg.motion_random_start:
            joint_pos += sample_uniform(
                *self.cfg.joint_position_range, joint_pos.shape, joint_pos.device
            )  # pyright: ignore[reportArgumentType]
            soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids_tensor]
            joint_pos[env_ids_tensor] = torch.clip(
                joint_pos[env_ids_tensor], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]
            )
        self.robot.write_joint_state_to_sim(joint_pos[env_ids_tensor], joint_vel[env_ids_tensor], env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1),
            env_ids=env_ids,
        )

    def _update_ground_heights(self, env_ids: Sequence[int] | None = None):
        # 根据机器人锚点的 XY 坐标查询地面高度，更新当前地面高度缓存。
        if env_ids is None:
            xy = self.robot_anchor_pos_w[:, :2]
        else:
            xy = self.robot_anchor_pos_w[env_ids, :2]

        if self.cfg.adapt_ref_height:
            if env_ids is None:
                residual = self._height_residual_filtered
                valid = self._height_residual_valid
                query_xy = xy
                query_env_ids = self._all_env_ids
            else:
                residual = self._height_residual_filtered[env_ids]
                valid = self._height_residual_valid[env_ids]
                query_xy = xy
                query_env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
            heights = torch.zeros_like(residual)
            heights[valid] = residual[valid]
            invalid = ~valid
            if invalid.any():
                terrain_heights_invalid = self._terrain_heights_at_xy(query_xy[invalid])
                if terrain_heights_invalid is None:
                    terrain_heights_invalid = self._env.scene.env_origins[query_env_ids[invalid], 2].clone()
                else:
                    misses = ~torch.isfinite(terrain_heights_invalid)
                    if misses.any():
                        terrain_heights_invalid = terrain_heights_invalid.clone()
                        terrain_heights_invalid[misses] = self._env.scene.env_origins[query_env_ids[invalid], 2][
                            misses
                        ]
                heights[invalid] = terrain_heights_invalid
        else:
            heights = self._terrain_heights_at_xy(xy)
            if heights is None:
                if env_ids is None:
                    heights = self._env.scene.env_origins[:, 2].clone()
                else:
                    heights = self._env.scene.env_origins[env_ids, 2].clone()
            else:
                misses = ~torch.isfinite(heights)
                if misses.any():
                    if env_ids is None:
                        fallback = self._env.scene.env_origins[:, 2]
                    else:
                        fallback = self._env.scene.env_origins[env_ids, 2]
                    heights = heights.clone()
                    heights[misses] = fallback[misses]

        if env_ids is None:
            self._ground_height_current[:] = heights
        else:
            self._ground_height_current[env_ids] = heights

    def _terrain_heights_at_xy(self, xy: torch.Tensor) -> torch.Tensor | None:
        # 统一入口：对给定 XY 查询地形高度，按 heightfield->cache->raycast 分层补全。
        mode = self.cfg.terrain_height_mode
        if mode == "none":
            return None
        terrain = self._env.scene.terrain
        if terrain is None:
            return None
        if not torch.is_tensor(xy) or xy.numel() == 0:
            return None
        if xy.dim() == 1:
            if xy.shape[0] < 2:
                return None
            xy = xy.unsqueeze(0)
        elif xy.dim() != 2 or xy.shape[1] < 2:
            return None
        xy = xy[:, :2]

        query_dtype = xy.dtype if xy.dtype.is_floating_point else torch.float32
        all_heights = torch.full((xy.shape[0],), float("inf"), device=self.device, dtype=query_dtype)
        finite_xy = torch.isfinite(xy).all(dim=1)
        if not finite_xy.any():
            return all_heights

        valid_ids = finite_xy.nonzero(as_tuple=False).squeeze(-1)
        valid_xy = xy[valid_ids]
        local_heights = torch.full((valid_xy.shape[0],), float("inf"), device=self.device, dtype=query_dtype)
        has_source = False

        def _fill_from_source(source_heights: torch.Tensor | None) -> None:
            nonlocal has_source, local_heights
            source = self._normalize_query_heights(source_heights, valid_xy.shape[0], query_dtype)
            if source is None:
                return
            has_source = True
            missing = ~torch.isfinite(local_heights)
            if not missing.any():
                return
            fillable = missing & torch.isfinite(source)
            if fillable.any():
                local_heights[fillable] = source[fillable]

        if mode in ("heightfield", "auto"):
            _fill_from_source(self._heightfield_heights_at_xy(terrain, valid_xy))
            _fill_from_source(self._height_cache_at_xy(terrain, valid_xy))
            if mode == "heightfield":
                all_heights[valid_ids] = local_heights
                return all_heights if has_source else None

        if mode in ("raycast", "auto"):
            missing = ~torch.isfinite(local_heights)
            if missing.any():
                raycast_heights = self._raycast_heights_at_xy(valid_xy[missing])
                raycast_heights = self._normalize_query_heights(raycast_heights, int(missing.sum().item()), query_dtype)
                if raycast_heights is not None:
                    has_source = True
                    fillable = torch.isfinite(raycast_heights)
                    if fillable.any():
                        missing_ids = missing.nonzero(as_tuple=False).squeeze(-1)
                        local_heights[missing_ids[fillable]] = raycast_heights[fillable]
        elif mode not in ("heightfield", "auto"):
            return None

        all_heights[valid_ids] = local_heights
        return all_heights if has_source else None

    def _raycast_heights_at_xy(self, xy: torch.Tensor) -> torch.Tensor | None:
        wp_mesh = self._get_terrain_warp_mesh()
        if wp_mesh is None:
            return None
        ray_starts = torch.zeros((xy.shape[0], 3), device=self.device)
        ray_starts[:, :2] = xy
        ray_starts[:, 2] = self.cfg.terrain_height_ray_start
        ray_dirs = torch.zeros_like(ray_starts)
        ray_dirs[:, 2] = -1.0
        ray_hits = raycast_mesh(ray_starts, ray_dirs, wp_mesh)[0]
        return ray_hits[:, 2]

    def _height_cache_at_xy(self, terrain, xy: torch.Tensor) -> torch.Tensor | None:
        # 使用预先栅格化的地形高度缓存，通过双线性插值查询高度。
        return self._height_cache.get_heights(
            terrain,
            xy,
            self._get_terrain_warp_mesh,
            raycast_mesh,
            heightfield_query_fn=lambda query_xy: self._heightfield_heights_at_xy(terrain, query_xy),
        )

    def _heightfield_heights_at_xy(self, terrain, xy: torch.Tensor) -> torch.Tensor | None:
        # 自动探测 terrain 支持的 API，并缓存可用的查询函数与模式。
        if self._heightfield_query_fn is not None:
            return self._call_heightfield_fn(self._heightfield_query_fn, xy, self._heightfield_query_mode)

        for name in ("get_height_at_xy", "get_heights_at_xy", "get_height"):
            fn = getattr(terrain, name, None)
            if not callable(fn):
                continue
            for mode in ("torch", "cpu", "numpy"):
                heights = self._call_heightfield_fn(fn, xy, mode)
                if heights is not None:
                    self._heightfield_query_fn = fn
                    self._heightfield_query_mode = mode
                    return heights
        return None

    def _normalize_query_heights(
        self,
        heights: torch.Tensor | None,
        expected_size: int,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if heights is None:
            return None
        if not torch.is_tensor(heights):
            heights = self._to_device_tensor(heights)
        if heights is None:
            return None
        if heights.dim() != 1:
            heights = heights.reshape(-1)
        if heights.shape[0] != expected_size:
            return None
        heights = heights.to(device=self.device, dtype=dtype)
        return heights

    def _call_heightfield_fn(self, fn, xy: torch.Tensor, mode: str | None) -> torch.Tensor | None:
        # 根据目标函数的输入类型，转换为 torch/cpu/numpy 再调用。
        if mode == "cpu":
            arg = xy.detach().cpu()
        elif mode == "numpy":
            arg = xy.detach().cpu().numpy()
        else:
            arg = xy
        try:
            heights = fn(arg)
        except TypeError:
            try:
                heights = fn(arg[:, 0], arg[:, 1])
            except Exception:
                return None
        except Exception:
            return None
        return self._to_device_tensor(heights)

    def _to_device_tensor(self, heights) -> torch.Tensor | None:
        # 将任意返回格式统一转换到当前 device 的 tensor。
        if heights is None:
            return None
        if isinstance(heights, torch.Tensor):
            return heights.to(self.device)
        if isinstance(heights, np.ndarray):
            return torch.tensor(heights, device=self.device)
        if isinstance(heights, (list, tuple)):
            return torch.tensor(heights, device=self.device)
        return None

    def _get_terrain_warp_mesh(self):
        # 构建并缓存用于 raycast 的 warp mesh；若没有 mesh 则回退到平面。
        if hasattr(self, "_terrain_warp_mesh"):
            return self._terrain_warp_mesh
        mesh_prim_path = self._env.scene.terrain.cfg.prim_path
        mesh_prim = sim_utils.get_first_matching_child_prim(
            mesh_prim_path, lambda prim: prim.GetTypeName() == "Mesh"
        )
        if mesh_prim is None:
            plane_prim = sim_utils.get_first_matching_child_prim(
                mesh_prim_path, lambda prim: prim.GetTypeName() == "Plane"
            )
            if plane_prim is None:
                self._terrain_warp_mesh = None
                return None
            plane_mesh = make_plane(size=(2.0e6, 2.0e6), height=0.0, center_zero=True)
            self._terrain_warp_mesh = convert_to_warp_mesh(plane_mesh.vertices, plane_mesh.faces, device=self.device)
            return self._terrain_warp_mesh

        mesh_geom = UsdGeom.Mesh(mesh_prim)
        points = np.asarray(mesh_geom.GetPointsAttr().Get())
        transform_matrix = np.array(omni.usd.get_world_transform_matrix(mesh_geom)).T  # type: ignore 
        points = np.matmul(points, transform_matrix[:3, :3].T)
        points += transform_matrix[:3, 3]
        indices = np.asarray(mesh_geom.GetFaceVertexIndicesAttr().Get())
        self._terrain_warp_mesh = convert_to_warp_mesh(points, indices, device=self.device)
        return self._terrain_warp_mesh

    def _update_command(self):
        # 每步更新：刷新地面高度 -> 时间步递增 -> 可能重采样 -> 对齐相对位姿。
        self._control_step_count += 1
        if self.cfg.adapt_ref_height:
            self._update_adapt_ref_height(self._all_env_ids)
        self._update_ground_heights()
        self.time_steps += 1
        env_ids = torch.where(self.time_steps >= self._motion_end_index)[0]
        if len(env_ids) > 0:
            if self.cfg.motion_random_start:
                self._resample_command(env_ids)  # type: ignore 
            elif self.cfg.motion_loop:
                self.time_steps[env_ids] = self._motion_start_index
            else:
                self.time_steps[env_ids] = self._motion_end_index - 1

        # 将目标 motion 通过锚点对齐到当前机器人锚点的朝向与位置。
        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

        delta_pos_w = robot_anchor_pos_w_repeat
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat)

        # 更新失败分箱的指数滑动平均，并清空当前累积。
        self.bin_failed_count = (
            self.cfg.adaptive_alpha * self._current_bin_failed + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
        )
        self._current_bin_failed.zero_()

    def _set_debug_vis_impl(self, debug_vis: bool):
        # 根据开关创建或隐藏可视化标记。
        if debug_vis:
            if self.cfg.show_robot_debug_vis and not hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/current/anchor")  # type: ignore 
                )
                self.current_body_visualizers = []
                for name in self.cfg.body_names:
                    self.current_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/current/" + name)  # type: ignore 
                        )
                    )
            if not hasattr(self, "goal_anchor_visualizer"):
                self.goal_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/anchor")  # type: ignore 
                )
                self.goal_body_visualizers = []
                for name in self.cfg.body_names:
                    self.goal_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/" + name)  # type: ignore 
                        )
                    )

            if self.cfg.show_robot_debug_vis and hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.set_visibility(True)
                for i in range(len(self.cfg.body_names)):
                    self.current_body_visualizers[i].set_visibility(True)
            if hasattr(self, "goal_anchor_visualizer"):
                self.goal_anchor_visualizer.set_visibility(True)
                for i in range(len(self.cfg.body_names)):
                    self.goal_body_visualizers[i].set_visibility(True)

        else:
            if hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.set_visibility(False)
                for i in range(len(self.cfg.body_names)):
                    self.current_body_visualizers[i].set_visibility(False)
            if hasattr(self, "goal_anchor_visualizer"):
                self.goal_anchor_visualizer.set_visibility(False)
                for i in range(len(self.cfg.body_names)):
                    self.goal_body_visualizers[i].set_visibility(False)

    def _debug_vis_callback(self, event):
        # 每帧刷新可视化：当前机器人姿态 vs 目标 motion 姿态。
        if not self.robot.is_initialized:
            return

        if self.cfg.show_robot_debug_vis and hasattr(self, "current_anchor_visualizer"):
            self.current_anchor_visualizer.visualize(self.robot_anchor_pos_w, self.robot_anchor_quat_w)
            for i in range(len(self.cfg.body_names)):
                self.current_body_visualizers[i].visualize(self.robot_body_pos_w[:, i], self.robot_body_quat_w[:, i])
        if hasattr(self, "goal_anchor_visualizer"):
            self.goal_anchor_visualizer.visualize(self.anchor_pos_w, self.anchor_quat_w)
            for i in range(len(self.cfg.body_names)):
                self.goal_body_visualizers[i].visualize(self.body_pos_relative_w[:, i], self.body_quat_relative_w[:, i])


@configclass
class MotionCommandCfg(CommandTermCfg):
    """Configuration for the motion command."""

    class_type: type = MotionCommand

    asset_name: str = MISSING  # type: ignore 

    motion_file: str = MISSING  # type: ignore 
    anchor_body_name: str = MISSING  # type: ignore 
    body_names: list[str] = MISSING  # type: ignore 
    motion_index_bias: int = 0
    motion_length: int | None = None
    motion_random_start: bool = True
    motion_loop: bool = True

    show_robot_debug_vis: bool = True

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}

    joint_position_range: tuple[float, float] = (-0.52, 0.52)
    # "auto" uses heightfield if available, otherwise raycast.
    terrain_height_mode: str = "auto"
    terrain_height_ray_start: float = 100.0
    # 栅格化地形高度缓存的分辨率（米）。None 或 <=0 表示禁用缓存。
    terrain_height_cache_resolution: float | None = 0.05
    # Capture Point related settings.
    adapt_ref_height: bool = False
    capture_point_alpha: float = 1.0
    capture_point_gravity: float = 9.81
    capture_point_height: float | None = None
    capture_point_z_min: float = 0.35
    capture_point_z_max: float = 1.0
    capture_point_nominal_terrain_height: float = 0.0
    adapt_ref_height_contact_sensor: str = "contact_forces"
    adapt_ref_height_left_foot_body_name: str = "left_ankle_roll_link"
    adapt_ref_height_right_foot_body_name: str = "right_ankle_roll_link"

    adaptive_kernel_size: int = 1
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001

    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")  # type: ignore
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)  # type: ignore

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")  # type: ignore
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)  # type: ignore
