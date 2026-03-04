from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import mujoco as _mujoco  # type: ignore
import numpy as np
import onnx
import onnxruntime as ort

from sim2sim.config import Config
from sim2sim.motion import MotionData

mujoco = cast(Any, _mujoco)


def _parse_csv_str_list(raw: str | None) -> list[str]:
    if raw is None:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_csv_float_list(raw: str | None) -> np.ndarray:
    if raw is None:
        return np.array([], dtype=np.float32)
    items = [item.strip() for item in raw.split(",") if item.strip()]
    if not items:
        return np.array([], dtype=np.float32)
    return np.asarray([float(item) for item in items], dtype=np.float32)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_inv(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([w, -x, -y, -z], dtype=np.float64)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    return np.array(
        [
            [ww + xx - yy - zz, 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), ww - xx + yy - zz, 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), ww - xx - yy + zz],
        ],
        dtype=np.float64,
    )


def _motion_root_pose(motion: MotionData, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
    root_pos = motion.body_pos_w[frame_index, motion.root_index].astype(np.float64).copy()
    if motion.root_xy0 is not None:
        root_pos[:2] -= motion.root_xy0.astype(np.float64)
    root_quat = motion.body_quat_w[frame_index, motion.root_index].astype(np.float64).copy()
    return root_pos, root_quat


@dataclass(frozen=True)
class PolicyMetadata:
    joint_names: tuple[str, ...]
    default_joint_pos: np.ndarray
    action_scale: np.ndarray
    joint_stiffness: np.ndarray
    joint_damping: np.ndarray
    anchor_body_name: str


class OnnxPolicyRunner:
    def __init__(
        self,
        onnx_path: Path,
        model: mujoco.MjModel,  # type: ignore
        data: mujoco.MjData,  # type: ignore
        motion: MotionData,
        cfg: Config,
    ) -> None:
        self.onnx_path = onnx_path
        self.model = model
        self.cfg = cfg
        self.motion = motion
        self._lab_to_mj = np.asarray(cfg.mj2lab, dtype=np.int32)

        onnx_model = onnx.load(str(onnx_path))
        metadata = {entry.key: entry.value for entry in onnx_model.metadata_props}
        self.meta = PolicyMetadata(
            joint_names=tuple(_parse_csv_str_list(metadata.get("joint_names"))),
            default_joint_pos=_parse_csv_float_list(metadata.get("default_joint_pos")),
            action_scale=_parse_csv_float_list(metadata.get("action_scale")),
            joint_stiffness=_parse_csv_float_list(metadata.get("joint_stiffness")),
            joint_damping=_parse_csv_float_list(metadata.get("joint_damping")),
            anchor_body_name=(metadata.get("anchor_body_name") or cfg.camera_parent_body),
        )

        self._session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        self.obs_dim = int(self._session.get_inputs()[0].shape[-1])
        self.num_actions = int(self._session.get_outputs()[0].shape[-1])
        if self._lab_to_mj.size != self.num_actions:
            raise ValueError(
                f"cfg.mj2lab size ({self._lab_to_mj.size}) does not match policy action dim ({self.num_actions})."
            )

        self.default_joint_pos = self._resolve_default_joint_pos()
        self.action_scale = self._resolve_action_scale()
        self.kp = self._resolve_joint_kp()
        self.kd = self._resolve_joint_kd()
        self.effort_limit = self._resolve_effort_limit()

        self.joint_qpos_idx, self.joint_qvel_idx = self._resolve_joint_state_indices()
        self.root_body_id = int(model.jnt_bodyid[0])

        anchor_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.meta.anchor_body_name)
        self.anchor_body_id = int(anchor_body_id) if int(anchor_body_id) >= 0 else self.root_body_id

        self.motion_anchor_index = self._infer_motion_anchor_index(data)
        self._body_velocity = np.zeros(6, dtype=np.float64)

    def _resolve_default_joint_pos(self) -> np.ndarray:
        if self.meta.default_joint_pos.size == self.num_actions:
            return self.meta.default_joint_pos.astype(np.float32, copy=True)
        return np.zeros(self.num_actions, dtype=np.float32)

    def _resolve_action_scale(self) -> np.ndarray:
        if self.meta.action_scale.size == self.num_actions:
            return self.meta.action_scale.astype(np.float32, copy=True)
        return np.ones(self.num_actions, dtype=np.float32)

    def _resolve_joint_kp(self) -> np.ndarray:
        if self.meta.joint_stiffness.size == self.num_actions:
            return self.meta.joint_stiffness.astype(np.float32, copy=True)
        raise ValueError("ONNX metadata 'joint_stiffness' is missing or has invalid size.")

    def _resolve_joint_kd(self) -> np.ndarray:
        if self.meta.joint_damping.size == self.num_actions:
            return self.meta.joint_damping.astype(np.float32, copy=True)
        raise ValueError("ONNX metadata 'joint_damping' is missing or has invalid size.")

    def _resolve_effort_limit(self) -> np.ndarray:
        # G1_ACTION_SCALE 来源：scale = 0.25 * effort_limit / stiffness
        # => effort_limit = 4 * scale * stiffness
        return (4.0 * self.action_scale * self.kp).astype(np.float32, copy=False)

    def _resolve_joint_state_indices(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.meta.joint_names) == self.num_actions:
            qpos_idx: list[int] = []
            qvel_idx: list[int] = []
            for name in self.meta.joint_names:
                jnt_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name))
                if jnt_id < 0:
                    raise ValueError(f"Policy joint '{name}' not found in MuJoCo model.")
                qpos_idx.append(int(self.model.jnt_qposadr[jnt_id]))
                qvel_idx.append(int(self.model.jnt_dofadr[jnt_id]))
            return np.asarray(qpos_idx, dtype=np.int32), np.asarray(qvel_idx, dtype=np.int32)

        # Fallback: use existing mapping from config if ONNX metadata is missing.
        return (
            7 + self._lab_to_mj.astype(np.int32),
            6 + self._lab_to_mj.astype(np.int32),
        )

    def _infer_motion_anchor_index(self, data: mujoco.MjData) -> int:  # type: ignore
        # Motion 数据未携带 body_names，使用 FK 反查最接近 anchor 姿态的 body 索引。
        if self.motion.body_quat_w.ndim != 3 or self.motion.body_quat_w.shape[1] <= 0:
            return int(self.motion.root_index)

        n_candidates = int(self.motion.body_quat_w.shape[1])
        errors = np.zeros(n_candidates, dtype=np.float64)
        test_count = min(20, int(self.motion.num_frames))
        if test_count <= 0:
            return int(self.motion.root_index)
        frame_indices = np.linspace(0, self.motion.num_frames - 1, test_count, dtype=np.int32)

        saved_qpos = data.qpos.copy()
        saved_qvel = data.qvel.copy()
        try:
            for frame_idx in frame_indices:
                frame = int(frame_idx)
                root_pos, root_quat = _motion_root_pose(self.motion, frame)
                data.qpos[:] = 0.0
                data.qvel[:] = 0.0
                data.qpos[:3] = root_pos
                data.qpos[3:7] = root_quat
                data.qpos[7 : 7 + self.num_actions][self._lab_to_mj] = self.motion.joint_pos[frame, : self.num_actions]
                mujoco.mj_forward(self.model, data)

                robot_anchor_quat = data.xquat[self.anchor_body_id].astype(np.float64)
                dots = np.abs(np.sum(self.motion.body_quat_w[frame].astype(np.float64) * robot_anchor_quat[None, :], axis=1))
                dots = np.clip(dots, -1.0, 1.0)
                errors += 2.0 * np.arccos(dots)
        finally:
            data.qpos[:] = saved_qpos
            data.qvel[:] = saved_qvel
            mujoco.mj_forward(self.model, data)

        return int(np.argmin(errors))

    def infer_action(self, obs_flat: np.ndarray) -> np.ndarray:
        if obs_flat.shape != (1, self.obs_dim):
            raise ValueError(f"Invalid policy input shape: {obs_flat.shape}, expected (1, {self.obs_dim}).")
        action = self._session.run([self._output_name], {self._input_name: obs_flat.astype(np.float32, copy=False)})[0]
        return action.reshape(-1).astype(np.float32, copy=False)

    def action_to_target_joint_pos(self, action: np.ndarray) -> np.ndarray:
        if action.shape[0] != self.num_actions:
            raise ValueError(f"Invalid action dim: {action.shape[0]}, expected {self.num_actions}.")
        return self.default_joint_pos + self.action_scale * action

    def compute_pd_torque(
        self,
        data: mujoco.MjData,  # type: ignore
        target_joint_pos_lab: np.ndarray,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
        torque_limit_scale: float = 1.0,
    ) -> np.ndarray:
        if target_joint_pos_lab.shape[0] != self.num_actions:
            raise ValueError(
                f"Invalid joint target dim: {target_joint_pos_lab.shape[0]}, expected {self.num_actions}."
            )
        joint_pos = data.qpos[self.joint_qpos_idx].astype(np.float32, copy=False)
        joint_vel = data.qvel[self.joint_qvel_idx].astype(np.float32, copy=False)
        tau = (target_joint_pos_lab - joint_pos) * (self.kp * float(kp_scale))
        tau += (0.0 - joint_vel) * (self.kd * float(kd_scale))
        effort_limit = self.effort_limit * float(max(0.0, torque_limit_scale))
        np.clip(tau, -effort_limit, effort_limit, out=tau)
        return tau

    def initialize_state_from_motion(
        self,
        data: mujoco.MjData,  # type: ignore
        frame_index: int,
        joint_pos_lab: np.ndarray,
        root_z_offset: float = 0.0,
    ) -> None:
        if joint_pos_lab.shape[0] != self.num_actions:
            raise ValueError(f"Invalid joint target dim: {joint_pos_lab.shape[0]}, expected {self.num_actions}.")
        root_pos, root_quat = _motion_root_pose(self.motion, frame_index)
        root_pos[2] += float(root_z_offset)
        data.qpos[:3] = root_pos
        data.qpos[3:7] = root_quat
        data.qpos[7 : 7 + self.num_actions][self._lab_to_mj] = joint_pos_lab
        data.qvel[:] = 0.0

    def build_obs(
        self,
        data: mujoco.MjData,  # type: ignore
        frame_index: int,
        depth_head_norm: np.ndarray,
        depth_back_norm: np.ndarray,
        last_action: np.ndarray,
    ) -> np.ndarray:
        command = np.concatenate(
            [
                self.motion.joint_pos[frame_index, : self.num_actions],
                self.motion.joint_vel[frame_index, : self.num_actions],
            ],
            axis=0,
        ).astype(np.float32, copy=False)

        robot_anchor_quat = data.xquat[self.anchor_body_id].astype(np.float64)
        motion_anchor_quat = self.motion.body_quat_w[frame_index, self.motion_anchor_index].astype(np.float64)
        rel_quat = _quat_mul(_quat_inv(robot_anchor_quat), motion_anchor_quat)
        rel_quat = rel_quat / (np.linalg.norm(rel_quat) + 1.0e-8)
        motion_anchor_ori_b = _quat_to_rotmat(rel_quat)[:, :2].reshape(-1).astype(np.float32)

        mujoco.mj_objectVelocity(
            self.model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.root_body_id,
            self._body_velocity,
            1,
        )
        base_ang_vel = self._body_velocity[:3].astype(np.float32, copy=False)

        joint_pos = data.qpos[self.joint_qpos_idx].astype(np.float32, copy=False)
        joint_pos_rel = joint_pos - self.default_joint_pos
        joint_vel_rel = data.qvel[self.joint_qvel_idx].astype(np.float32, copy=False)

        obs = np.concatenate(
            [
                command,
                motion_anchor_ori_b,
                base_ang_vel,
                joint_pos_rel,
                joint_vel_rel,
                last_action.astype(np.float32, copy=False),
                depth_head_norm.reshape(-1).astype(np.float32, copy=False),
                depth_back_norm.reshape(-1).astype(np.float32, copy=False),
            ],
            axis=0,
        )
        if obs.shape[0] != self.obs_dim:
            raise ValueError(f"Invalid observation dim: {obs.shape[0]}, expected {self.obs_dim}.")
        return obs.reshape(1, -1)
