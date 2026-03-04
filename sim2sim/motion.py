from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MotionData:
    """动作数据容器：保存关节、根节点的位姿与速度序列。"""

    joint_pos: np.ndarray
    joint_vel: np.ndarray
    body_pos_w: np.ndarray
    body_quat_w: np.ndarray
    fps: float
    root_index: int = 0
    root_xy0: np.ndarray | None = None

    @property
    def num_frames(self) -> int:
        return int(self.joint_pos.shape[0])

    def frame_index(self, t: float) -> int:
        """将时间映射到帧索引，默认循环播放。"""
        if self.num_frames <= 0:
            return 0
        return int(t * self.fps) % self.num_frames

    def apply_to_mjdata(
        self,
        model,
        data,
        mj2lab,
        frame_index: int,
        default_qpos: np.ndarray | None = None,
        root_z_offset: float = 0.0,
    ) -> None:
        """将指定帧的动作写入 MuJoCo 的 qpos/qvel。"""
        if default_qpos is not None:
            data.qpos[:] = default_qpos
        else:
            data.qpos[:] = 0.0

        # 根节点（自由基座）位姿，假设 qpos 前 7 维为 [pos(3), quat(4)]。
        if model.nq >= 7:
            root_pos = self.body_pos_w[frame_index, self.root_index].copy()
            if self.root_xy0 is not None:
                # 水平对齐：以第一帧 root 的 (x, y) 为原点。
                root_pos[:2] -= self.root_xy0
            root_pos[2] += float(root_z_offset)
            data.qpos[:3] = root_pos
            data.qpos[3:7] = self.body_quat_w[frame_index, self.root_index]

            # 关节角度写入 qpos 剩余部分。
            joint_dim = min(self.joint_pos.shape[1], model.nq - 7)
            if joint_dim > 0:
                data.qpos[7 : 7 + joint_dim][mj2lab] = self.joint_pos[frame_index, :joint_dim]

        # 速度：仅写入关节速度，基座速度保持 0。
        if data.qvel is not None and data.qvel.size:
            data.qvel[:] = 0.0
            if model.nv >= 6:
                joint_vel_dim = min(self.joint_vel.shape[1], model.nv - 6)
                if joint_vel_dim > 0:
                    data.qvel[6 : 6 + joint_vel_dim][mj2lab] = self.joint_vel[
                        frame_index, :joint_vel_dim
                    ]


def load_motion(path: Path, fps: float) -> MotionData:
    """加载动作文件（npz），返回 MotionData 实例。"""
    data = np.load(path)

    # 关键字段：关节角、关节角速度、根节点位置与四元数。
    # 使用 astype(float32) 统一 dtype，减少后续拷贝。
    joint_pos = data["joint_pos"].astype(np.float32)
    joint_vel = data["joint_vel"].astype(np.float32)
    body_pos_w = data["body_pos_w"].astype(np.float32)
    body_quat_w = data["body_quat_w"].astype(np.float32)

    # 轻量校验：保证时间维一致。
    if (
        joint_pos.shape[0] != joint_vel.shape[0]
        or joint_pos.shape[0] != body_pos_w.shape[0]
        or joint_pos.shape[0] != body_quat_w.shape[0]
    ):
        raise ValueError("Motion data length mismatch across arrays.")

    return MotionData(
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        body_pos_w=body_pos_w,
        body_quat_w=body_quat_w,
        fps=fps,
        root_xy0=body_pos_w[0, 0, :2].copy(),
    )
