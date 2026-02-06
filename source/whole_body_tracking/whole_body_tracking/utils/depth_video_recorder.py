from __future__ import annotations

import os
import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch

import whole_body_tracking.tasks.tracking.mdp as mdp

try:
    import imageio.v2 as imageio  # type: ignore
except Exception:  # pragma: no cover - fallback handled at runtime
    imageio = None  # type: ignore


class DepthVideoRecorderWrapper(gym.Wrapper):
    """在 step() 过程中录制 env0 的头/背深度相机视频。"""

    def __init__(
        self,
        env: gym.Env,
        *,
        enabled: bool,
        log_dir: str,
        video_length: int,
        video_interval: int,
        fps: float,
        prefix: str = "depth",
        macro_block_size: int = 16,
    ) -> None:
        super().__init__(env)
        self.enabled = bool(enabled)
        self.log_dir = log_dir
        self.video_length = int(video_length)
        self.video_interval = int(video_interval)
        self.fps = float(fps)
        self.prefix = str(prefix)
        self.macro_block_size = int(macro_block_size)

        self._base_env = env.unwrapped
        self._step_count = 0
        self._recording = False
        self._frames_head: list[np.ndarray] = []
        self._frames_back: list[np.ndarray] = []
        self._writer_head = None
        self._writer_back = None
        self._current_tag = None
        self._recorded_once = False

        if self.enabled:
            if imageio is None:
                raise ImportError("imageio is required for depth video recording. Please install imageio.")
            if self.video_length <= 0:
                raise ValueError("video_length must be positive when depth_video is enabled.")
            os.makedirs(self._video_dir(), exist_ok=True)

    def _video_dir(self) -> str:
        return os.path.join(self.log_dir, "depth_videos")

    def _get_depth_params(self, group_name: str) -> dict[str, Any]:
        cfg = getattr(self._base_env, "cfg", None)
        if cfg is None:
            raise AttributeError("Environment does not expose cfg for depth video recording.")
        obs_cfg = getattr(cfg.observations, group_name, None)
        if obs_cfg is None:
            raise ValueError(f"Observation group '{group_name}' is not available for depth video recording.")
        term = getattr(obs_cfg, "depth_image", None)
        if term is None:
            raise ValueError(f"Observation term 'depth_image' not found in group '{group_name}'.")
        params = dict(term.params)
        params["flatten_output"] = False
        return params

    def _capture_frame(self, group_name: str) -> np.ndarray:
        params = self._get_depth_params(group_name)
        depth = mdp.depth_image(self._base_env, **params)
        # depth: (N, H, W), 取 env0
        frame = depth[0].detach()
        frame = torch.clamp(frame, 0.0, 1.0)
        frame = (frame * 255.0).to(torch.uint8).cpu().numpy()
        # 统一为 3 通道灰度，便于编码器处理
        if frame.ndim == 2:
            frame = np.repeat(frame[:, :, None], 3, axis=2)
        return frame

    def _pad_frame(self, frame: np.ndarray) -> np.ndarray:
        """Pad frame to macro block size with black pixels if needed."""
        block = self.macro_block_size
        if block <= 1:
            return frame
        h, w = frame.shape[:2]
        pad_h = (block - (h % block)) % block
        pad_w = (block - (w % block)) % block
        if pad_h == 0 and pad_w == 0:
            return frame
        return np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0)

    def _start_recording(self) -> None:
        self._recording = True
        self._frames_head = []
        self._frames_back = []
        tag = f"{self.prefix}_{int(time.time())}_step{self._step_count}"
        self._current_tag = tag
        head_path = os.path.join(self._video_dir(), f"{tag}_head.mp4")
        back_path = os.path.join(self._video_dir(), f"{tag}_back.mp4")
        self._writer_head = imageio.get_writer(head_path, fps=self.fps)
        self._writer_back = imageio.get_writer(back_path, fps=self.fps)

    def _finish_recording(self) -> None:
        if self._writer_head is not None:
            self._writer_head.close()
        if self._writer_back is not None:
            self._writer_back.close()
        self._writer_head = None
        self._writer_back = None
        self._recording = False

    def _maybe_start(self) -> None:
        if not self.enabled or self._recording:
            return
        if self.video_interval <= 0:
            if not self._recorded_once:
                self._start_recording()
                self._recorded_once = True
            return
        if self._step_count % self.video_interval == 0:
            self._start_recording()

    def _maybe_capture(self) -> None:
        if not self._recording:
            return
        head_frame = self._pad_frame(self._capture_frame("depth_head"))
        back_frame = self._pad_frame(self._capture_frame("depth_back"))
        self._frames_head.append(head_frame)
        self._frames_back.append(back_frame)
        if self._writer_head is not None:
            self._writer_head.append_data(head_frame)
        if self._writer_back is not None:
            self._writer_back.append_data(back_frame)
        if len(self._frames_head) >= self.video_length:
            self._finish_recording()

    def reset(self, **kwargs):  # type: ignore[override]
        obs = self.env.reset(**kwargs)
        # 不重置全局 step 计数，避免频繁录制；仅在首次 reset 时触发。
        if self._step_count == 0:
            self._recording = False
            self._maybe_start()
        return obs

    def step(self, action):  # type: ignore[override]
        result = self.env.step(action)
        if isinstance(result, tuple) and len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = terminated | truncated
        else:
            obs, reward, done, info = result
        self._step_count += 1
        self._maybe_start()
        self._maybe_capture()
        if isinstance(result, tuple) and len(result) == 5:
            return obs, reward, terminated, truncated, info
        return obs, reward, done, info

    def close(self):  # type: ignore[override]
        if self._recording:
            self._finish_recording()
        return self.env.close()
