from __future__ import annotations

import multiprocessing as mp
import queue

import cv2
import numpy as np


def normalize_depth(depth: np.ndarray, depth_min: float, depth_max: float) -> np.ndarray:
    """将深度映射到 [0, 1]，便于可视化。"""
    depth = np.where(np.isfinite(depth), depth, depth_max)
    depth = np.clip(depth, depth_min, depth_max)
    return (depth - depth_min) / (depth_max - depth_min + 1e-8)


def _run_depth_window(
    title: str,
    scale: int,
    frame_queue: mp.Queue,
    stop_event: mp.Event,
) -> None:
    """在独立进程中创建窗口并显示深度图。"""
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    while not stop_event.is_set():
        try:
            depth_norm = frame_queue.get(timeout=0.1)
        except queue.Empty:
            cv2.waitKey(1)
            continue

        img = np.clip(depth_norm * 255.0, 0.0, 255.0).astype(np.uint8)
        img = cv2.applyColorMap(img, cv2.COLORMAP_JET)
        if scale > 1:
            img = cv2.resize(
                img,
                (img.shape[1] * scale, img.shape[0] * scale),
                interpolation=cv2.INTER_NEAREST,
            )
        cv2.imshow(title, img)
        cv2.waitKey(1)
    cv2.destroyWindow(title)


class DepthWindow:
    """独立进程显示深度图，避免 GUI 线程限制导致卡死。"""

    def __init__(self, title: str, scale: int = 16):
        self._title = title
        self._scale = scale
        ctx = mp.get_context("spawn")
        self._queue: mp.Queue = ctx.Queue(maxsize=1)
        self._stop = ctx.Event()
        self._proc = ctx.Process(
            target=_run_depth_window,
            args=(self._title, self._scale, self._queue, self._stop),
            daemon=True,
        )

    def start(self) -> None:
        """启动显示进程。"""
        self._proc.start()

    def submit(self, depth_norm: np.ndarray) -> None:
        """提交归一化深度图；只保留最新一帧。"""
        if self._stop.is_set():
            return
        try:
            self._queue.put_nowait(depth_norm)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(depth_norm)
            except queue.Full:
                return

    def stop(self) -> None:
        """通知进程退出。"""
        self._stop.set()

    def join(self, timeout: float | None = None) -> None:
        """等待进程结束。"""
        self._proc.join(timeout=timeout)
