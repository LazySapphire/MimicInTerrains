from __future__ import annotations

import multiprocessing as mp
import queue
import sys
import threading
import time

import cv2
import numpy as np


def _opencv_gui_available() -> tuple[bool, str]:
    """检查当前 OpenCV 是否带有 highgui 能力。"""
    try:
        info = cv2.getBuildInformation()
    except Exception as exc:  # pragma: no cover - 仅用于运行时诊断。
        return False, f"cannot read OpenCV build information: {exc}"
    for line in info.splitlines():
        if line.strip().startswith("GUI:"):
            gui_value = line.split(":", 1)[1].strip()
            if gui_value.upper() == "NONE":
                return False, "OpenCV GUI backend is NONE"
            return True, ""
    return False, "OpenCV build info has no GUI section"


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
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    except cv2.error as exc:
        print(f"[DepthWindow] unable to open '{title}': {exc}", file=sys.stderr)
        stop_event.set()
        return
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
        self._disabled_reason: str | None = None
        self._queue: mp.Queue | queue.Queue[np.ndarray]
        self._stop: mp.Event | threading.Event
        self._proc: mp.Process | None = None
        self._thread: threading.Thread | None = None
        self._backend: str = ""
        ok, reason = _opencv_gui_available()
        if not ok:
            self._disabled_reason = reason
            self._backend = "disabled"
            return
        self._prepare_backend()

    def _prepare_backend(self) -> None:
        """优先使用多进程；失败时回退到线程，提升在受限环境中的可用性。"""
        try:
            ctx = mp.get_context("spawn")
            self._queue = ctx.Queue(maxsize=1)
            self._stop = ctx.Event()
            self._proc = ctx.Process(
                target=_run_depth_window,
                args=(self._title, self._scale, self._queue, self._stop),
                daemon=True,
            )
            self._backend = "process"
        except (PermissionError, OSError) as exc:
            self._use_thread_backend(f"prepare process backend failed: {exc}")

    def _use_thread_backend(self, reason: str) -> None:
        print(
            f"[DepthWindow] fallback to thread for '{self._title}': {reason}",
            file=sys.stderr,
        )
        self._queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=_run_depth_window,
            args=(self._title, self._scale, self._queue, self._stop),
            daemon=True,
        )
        self._backend = "thread"

    def start(self) -> None:
        """启动显示进程。"""
        if self._backend == "disabled":
            assert self._disabled_reason is not None
            print(
                f"[DepthWindow] disabled for '{self._title}': {self._disabled_reason}",
                file=sys.stderr,
            )
            return
        if self._backend == "process":
            assert self._proc is not None
            try:
                self._proc.start()
                # 子进程若在启动阶段立刻退出，自动回退线程后端。
                time.sleep(0.1)
                if not self._proc.is_alive():
                    exit_code = self._proc.exitcode
                    self._use_thread_backend(
                        f"process exited early with code {exit_code}"
                    )
                    assert self._thread is not None
                    self._thread.start()
            except Exception as exc:  # pragma: no cover - 环境相关异常。
                self._use_thread_backend(f"start process backend failed: {exc}")
                assert self._thread is not None
                self._thread.start()
            return

        assert self._thread is not None
        self._thread.start()

    def submit(self, depth_norm: np.ndarray) -> None:
        """提交归一化深度图；只保留最新一帧。"""
        if self._backend == "disabled":
            return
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
        if self._backend == "disabled":
            return
        self._stop.set()

    def join(self, timeout: float | None = None) -> None:
        """等待进程结束。"""
        if self._backend == "disabled":
            return
        if self._backend == "process":
            assert self._proc is not None
            self._proc.join(timeout=timeout)
            return

        assert self._thread is not None
        self._thread.join(timeout=timeout)
