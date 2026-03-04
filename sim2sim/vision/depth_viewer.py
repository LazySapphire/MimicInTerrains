from __future__ import annotations

import multiprocessing as mp
import os
import queue
import sys
import time

import numpy as np


def _display_env_available() -> tuple[bool, str]:
    wayland = os.environ.get("WAYLAND_DISPLAY")
    if wayland:
        return True, ""

    display = os.environ.get("DISPLAY")
    if not display:
        return False, "DISPLAY/WAYLAND_DISPLAY not set"

    # 对本地 X11 显示做轻量检查，避免在无效 DISPLAY 上触发 SDL 崩溃。
    if display.startswith(":"):
        disp_num = display[1:].split(".", 1)[0]
        x11_sock = f"/tmp/.X11-unix/X{disp_num}"
        if not os.path.exists(x11_sock):
            return False, f"X11 socket not found: {x11_sock}"
    return True, ""


def _pygame_available() -> tuple[bool, str]:
    """检查 pygame 是否可用。"""
    ok, reason = _display_env_available()
    if not ok:
        return False, reason
    try:
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame  # noqa: F401
    except Exception as exc:  # pragma: no cover - 仅用于运行时诊断。
        return False, f"pygame import failed: {exc}"
    return True, ""


def normalize_depth(depth: np.ndarray, depth_min: float, depth_max: float) -> np.ndarray:
    """将深度映射到 [0, 1]，便于可视化。"""
    depth = np.where(np.isfinite(depth), depth, depth_max)
    depth = np.clip(depth, depth_min, depth_max)
    return (depth - depth_min) / (depth_max - depth_min + 1e-8)


def _jet_colormap(depth_norm: np.ndarray) -> np.ndarray:
    """将 [0,1] 深度图映射为伪彩色 RGB（近似 Jet）。"""
    x = np.clip(depth_norm.astype(np.float32, copy=False), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack((r, g, b), axis=-1)


def _resize_nearest_rgb(img: np.ndarray, scale: int) -> np.ndarray:
    if scale <= 1:
        return img
    img = np.repeat(img, scale, axis=0)
    img = np.repeat(img, scale, axis=1)
    return img


def _run_depth_window(
    title: str,
    scale: int,
    frame_queue,
    stop_event,
) -> None:
    """在独立进程/线程中创建窗口并显示深度图。"""
    try:
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        import pygame

        pygame.init()
        pygame.display.init()
    except Exception as exc:
        print(f"[DepthWindow] unable to initialize '{title}': {exc}", file=sys.stderr)
        stop_event.set()
        return

    screen = None
    while not stop_event.is_set():
        try:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    stop_event.set()
                    break
        except Exception:
            # 某些平台上窗口未创建前 get() 可能抛错，忽略并继续。
            pass

        try:
            depth_norm = frame_queue.get(timeout=0.1)
        except queue.Empty:
            time.sleep(0.001)
            continue

        img = _jet_colormap(depth_norm)
        img = _resize_nearest_rgb(img, scale)
        img_u8 = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8, copy=False)

        if screen is None:
            h, w = img_u8.shape[:2]
            try:
                screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
                pygame.display.set_caption(title)
            except Exception as exc:
                print(f"[DepthWindow] unable to create window '{title}': {exc}", file=sys.stderr)
                stop_event.set()
                break

        surface = pygame.surfarray.make_surface(np.ascontiguousarray(np.transpose(img_u8, (1, 0, 2))))
        screen.blit(surface, (0, 0))
        pygame.display.flip()

    try:
        pygame.display.quit()
        pygame.quit()
    except Exception:
        pass


class DepthWindow:
    """独立进程显示深度图，避免 GUI 线程限制导致卡死。"""

    def __init__(self, title: str, scale: int = 16):
        self._title = title
        self._scale = scale
        self._disabled_reason: str | None = None
        self._queue: mp.Queue
        self._stop: mp.Event
        self._proc: mp.Process | None = None
        self._backend: str = ""
        ok, reason = _pygame_available()
        if not ok:
            self._disabled_reason = reason
            self._backend = "disabled"
            return
        self._prepare_backend()

    def _prepare_backend(self) -> None:
        """使用多进程 GUI 显示，避免与主仿真线程互相阻塞。"""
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
            self._disabled_reason = f"prepare process backend failed: {exc}"
            self._backend = "disabled"

    def start(self) -> None:
        """启动显示进程。"""
        if self._backend == "disabled":
            assert self._disabled_reason is not None
            print(
                f"[DepthWindow] disabled for '{self._title}': {self._disabled_reason}",
                file=sys.stderr,
            )
            return
        assert self._proc is not None
        try:
            self._proc.start()
            time.sleep(0.1)
            if not self._proc.is_alive():
                exit_code = self._proc.exitcode
                self._disabled_reason = f"process exited early with code {exit_code}"
                self._backend = "disabled"
                print(
                    f"[DepthWindow] disabled for '{self._title}': {self._disabled_reason}",
                    file=sys.stderr,
                )
        except Exception as exc:  # pragma: no cover - 环境相关异常。
            self._disabled_reason = f"start process backend failed: {exc}"
            self._backend = "disabled"
            print(
                f"[DepthWindow] disabled for '{self._title}': {self._disabled_reason}",
                file=sys.stderr,
            )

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
        assert self._proc is not None
        self._proc.join(timeout=timeout)
