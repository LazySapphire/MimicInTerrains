from __future__ import annotations

# 将仓库根目录加入 sys.path，便于以模块方式导入本项目代码。
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


import argparse
import time

from typing import Any, cast
import mujoco.viewer as mujoco_viewer
import mujoco as _mujoco  # type: ignore
mujoco = cast(Any, _mujoco)

import numpy as np

from sim2sim.config import CONFIG, DepthCameraCfg, DotConfig
from sim2sim.depth_viewer import DepthWindow, normalize_depth
from sim2sim.motion import load_motion
from sim2sim.terrains import build_model


def update_ground_dots(
    viewer: mujoco.viewer.Handle,  # type: ignore
    model: mujoco.MjModel,  # type: ignore
    data: mujoco.MjData,  # type: ignore
    cfg: DotConfig,
    cam_cfg: DepthCameraCfg,
    cam_id: int,
    ray_width: int,
    ray_height: int,
    ground_geom_ids: np.ndarray,
    body_exclude: int,
    rgba: np.ndarray,
    near_rgba: np.ndarray,
    far_rgba: np.ndarray,
    clear: bool,
    geomgroup: np.ndarray,
) -> None:
    """从相机视角发射射线，并在地面几何体上绘制可视化圆点。"""

    scn = viewer.user_scn
    if scn is None:
        return

    # ray_width/ray_height 用于与深度裁剪后的分辨率对齐。
    width = ray_width
    height = ray_height
    if width <= 0 or height <= 0:
        return

    fovy = np.deg2rad(cam_cfg.fovy)
    aspect = width / height
    fovx = 2.0 * np.arctan(np.tan(fovy * 0.5) * aspect)

    # 以 NDC（归一化设备坐标）采样一部分像素，降低射线数量。
    xs_full = (np.arange(width, dtype=np.float64) + 0.5) / width * 2.0 - 1.0
    ys_full = 1.0 - (np.arange(height, dtype=np.float64) + 0.5) / height * 2.0

    # x_sel = xs_full[: width // 2]
    # y_sel = ys_full[height // 4 : (3 * height) // 4]

    x_sel = xs_full[width//4 : 3*width//4]
    y_sel = ys_full[height//2:]
    grid_x, grid_y = np.meshgrid(x_sel, y_sel)
    # grid_x, grid_y = np.meshgrid(xs_full, ys_full)

    dirs_cam = np.stack(
        [
            grid_x * np.tan(fovx * 0.5),
            grid_y * np.tan(fovy * 0.5),
            -np.ones_like(grid_x),
        ],
        axis=-1,
    )
    dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
    dirs_cam = dirs_cam.reshape(-1, 3)

    # 将相机坐标系射线方向转换到世界坐标系。
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3)
    dirs_world = dirs_cam @ cam_mat.T

    nray = dirs_world.shape[0]
    geomid = np.full(nray, -1, dtype=np.int32)
    dist = np.full(nray, -1.0, dtype=np.float64)

    # 批量射线检测，返回命中几何体与距离。
    mujoco.mj_multiRay(
        model,
        data,
        cam_pos,
        dirs_world.reshape(-1),
        geomgroup,
        1,
        body_exclude,
        geomid,
        dist,
        nray,
        cam_cfg.depth_max,
    )

    if ground_geom_ids.size == 0:
        return

    # 仅保留命中地面几何体的射线。
    hit_mask = (
        (dist > 0.0)
        & (geomid >= 0)
        & np.isin(geomid, ground_geom_ids)
    )
    if not np.any(hit_mask):
        if clear:
            with viewer.lock():
                scn.ngeom = 0
        return

    points = cam_pos + dirs_world[hit_mask] * dist[hit_mask, None]
    hit_dist = dist[hit_mask]

    with viewer.lock():
        # 根据距离范围选择颜色：正常/近/远。
        if clear:
            scn.ngeom = 0
        mat = np.eye(3, dtype=np.float64).reshape(9)
        size = np.array([cfg.radius, 0.0, 0.0], dtype=np.float64)
        for pos, ray_dist in zip(points, hit_dist):
            if scn.ngeom >= scn.maxgeom:
                break
            if ray_dist < cam_cfg.depth_min:
                color = near_rgba
            elif ray_dist > cam_cfg.depth_max:
                color = far_rgba
            else:
                color = rgba
            geom = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                geom,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                size,
                pos,
                mat,
                color,
            )
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR
            scn.ngeom += 1


def _crop_depth_to_rays(depth: np.ndarray) -> np.ndarray:
    """裁剪深度图，使其与射线采样范围一致（左半宽 + 中间半高）。"""
    height, width = depth.shape[:2]
    return depth[height//2:, width//4:width*3//4]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sim2Sim demo")
    parser.add_argument(
        "--terrain",
        choices=("floor", "stair"),
        default=CONFIG.default_terrain,
        help="Choose terrain type.",
    )
    parser.add_argument(
        "--stair-base-z",
        type=float,
        default=CONFIG.default_stair_base_z,
        help="Base height offset for stair terrain (helps avoid z-fighting at z=0).",
    )
    parser.add_argument(
        "--stair-samples-per-step",
        type=int,
        default=CONFIG.default_stair_samples_per_step,
        help="Heightfield resolution per step depth; higher looks closer to vertical.",
    )
    parser.add_argument(
        "--motion",
        type=str,
        default=None,
        help="Optional motion npz file path; if missing, keep default pose.",
    )
    args = parser.parse_args()

    cfg = CONFIG
    dot_cfg = cfg.dot_cfg

    model = build_model(args.terrain, cfg, args.stair_base_z, args.stair_samples_per_step)
    model.opt.timestep = cfg.sim_timestep
    data = mujoco.MjData(model)
    # 将机器人放在地面上方，避免初始化时与地形穿插。
    data.qpos[:3] = np.array(
        cfg.init_base_pos,
        dtype=np.float64,
    )
    data.qpos[3:7] = np.array(cfg.init_base_quat, dtype=np.float64)
    # for idx, value in cfg.init_qpos_overrides:
    #     data.qpos[idx] = value
    mujoco.mj_forward(model, data)
    default_qpos = data.qpos.copy()

    head_cam = cfg.head_camera
    back_cam = cfg.back_camera
    head_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, head_cam.name)
    back_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, back_cam.name)

    render_width = head_cam.width * cfg.depth_render_scale
    render_height = head_cam.height * cfg.depth_render_scale
    renderer = mujoco.Renderer(model, width=render_width, height=render_height)
    renderer.enable_depth_rendering()

    head_window = DepthWindow("Depth Head", scale=cfg.depth_window_scale)
    back_window = DepthWindow("Depth Back", scale=cfg.depth_window_scale)
    head_window.start()
    back_window.start()
    # 仅将名为 "floor" 的 geom 视为地面，兼容平面与 hfield。
    ground_geom_list: list[int] = []
    for i in range(model.ngeom):
        name = model.geom(i).name
        if name and name == cfg.floor_geom_name:
            ground_geom_list.append(i)
    ground_geom_ids = np.array(ground_geom_list, dtype=np.int32)
    if ground_geom_ids.size > 0:
        # 让地面不参与射线遮挡：使用 geomgroup 来过滤。
        model.geom_group[:] = 1
        model.geom_group[ground_geom_ids] = 0
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    body_exclude = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg.camera_parent_body)
    head_rgba = np.array(cfg.head_rgba, dtype=np.float32)
    back_rgba = np.array(cfg.back_rgba, dtype=np.float32)
    near_rgba = np.array(cfg.near_rgba, dtype=np.float32)
    far_rgba = np.array(cfg.far_rgba, dtype=np.float32)

    # 动作数据：未指定或文件不存在时保持默认姿态。
    motion = None
    if args.motion:
        motion_path = Path(args.motion)
        if motion_path.is_file():
            motion = load_motion(motion_path, fps=cfg.motion_fps)

    try:
        with mujoco_viewer.launch_passive(model, data) as viewer:
            step = 0
            start_time = time.time()

            while viewer.is_running():
                if motion is None:
                    data.qpos[:] = default_qpos
                    data.qvel[:] = 0.0
                else:
                    sim_time = step * model.opt.timestep
                    frame_index = motion.frame_index(sim_time)
                    motion.apply_to_mjdata(
                        model=model,
                        data=data,
                        mj2lab=cfg.mj2lab,
                        frame_index=frame_index,
                        default_qpos=default_qpos,
                    )
                mujoco.mj_forward(model, data)

                if step % 2 == 0:
                    renderer.update_scene(data, camera=head_cam.name)
                    depth_head = _crop_depth_to_rays(renderer.render())
                    renderer.update_scene(data, camera=back_cam.name)
                    depth_back = _crop_depth_to_rays(renderer.render())
                    head_window.submit(
                        normalize_depth(depth_head, head_cam.depth_min, head_cam.depth_max)
                    )
                    back_window.submit(
                        normalize_depth(depth_back, back_cam.depth_min, back_cam.depth_max)
                    )

                update_ground_dots(
                    viewer,
                    model,
                    data,
                    dot_cfg,
                    head_cam,
                    head_cam_id,
                    render_width,
                    render_height,
                    ground_geom_ids,
                    body_exclude,
                    head_rgba,
                    near_rgba,
                    far_rgba,
                    True,   # 第一组射线先清空场景，再绘制。
                    geomgroup,
                )
                update_ground_dots(
                    viewer,
                    model,
                    data,
                    dot_cfg,
                    back_cam,
                    back_cam_id,
                    render_width,
                    render_height,
                    ground_geom_ids,
                    body_exclude,
                    back_rgba,
                    near_rgba,
                    far_rgba,
                    False,
                    geomgroup,
                )

                viewer.sync()

                step += 1
                target = start_time + step * model.opt.timestep
                delay = target - time.time()
                if delay > 0:
                    time.sleep(delay)
    finally:
        head_window.stop()
        back_window.stop()
        head_window.join(timeout=1.0)
        back_window.join(timeout=1.0)
        renderer.close()


if __name__ == "__main__":
    main()
