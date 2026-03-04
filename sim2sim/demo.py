from __future__ import annotations

# 将仓库根目录加入 sys.path，便于以模块方式导入本项目代码。
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


import time

from typing import Any, cast
import mujoco.viewer as mujoco_viewer
import mujoco as _mujoco  # type: ignore
mujoco = cast(Any, _mujoco)

import numpy as np

from sim2sim.config import CONFIG, DepthCameraCfg, DotConfig
from sim2sim.control import OnnxPolicyRunner
from sim2sim.motion import load_motion
from sim2sim.terrain import build_model
from sim2sim.vision import DepthWindow, normalize_depth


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
        return

    points = cam_pos + dirs_world[hit_mask] * dist[hit_mask, None]
    hit_dist = dist[hit_mask]

    with viewer.lock():
        # 根据距离范围选择颜色：正常/近/远。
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


def _terrain_reset_z_offset(cfg) -> float:
    if cfg.default_terrain != "stair":
        return 0.0
    # 仅启用中心平台时，重置到中心平台顶面高度。
    if not bool(cfg.stair_use_center_block):
        return 0.0
    return float(cfg.default_stair_base_z + cfg.stair_center_height)


def main() -> None:
    cfg = CONFIG
    dot_cfg = cfg.dot_cfg
    decimation = max(1, int(cfg.decimation))
    terrain_z_offset = _terrain_reset_z_offset(cfg)

    model = build_model(
        cfg.default_terrain,
        cfg,
        cfg.default_stair_base_z,
        cfg.default_stair_samples_per_step,
    )
    model.opt.timestep = cfg.sim_timestep
    data = mujoco.MjData(model)
    # 将机器人放在地面上方，避免初始化时与地形穿插。
    init_base_pos = np.array(cfg.init_base_pos, dtype=np.float64)
    init_base_pos[2] += terrain_z_offset
    data.qpos[:3] = init_base_pos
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
    # 将 floor 与 stair box geom 视为地面，兼容平面/box 阶梯。
    ground_geom_list: list[int] = []
    for i in range(model.ngeom):
        name = model.geom(i).name
        if not name:
            continue
        is_floor = name == cfg.floor_geom_name
        is_stair = cfg.default_terrain == "stair" and name.startswith(cfg.stair_geom_prefix)
        if is_floor or is_stair:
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
    if cfg.default_motion_path:
        motion_path = Path(cfg.default_motion_path)
        if not motion_path.is_absolute():
            motion_path = cfg.repo_root / motion_path
        if motion_path.is_file():
            motion = load_motion(motion_path, fps=cfg.motion_fps)

    policy = None
    if motion is not None and cfg.default_policy_path:
        policy_path = Path(cfg.default_policy_path)
        if not policy_path.is_absolute():
            policy_path = cfg.repo_root / policy_path
        if policy_path.is_file():
            try:
                policy = OnnxPolicyRunner(policy_path, model, data, motion, cfg)
                print(f"[sim2sim] policy loaded: {policy_path}")
            except Exception as exc:
                policy = None
                print(f"[sim2sim] policy disabled: {exc}")
    policy_pd_mode = policy is not None and bool(cfg.policy_use_pd)
    if policy_pd_mode:
        print("[sim2sim] control mode: policy + PD")
    else:
        print("[sim2sim] control mode: motion replay")

    try:
        with mujoco_viewer.launch_passive(model, data) as viewer:
            step = 0
            current_frame_index = 0
            last_action = np.zeros(policy.num_actions, dtype=np.float32) if policy is not None else None
            target_joint_pos_lab = (
                policy.action_to_target_joint_pos(last_action).astype(np.float32, copy=False)
                if policy is not None and last_action is not None
                else None
            )
            if policy_pd_mode:
                assert policy is not None and target_joint_pos_lab is not None
                policy.initialize_state_from_motion(
                    data,
                    frame_index=0,
                    joint_pos_lab=target_joint_pos_lab,
                    root_z_offset=terrain_z_offset,
                )
                data.qfrc_applied[:] = 0.0
                mujoco.mj_forward(model, data)

            while viewer.is_running():
                loop_start = time.perf_counter()

                if motion is not None and step % decimation == 0:
                    current_frame_index = (step // decimation) % motion.num_frames

                if motion is None:
                    data.qpos[:] = default_qpos
                    data.qvel[:] = 0.0
                    data.qfrc_applied[:] = 0.0
                    mujoco.mj_forward(model, data)
                    if step % decimation == 0:
                        renderer.update_scene(data, camera=head_cam.name)
                        depth_head = _crop_depth_to_rays(renderer.render())
                        renderer.update_scene(data, camera=back_cam.name)
                        depth_back = _crop_depth_to_rays(renderer.render())
                        head_window.submit(normalize_depth(depth_head, head_cam.depth_min, head_cam.depth_max))
                        back_window.submit(normalize_depth(depth_back, back_cam.depth_min, back_cam.depth_max))
                else:
                    if not policy_pd_mode:
                        motion.apply_to_mjdata(
                            model=model,
                            data=data,
                            mj2lab=cfg.mj2lab,
                            frame_index=current_frame_index,
                            default_qpos=default_qpos,
                            root_z_offset=terrain_z_offset,
                        )
                        data.qfrc_applied[:] = 0.0
                        mujoco.mj_forward(model, data)
                        if step % decimation == 0:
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
                    else:
                        assert policy is not None
                        if step % decimation == 0:
                            renderer.update_scene(data, camera=head_cam.name)
                            depth_head = _crop_depth_to_rays(renderer.render())
                            renderer.update_scene(data, camera=back_cam.name)
                            depth_back = _crop_depth_to_rays(renderer.render())
                            depth_head_norm = normalize_depth(depth_head, head_cam.depth_min, head_cam.depth_max)
                            depth_back_norm = normalize_depth(depth_back, back_cam.depth_min, back_cam.depth_max)
                            head_window.submit(depth_head_norm)
                            back_window.submit(depth_back_norm)

                            assert last_action is not None
                            obs = policy.build_obs(
                                data=data,
                                frame_index=current_frame_index,
                                depth_head_norm=depth_head_norm,
                                depth_back_norm=depth_back_norm,
                                last_action=last_action,
                            )
                            action = policy.infer_action(obs)
                            last_action = action
                            target_joint_pos_lab = policy.action_to_target_joint_pos(action)

                        assert target_joint_pos_lab is not None
                        tau = policy.compute_pd_torque(
                            data=data,
                            target_joint_pos_lab=target_joint_pos_lab,
                            kp_scale=cfg.policy_kp_scale,
                            kd_scale=cfg.policy_kd_scale,
                            torque_limit_scale=cfg.policy_torque_limit_scale,
                        )
                        data.qfrc_applied[:] = 0.0
                        data.qfrc_applied[policy.joint_qvel_idx] = tau.astype(np.float64, copy=False)
                        mujoco.mj_step(model, data)

                # 每帧统一清空一次装饰几何体，避免“某一路相机没命中就清空全部”造成闪烁/消失。
                scn = viewer.user_scn
                if scn is not None:
                    with viewer.lock():
                        scn.ngeom = 0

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
                    geomgroup,
                )

                viewer.sync()

                step += 1
                # 非追赶式节流：单步超时后不“追帧”，避免视觉上突然加速。
                elapsed = time.perf_counter() - loop_start
                delay = model.opt.timestep - elapsed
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
