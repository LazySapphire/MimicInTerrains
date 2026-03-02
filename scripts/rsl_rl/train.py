# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
import re

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--depth_video", action="store_true", default=False, help="Record depth videos (env0 only).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--registry_name", type=str, default=None, help="The name of the wand registry.")
parser.add_argument("--motion_type", type=str, default="walk" )
parser.add_argument(
    "--vision_type",
    type=str,
    default="depth",
    choices=["depth", "heightmap"],
    help="Vision input for actor: 'depth' uses dual depth cameras, 'heightmap' uses privileged heightmap.",
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# only enable RTX cameras for RGB video; depth_video uses raycast sensors and does not need RTX
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import atexit
from datetime import datetime
import faulthandler
import gymnasium as gym
import os
import pickle
import signal
import torch
import traceback

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml  # dump_pickle
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner as OnPolicyRunner
from whole_body_tracking.utils.nan_safe_env import NaNGuardConfig, NaNSafeVecEnvWrapper
from whole_body_tracking.utils.depth_video_recorder import DepthVideoRecorderWrapper

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def _apply_headless_debug_overrides(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, headless: bool) -> None:
    """Disable heavy debug visualization when running headless."""
    if not headless:
        return

    # Command debug markers
    commands = getattr(env_cfg, "commands", None)
    motion = getattr(commands, "motion", None) if commands is not None else None
    if motion is not None:
        motion.debug_vis = False
        motion.show_robot_debug_vis = False

    # Contact sensor debug markers
    scene = getattr(env_cfg, "scene", None)
    contact_forces = getattr(scene, "contact_forces", None) if scene is not None else None
    if contact_forces is not None:
        contact_forces.debug_vis = False

    # Observation debug markers (heightmap / depth)
    observations = getattr(env_cfg, "observations", None)
    if observations is None:
        return

    heightmap = getattr(observations, "heightmap", None)
    if heightmap is not None and getattr(heightmap, "terrain_heightmap", None) is not None:
        params = heightmap.terrain_heightmap.params
        if isinstance(params, dict):
            params["debug_vis"] = False

    depth_head = getattr(observations, "depth_head", None)
    if depth_head is not None and getattr(depth_head, "depth_image", None) is not None:
        params = depth_head.depth_image.params
        if isinstance(params, dict):
            params["debug_vis"] = False
            params["debug_frame_vis"] = False

    depth_back = getattr(observations, "depth_back", None)
    if depth_back is not None and getattr(depth_back, "depth_image", None) is not None:
        params = depth_back.depth_image.params
        if isinstance(params, dict):
            params["debug_vis"] = False
            params["debug_frame_vis"] = False


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    _apply_headless_debug_overrides(env_cfg, getattr(args_cli, "headless", False))

    # Override vision mode via CLI for clarity.
    if getattr(args_cli, "vision_type", None) is not None:
        if args_cli.vision_type == "depth":
            # Actor uses depth; critic keeps heightmap privileged input.
            env_cfg.visual_depth_mode = "on"  # type: ignore[assignment]
            env_cfg.visual_heightmap_mode = "on"  # type: ignore[assignment]
            agent_cfg.policy.class_name = "DepthVisionActorCritic"
        elif args_cli.vision_type == "heightmap":
            # Actor uses heightmap; depth cameras disabled.
            env_cfg.visual_depth_mode = "off"  # type: ignore[assignment]
            env_cfg.visual_heightmap_mode = "on"  # type: ignore[assignment]
            agent_cfg.policy.class_name = "HeightmapActorCritic"
        else:
            raise ValueError(f"Invalid vision_type: {args_cli.vision_type}. Use 'depth' or 'heightmap'.")


    if args_cli.logger == 'wandb':
        raise NotImplementedError

    elif args_cli.logger == 'tensorboard':
        # motion_files = {
        #     f"/home/hypnos/repository/BeyondMimicX/dataset/ref_motion/run1_subject2.npz": [5600, 5750], # 奔跑
        #     f"/home/hypnos/repository/BeyondMimicX/dataset/ref_motion/walk1_subject1.npz": [230, 450], # 走
        #     "/home/hypnos/Dataset/AMASS_G1/KIT/punch_left02_stageii.npz": [110, 220], # *
        #     "/home/hypnos/Dataset/AMASS_G1/KIT/punch_left04_stageii.npz": [], # **
        #     "/home/hypnos/Dataset/AMASS_G1/KIT/punch_right03_stageii.npz": [100, 210], # *
        # }

        # # 动作文件文件夹
        # directory_path = "/home/hypnos/repository/BeyondMimicX/dataset/ref_motion"
        # # 读取文件夹内所有文件
        # motion_files_path_list = [os.path.join(directory_path, f) 
        #     for f in os.listdir(directory_path) 
        #     if f.endswith('.npz') and os.path.isfile(os.path.join(directory_path, f)) 
        # ]
        # # 保存为接口格式用于赋值
        # motion_files = {m_file: [0, -1] for m_file in motion_files_path_list}
        motion_name = "dance1_subject2" if args_cli.motion_type == "dance" else "walk1_subject1"
        this_motion_file = f"dataset/ref_motion/{motion_name}.npz"

        CANDIDATE_ROOT_PATH = [
            "/home/hypnos/repository/MimicInTerrains",  # 本地路径
            "/home/MimicInTerrains",                    # 服务器系统盘路径
            "/root/data_user/MimicInTerrains",         # 服务器用户盘路径
            "/home/brainco/hypnos/MimicInTerrains",    # 工作站路径
            None
        ]
        for p in CANDIDATE_ROOT_PATH:
            if not p:
                raise FileNotFoundError(f"{CANDIDATE_ROOT_PATH} not exists for motion_file path resolution.")
            elif os.path.exists(p):
                motion_file = f"{p}/{this_motion_file}"
                break
        

    else:
        raise NotImplementedError

    # # load the motion file from the wandb registry
    # registry_name = args_cli.registry_name
    # if ":" not in registry_name:  # Check if the registry name includes alias, if not, append ":latest"
    #     registry_name += ":latest"
    # import pathlib

    # import wandb

    # api = wandb.Api()
    # artifact = api.artifact(registry_name)
    # env_cfg.commands.motion.motion_file = str(pathlib.Path(artifact.download()) / "motion.npz")

    env_cfg.commands.motion.motion_file = motion_file   #*# type: ignore

    # specify directory for logging experiments (always from config)
    save_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    # optionally override resume base directory
    resume_root_path = save_root_path
    if args_cli.log_path is not None:
        resume_root_path = (
            args_cli.log_path
            if os.path.isabs(args_cli.log_path)
            else os.path.join("logs", "rsl_rl", args_cli.log_path)
        )
        resume_root_path = os.path.abspath(resume_root_path)
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(save_root_path, log_dir)
    log_path = setup_run_logging(log_dir)
    print(f"[INFO] Logging experiment in directory: {save_root_path}")
    if resume_root_path != save_root_path:
        print(f"[INFO] Using resume base directory: {resume_root_path}")
    print(f"[INFO] Writing training log to: {log_path}")

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # 深度相机视频（env0）：与控制周期一致的 FPS。
    if args_cli.depth_video:
        depth_fps = 1.0 / (env_cfg.decimation * env_cfg.sim.dt)
        env = DepthVideoRecorderWrapper(
            env,
            enabled=True,
            log_dir=log_dir,
            video_length=args_cli.video_length,
            video_interval=args_cli.video_interval,
            fps=depth_fps,
            prefix="train",
        )

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)   #*# type: ignore

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)   #*# type: ignore
    # expose num_steps_per_env for curriculum scheduling
    try:
        env.unwrapped.num_steps_per_env = agent_cfg.num_steps_per_env  # type: ignore[attr-defined]
    except Exception:
        pass
    # Guard against NaN/Inf in actions/observations/rewards. Configurable via env vars.
    nan_guard_cfg = NaNGuardConfig.from_env()
    if nan_guard_cfg.reset_on_nan or nan_guard_cfg.raise_on_excess:
        env = NaNSafeVecEnvWrapper(env, nan_guard_cfg, log_dir=log_dir)

    # create runner from rsl-rl
    runner = OnPolicyRunner(
        env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device, # registry_name=registry_name    #*# type: ignore
    )
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # save resume path before creating a new log_dir
    if agent_cfg.resume:
        # get path to previous checkpoint
        resume_path = get_checkpoint_path(resume_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # close the simulator
    env.close()


def dump_pickle(path, obj):
    """简单封装： mimic 旧版 isaaclab.utils.io.dump_pickle 行为"""
    # 确保目录存在
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def setup_run_logging(log_dir: str) -> str:
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "train.log")
    log_file = open(log_path, "a", buffering=1)
    stdout = sys.stdout
    stderr = sys.stderr
    filter_training_logs = os.getenv("WBT_LOG_FILTER_TRAINING", "1") not in ("0", "false", "False")
    filter_patterns = [
        r"^\s*Learning iteration",
        r"^\s*Computation:",
        r"^\s*Mean ",
        r"^\s*Episode_Reward/",
        r"^\s*Episode_Termination/",
        r"^\s*Metrics/",
        r"^\s*Total timesteps:",
        r"^\s*Iteration time:",
        r"^\s*Time elapsed:",
        r"^\s*ETA:",
        r"^#+$",
        r"^-+$",
    ]
    filter_regexes = [re.compile(p) for p in filter_patterns]

    def _strip_ansi(text: str) -> str:
        return re.sub(r"\x1b\[[0-9;]*m", "", text)

    class FilteredLogStream:
        def __init__(self, stream):
            self._stream = stream
            self._buffer = ""

        def write(self, data):
            if not filter_training_logs:
                self._stream.write(data)
                return len(data)
            self._buffer += data
            lines = self._buffer.splitlines(keepends=True)
            if lines and not lines[-1].endswith(("\n", "\r")):
                self._buffer = lines.pop()
            else:
                self._buffer = ""
            for line in lines:
                clean_line = _strip_ansi(line)
                if any(regex.search(clean_line) for regex in filter_regexes):
                    continue
                self._stream.write(line)
            return len(data)

        def flush(self):
            try:
                if self._buffer:
                    clean_line = _strip_ansi(self._buffer)
                    if not any(regex.search(clean_line) for regex in filter_regexes):
                        self._stream.write(self._buffer)
                    self._buffer = ""
                self._stream.flush()
            except Exception:
                pass

        def isatty(self):
            return getattr(self._stream, "isatty", lambda: False)()

    class TeeIO:
        def __init__(self, *streams):
            self._streams = streams

        def write(self, data):
            for stream in self._streams:
                try:
                    stream.write(data)
                except Exception:
                    pass
            self.flush()
            return len(data)

        def flush(self):
            for stream in self._streams:
                try:
                    stream.flush()
                except Exception:
                    pass

        def isatty(self):
            return any(getattr(stream, "isatty", lambda: False)() for stream in self._streams)

    filtered_log_file = FilteredLogStream(log_file)
    sys.stdout = TeeIO(stdout, filtered_log_file)
    sys.stderr = TeeIO(stderr, filtered_log_file)

    def _excepthook(exc_type, exc, tb):
        print("[ERROR] Uncaught exception:", file=sys.stderr)
        traceback.print_exception(exc_type, exc, tb)

    def _handle_signal(signum, _frame):
        print(f"[WARN] Received signal {signum}, shutting down.", file=sys.stderr)
        raise SystemExit(128 + signum)

    sys.excepthook = _excepthook
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGQUIT):
        signal.signal(sig, _handle_signal)

    faulthandler.enable(file=log_file, all_threads=True)

    def _close():
        try:
            log_file.flush()
        except Exception:
            pass
        try:
            log_file.close()
        except Exception:
            pass

    atexit.register(_close)
    return log_path

if __name__ == "__main__":
    # run the main function
    main()                      # type: ignore
    # close sim app
    simulation_app.close()
