"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--depth_video", action="store_true", default=False, help="Record depth videos (env0 only).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=4, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--motion_file", type=str, default=None, help="Path to the motion file.")
parser.add_argument("--motion_type", type=str, default="walk" )
parser.add_argument(
    "--vision_type",
    type=str,
    default=None,
    choices=["depth", "heightmap"],
    help="Vision input for actor: 'depth' uses dual depth cameras, 'heightmap' uses privileged heightmap.",
)
parser.add_argument(
    "--motion_start",
    type=int,
    default=None,
    help="Start frame index for fixed motion playback (0-based).",
)

parser.add_argument(
    "--no_push", 
    action="store_true", 
    default=False,
    help="no push.",
)

parser.add_argument(
    "--motion_length",
    type=int,
    default=None,
    help="Number of frames to play before looping (<= motion length).",
)
parser.add_argument(
    "--export_motion_data",
    action="store_true",
    default=False,
    help="Include motion data outputs in exported ONNX.",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video or args_cli.depth_video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import pathlib
import torch
import json
import numpy as np 

from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner as OnPolicyRunner
from whole_body_tracking.utils.nan_safe_env import NaNGuardConfig, NaNSafeVecEnvWrapper

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx
from whole_body_tracking.utils.depth_video_recorder import DepthVideoRecorderWrapper
import whole_body_tracking.tasks.tracking.mdp as mdp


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
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg): # type: ignore
    """Play with RSL-RL agent."""
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    _apply_headless_debug_overrides(env_cfg, getattr(args_cli, "headless", False))

    if getattr(args_cli, "no_push", None) is not None:
        if args_cli.no_push:
            env_cfg.events.push_robot = None  # type: ignore[assignment]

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

    # specify directory for logging experiments
    if args_cli.log_path is not None:
        log_root_path = (
            args_cli.log_path
            if os.path.isabs(args_cli.log_path)
            else os.path.join("logs", "rsl_rl", args_cli.log_path)
        )
    else:
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    if args_cli.wandb_path:

        # import wandb

        # run_path = args_cli.wandb_path

        # api = wandb.Api()
        # if "model" in args_cli.wandb_path:
        #     run_path = "/".join(args_cli.wandb_path.split("/")[:-1])
        # wandb_run = api.run(run_path)
        # # loop over files in the run
        # files = [file.name for file in wandb_run.files() if "model" in file.name]
        # # files are all model_xxx.pt find the largest filename
        # if "model" in args_cli.wandb_path:
        #     file = args_cli.wandb_path.split("/")[-1]
        # else:
        #     file = max(files, key=lambda x: int(x.split("_")[1].split(".")[0]))

        # wandb_file = wandb_run.file(str(file))
        # wandb_file.download("./logs/rsl_rl/temp", replace=True)

        # print(f"[INFO]: Loading model checkpoint from: {run_path}/{file}")
        # resume_path = f"./logs/rsl_rl/temp/{file}"

        # if args_cli.motion_file is not None:
        #     print(f"[INFO]: Using motion file from CLI: {args_cli.motion_file}")
        #     env_cfg.commands.motion.motion_file = args_cli.motion_file

        # art = next((a for a in wandb_run.used_artifacts() if a.type == "motions"), None)
        # if art is None:
        #     print("[WARN] No model artifact found in the run.")
        # else:
        #     env_cfg.commands.motion.motion_file = str(pathlib.Path(art.download()) / "motion.npz")

        raise NotImplementedError

    else:
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")

        motion_name = "dance1_subject2" if args_cli.motion_type == "dance" else "walk1_subject1"
        motion_file = f"/home/hypnos/repository/MimicInTerrains/dataset/ref_motion/{motion_name}.npz"
        env_cfg.commands.motion.motion_file = motion_file
        if args_cli.motion_start is not None or args_cli.motion_length is not None:
            if args_cli.motion_start is not None and args_cli.motion_start < 0:
                raise ValueError("--motion_start must be >= 0.")
            if args_cli.motion_length is not None and args_cli.motion_length <= 0:
                raise ValueError("--motion_length must be > 0.")
            env_cfg.commands.motion.motion_index_bias = args_cli.motion_start or 0
            if args_cli.motion_length is not None:
                env_cfg.commands.motion.motion_length = args_cli.motion_length
            env_cfg.commands.motion.motion_random_start = False
            env_cfg.episode_length_s = 1.0e9

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    log_dir = os.path.dirname(resume_path)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    if args_cli.depth_video:
        depth_fps = 1.0 / (env_cfg.decimation * env_cfg.sim.dt)
        env = DepthVideoRecorderWrapper(
            env,
            enabled=True,
            log_dir=log_dir,
            video_length=args_cli.video_length,
            video_interval=0,
            fps=depth_fps,
            prefix="play",
        )

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)
    nan_guard_cfg = NaNGuardConfig.from_env()
    if nan_guard_cfg.reset_on_nan or nan_guard_cfg.raise_on_excess:
        env = NaNSafeVecEnvWrapper(env, nan_guard_cfg, log_dir=log_dir)

    # load previously trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    export_motion_policy_as_onnx(
        env.unwrapped,
        ppo_runner.alg.policy,
        # normalizer=ppo_runner.obs_normalizer, 
        normalizer=ppo_runner.alg.policy.actor_obs_normalizer, # 版本更新。ppo_cfg里的empirical_normalization 就对应了 actor_obs_normalization
        path=export_model_dir,
        filename="policy.onnx",
        include_motion_data=args_cli.export_motion_data,
    )
    attach_onnx_metadata(env.unwrapped, args_cli.wandb_path if args_cli.wandb_path else "none", export_model_dir)
    # reset environment
    obs = env.get_observations()
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, _, _ = env.step(actions)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()                  # type: ignore
    # close sim app
    simulation_app.close()
