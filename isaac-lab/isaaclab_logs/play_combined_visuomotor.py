"""Watch the combined vision pose-chunk + gripper-only policy play, via livestream.

Same execution logic as diagnose_checkpoint_combined_visuomotor.py (pose model queried
once every chunk_size steps and executed open-loop for that window; gripper model
queried every step; both fed properly-converted CHW/[0,1] images) but meant to be run
with rendering/livestream on instead of headless, looping across resets so it can be
watched continuously.
"""

import argparse
import copy

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--pose_checkpoint", type=str, required=True)
parser.add_argument("--gripper_checkpoint", type=str, required=True)
parser.add_argument("--chunk_size", type=int, required=True)
parser.add_argument("--num_rollouts", type=int, default=10)
parser.add_argument("--horizon", type=int, default=800)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from robomimic.utils.file_utils import policy_from_checkpoint
import gymnasium as gym

env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
env_cfg.observations.policy.concatenate_terms = False
env_cfg.terminations.time_out = None
env_cfg.recorders = None

success_term = env_cfg.terminations.success
env_cfg.terminations.success = None

env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
pose_policy, _ = policy_from_checkpoint(ckpt_path=args_cli.pose_checkpoint, device=args_cli.device, verbose=False)
gripper_policy, _ = policy_from_checkpoint(ckpt_path=args_cli.gripper_checkpoint, device=args_cli.device, verbose=False)

K = args_cli.chunk_size
image_obs_list = getattr(env.cfg, "image_obs_list", [])


def prepare_obs(raw_obs):
    obs = copy.deepcopy(raw_obs)
    for ob in obs:
        obs[ob] = torch.squeeze(obs[ob], dim=0)
    for image_name in image_obs_list:
        if image_name in obs:
            image = obs[image_name].permute(2, 0, 1).clone().float()
            image = image / 255.0
            image = image.clip(0.0, 1.0)
            obs[image_name] = image
    return obs


for trial in range(args_cli.num_rollouts):
    print(f"[INFO] Starting trial {trial}")
    pose_policy.start_episode()
    gripper_policy.start_episode()
    obs_dict, _ = env.reset()

    steps_run = 0
    done = False
    result = "timeout"
    while steps_run < args_cli.horizon and not done and simulation_app.is_running():
        obs = prepare_obs(obs_dict["policy"])
        pose_flat = pose_policy(obs)
        pose_chunk = pose_flat.reshape(K, 6)

        for i in range(K):
            if steps_run >= args_cli.horizon:
                break
            obs_now = prepare_obs(obs_dict["policy"])
            gripper_val = float(gripper_policy(obs_now)[0])

            action_np = pose_chunk[i].tolist() + [gripper_val]
            action_t = torch.tensor(action_np, dtype=torch.float32, device=env.device).view(1, 7)
            obs_dict, _, terminated, truncated, _ = env.step(action_t)
            steps_run += 1

            if bool(success_term.func(env, **success_term.params)[0]):
                result = "SUCCESS"
                done = True
                break
            if bool(terminated[0]) or bool(truncated[0]):
                result = "timeout"
                done = True
                break

    print(f"[INFO] Trial {trial}: {result} ({steps_run} steps)\n")

env.close()
simulation_app.close()
