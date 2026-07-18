"""Watch a single-checkpoint vision-based BC policy play, via livestream.

Correctly converts image observations (uint8 HWC -> float CHW in [0,1]) before querying
the policy, unlike play_chunked_combined.py which predates the vision work and has no
image handling at all. Not chunked -- this is for the plain single-step vision baseline
(push_bc_visuomotor), one policy query per env step.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_rollouts", type=int, default=10)
parser.add_argument("--horizon", type=int, default=400)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import copy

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
policy, _ = policy_from_checkpoint(ckpt_path=args_cli.checkpoint, device=args_cli.device, verbose=False)

image_obs_list = getattr(env.cfg, "image_obs_list", [])

for trial in range(args_cli.num_rollouts):
    print(f"[INFO] Starting trial {trial}")
    policy.start_episode()
    obs_dict, _ = env.reset()

    steps_run = 0
    done = False
    result = "timeout"
    while steps_run < args_cli.horizon and not done and simulation_app.is_running():
        obs = copy.deepcopy(obs_dict["policy"])
        for ob in obs:
            obs[ob] = torch.squeeze(obs[ob], dim=0)
        for image_name in image_obs_list:
            if image_name in obs:
                image = obs[image_name].permute(2, 0, 1).clone().float()
                image = image / 255.0
                image = image.clip(0.0, 1.0)
                obs[image_name] = image

        action = policy(obs)
        action_t = torch.from_numpy(action).to(device=env.device).view(1, env.action_space.shape[1])
        obs_dict, _, terminated, truncated, _ = env.step(action_t)
        steps_run += 1

        if bool(success_term.func(env, **success_term.params)[0]):
            result = "SUCCESS"
            done = True
        elif bool(terminated[0]) or bool(truncated[0]):
            result = "timeout"
            done = True

    print(f"[INFO] Trial {trial}: {result} ({steps_run} steps)\n")

env.close()
simulation_app.close()
