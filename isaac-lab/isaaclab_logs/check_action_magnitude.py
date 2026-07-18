"""Compare per-step action magnitude between a BC policy rollout and human demos."""

import argparse
import copy

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--horizon", type=int, default=400)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from robomimic.utils.file_utils import policy_from_checkpoint

env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
env_cfg.observations.policy.concatenate_terms = False
env_cfg.terminations.time_out = None
env_cfg.terminations.success = None
env_cfg.recorders = None

env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
policy, _ = policy_from_checkpoint(ckpt_path=args_cli.checkpoint, device=args_cli.device, verbose=False)

policy.start_episode()
obs_dict, _ = env.reset()

mags = []
for i in range(args_cli.horizon):
    obs = copy.deepcopy(obs_dict["policy"])
    for ob in obs:
        obs[ob] = torch.squeeze(obs[ob], dim=0)
    actions = policy(obs)
    mags.append(np.linalg.norm(actions[:3]))
    actions_t = torch.from_numpy(actions).to(device=env.device).view(1, env.action_space.shape[1])
    obs_dict, _, terminated, truncated, _ = env.step(actions_t)
    if terminated or truncated:
        break

mags = np.array(mags)
print(f"policy steps run: {len(mags)}")
print(f"policy per-step position-delta magnitude: mean={mags.mean():.4f}  median={np.median(mags):.4f}  std={mags.std():.4f}")
print(f"fraction of steps with near-zero motion (<0.01): {(mags < 0.01).mean()*100:.1f}%")
print(f"fraction of steps with large motion (>0.1): {(mags > 0.1).mean()*100:.1f}%")
print(f"max single-step magnitude: {mags.max():.4f}")

env.close()
simulation_app.close()
