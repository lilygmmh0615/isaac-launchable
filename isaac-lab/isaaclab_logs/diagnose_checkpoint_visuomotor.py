"""Instrumented headless rollout diagnostic for a vision-based BC checkpoint.

Same measurements as diagnose_checkpoint.py, but handles image observations correctly:
uint8 HWC -> float CHW normalized to [0,1], matching the conversion play.py does via
env.cfg.image_obs_list (robomimic's ObsTerm stores raw un-normalized images; normalization
happens here at inference time, not baked into the recorded dataset).
"""

import argparse
import copy

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_trials", type=int, default=10)
parser.add_argument("--horizon", type=int, default=400)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.manager_based.manipulation.push.mdp.observations import object_grasped, object_to_goal_distance
from isaaclab_tasks.utils import parse_env_cfg
from robomimic.utils.file_utils import policy_from_checkpoint
import gymnasium as gym

env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
env_cfg.observations.policy.concatenate_terms = False
env_cfg.terminations.time_out = None
env_cfg.recorders = None

env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
policy, _ = policy_from_checkpoint(ckpt_path=args_cli.checkpoint, device=args_cli.device, verbose=False)

image_obs_list = getattr(env.cfg, "image_obs_list", [])

results = []
for trial in range(args_cli.num_trials):
    policy.start_episode()
    obs_dict, _ = env.reset()

    min_dist = float("inf")
    ever_grasped = False
    success = False
    steps_run = 0

    for i in range(args_cli.horizon):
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

        object_pos = env.scene["object"].data.root_pos_w
        ee_pos = env.scene["ee_frame"].data.target_pos_w[:, 0, :]
        dist = torch.linalg.vector_norm(object_pos - ee_pos, dim=1).item()
        min_dist = min(min_dist, dist)
        if bool(object_grasped(env)[0]):
            ever_grasped = True
        if bool(terminated[0]):
            success = True
            break
        if bool(truncated[0]):
            break

    goal_dist = object_to_goal_distance(env, goal_pos=env.cfg.terminations.success.params["goal_pos"])[0].item()

    results.append(
        dict(trial=trial, steps=steps_run, min_dist=min_dist, ever_grasped=ever_grasped,
             success=success, final_goal_dist=goal_dist)
    )
    print(f"trial {trial:2d}: steps={steps_run:3d} min_eef_cube_dist={min_dist:.4f} "
          f"grasped={ever_grasped} success={success} final_cube_to_goal={goal_dist:.4f}")

import numpy as np

min_dists = np.array([r["min_dist"] for r in results])
goal_dists = np.array([r["final_goal_dist"] for r in results])
n_success = sum(r["success"] for r in results)
n_grasped = sum(r["ever_grasped"] for r in results)

print("\n==== SUMMARY:", args_cli.checkpoint, "====")
print(f"success: {n_success}/{len(results)}")
print(f"ever grasped cube: {n_grasped}/{len(results)}")
print(f"min eef-cube dist: mean={min_dists.mean():.4f} median={np.median(min_dists):.4f} "
      f"best={min_dists.min():.4f} worst={min_dists.max():.4f}")
print(f"final cube-to-goal dist: mean={goal_dists.mean():.4f} median={np.median(goal_dists):.4f} "
      f"best={goal_dists.min():.4f} worst={goal_dists.max():.4f}")

env.close()
simulation_app.close()
