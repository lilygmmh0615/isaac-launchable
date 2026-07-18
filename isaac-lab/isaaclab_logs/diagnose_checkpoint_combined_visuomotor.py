"""Instrumented headless rollout diagnostic combining two separately-trained vision
policies: a chunked pose-only model (queried once every chunk_size steps, plans K future
6-dim pose deltas from proprioception+cameras) and a dedicated single-step gripper-only
model (queried every step, also from proprioception+cameras -- no privileged distance
feature). Correctly converts image observations for both policies.
"""

import argparse
import copy

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--pose_checkpoint", type=str, required=True)
parser.add_argument("--gripper_checkpoint", type=str, required=True)
parser.add_argument("--chunk_size", type=int, required=True)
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


results = []
for trial in range(args_cli.num_trials):
    pose_policy.start_episode()
    gripper_policy.start_episode()
    obs_dict, _ = env.reset()

    min_dist = float("inf")
    ever_grasped = False
    success = False
    steps_run = 0
    done = False

    while steps_run < args_cli.horizon and not done:
        obs = prepare_obs(obs_dict["policy"])
        pose_flat = pose_policy(obs)  # shape (K*6,)
        pose_chunk = pose_flat.reshape(K, 6)

        for i in range(K):
            if steps_run >= args_cli.horizon:
                break
            # re-query the gripper model every single step using the current obs
            obs_now = prepare_obs(obs_dict["policy"])
            gripper_val = float(gripper_policy(obs_now)[0])

            action_np = pose_chunk[i].tolist() + [gripper_val]
            action_t = torch.tensor(action_np, dtype=torch.float32, device=env.device).view(1, 7)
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
                done = True
                break
            if bool(truncated[0]):
                done = True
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

print("\n==== SUMMARY: combined vision pose-chunk + gripper-only policies ====")
print(f"success: {n_success}/{len(results)}")
print(f"ever grasped cube: {n_grasped}/{len(results)}")
print(f"min eef-cube dist: mean={min_dists.mean():.4f} median={np.median(min_dists):.4f} "
      f"best={min_dists.min():.4f} worst={min_dists.max():.4f}")
print(f"final cube-to-goal dist: mean={goal_dists.mean():.4f} median={np.median(goal_dists):.4f} "
      f"best={goal_dists.min():.4f} worst={goal_dists.max():.4f}")

env.close()
simulation_app.close()
