"""Trace the combined vision policy's gripper behavior at close range."""

import argparse
import copy

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--pose_checkpoint", type=str, required=True)
parser.add_argument("--gripper_checkpoint", type=str, required=True)
parser.add_argument("--chunk_size", type=int, required=True)
parser.add_argument("--num_trials", type=int, default=5)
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

env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
pose_policy, _ = policy_from_checkpoint(ckpt_path=args_cli.pose_checkpoint, device=args_cli.device, verbose=False)
gripper_policy, _ = policy_from_checkpoint(ckpt_path=args_cli.gripper_checkpoint, device=args_cli.device, verbose=False)

K = args_cli.chunk_size
image_obs_list = getattr(env.cfg, "image_obs_list", [])
gripper_joint_ids, _ = env.scene["robot"].find_joints(env.cfg.gripper_joint_names)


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


for trial in range(args_cli.num_trials):
    pose_policy.start_episode()
    gripper_policy.start_episode()
    obs_dict, _ = env.reset()

    step = 0
    done = False
    min_dist_seen = float("inf")
    printed_any_close = False
    while step < args_cli.horizon and not done:
        obs = prepare_obs(obs_dict["policy"])
        pose_flat = pose_policy(obs)
        pose_chunk = pose_flat.reshape(K, 6)

        for i in range(K):
            if step >= args_cli.horizon:
                break
            obs_now = prepare_obs(obs_dict["policy"])
            gripper_val = float(gripper_policy(obs_now)[0])

            action_np = pose_chunk[i].tolist() + [gripper_val]
            action_t = torch.tensor(action_np, dtype=torch.float32, device=env.device).view(1, 7)

            object_pos = env.scene["object"].data.root_pos_w
            ee_pos = env.scene["ee_frame"].data.target_pos_w[:, 0, :]
            dist = torch.linalg.vector_norm(object_pos - ee_pos, dim=1).item()
            finger_pos = env.scene["robot"].data.joint_pos[0, gripper_joint_ids[0]].item()
            min_dist_seen = min(min_dist_seen, dist)

            if dist < 0.06:
                if not printed_any_close:
                    print(f"=== trial {trial} (entering <0.06 zone) ===")
                    printed_any_close = True
                print(f"  step={step:4d} dist={dist:.4f} finger_pos={finger_pos:.4f} gripper_val={gripper_val:.4f}")

            obs_dict, _, terminated, truncated, _ = env.step(action_t)
            step += 1
            if bool(terminated[0]) or bool(truncated[0]):
                done = True
                break
    if not printed_any_close:
        print(f"trial {trial}: never got under 0.06 (min={min_dist_seen:.4f})")

env.close()
simulation_app.close()
