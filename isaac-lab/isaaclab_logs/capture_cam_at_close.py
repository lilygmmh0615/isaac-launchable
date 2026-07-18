"""Run the combined vision policy and save wrist_cam/table_cam frames specifically at
the moments the arm is within grasp range of the cube, so we can see exactly what each
camera shows during the critical grasp-decision window."""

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

import numpy as np
import torch
from PIL import Image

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


saved_count = 0
for trial in range(args_cli.num_trials):
    pose_policy.start_episode()
    gripper_policy.start_episode()
    obs_dict, _ = env.reset()

    step = 0
    done = False
    already_saved_this_trial = False
    while step < args_cli.horizon and not done:
        raw_obs = copy.deepcopy(obs_dict["policy"])
        obs = prepare_obs(obs_dict["policy"])
        pose_flat = pose_policy(obs)
        pose_chunk = pose_flat.reshape(K, 6)

        for i in range(K):
            if step >= args_cli.horizon:
                break
            obs_now_raw = copy.deepcopy(obs_dict["policy"])
            obs_now = prepare_obs(obs_dict["policy"])
            gripper_val = float(gripper_policy(obs_now)[0])

            object_pos = env.scene["object"].data.root_pos_w
            ee_pos = env.scene["ee_frame"].data.target_pos_w[:, 0, :]
            dist = torch.linalg.vector_norm(object_pos - ee_pos, dim=1).item()

            if dist < 0.05 and not already_saved_this_trial:
                for cam_name in ["wrist_cam", "table_cam"]:
                    img_np = obs_now_raw[cam_name][0].cpu().numpy().astype(np.uint8)
                    out_path = f"/workspace/isaaclab/logs/close_{cam_name}_trial{trial}.png"
                    Image.fromarray(img_np).save(out_path)
                print(f"trial {trial} step {step}: dist={dist:.4f} -- saved frames")
                already_saved_this_trial = True
                saved_count += 1

            action_np = pose_chunk[i].tolist() + [gripper_val]
            action_t = torch.tensor(action_np, dtype=torch.float32, device=env.device).view(1, 7)
            obs_dict, _, terminated, truncated, _ = env.step(action_t)
            step += 1
            if bool(terminated[0]) or bool(truncated[0]):
                done = True
                break

        if already_saved_this_trial:
            break

print(f"saved close-range frames for {saved_count}/{args_cli.num_trials} trials")

env.close()
simulation_app.close()
