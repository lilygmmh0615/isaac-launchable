"""Smoke test: instantiate the visuomotor push env, step a few times, save the wrist
camera's RGB output to a PNG for visual inspection."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch
from PIL import Image

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

env_cfg = parse_env_cfg("Isaac-Push-Cube-Franka-IK-Rel-Visuomotor-v0", device=args_cli.device, num_envs=1)
env = gym.make("Isaac-Push-Cube-Franka-IK-Rel-Visuomotor-v0", cfg=env_cfg).unwrapped

obs_dict, _ = env.reset()
for i in range(5):
    zero_action = torch.zeros((1, env.action_space.shape[1]), device=env.device)
    obs_dict, _, _, _, _ = env.step(zero_action)

for cam_name in ["wrist_cam", "table_cam"]:
    img = obs_dict["policy"][cam_name]
    print(f"{cam_name} obs shape:", img.shape, img.dtype, "min:", img.min().item(), "max:", img.max().item())
    img_np = img[0].cpu().numpy().astype(np.uint8)
    out_path = f"/workspace/isaaclab/logs/{cam_name}_test.png"
    Image.fromarray(img_np).save(out_path)
    print("saved to", out_path)

print("remaining policy obs keys:", list(obs_dict["policy"].keys()))

env.close()
simulation_app.close()
