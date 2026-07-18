from isaaclab.app import AppLauncher
import argparse

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

cfg = parse_env_cfg("Isaac-Push-Cube-Franka-IK-Rel-v0", device=args_cli.device, num_envs=1)
env = gym.make("Isaac-Push-Cube-Franka-IK-Rel-v0", cfg=cfg).unwrapped
obs, _ = env.reset()
jp = env.scene["robot"].data.joint_pos[0]
print("CURRENT LIVE joint6 value:", jp[5].item())
print("full joint_pos:", jp.tolist())
env.close()
simulation_app.close()
