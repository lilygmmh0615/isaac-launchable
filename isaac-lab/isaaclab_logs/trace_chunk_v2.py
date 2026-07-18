"""Per-step trace for a v2 chunked-action checkpoint: distance and gripper state."""

import argparse
import copy

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--chunk_size", type=int, required=True)
parser.add_argument("--num_trials", type=int, default=3)
parser.add_argument("--horizon", type=int, default=400)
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
policy, _ = policy_from_checkpoint(ckpt_path=args_cli.checkpoint, device=args_cli.device, verbose=False)

K = args_cli.chunk_size
gripper_joint_ids, _ = env.scene["robot"].find_joints(env.cfg.gripper_joint_names)

for trial in range(args_cli.num_trials):
    policy.start_episode()
    obs_dict, _ = env.reset()
    print(f"\n=== trial {trial} ===")
    print(f"{'step':>5} {'dist':>8} {'finger_pos':>10} {'gripper_val':>12}")

    step = 0
    done = False
    while step < args_cli.horizon and not done:
        obs = copy.deepcopy(obs_dict["policy"])
        for ob in obs:
            obs[ob] = torch.squeeze(obs[ob], dim=0)
        flat_action = policy(obs)
        pose_chunk = flat_action[: K * 6].reshape(K, 6)
        gripper_val = flat_action[K * 6]

        for i in range(K):
            if step >= args_cli.horizon:
                break
            action_np = pose_chunk[i].tolist() + [gripper_val]
            action_t = torch.tensor(action_np, dtype=torch.float32, device=env.device).view(1, 7)

            object_pos = env.scene["object"].data.root_pos_w
            ee_pos = env.scene["ee_frame"].data.target_pos_w[:, 0, :]
            dist = torch.linalg.vector_norm(object_pos - ee_pos, dim=1).item()
            finger_pos = env.scene["robot"].data.joint_pos[0, gripper_joint_ids[0]].item()

            if step % 20 == 0 or dist < 0.15:
                print(f"{step:5d} {dist:8.4f} {finger_pos:10.4f} {gripper_val:12.4f}")

            obs_dict, _, terminated, truncated, _ = env.step(action_t)
            step += 1
            if bool(terminated[0]) or bool(truncated[0]):
                done = True
                break

env.close()
simulation_app.close()
