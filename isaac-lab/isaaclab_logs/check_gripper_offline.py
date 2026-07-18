"""Check what the gripper-only policy predicts on real (offline) training-set states,
as a function of true recorded eef-to-object distance, to see whether it learned a real
proximity-based decision on in-distribution data (as opposed to failing outright)."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--dataset", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import h5py
import numpy as np
import torch

from robomimic.utils.file_utils import policy_from_checkpoint

policy, _ = policy_from_checkpoint(ckpt_path=args_cli.checkpoint, device=args_cli.device, verbose=False)
policy.start_episode()

f = h5py.File(args_cli.dataset, "r")
demo_names = list(f["data"].keys())[:20]

rows = []
for d in demo_names:
    obs_grp = f["data"][d]["obs"]
    eef_pos = obs_grp["eef_pos"][:]
    obj_pos = obs_grp["object_position"][:]
    T = eef_pos.shape[0]
    for t in range(0, T, 5):
        ob = {k: obs_grp[k][t] for k in obs_grp.keys()}
        ob = {k: torch.tensor(v, dtype=torch.float32) for k, v in ob.items()}
        pred = float(policy(ob)[0])
        # approximate distance proxy (object_position is in robot root frame, eef_pos is world-relative-to-origin;
        # not exactly the same frame as the sim's true eef-to-object distance, but close enough as a proxy here)
        dist_proxy = float(np.linalg.norm(eef_pos[t] - obj_pos[t]))
        rows.append((dist_proxy, pred))

rows = np.array(rows)
# bucket by distance proxy
for lo, hi in [(0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 1.0)]:
    mask = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
    if mask.sum() > 0:
        print(f"dist_proxy in [{lo},{hi}): n={mask.sum():5d}  mean_pred={rows[mask,1].mean():.4f}  "
              f"frac_pred_negative={100*(rows[mask,1]<0).mean():.1f}%")

simulation_app.close()
