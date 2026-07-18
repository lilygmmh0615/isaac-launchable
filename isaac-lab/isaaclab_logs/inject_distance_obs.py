"""Add an explicit eef_object_distance obs field to each demo in-place, computed from
the already-stored eef_pos/object_position arrays. Modifies the file in place so
existing train/val split masks stay valid.
"""

import argparse

import h5py
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True)
args = parser.parse_args()

f = h5py.File(args.dataset, "r+")

n_done = 0
for demo_name in f["data"].keys():
    obs = f["data"][demo_name]["obs"]
    if "eef_object_distance" in obs:
        continue
    eef = obs["eef_pos"][:]
    obj = obs["object_position"][:]
    dist = np.linalg.norm(eef - obj, axis=1, keepdims=True).astype(np.float32)
    obs.create_dataset("eef_object_distance", data=dist)
    n_done += 1

print(f"added eef_object_distance to {n_done} demos")
f.close()
