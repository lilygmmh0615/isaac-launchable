"""Trim leading dead-time frames (gripper stuck closed from the previous episode's teleop
toggle state, zero arm motion) from each demo in an annotated Mimic source HDF5 file.

Root cause: Se3Keyboard's gripper toggle isn't reset on episode boundary in record_demos.py's
handle_reset(), so every demo after the first in a session starts recording whatever gripper
state the previous demo ended in (closed), for however many frames pass before the human
notices and re-toggles it. During that window the arm doesn't move at all (delta action ~ 0),
confirming it's pure dead time, not a real (if unusual) part of the demonstration -- safe to
drop entirely rather than relabel in place.
"""

import argparse

import h5py
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, required=True)
parser.add_argument("--output", type=str, required=True)
parser.add_argument("--motion_eps", type=float, default=1e-5)
args = parser.parse_args()

src = h5py.File(args.input, "r")
dst = h5py.File(args.output, "w")

data_grp = dst.create_group("data")
for k, v in src["data"].attrs.items():
    data_grp.attrs[k] = v

total_samples = 0
n_trimmed = 0
trim_counts = []

for demo_name in src["data"].keys():
    src_demo = src["data"][demo_name]
    actions = src_demo["actions"][:]
    gripper = actions[:, -1]
    arm_motion = np.linalg.norm(actions[:, :3], axis=1)

    k = 0
    while k < len(actions) and gripper[k] < 0 and arm_motion[k] < args.motion_eps:
        k += 1

    if k >= len(actions) - 5:
        # Degenerate: whole demo is idle. Don't trim blindly, keep as-is and flag.
        print(f"WARNING: {demo_name} looks entirely idle (k={k} of {len(actions)}), leaving untouched")
        k = 0

    trim_counts.append(k)
    if k > 0:
        n_trimmed += 1

    dst_demo = dst.create_group(f"data/{demo_name}")
    for key, val in src_demo.attrs.items():
        dst_demo.attrs[key] = val

    def copy_trimmed(src_group, dst_group, k):
        for key in src_group.keys():
            item = src_group[key]
            if isinstance(item, h5py.Group):
                new_group = dst_group.create_group(key)
                copy_trimmed(item, new_group, k)
            else:
                dst_group.create_dataset(key, data=item[k:])

    for top_key in src_demo.keys():
        if top_key == "initial_state":
            continue
        item = src_demo[top_key]
        if isinstance(item, h5py.Group):
            new_group = dst_demo.create_group(top_key)
            copy_trimmed(item, new_group, k)
        else:
            dst_demo.create_dataset(top_key, data=item[k:])

    # Rebuild initial_state from states at index k (new frame 0), same nested layout.
    def build_initial_state(states_group, init_group, k):
        for key in states_group.keys():
            item = states_group[key]
            if isinstance(item, h5py.Group):
                new_group = init_group.create_group(key)
                build_initial_state(item, new_group, k)
            else:
                new_group_data = item[k : k + 1]
                init_group.create_dataset(key, data=new_group_data)

    init_group = dst_demo.create_group("initial_state")
    build_initial_state(src_demo["states"], init_group, k)

    new_len = len(actions) - k
    dst_demo.attrs["num_samples"] = new_len
    total_samples += new_len

dst["data"].attrs["total"] = total_samples

print(f"\ndemos trimmed: {n_trimmed} / {len(trim_counts)}")
print(f"trim amounts: min={min(trim_counts)} max={max(trim_counts)} mean={np.mean(trim_counts):.1f}")
print(f"total samples: {total_samples} (was {src['data'].attrs.get('total', '?')})")

src.close()
dst.close()
print(f"\nwrote {args.output}")
