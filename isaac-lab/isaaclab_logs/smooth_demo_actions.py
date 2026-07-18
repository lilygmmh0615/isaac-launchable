"""Smooth the arm (position+rotation delta) action channels of each demo, leaving the
gripper channel (last dim) untouched since it's meant to stay binary/bang-bang.

Keyboard teleop produces a step-function signal: either a key is held (constant max
delta) or not (zero). BC trained with L2 loss on that bimodal target tends to predict
the average of the two modes -- a small, mushy, constant crawl -- rather than committing
to either. Smoothing the recorded action with a centered moving average turns it into a
continuous target the network can actually fit, without a discrete jump to regress toward
the middle of.

Only the raw "actions" and "initial_state" fields are written (the same schema
record_demos.py itself produces) -- annotate_demos.py re-simulates from these by
resetting to initial_state and stepping through the (now smoothed) actions, so all
derived fields (obs, states, datagen_info, subtask signals) come out self-consistent
with the actual smoothed trajectory rather than being patched in place.
"""

import argparse

import h5py
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, required=True)
parser.add_argument("--output", type=str, required=True)
parser.add_argument("--window", type=int, default=5, help="centered moving-average window, must be odd")
args = parser.parse_args()

assert args.window % 2 == 1, "window must be odd for a centered filter"
half = args.window // 2

src = h5py.File(args.input, "r")
dst = h5py.File(args.output, "w")

data_grp = dst.create_group("data")
for k, v in src["data"].attrs.items():
    data_grp.attrs[k] = v

for demo_name in src["data"].keys():
    src_demo = src["data"][demo_name]
    actions = src_demo["actions"][:]

    arm = actions[:, :6]
    gripper = actions[:, 6:7]

    # Centered moving average with edge-padding so the first/last half-window
    # don't get artificially shrunk toward zero.
    padded = np.pad(arm, ((half, half), (0, 0)), mode="edge")
    kernel = np.ones(args.window) / args.window
    smoothed_arm = np.stack(
        [np.convolve(padded[:, d], kernel, mode="valid") for d in range(arm.shape[1])], axis=1
    )

    smoothed_actions = np.concatenate([smoothed_arm, gripper], axis=1).astype(np.float32)

    dst_demo = dst.create_group(f"data/{demo_name}")
    for key, val in src_demo.attrs.items():
        dst_demo.attrs[key] = val
    dst_demo.create_dataset("actions", data=smoothed_actions)

    init_group = dst_demo.create_group("initial_state")

    def copy_group(src_group, dst_group):
        for key in src_group.keys():
            item = src_group[key]
            if isinstance(item, h5py.Group):
                new_group = dst_group.create_group(key)
                copy_group(item, new_group)
            else:
                dst_group.create_dataset(key, data=item[:])

    copy_group(src_demo["initial_state"], init_group)

print(f"smoothed {len(src['data'].keys())} demos (window={args.window}), wrote {args.output}")

src.close()
dst.close()
