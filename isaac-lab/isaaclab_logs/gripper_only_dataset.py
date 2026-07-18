"""Gripper-only single-step dataset: action dim = 1, so its loss is never diluted by
sharing a vector with the (60-dim) pose chunk. Same per-step examples as the source
dataset, just the action field sliced down to the last (gripper) column.
"""

import argparse

import h5py

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, required=True)
parser.add_argument("--output", type=str, required=True)
args = parser.parse_args()

src = h5py.File(args.input, "r")
dst = h5py.File(args.output, "w")

data_grp = dst.create_group("data")
for k, v in src["data"].attrs.items():
    data_grp.attrs[k] = v

total_samples = 0

for demo_name in src["data"].keys():
    src_demo = src["data"][demo_name]
    actions = src_demo["actions"][:]
    gripper_only = actions[:, 6:7]

    dst_demo = dst.create_group(f"data/{demo_name}")
    for key, val in src_demo.attrs.items():
        dst_demo.attrs[key] = val
    dst_demo.create_dataset("actions", data=gripper_only)

    def copy_all(src_group, dst_group):
        for key in src_group.keys():
            item = src_group[key]
            if isinstance(item, h5py.Group):
                new_group = dst_group.create_group(key)
                copy_all(item, new_group)
            else:
                dst_group.create_dataset(key, data=item[:])

    for top_key in src_demo.keys():
        if top_key == "actions":
            continue
        item = src_demo[top_key]
        if isinstance(item, h5py.Group):
            new_group = dst_demo.create_group(top_key)
            copy_all(item, new_group)
        else:
            dst_demo.create_dataset(top_key, data=item[:])

    total_samples += len(gripper_only)

dst["data"].attrs["total"] = total_samples

print(f"action_dim=1 (gripper only)")
print(f"demos processed: {len(src['data'].keys())}")
print(f"total samples: {total_samples}")
print(f"wrote {args.output}")

src.close()
dst.close()
