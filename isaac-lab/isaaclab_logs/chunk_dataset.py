"""Reshape a generated Mimic dataset for naive action-chunking BC.

For each demo, replace the per-step 7-dim action with a (K*7)-dim action that is the
concatenation of the next K raw actions starting at that timestep. The observation at
timestep t is kept as-is (that's genuinely the state the policy would see before
committing to the chunk); the demo is truncated by K-1 steps at the end since there
aren't K future actions available there.

No robomimic/algo changes needed downstream: the actor network's output dimension is
inferred straight from the dataset's action shape, so training the existing "bc"
deterministic-MLP config against this reshaped dataset automatically produces a
chunk-predicting policy.
"""

import argparse

import h5py
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, required=True)
parser.add_argument("--output", type=str, required=True)
parser.add_argument("--chunk_size", type=int, required=True)
args = parser.parse_args()

K = args.chunk_size
src = h5py.File(args.input, "r")
dst = h5py.File(args.output, "w")

data_grp = dst.create_group("data")
for k, v in src["data"].attrs.items():
    data_grp.attrs[k] = v

total_samples = 0
n_skipped = 0

for demo_name in src["data"].keys():
    src_demo = src["data"][demo_name]
    actions = src_demo["actions"][:]
    T = len(actions)
    T_new = T - K + 1

    if T_new <= 0:
        n_skipped += 1
        continue

    # sliding-window concat: chunked_actions[t] = actions[t:t+K].flatten()
    chunked_actions = np.stack([actions[t : t + K].reshape(-1) for t in range(T_new)], axis=0).astype(np.float32)

    dst_demo = dst.create_group(f"data/{demo_name}")
    for key, val in src_demo.attrs.items():
        dst_demo.attrs[key] = val
    dst_demo.attrs["num_samples"] = T_new
    dst_demo.create_dataset("actions", data=chunked_actions)

    def copy_truncated(src_group, dst_group, length):
        for key in src_group.keys():
            item = src_group[key]
            if isinstance(item, h5py.Group):
                new_group = dst_group.create_group(key)
                copy_truncated(item, new_group, length)
            else:
                dst_group.create_dataset(key, data=item[:length])

    for top_key in src_demo.keys():
        if top_key in ("actions", "initial_state"):
            continue
        item = src_demo[top_key]
        if isinstance(item, h5py.Group):
            new_group = dst_demo.create_group(top_key)
            copy_truncated(item, new_group, T_new)
        else:
            dst_demo.create_dataset(top_key, data=item[:T_new])

    # initial_state is a single-frame snapshot, unaffected by truncation -- copy as-is.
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

    total_samples += T_new

dst["data"].attrs["total"] = total_samples

print(f"chunk_size={K}")
print(f"demos processed: {len(src['data'].keys()) - n_skipped} (skipped {n_skipped} too-short demos)")
print(f"total samples: {total_samples}")
print(f"wrote {args.output}")

src.close()
dst.close()
