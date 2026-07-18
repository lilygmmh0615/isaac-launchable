"""Inspect a recorded (or Mimic-annotated) Isaac Lab demo dataset.

Works on both raw recordings (from record_demos.py) and annotated datasets
(from annotate_demos.py) -- it just shows more when annotation data is present.

Usage:
    ./isaaclab.sh -p inspect_demos.py --file /workspace/isaaclab/logs/datasets/my_demos.hdf5
    ./isaaclab.sh -p inspect_demos.py --file /path/to/file.hdf5 --demo demo_3
"""

import argparse

import h5py
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--file", type=str, required=True, help="Path to the .hdf5 dataset file.")
parser.add_argument("--demo", type=str, default=None, help="Inspect one specific demo (e.g. 'demo_3') in detail.")
args = parser.parse_args()


def walk(group: h5py.Group, prefix: str = "") -> None:
    for key in group.keys():
        item = group[key]
        if isinstance(item, h5py.Group):
            print(f"{prefix}{key}/")
            walk(item, prefix + "  ")
        else:
            print(f"{prefix}{key} {item.shape} {item.dtype}")


def demo_sort_key(name: str) -> int:
    return int(name.split("_")[1])


f = h5py.File(args.file, "r")
data = f["data"]

print(f"=== {args.file} ===")
for k, v in data.attrs.items():
    print(f"{k}: {v}")

demos = sorted(data.keys(), key=demo_sort_key)
print(f"\nnum episodes: {len(demos)}")

if args.demo is not None:
    print(f"\n=== structure of {args.demo} ===")
    walk(data[args.demo])
    f.close()
    raise SystemExit

# Per-episode length summary
lengths = [data[name]["actions"].shape[0] for name in demos]
print(f"episode lengths: min={min(lengths)} max={max(lengths)} mean={np.mean(lengths):.0f}")

# If Mimic annotation is present, summarize subtask signal timing per eef/subtask.
sample = data[demos[0]]
has_datagen_info = "obs" in sample and "datagen_info" in sample["obs"] and "subtask_term_signals" in sample["obs"]["datagen_info"]

if has_datagen_info:
    signal_group = sample["obs"]["datagen_info"]["subtask_term_signals"]
    signal_names = list(signal_group.keys())
    print(f"\nannotated subtask signals: {signal_names}")

    for signal_name in signal_names:
        print(f"\n--- signal: {signal_name} ---")
        never_true = []
        for name in demos:
            sig = data[name]["obs"]["datagen_info"]["subtask_term_signals"][signal_name][:]
            n = len(sig)
            if sig.any():
                first_true = int(np.argmax(sig))
                pct = 100 * first_true / n
                print(f"{name:10s}: len={n:4d}  first True at step {first_true:4d} ({pct:5.1f}%)")
            else:
                never_true.append(name)
                print(f"{name:10s}: len={n:4d}  NEVER True")
        if never_true:
            print(f"\n  WARNING: {len(never_true)} episode(s) never triggered this signal: {never_true}")
            print("  These won't get a clean auto-annotated subtask split.")
else:
    print("\nno Mimic subtask annotation found (this looks like a raw, unannotated recording)")
    print(f"\nobs keys in {demos[0]}: {list(sample['obs'].keys())}")

f.close()
