"""Summarize and plot a robomimic training run's loss curve from its log.txt.

Usage:
    ./isaaclab.sh -p logs/plot_training_log.py --log /workspace/isaaclab/logs/robomimic/<task>/<run_name>/<timestamp>/logs/log.txt

Saves a PNG next to the log file (or wherever --out points) and prints a text summary.
No tensorboard server / port-forwarding needed -- just open the PNG in your editor.
"""

import argparse
import os
import re

import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--log", type=str, required=True, help="Path to a robomimic run's logs/log.txt")
parser.add_argument("--out", type=str, default=None, help="Where to save the plot PNG (default: next to the log)")
args = parser.parse_args()

text = open(args.log).read()

# Each "Train Epoch N" / "Validation Epoch N" header is followed by a JSON-ish block containing "Loss": <value>.
pattern = re.compile(r"(Train|Validation) Epoch (\d+)\n\{(.*?)\n\}", re.DOTALL)
train_epochs, train_losses = [], []
valid_epochs, valid_losses = [], []

for kind, epoch_str, block in pattern.findall(text):
    loss_match = re.search(r'"Loss":\s*([-\d.eE]+)', block)
    if loss_match is None:
        continue
    epoch = int(epoch_str)
    loss = float(loss_match.group(1))
    if kind == "Train":
        train_epochs.append(epoch)
        train_losses.append(loss)
    else:
        valid_epochs.append(epoch)
        valid_losses.append(loss)

if not train_epochs:
    raise SystemExit(f"No 'Train Epoch N' loss entries found in {args.log}")

print(f"=== {args.log} ===")
print(f"epochs logged: {len(train_epochs)} (train), {len(valid_epochs)} (valid)")
print(f"train loss:  first={train_losses[0]:.6g}  last={train_losses[-1]:.6g}  min={min(train_losses):.6g}")
if valid_losses:
    print(f"valid loss:  first={valid_losses[0]:.6g}  last={valid_losses[-1]:.6g}  min={min(valid_losses):.6g}")
    gap = valid_losses[-1] - train_losses[-1]
    print(f"final train/valid gap: {gap:.6g}  (large gap relative to train loss magnitude suggests overfitting)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
title = os.path.basename(os.path.dirname(os.path.dirname(args.log)))

for ax in (ax1, ax2):
    ax.plot(train_epochs, train_losses, label="train", marker=".", markersize=3)
    if valid_losses:
        ax.plot(valid_epochs, valid_losses, label="validation", marker=".", markersize=3)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()
    ax.grid(alpha=0.3)

ax1.set_title(f"{title} (linear scale)")
# symlog handles the mix of negative and huge-magnitude values GMM/NLL losses can produce --
# plain log scale can't plot negative numbers at all.
ax2.set_yscale("symlog")
ax2.set_title(f"{title} (symlog scale)")
fig.tight_layout()

out_path = args.out or os.path.join(os.path.dirname(args.log), "loss_curve.png")
fig.savefig(out_path, dpi=120)
print(f"\nsaved plot to: {out_path}")
