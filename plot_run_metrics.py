"""Render local PNG plots for a verl training run by parsing its console log.

wandb is offline (no dashboard); the per-step ' - key:value - ...' lines in the
training log carry the full metric history, so we parse those directly.
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG = sys.argv[1] if len(sys.argv) > 1 else \
    "/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/training-138302.log"
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else \
    "/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/plots"
RUN = os.path.splitext(os.path.basename(LOG))[0]
os.makedirs(OUTDIR, exist_ok=True)


def num(line, key):
    m = re.search(re.escape(key) + r":([-0-9.eE]+)", line)
    return float(m.group(1)) if m else None


steps, reward, score_max, pg_loss, entropy, grad_norm, kl_loss = [], [], [], [], [], [], []
val_step, val_acc, val_judge = [], [], []

for line in open(LOG, errors="ignore"):
    if "critic/rewards/mean:" not in line:
        continue
    gs = num(line, "training/global_step")
    if gs is None:
        continue
    gs = int(gs)
    steps.append(gs)
    reward.append(num(line, "critic/rewards/mean"))
    score_max.append(num(line, "critic/score/max"))
    pg_loss.append(num(line, "actor/pg_loss"))
    entropy.append(num(line, "actor/entropy"))
    grad_norm.append(num(line, "actor/grad_norm"))
    kl_loss.append(num(line, "actor/kl_loss"))
    m = re.search(r"val-core/[^/]+/acc/mean@1:([-0-9.eE]+)", line)
    va = float(m.group(1)) if m else None
    if va is not None:
        val_step.append(gs)
        val_acc.append(va)
        jm = re.search(r"val-aux/[^/]+/judge_used/mean@1:([-0-9.eE]+)", line)
        ju = float(jm.group(1)) if jm else None
        val_judge.append(ju)

print(f"parsed {len(steps)} train steps, {len(val_step)} val points from {RUN}")
if not steps:
    sys.exit("no metric lines found")


def line_plot(fname, series, title, ylabel, color="C0", pts=None):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    xs = [s for s, y in zip(steps, series) if y is not None]
    ys = [y for y in series if y is not None]
    ax.plot(xs, ys, marker="o", ms=4, color=color, lw=1.6)
    if pts is not None:
        px, py = pts
        ax.plot(px, py, marker="s", ms=7, color="C3", lw=1.8, label="validation")
        ax.legend()
    ax.set_xlabel("global step")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{RUN}\n{title}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUTDIR, fname)
    fig.savefig(p, dpi=120)
    plt.close(fig)
    print("wrote", p)


line_plot("01_reward_mean.png", reward, "critic/rewards/mean (training reward)", "reward", "C0")
line_plot("02_val_acc.png", [None] * len(steps), "held-out validation accuracy", "acc@1",
          pts=(val_step, val_acc))
line_plot("03_pg_loss.png", pg_loss, "actor/pg_loss (policy-gradient loss)", "pg_loss", "C1")
line_plot("04_entropy.png", entropy, "actor/entropy", "entropy", "C2")
line_plot("05_grad_norm.png", grad_norm, "actor/grad_norm", "grad_norm", "C4")
line_plot("06_kl_loss.png", kl_loss, "actor/kl_loss", "kl_loss", "C5")

# combined overview
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
panels = [
    ("critic/rewards/mean", reward, "C0"),
    ("actor/pg_loss", pg_loss, "C1"),
    ("actor/entropy", entropy, "C2"),
    ("actor/grad_norm", grad_norm, "C4"),
    ("actor/kl_loss", kl_loss, "C5"),
]
for ax, (t, s, c) in zip(axes.flat, panels):
    xs = [x for x, y in zip(steps, s) if y is not None]
    ys = [y for y in s if y is not None]
    ax.plot(xs, ys, marker="o", ms=3, color=c, lw=1.4)
    ax.set_title(t)
    ax.set_xlabel("step")
    ax.grid(True, alpha=0.3)
ax = axes.flat[5]
ax.plot(val_step, val_acc, marker="s", ms=6, color="C3", lw=1.6)
ax.set_title("val acc@1")
ax.set_xlabel("step")
ax.grid(True, alpha=0.3)
fig.suptitle(RUN, fontsize=13)
fig.tight_layout()
p = os.path.join(OUTDIR, "00_overview.png")
fig.savefig(p, dpi=110)
plt.close(fig)
print("wrote", p)
