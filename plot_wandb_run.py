#!/usr/bin/env python3
"""Plot wandb offline run metrics as PNGs for General-Reasoner GRPO training.

Adapted from meta-autoresearch/code/train/scripts/plot_wandb_run.py.
Reads the .wandb LevelDB binary, extracts history records, and saves
PNGs into <offline-run-dir>/plots/.

Usage:
    python plot_wandb_run.py <offline-run-dir>
    python plot_wandb_run.py wandb/latest-run
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal.datastore import DataStore


def read_history(run_dir: str) -> list[dict]:
    wandb_files = glob.glob(os.path.join(run_dir, "run-*.wandb"))
    if not wandb_files:
        sys.exit(f"No .wandb file found in {run_dir}")
    wandb_file = wandb_files[0]

    ds = DataStore()
    ds.open_for_scan(wandb_file)

    history = []
    while True:
        data = ds.scan_data()
        if data is None:
            break
        if not isinstance(data, bytes):
            continue
        rec = pb.Record()
        try:
            rec.ParseFromString(data)
        except Exception:
            continue
        fields = [f.name for f, _ in rec.ListFields()]
        if "history" not in fields:
            continue
        row = {"_step": rec.history.step.num}
        for item in rec.history.item:
            nk = list(item.nested_key)
            k = nk[0] if nk else item.key
            if not k:
                continue
            try:
                row[k] = json.loads(item.value_json)
            except (json.JSONDecodeError, TypeError):
                row[k] = item.value_json
        history.append(row)
    return history


def extract(history, key):
    steps, vals = [], []
    for h in history:
        if key in h and isinstance(h[key], (int, float)):
            steps.append(h["_step"])
            vals.append(h[key])
    return steps, vals


def save_fig(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {os.path.relpath(path)}")


def plot_dual_axis(history, key1, key2, label1, label2, title, out_dir, name,
                   color1="tab:blue", color2="tab:orange", marker2="o"):
    s1, v1 = extract(history, key1)
    s2, v2 = extract(history, key2)
    if not s1 and not s2:
        return
    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax1.set_xlabel("Step")
    ax1.set_title(title)
    if s1:
        ax1.plot(s1, v1, color=color1, alpha=0.7, label=label1)
        ax1.set_ylabel(label1, color=color1)
        ax1.tick_params(axis="y", labelcolor=color1)
    if s2:
        ax2 = ax1.twinx()
        ax2.plot(s2, v2, color=color2, marker=marker2, markersize=4,
                 linestyle="--", label=label2)
        ax2.set_ylabel(label2, color=color2)
        ax2.tick_params(axis="y", labelcolor=color2)
    lines1, labels1 = ax1.get_legend_handles_labels()
    if s2:
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    else:
        ax1.legend(loc="upper left")
    fig.tight_layout()
    save_fig(fig, out_dir, name)


def plot_multi(history, keys_labels, title, out_dir, name, ylabel=None):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlabel("Step")
    ax.set_title(title)
    has_data = False
    for key, label, kwargs in keys_labels:
        s, v = extract(history, key)
        if s:
            ax.plot(s, v, label=label, **kwargs)
            has_data = True
    if not has_data:
        plt.close(fig)
        return
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_fig(fig, out_dir, name)


def plot_single(history, key, out_dir, ylabel=None):
    s, v = extract(history, key)
    if not s:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(s, v, color="tab:blue", alpha=0.8)
    ax.set_xlabel("Step")
    ax.set_ylabel(ylabel or key.split("/")[-1])
    ax.set_title(key)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    safe_name = key.replace("/", "_")
    save_fig(fig, out_dir, safe_name)


def collect_scalar_keys(history):
    keys = set()
    for h in history:
        for k, v in h.items():
            if not k.startswith("_") and isinstance(v, (int, float)):
                keys.add(k)
    return keys


def plot_all(history, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print(f"Saving plots to {out_dir}/")

    d_train = os.path.join(out_dir, "train")
    d_perf = os.path.join(out_dir, "performance")
    d_timing = os.path.join(out_dir, "timing")
    d_val = os.path.join(out_dir, "validation")

    plotted_keys = set()

    def mark(*keys):
        plotted_keys.update(keys)

    # ======================== Hero chart ========================

    plot_dual_axis(history, "critic/score/mean", "val-core/macroscope-physics/reward/best@1/mean",
                   "Train Score (mean)", "Val Reward (best@1)",
                   "Training Score & Validation Reward", out_dir, "score_and_val_reward")
    mark("critic/score/mean", "val-core/macroscope-physics/reward/best@1/mean")

    # ======================== train/ ========================

    # Score (reward) stats
    plot_multi(history, [
        ("critic/score/mean", "mean", {"color": "tab:blue"}),
        ("critic/score/max", "max", {"color": "tab:green", "alpha": 0.5}),
        ("critic/score/min", "min", {"color": "tab:red", "alpha": 0.5}),
    ], "Training Score (Reward)", d_train, "score", ylabel="Score")
    mark("critic/score/mean", "critic/score/max", "critic/score/min",
         "critic/rewards/mean", "critic/rewards/max", "critic/rewards/min")

    # Loss + grad norm
    plot_dual_axis(history, "actor/pg_loss", "actor/grad_norm",
                   "PG Loss", "Grad Norm",
                   "Policy Gradient Loss & Gradient Norm", d_train, "loss_and_grad_norm",
                   color2="tab:red")
    mark("actor/pg_loss", "actor/grad_norm")

    # Learning rate
    plot_multi(history, [
        ("actor/lr", "LR", {"color": "tab:blue"}),
    ], "Learning Rate", d_train, "learning_rate", ylabel="LR")
    mark("actor/lr")

    # Entropy
    plot_multi(history, [
        ("actor/entropy", "entropy", {"color": "tab:blue"}),
    ], "Policy Entropy", d_train, "entropy", ylabel="Entropy")
    mark("actor/entropy")

    # KL metrics
    plot_multi(history, [
        ("actor/kl_loss", "KL loss", {"color": "tab:blue"}),
        ("actor/ppo_kl", "PPO KL", {"color": "tab:orange"}),
        ("actor/kl_coef", "KL coef", {"color": "tab:green", "linestyle": "--"}),
    ], "KL Divergence Metrics", d_train, "kl_metrics")
    mark("actor/kl_loss", "actor/ppo_kl", "actor/kl_coef")

    # Clip fractions
    plot_multi(history, [
        ("actor/pg_clipfrac", "clip fraction", {"color": "tab:blue"}),
        ("actor/pg_clipfrac_lower", "clip fraction (lower)", {"color": "tab:orange"}),
    ], "Policy Gradient Clip Fractions", d_train, "clip_fractions", ylabel="Fraction")
    mark("actor/pg_clipfrac", "actor/pg_clipfrac_lower")

    # Advantages
    plot_multi(history, [
        ("critic/advantages/mean", "mean", {"color": "tab:blue"}),
        ("critic/advantages/max", "max", {"color": "tab:green", "alpha": 0.5}),
        ("critic/advantages/min", "min", {"color": "tab:red", "alpha": 0.5}),
    ], "Advantages", d_train, "advantages", ylabel="Advantage")
    mark("critic/advantages/mean", "critic/advantages/max", "critic/advantages/min")

    # Returns
    plot_multi(history, [
        ("critic/returns/mean", "mean", {"color": "tab:blue"}),
        ("critic/returns/max", "max", {"color": "tab:green", "alpha": 0.5}),
        ("critic/returns/min", "min", {"color": "tab:red", "alpha": 0.5}),
    ], "Returns", d_train, "returns", ylabel="Return")
    mark("critic/returns/mean", "critic/returns/max", "critic/returns/min")

    # Response length
    plot_multi(history, [
        ("response_length/mean", "mean", {"color": "tab:blue"}),
        ("response_length/max", "max", {"color": "tab:green", "alpha": 0.5}),
        ("response_length/min", "min", {"color": "tab:red", "alpha": 0.5}),
    ], "Response Length", d_train, "response_length", ylabel="Tokens")
    plot_multi(history, [
        ("response_length/clip_ratio", "clip ratio", {"color": "tab:red"}),
    ], "Response Length Clip Ratio (% hitting max)", d_train, "response_clip_ratio",
       ylabel="Ratio")
    mark("response_length/mean", "response_length/max", "response_length/min",
         "response_length/clip_ratio")

    # Prompt length
    plot_multi(history, [
        ("prompt_length/mean", "mean", {"color": "tab:blue"}),
        ("prompt_length/max", "max", {"color": "tab:green", "alpha": 0.5}),
        ("prompt_length/min", "min", {"color": "tab:red", "alpha": 0.5}),
    ], "Prompt Length", d_train, "prompt_length", ylabel="Tokens")
    mark("prompt_length/mean", "prompt_length/max", "prompt_length/min",
         "prompt_length/clip_ratio")

    # Sequence length balance
    plot_multi(history, [
        ("global_seqlen/mean", "mean", {"color": "tab:blue"}),
        ("global_seqlen/balanced_min", "balanced min", {"color": "tab:green", "alpha": 0.6}),
        ("global_seqlen/balanced_max", "balanced max", {"color": "tab:orange", "alpha": 0.6}),
        ("global_seqlen/min", "raw min", {"color": "tab:red", "alpha": 0.4, "linestyle": "--"}),
        ("global_seqlen/max", "raw max", {"color": "tab:purple", "alpha": 0.4, "linestyle": "--"}),
    ], "Global Sequence Length Balance", d_train, "seqlen_balance", ylabel="Tokens")
    plot_multi(history, [
        ("global_seqlen/minmax_diff", "min-max diff", {"color": "tab:red"}),
    ], "Sequence Length Imbalance (max - min)", d_train, "seqlen_imbalance", ylabel="Tokens")
    mark("global_seqlen/mean", "global_seqlen/balanced_min", "global_seqlen/balanced_max",
         "global_seqlen/min", "global_seqlen/max", "global_seqlen/minmax_diff")

    # ======================== validation/ ========================

    plot_multi(history, [
        ("val-core/macroscope-physics/reward/best@1/mean", "best@1 mean", {"color": "tab:blue", "marker": "o", "markersize": 4}),
        ("val-aux/macroscope-physics/reward/mean@1", "mean@1", {"color": "tab:orange", "marker": "s", "markersize": 4}),
        ("val-aux/macroscope-physics/reward/worst@1/mean", "worst@1 mean", {"color": "tab:red", "marker": "^", "markersize": 4}),
    ], "Validation Reward", d_val, "val_reward", ylabel="Reward")
    mark("val-core/macroscope-physics/reward/best@1/mean", "val-core/macroscope-physics/reward/best@1/std",
         "val-aux/macroscope-physics/reward/mean@1", "val-aux/macroscope-physics/reward/std@1",
         "val-aux/macroscope-physics/reward/worst@1/mean", "val-aux/macroscope-physics/reward/worst@1/std")

    # ======================== performance/ ========================

    plot_multi(history, [
        ("perf/throughput", "tokens/sec", {"color": "tab:blue"}),
    ], "Training Throughput", d_perf, "throughput", ylabel="Tokens/sec")
    mark("perf/throughput")

    plot_multi(history, [
        ("perf/time_per_step", "seconds/step", {"color": "tab:blue"}),
    ], "Time per Step", d_perf, "time_per_step", ylabel="Seconds")
    mark("perf/time_per_step", "perf/total_num_tokens")

    plot_multi(history, [
        ("perf/max_memory_allocated_gb", "allocated", {"color": "tab:blue"}),
        ("perf/max_memory_reserved_gb", "reserved", {"color": "tab:orange"}),
        ("perf/cpu_memory_used_gb", "CPU used", {"color": "tab:green", "linestyle": "--"}),
    ], "Memory Usage", d_perf, "memory", ylabel="GB")
    mark("perf/max_memory_allocated_gb", "perf/max_memory_reserved_gb",
         "perf/cpu_memory_used_gb", "perf/mfu/actor")

    # ======================== timing/ ========================

    plot_multi(history, [
        ("timing_s/step", "total step", {"color": "tab:blue", "linewidth": 2}),
        ("timing_s/gen", "generation", {"color": "tab:orange"}),
        ("timing_s/update_actor", "update actor", {"color": "tab:green"}),
        ("timing_s/old_log_prob", "old log prob", {"color": "tab:red"}),
        ("timing_s/ref", "ref log prob", {"color": "tab:purple"}),
        ("timing_s/adv", "advantage", {"color": "tab:brown"}),
    ], "Step Timing Breakdown", d_timing, "breakdown", ylabel="Seconds")
    mark("timing_s/step", "timing_s/gen", "timing_s/update_actor",
         "timing_s/old_log_prob", "timing_s/ref", "timing_s/adv",
         "timing_s/testing", "timing_s/save_checkpoint")

    plot_multi(history, [
        ("timing_per_token_ms/gen", "generation", {"color": "tab:orange"}),
        ("timing_per_token_ms/update_actor", "update actor", {"color": "tab:green"}),
        ("timing_per_token_ms/ref", "ref log prob", {"color": "tab:purple"}),
        ("timing_per_token_ms/adv", "advantage", {"color": "tab:brown"}),
    ], "Per-Token Timing", d_timing, "per_token", ylabel="ms/token")
    mark("timing_per_token_ms/gen", "timing_per_token_ms/update_actor",
         "timing_per_token_ms/ref", "timing_per_token_ms/adv")

    # ======================== catch-all ========================

    all_scalar = collect_scalar_keys(history)
    remaining = sorted(all_scalar - plotted_keys)
    if remaining:
        d_other = os.path.join(out_dir, "other")
        print(f"\n  Plotting {len(remaining)} remaining metrics individually:")
        for key in remaining:
            plot_single(history, key, d_other)


def main():
    parser = argparse.ArgumentParser(description="Plot wandb offline run metrics for General-Reasoner")
    parser.add_argument("run_dir", nargs="?", default=None,
                        help="Path to offline-run-* directory (default: wandb/latest-run)")
    args = parser.parse_args()

    if args.run_dir:
        run_dir = os.path.abspath(args.run_dir)
    else:
        run_dir = os.path.abspath("wandb/latest-run")

    if os.path.islink(run_dir):
        run_dir = os.path.realpath(run_dir)

    if not os.path.isdir(run_dir):
        sys.exit(f"Not a directory: {run_dir}")

    print(f"Reading wandb data from {run_dir}")
    history = read_history(run_dir)
    print(f"Found {len(history)} history records")

    if not history:
        sys.exit("No history data found")

    out_dir = os.path.join(run_dir, "plots")
    plot_all(history, out_dir)
    print(f"\nDone. Plots saved to {out_dir}/")


if __name__ == "__main__":
    main()
