#!/usr/bin/env python3
"""Compact trend monitor for the 1-epoch physics + chemistry GRPO runs.

Parses the verl tee logs for train reward (critic/rewards/mean) and val
accuracy (val-core/<data_source>/acc/mean@1) per global step, plus the live
SLURM state. Prints a short trend block for each job. Safe to run repeatedly
(e.g. from cron) — it only reads logs.
"""
import re, subprocess, os, glob

LOGDIR = "/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/1epoch"
JOBS = [
    ("physics", 155301, f"{LOGDIR}/training-155301.log"),
    ("chemistry", 155440, f"{LOGDIR}/training-chem-155440.log"),
]

STEP_RE   = re.compile(r"step:(\d+) -")
REWARD_RE = re.compile(r"critic/rewards/mean:([0-9.eE+-]+)")
VALACC_RE = re.compile(r"val-core/[^/]+/acc/mean@1:([0-9.eE+-]+)")
VALREW_RE = re.compile(r"val-aux/[^/]+/reward/mean@1:([0-9.eE+-]+)")

def slurm_state(jobid):
    try:
        out = subprocess.run(["sacct", "-j", str(jobid), "-X", "-n",
                              "--format=State,Elapsed,ExitCode"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return out.splitlines()[0].strip() if out else "UNKNOWN"
    except Exception as e:
        return f"sacct-err:{e}"

def parse(path):
    train, val = [], []   # (step, value)
    if not os.path.exists(path):
        return train, val, 0
    with open(path, errors="ignore") as f:
        for line in f:
            sm = STEP_RE.search(line)
            if not sm:
                continue
            step = int(sm.group(1))
            rm = REWARD_RE.search(line)
            if rm:
                train.append((step, float(rm.group(1))))
            vm = VALACC_RE.search(line)
            if vm:
                val.append((step, float(vm.group(1))))
    last_step = train[-1][0] if train else 0
    return train, val, last_step

def fmt_pts(pts, n=6):
    if not pts:
        return "  (none yet)"
    show = pts[-n:]
    return "  " + "  ".join(f"s{s}:{v:.3f}" for s, v in show)

def trend(pts):
    if len(pts) < 2:
        return ""
    d = pts[-1][1] - pts[0][1]
    return f"  [Δ {d:+.3f} over s{pts[0][0]}→s{pts[-1][0]}]"

TOTAL_STEPS = 26   # ceil(19800/768) for 1 epoch
def main():
    for name, jobid, log in JOBS:
        st = slurm_state(jobid)
        train, val, last = parse(log)
        print(f"===== {name.upper()} (job {jobid}) — {st} =====")
        print(f"  progress: step {last}/{TOTAL_STEPS}")
        print(f"  train reward:{fmt_pts(train)}{trend(train)}")
        print(f"  val acc:    {fmt_pts(val)}{trend(val)}")
        if val:
            best = max(val, key=lambda x: x[1])
            print(f"  best val acc: {best[1]:.3f} @ step {best[0]}")
        print()

if __name__ == "__main__":
    main()
