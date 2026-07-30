"""Merge multiple verl training-log segments (crash/resume resubmits) into one
clean per-run log for plotting.

Each resubmit writes its own logs/training-<jobid>.log. After a crash, the new
job resumes from the last checkpoint and RECOMPUTES the steps that ran after that
checkpoint in the dead job. So a given global_step can appear in several segments;
only the one from the segment that actually carried the run forward is real.

Strategy: walk segments in chronological (resubmit) order, keep only lines that
carry per-step metrics ('critic/rewards/mean:'), key them by training/global_step,
and let later segments overwrite earlier ones. The last writer for any step is
always the run that continued past it (orphaned steps live only in crashed
segments), so this yields the correct continuous 1..69 trajectory.
"""
import re
import sys

# segments in chronological resubmit order (oldest first)
SEGMENTS = sys.argv[1].split(",")
OUT = sys.argv[2]

by_step = {}
order_seen = []
for seg in SEGMENTS:
    for line in open(seg, errors="ignore"):
        if "critic/rewards/mean:" not in line:
            continue
        m = re.search(r"training/global_step:([0-9]+)", line)
        if not m:
            continue
        gs = int(m.group(1))
        by_step[gs] = line if line.endswith("\n") else line + "\n"

with open(OUT, "w") as f:
    for gs in sorted(by_step):
        f.write(by_step[gs])

print(f"wrote {OUT}: {len(by_step)} unique steps, range {min(by_step)}..{max(by_step)}")
