#!/usr/bin/env python3
"""Inspect the HF dataset repo Jerry9999/CrossDomainTransferArtifacts and diff it
against the local multiagent/runs and multiagent/logs folders.

Run from a machine WITH network (login node), not a compute node:
    /usr/bin/python3 code/General-Reasoner/multiagent/hf_inspect_artifacts.py

If the repo is private, export a token first:  export HF_TOKEN=hf_xxxxxxxxxxxx
"""
import os
import sys

from huggingface_hub import HfApi

REPO = "Jerry9999/CrossDomainTransferArtifacts"
MA = os.path.dirname(os.path.abspath(__file__))          # .../multiagent
# folders to diff: local dir -> path prefix in the repo
FOLDERS = {"runs": os.path.join(MA, "runs"),
           "logs": os.path.join(MA, "logs")}


def human(n):
    return f"{n / 1e6:8.2f} MB"


def main():
    api = HfApi()
    try:
        info = api.repo_info(REPO, repo_type="dataset", files_metadata=True)
    except Exception as e:
        print(f"ERROR reading {REPO}: {e}")
        print("If the repo is private, run:  export HF_TOKEN=hf_...  then retry.")
        sys.exit(1)

    remote = {s.rfilename: (s.size or 0) for s in info.siblings}

    print(f"=== REMOTE {REPO} ({len(remote)} files) ===")
    print(f"{'size':>12}  path")
    for path in sorted(remote):
        print(f"{human(remote[path])}  {path}")
    print(f"{human(sum(remote.values()))}  TOTAL\n")

    for prefix, local_dir in FOLDERS.items():
        if not os.path.isdir(local_dir):
            print(f"=== {prefix}/  (local dir missing: {local_dir}) ===\n")
            continue
        local = {f: os.path.getsize(os.path.join(local_dir, f))
                 for f in os.listdir(local_dir)
                 if os.path.isfile(os.path.join(local_dir, f))}
        missing, size_mismatch, ok = [], [], []
        for f, sz in sorted(local.items()):
            rkey = f"{prefix}/{f}"
            if rkey not in remote:
                missing.append((f, sz))
            elif remote[rkey] != sz:
                size_mismatch.append((f, sz, remote[rkey]))
            else:
                ok.append(f)

        print(f"=== {prefix}/  diff (local {len(local)} files vs remote) ===")
        if missing:
            print(f"  MISSING on remote ({len(missing)}, {sum(s for _, s in missing)/1e6:.1f} MB):")
            for f, sz in missing:
                print(f"     {human(sz)}  {prefix}/{f}")
        if size_mismatch:
            print(f"  SIZE MISMATCH ({len(size_mismatch)}) — local vs remote:")
            for f, ls, rs in size_mismatch:
                print(f"     local {ls/1e6:.2f}MB / remote {rs/1e6:.2f}MB  {prefix}/{f}")
        if ok:
            print(f"  already up to date: {len(ok)} files")
        if not (missing or size_mismatch):
            print("  nothing to upload ✓")
        print()


if __name__ == "__main__":
    main()
