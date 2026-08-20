#!/usr/bin/env python3
"""Build the bucketed debate eval set from MMLU-Pro / SuperGPQA / GPQA-Diamond.

Emits the schema two_agent_debate.py expects, one JSON object per line:

    {"id","question","choices","answer","bucket","source","field"}

`choices` is kept as a LIST (unlike eval_bench.py, which folds options into the
question text) so the debate script's _question_block renders the options itself.

Buckets (runbook docs/runbooks/two_agent_debate.md §3):
    P  physics only        C  chemistry only
    X  cross-domain physical-chemistry / thermo / spectroscopy / kinetics
    N  neither (held-out off-domain regression check)

Outputs (under --out-dir, default code/General-Reasoner/multiagent/eval):
    all_buckets.jsonl                 the full test set
    all_buckets.<source>.jsonl        per-source shards (for resumable sharded runs)
    valid.jsonl                       stratified hold-out for logprob calibration (§4)

The valid items are removed from all_buckets.* so calibration never touches test.
Data is read from the offline HF-hub cache used by evaluation/eval_bench.py.
"""
import argparse
import glob
import json
import os
import random
import re

import datasets
import pandas

LETTERS = list("ABCDEFGHIJ")

# cross-domain (bucket X) detector, applied to SuperGPQA subfield / GPQA subdomain
X_RE = re.compile(r"physical chem|thermodynam|spectrosc|kinetic|quantum chem|electrochem",
                  re.I)

EVAL_DATA = os.environ.get(
    "EVAL_DATA", "/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/eval_data")


def _snapshot_dir(repo):
    """Newest local HF-hub cache snapshot for a dataset repo (offline)."""
    hub = os.path.join(EVAL_DATA, "hf_cache", "hub")
    base = os.path.join(hub, "datasets--" + repo.replace("/", "--"), "snapshots")
    snaps = sorted(glob.glob(os.path.join(base, "*")))
    if not snaps:
        raise FileNotFoundError(f"no cached snapshot for {repo} under {base}")
    return snaps[-1]


def bucket_pc(field):
    """P/C from a physics/chemistry field-or-category string, else None."""
    f = (field or "").lower()
    if "physic" in f:
        return "P"
    if "chemistr" in f:
        return "C"
    return None


def build_mmlupro():
    snap = _snapshot_dir("TIGER-Lab/MMLU-Pro")
    files = glob.glob(os.path.join(snap, "**", "test*.parquet"), recursive=True)
    ds = datasets.load_dataset("parquet", data_files=files, split="train")
    out = []
    for i, e in enumerate(ds):
        cat = e["category"]
        b = bucket_pc(cat) or "N"          # MMLU-Pro has no cross-domain subfield -> P/C/N
        out.append(dict(id=f"mmlupro_{i}", question=e["question"],
                        choices=list(e["options"]), answer=str(e["answer"]).strip().upper()[:1],
                        bucket=b, source="mmlupro", field=cat))
    return out


def build_supergpqa():
    snap = _snapshot_dir("m-a-p/SuperGPQA")
    files = glob.glob(os.path.join(snap, "**", "*.jsonl"), recursive=True)
    ds = datasets.load_dataset("json", data_files=files, split="train")
    out = []
    for i, e in enumerate(ds):
        field, subfield = e.get("field"), e.get("subfield")
        b = bucket_pc(field)
        if b is None:
            b = "X" if X_RE.search(subfield or "") else "N"
        out.append(dict(id=f"supergpqa_{i}", question=e["question"],
                        choices=list(e["options"]),
                        answer=str(e["answer_letter"]).strip().upper()[:1],
                        bucket=b, source="supergpqa", field=field, subfield=subfield))
    return out


def build_gpqa():
    df = pandas.read_csv(os.path.join(EVAL_DATA, "gpqa_diamond.csv"))
    rng = random.Random(0)                 # same seed/order as eval_bench.build_gpqa
    out = []
    for i, row in df.iterrows():
        choices = [row["Correct Answer"], row["Incorrect Answer 1"],
                   row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
        perm = rng.sample(range(4), 4)
        choices = [choices[j] for j in perm]
        gold = LETTERS[choices.index(row["Correct Answer"])]
        dom, sub = row.get("High-level domain"), row.get("Subdomain")
        b = bucket_pc(dom)
        if b is None:
            b = "X" if X_RE.search(str(sub) or "") else "N"
        out.append(dict(id=f"gpqa_{i}", question=row["Question"], choices=choices,
                        answer=gold, bucket=b, source="gpqa", field=dom, subfield=sub))
    return out


BUILDERS = {"mmlupro": build_mmlupro, "supergpqa": build_supergpqa, "gpqa": build_gpqa}


def validate(items):
    bad = []
    for it in items:
        n = len(it["choices"])
        if n == 0 or n > len(LETTERS):
            bad.append((it["id"], f"nchoices={n}"))
        elif it["answer"] not in LETTERS[:n]:
            bad.append((it["id"], f"answer={it['answer']!r} out of range 0..{n}"))
    return bad


def table(items, title):
    by = {}
    for it in items:
        by.setdefault((it["source"], it["bucket"]), 0)
        by[(it["source"], it["bucket"])] += 1
    print(f"\n=== {title} (n={len(items)}) ===")
    print(f"{'source':<12}{'P':>7}{'C':>7}{'X':>7}{'N':>7}{'total':>8}")
    for src in sorted({s for s, _ in by}):
        row = [by.get((src, b), 0) for b in "PCXN"]
        print(f"{src:<12}" + "".join(f"{v:>7}" for v in row) + f"{sum(row):>8}")
    for b in "PCXN":
        print(f"  bucket {b}: {sum(v for (s, bb), v in by.items() if bb == b)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "eval"))
    ap.add_argument("--valid-size", type=int, default=200, help="stratified calibration hold-out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print tables + a few X samples, write nothing")
    a = ap.parse_args()

    all_items = []
    for name, fn in BUILDERS.items():
        items = fn()
        print(f"{name}: {len(items)} items")
        all_items.extend(items)

    bad = validate(all_items)
    if bad:
        print(f"\n[FATAL] {len(bad)} malformed items, e.g. {bad[:5]}")
        raise SystemExit(1)
    table(all_items, "FULL")

    # a few X-bucket samples to eyeball the physchem regex
    xs = [it for it in all_items if it["bucket"] == "X"]
    print(f"\n--- {len(xs)} X-bucket items; 8 samples ---")
    for it in random.Random(1).sample(xs, min(8, len(xs))):
        print(f"  [{it['source']}] field={it.get('field')} subfield={it.get('subfield')} :: "
              f"{it['question'][:90]!r}")

    # stratified hold-out across buckets for calibration. Cap each bucket at 20% so a small
    # bucket (X) is never fully drained out of the test set — calibration only needs a
    # representative logprob sample per model, not perfect bucket balance.
    rng = random.Random(a.seed)
    by_bucket = {}
    for it in all_items:
        by_bucket.setdefault(it["bucket"], []).append(it)
    per = max(1, a.valid_size // len(by_bucket))
    valid_ids = set()
    for b, lst in by_bucket.items():
        rng.shuffle(lst)
        take = min(per, max(1, len(lst) // 5))
        for it in lst[:take]:
            valid_ids.add(it["id"])
    valid = [it for it in all_items if it["id"] in valid_ids]
    test = [it for it in all_items if it["id"] not in valid_ids]
    table(valid, "VALID (calibration hold-out)")

    if a.dry_run:
        print("\n[dry-run] no files written")
        return

    os.makedirs(a.out_dir, exist_ok=True)

    def dump(path, rows):
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(rows):>6}  {path}")

    dump(os.path.join(a.out_dir, "all_buckets.jsonl"), test)
    dump(os.path.join(a.out_dir, "valid.jsonl"), valid)
    for src in BUILDERS:
        dump(os.path.join(a.out_dir, f"all_buckets.{src}.jsonl"),
             [it for it in test if it["source"] == src])


if __name__ == "__main__":
    main()
