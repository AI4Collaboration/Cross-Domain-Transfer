#!/usr/bin/env python3
"""
Import already-generated per-model outputs into the Round-1 cache.  NO model calls.

If the two experts have already been evaluated on this eval set, Round 1 is a data import,
not a generation pass -- point two_agent_debate.py at the resulting cache with --cache-r1
and it will go straight to rounds 2-3 on the disagreement subset.

Cache schema (what this writes)
-------------------------------
    { "<item_id>||<model_name>": {"text": str, "ans": str|null,
                                  "conf": float|null, "lp": float|null}, ... }

`ans` and `conf` are re-derived from `text` with the exact same parsers the live protocol
uses, so imported and generated entries are scored identically.

Three fields degrade gracefully, and the tool tells you which ones you lost:
  lp    answer-span logprob -- absent from most eval harnesses.  Without it the `logprob`
        and `logprob_cal` tie-breaks are unavailable; `confidence`, `domain`, `first` still work.
  conf  verbalized confidence -- present only if the original prompt asked for it.
  ans   if the saved text used a different answer format, parsing fails; --answer-key lets
        you supply the already-extracted answer instead of re-parsing.

Usage
-----
  # one file per model
  python import_r1.py --out runs/r1_cache.json --mc \\
      --from evals/physics_expert_preds.jsonl:physics-expert \\
      --from evals/chem_expert_preds.jsonl:chemistry-expert

  # one file containing both, with a column naming the model
  python import_r1.py --out runs/r1_cache.json --mc \\
      --from evals/all_preds.jsonl --model-key model

  # non-default column names
  python import_r1.py ... --id-key question_id --text-key generation --answer-key pred
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from two_agent_debate import answer_span, confidence  # noqa: E402  (same parsers as the live run)


def load(path):
    if path.endswith(".jsonl"):
        return [json.loads(l) for l in open(path) if l.strip()]
    obj = json.load(open(path))
    return obj if isinstance(obj, list) else obj.get("results") or obj.get("data") or []


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="sources", action="append", required=True,
                   help="PATH or PATH:MODEL_NAME; repeatable")
    p.add_argument("--out", required=True, help="cache JSON to write or merge into")
    p.add_argument("--model-key", default=None,
                   help="field naming the model, if a file mixes several")
    p.add_argument("--id-key", default="id")
    p.add_argument("--text-key", default="response")
    p.add_argument("--answer-key", default=None,
                   help="use this pre-extracted answer instead of re-parsing the text")
    p.add_argument("--logprob-key", default=None,
                   help="field holding an answer-span mean logprob, if you happen to have one")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--mc", action="store_true", help="multiple choice (parse an option letter)")
    g.add_argument("--open", dest="open_ended", action="store_true", help="free-form answers")
    p.add_argument("--overwrite", action="store_true",
                   help="replace existing cache entries instead of keeping them")
    a = p.parse_args()

    cache = json.load(open(a.out)) if os.path.exists(a.out) else {}
    before = len(cache)
    stats = {}

    for src in a.sources:
        path, _, model = src.partition(":")
        rows = load(path)
        if not rows:
            sys.exit(f"no rows read from {path}")
        for r in rows:
            m = r.get(a.model_key) if a.model_key else model
            if not m:
                sys.exit(f"no model name for a row in {path}: pass PATH:MODEL or --model-key")
            iid, text = r.get(a.id_key), r.get(a.text_key)
            if iid is None:
                sys.exit(f"missing --id-key '{a.id_key}' in {path}; keys present: {list(r)[:12]}")
            key = f"{iid}||{m}"
            if key in cache and not a.overwrite:
                continue
            text = text or ""
            if a.answer_key and r.get(a.answer_key) is not None:
                ans = str(r[a.answer_key]).strip()
                ans = ans.upper()[:1] if a.mc else ans
            else:
                ans, _, _ = answer_span(text, a.mc)
            cache[key] = {"text": text, "ans": ans, "conf": confidence(text),
                          "lp": r.get(a.logprob_key) if a.logprob_key else None}
            s = stats.setdefault(m, dict(n=0, ans=0, conf=0, lp=0))
            s["n"] += 1
            s["ans"] += ans is not None
            s["conf"] += cache[key]["conf"] is not None
            s["lp"] += cache[key]["lp"] is not None

    json.dump(cache, open(a.out, "w"))
    print(f"cache {a.out}: {before} -> {len(cache)} entries\n")
    print(f"{'model':<24}{'rows':>7}{'parsed':>9}{'conf':>8}{'logprob':>10}")
    for m, s in stats.items():
        print(f"{m:<24}{s['n']:>7}{100 * s['ans'] / s['n']:>8.1f}%"
              f"{100 * s['conf'] / s['n']:>7.1f}%{100 * s['lp'] / s['n']:>9.1f}%")

    tot = sum(s["n"] for s in stats.values()) or 1
    if sum(s["ans"] for s in stats.values()) < tot:
        print("\n! some rows did not parse. Fix before running: an unparseable Round-1 answer\n"
              "  counts as a disagreement, inflating the debated subset with noise.")
    if not sum(s["lp"] for s in stats.values()):
        print("\n! no logprobs imported -> --tiebreak logprob / logprob_cal are unavailable.\n"
              "  Use --tiebreak confidence, domain, or first, or regenerate Round 1 live.")
    if not sum(s["conf"] for s in stats.values()):
        print("! no verbalized confidence found -> --tiebreak confidence is unavailable.\n"
              "  (Expected: your original eval prompt would not have asked for it.)")
    print("\nBEFORE TRUSTING THIS: your saved outputs came from a different Round-1 prompt than\n"
          "the protocol's. Run the 50-item prompt-parity check in the runbook (section 5.1)\n"
          "to confirm the agreement rate and accuracy match a live Round 1.")


if __name__ == "__main__":
    main()
