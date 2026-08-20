#!/usr/bin/env python3
"""
Offline re-scoring of a two_agent_debate.py run.  NO model calls.

Everything needed to evaluate a different tie-break or a shallower cycle depth is already
in the run's JSONL -- each agent's answer, verbalized confidence, and answer-span logprob
are recorded at Round 1 and after every cycle.  So the five tie-breaks and the depth sweep
are a table you compute, not experiments you run.

Usage
-----
  python rescore.py runs/2a_debate.jsonl --calib runs/calib.json

Prints, for every (tie-break x cycle-depth) cell, the accuracy that the run WOULD have had,
plus the fixed quantities that no tie-break can change: the agreement early-exit accuracy,
the agreed-but-wrong floor, and the best-of-two oracle ceiling.
"""

import argparse
import json
import math
import re

TIEBREAKS = ["logprob", "logprob_cal", "confidence", "domain", "oracle"]


def norm(s):
    s = s.strip().rstrip(".").replace("$", "").replace(" ", "").replace(",", "")
    s = re.sub(r"\\(text|mathrm|mbox)\{([^}]*)\}", r"\2", s)
    try:
        return str(round(float(s), 6))
    except ValueError:
        return s.lower()


def correct(pred, gold, is_mc):
    if pred is None:
        return False
    return pred == gold.strip().upper()[:1] if is_mc else pred == norm(gold)


def pick(state, models, bucket, how, calib, gold, is_mc):
    """state: two dicts with keys ans/conf/lp.  models: checkpoint name per slot."""
    if how == "oracle":                     # cheating upper bound, for the ceiling row
        return 0 if correct(state[0]["ans"], gold, is_mc) else 1
    if how == "domain":
        b = (bucket or "").upper()
        for i, m in enumerate(models):
            if (b == "P" and "physics" in m) or (b == "C" and "chem" in m):
                return i
        how = "logprob_cal" if calib else "logprob"
    if how == "confidence":
        c = [s.get("conf") if s.get("conf") is not None else -1.0 for s in state]
        return 0 if c[0] >= c[1] else 1
    v = [s.get("lp") for s in state]
    if how == "logprob_cal" and calib:
        v = [None if v[i] is None or models[i] not in calib else
             (v[i] - calib[models[i]]["mean"]) / max(calib[models[i]]["std"], 1e-6)
             for i in range(2)]
    v = [x if x is not None else -math.inf for x in v]
    return 0 if v[0] >= v[1] else 1


def replay(rec, depth, how, calib):
    """Re-derive the final answer for cycle depth `depth` and tie-break `how`."""
    gold, is_mc, models = rec["gold"], rec.get("is_mc", True), rec["agent_models"]
    r1 = rec["r1"]
    if r1[0]["ans"] is not None and r1[0]["ans"] == r1[1]["ans"]:
        return r1[0]["ans"], "agree@r1"
    for k, cyc in enumerate(rec["cycles"][:depth]):
        if cyc[0]["ans"] is not None and cyc[0]["ans"] == cyc[1]["ans"]:
            return cyc[0]["ans"], f"agree@r3c{k + 1}"
    state = rec["cycles"][depth - 1] if rec["cycles"][:depth] else r1
    i = pick(state, models, rec.get("bucket"), how, calib, gold, is_mc)
    return state[i]["ans"], "tiebreak"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--calib", default=None)
    p.add_argument("--bucket", default=None, help="restrict to one bucket (P/C/X/N)")
    a = p.parse_args()

    recs = [json.loads(l) for l in open(a.run) if l.strip()]
    if a.bucket:
        recs = [r for r in recs if (r.get("bucket") or "") == a.bucket]
    calib = json.load(open(a.calib)) if a.calib else None
    n = len(recs)
    maxd = max(len(r["cycles"]) for r in recs) or 1
    is_mc = recs[0].get("is_mc", True)

    print(f"\nrun={a.run}  n={n}  mode={recs[0].get('mode')}"
          f"{'  bucket=' + a.bucket if a.bucket else ''}")

    # --- quantities no tie-break can move -------------------------------------------
    agree1 = [r for r in recs if r["r1"][0]["ans"] is not None
              and r["r1"][0]["ans"] == r["r1"][1]["ans"]]
    wrong1 = [r for r in agree1 if not correct(r["r1"][0]["ans"], r["gold"], is_mc)]
    dis = [r for r in recs if r not in agree1]
    orc = sum(any(correct(s["ans"], r["gold"], is_mc) for s in r["r1"]) for r in dis)
    print(f"  agree@r1        {len(agree1):>5} ({100 * len(agree1) / n:5.1f}%)  "
          f"acc {100 * (len(agree1) - len(wrong1)) / max(len(agree1), 1):5.1f}")
    print(f"  agreed-but-WRONG{len(wrong1):>5} ({100 * len(wrong1) / n:5.1f}%)  "
          f"<- hard floor: overall accuracy cannot exceed {100 - 100 * len(wrong1) / n:.1f}")
    print(f"  disagreement    {len(dis):>5} ({100 * len(dis) / n:5.1f}%)  "
          f"round-1 best-of-two oracle {100 * orc / max(len(dis), 1):5.1f}")

    # --- the grid --------------------------------------------------------------------
    print(f"\n  overall accuracy by tie-break x cycle depth")
    print("  " + f"{'tiebreak':<14}" + "".join(f"{'depth ' + str(d):>11}" for d in range(1, maxd + 1)))
    for how in TIEBREAKS:
        if how == "logprob_cal" and not calib:
            continue
        row = f"  {how:<14}"
        for d in range(1, maxd + 1):
            acc = 100 * sum(correct(replay(r, d, how, calib)[0], r["gold"], is_mc)
                            for r in recs) / n
            row += f"{acc:>11.1f}"
        print(row + ("   <- ceiling" if how == "oracle" else ""))

    # --- how often the tie-break is even consulted ----------------------------------
    print()
    for d in range(1, maxd + 1):
        tb = sum(1 for r in recs if replay(r, d, "logprob", calib)[1] == "tiebreak")
        print(f"  depth {d}: tie-break fires on {tb} items ({100 * tb / n:.1f}%)"
              f"  -- it can move the headline by at most {100 * tb / n:.1f} points")


if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)   # allow `| head` without a traceback
    main()
