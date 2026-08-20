#!/usr/bin/env python3
"""
Heterogeneous multi-agent debate driver for the physics/chemistry expert pair.

Implements the Du et al. (arXiv 2305.14325) Society-of-Minds protocol, with three
additions the original repo lacks and that the diagnostic requires:

  1. Per-agent model binding  -- each agent may be a different checkpoint.
  2. Per-round majority vote  -- the original regex-parses the last round and assumes
                                 convergence; we need MajVote@round0 to compute
                                 Delta = Debate_final - MajVote_round0  (SDRL's metric).
  3. Full token accounting    -- accuracy without matched-compute cost is uninterpretable.

Plus two ablation switches specific to a two-domain-expert setup:
  --peer-labels   name the peer's specialty in the prompt (vs. Du et al.'s blind default)
  --shuffle-peers randomize peer order to control for position bias

Talks to any OpenAI-compatible endpoint (vLLM directly, or a LiteLLM proxy in front of
several vLLM servers -- see docs/plans/multiagent_debate_baselines.md section 3).

Example
-------
  python run_debate.py \
      --data eval/physics_test.jsonl \
      --agents physics-expert:1,chemistry-expert:1,mixed:1 \
      --rounds 3 --out runs/mad_1b_physics.jsonl

  # homogeneous control (reproduces SDRL's negative-delta finding on your own weights)
  python run_debate.py --data eval/physics_test.jsonl --agents physics-expert:3 ...

  # random-peer ablation (does the *content* of the peer message matter?)
  python run_debate.py --data ... --agents physics-expert:1,chemistry-expert:1,mixed:1 \
      --random-peer

Input format: JSONL, one object per line with keys
  id, question, answer, bucket        (bucket in {P, C, X, N}; see the plan doc section 4)
  choices                             (optional list; if present the task is multiple choice)
"""

import argparse
import collections
import concurrent.futures as futures
import json
import os
import random
import re
import sys
import time

from openai import OpenAI

# --------------------------------------------------------------------------------------
# Prompting.  The wording here is load-bearing: Du et al. found the "stubborn" long form
# converges more slowly and to better answers than a short one, so we keep the long form.
# --------------------------------------------------------------------------------------

SPECIALTY = {
    "physics-expert": "a physics specialist",
    "chemistry-expert": "a chemistry specialist",
    "mixed": "a generalist trained on physics and chemistry",
    "base": "a general-purpose assistant",
}

FORMAT_MC = "Explain your reasoning step by step, then end your reply with exactly:\nAnswer: (X)\nwhere X is one of the option letters."
FORMAT_OPEN = "Explain your reasoning step by step, then end your reply with exactly:\nAnswer: <your final answer>"


def initial_prompt(item):
    q = item["question"]
    if item.get("choices"):
        opts = "\n".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(item["choices"]))
        return f"{q}\n\n{opts}\n\n{FORMAT_MC}"
    return f"{q}\n\n{FORMAT_OPEN}"


def debate_prompt(item, peers, labeled):
    """peers: list of (model_name, response_text) from the previous round."""
    blocks = []
    for model, text in peers:
        who = f"one agent ({SPECIALTY.get(model, model)})" if labeled else "one agent"
        blocks.append(f"### Solution from {who}:\n{text}")
    joined = "\n\n".join(blocks)
    fmt = FORMAT_MC if item.get("choices") else FORMAT_OPEN
    return (
        "These are solutions to the problem from other agents:\n\n"
        f"{joined}\n\n"
        "Using the reasoning from other agents as additional information and referring to "
        "your own earlier solution, give an updated answer. Examine the other agents' "
        "reasoning critically -- it may be wrong. Do not simply defer to it, and do not "
        "abandon a correct derivation because someone disagrees.\n\n"
        f"The original problem is:\n{initial_prompt(item)}\n\n{fmt}"
    )


# --------------------------------------------------------------------------------------
# Answer extraction and scoring.  Two separately-RL'd checkpoints often emit different
# formats; normalize aggressively and log parse failures per agent (a silent parse failure
# turns a correct peer answer into noise and will quietly sink the whole experiment).
# --------------------------------------------------------------------------------------

_MC = re.compile(r"answer\s*:\s*\(?\s*([A-J])\s*\)?", re.I)
_BOXED = re.compile(r"\\boxed\{([^}]*)\}")
_OPEN = re.compile(r"answer\s*:\s*(.+?)\s*$", re.I | re.M)


def extract(text, is_mc):
    if text is None:
        return None
    if is_mc:
        hits = _MC.findall(text)
        if hits:
            return hits[-1].upper()
        hits = _BOXED.findall(text)
        return hits[-1].strip().upper()[:1] if hits else None
    hits = _BOXED.findall(text)
    if hits:
        return norm(hits[-1])
    hits = _OPEN.findall(text)
    return norm(hits[-1]) if hits else None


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


def majority(answers):
    """Plurality over non-None answers; ties broken deterministically by sorted order
    so that a 1-1 split does not silently become a coin flip across runs."""
    votes = [a for a in answers if a is not None]
    if not votes:
        return None, 0.0
    counts = collections.Counter(votes)
    top = max(counts.values())
    winner = sorted(k for k, v in counts.items() if v == top)[0]
    return winner, top / len(votes)


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------


class Client:
    def __init__(self, base_url, api_key, temperature, top_p, max_tokens):
        self.c = OpenAI(base_url=base_url, api_key=api_key)
        self.kw = dict(temperature=temperature, top_p=top_p, max_tokens=max_tokens)
        self.tok = collections.Counter()

    def __call__(self, model, prompt, seed):
        for attempt in range(4):
            try:
                r = self.c.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    seed=seed,
                    **self.kw,
                )
                u = r.usage
                self.tok[f"{model}:prompt"] += u.prompt_tokens
                self.tok[f"{model}:completion"] += u.completion_tokens
                return r.choices[0].message.content
            except Exception as e:  # noqa: BLE001 -- transient 5xx / timeouts
                if attempt == 3:
                    print(f"[warn] {model} failed after 4 tries: {e}", file=sys.stderr)
                    return None
                time.sleep(2**attempt)


def run_item(item, agents, client, rounds, labeled, shuffle, random_peer, pool, seed):
    """Returns a record with every round's per-agent answer plus per-round majority vote."""
    is_mc = bool(item.get("choices"))
    gold = str(item["answer"])
    texts = [None] * len(agents)
    rec = {"id": item["id"], "bucket": item.get("bucket"), "gold": gold, "rounds": []}

    for r in range(rounds):
        prompts = []
        for i, model in enumerate(agents):
            if r == 0:
                prompts.append(initial_prompt(item))
            else:
                if random_peer:
                    # ablation: peer content is a real answer, but to a DIFFERENT question
                    peers = [(agents[j], random.choice(pool)) for j in range(len(agents)) if j != i]
                else:
                    peers = [(agents[j], texts[j]) for j in range(len(agents))
                             if j != i and texts[j] is not None]
                if shuffle:
                    random.shuffle(peers)
                prompts.append(debate_prompt(item, peers, labeled))

        with futures.ThreadPoolExecutor(max_workers=len(agents)) as ex:
            texts = list(ex.map(lambda p: client(p[0], p[1], seed + r),
                                list(zip(agents, prompts))))

        answers = [extract(t, is_mc) for t in texts]
        mv, agree = majority(answers)
        rec["rounds"].append({
            "answers": answers,
            "correct": [correct(a, gold, is_mc) for a in answers],
            "majority": mv,
            "majority_correct": correct(mv, gold, is_mc),
            "agreement": round(agree, 3),
            "parse_fail": [a is None for a in answers],
        })
    return rec


# --------------------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="JSONL with id/question/answer/bucket[/choices]")
    p.add_argument("--agents", required=True,
                   help="comma-separated model:count, e.g. physics-expert:1,chemistry-expert:1,mixed:1")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--out", required=True)
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:4000/v1"))
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "dummy"))
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8, help="items in flight")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--peer-labels", action="store_true", help="name each peer's specialty")
    p.add_argument("--shuffle-peers", action="store_true")
    p.add_argument("--random-peer", action="store_true", help="ablation: peer text from another item")
    a = p.parse_args()

    agents = []
    for spec in a.agents.split(","):
        name, _, n = spec.partition(":")
        agents += [name.strip()] * int(n or 1)
    print(f"agents = {agents}  rounds = {a.rounds}  "
          f"generations/item = {len(agents) * a.rounds}", file=sys.stderr)

    items = [json.loads(l) for l in open(a.data) if l.strip()]
    if a.limit:
        items = items[: a.limit]
    random.seed(a.seed)

    client = Client(a.base_url, a.api_key, a.temperature, a.top_p, a.max_tokens)
    pool = ["(placeholder peer answer)"]
    if a.random_peer:  # seed the ablation pool with genuine round-0 text from other items
        pool = [initial_prompt(i) for i in items[:64]]

    t0, recs = time.time(), []
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fo, futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        jobs = [ex.submit(run_item, it, agents, client, a.rounds, a.peer_labels,
                          a.shuffle_peers, a.random_peer, pool, a.seed) for it in items]
        for k, j in enumerate(futures.as_completed(jobs), 1):
            r = j.result()
            recs.append(r)
            fo.write(json.dumps(r) + "\n")
            if k % 25 == 0:
                print(f"  {k}/{len(items)}", file=sys.stderr)

    report(recs, agents, client, a, time.time() - t0)


def report(recs, agents, client, a, elapsed):
    buckets = sorted({r.get("bucket") or "ALL" for r in recs})
    print(f"\n{'bucket':<8}{'n':>5}{'MV@r0':>9}{'MV@final':>10}{'Delta':>9}"
          + "".join(f"{m[:11]:>13}" for m in dict.fromkeys(agents)))
    for b in buckets + ["ALL"]:
        sub = recs if b == "ALL" else [r for r in recs if (r.get("bucket") or "ALL") == b]
        if not sub:
            continue
        mv0 = 100 * sum(r["rounds"][0]["majority_correct"] for r in sub) / len(sub)
        mvf = 100 * sum(r["rounds"][-1]["majority_correct"] for r in sub) / len(sub)
        row = f"{b:<8}{len(sub):>5}{mv0:>9.1f}{mvf:>10.1f}{mvf - mv0:>+9.1f}"
        for m in dict.fromkeys(agents):
            idx = [i for i, x in enumerate(agents) if x == m]
            acc = 100 * sum(r["rounds"][0]["correct"][i] for r in sub for i in idx) / (len(sub) * len(idx))
            row += f"{acc:>13.1f}"
        print(row)

    # the stratum where Chen et al. (2403.02419) prove more rounds must hurt
    both_wrong = sum(1 for r in recs
                     if r["rounds"][0]["majority"] is not None and not r["rounds"][0]["majority_correct"])
    print(f"\nround-0 majority is confidently WRONG on {both_wrong}/{len(recs)} "
          f"({100 * both_wrong / len(recs):.1f}%)  <- more rounds provably hurt here")

    pf = sum(sum(rd["parse_fail"]) for r in recs for rd in r["rounds"])
    tot = sum(len(rd["parse_fail"]) for r in recs for rd in r["rounds"])
    print(f"parse failures: {pf}/{tot} ({100 * pf / max(tot, 1):.2f}%)")

    comp = sum(v for k, v in client.tok.items() if k.endswith(":completion"))
    prom = sum(v for k, v in client.tok.items() if k.endswith(":prompt"))
    print(f"tokens: {comp:,} completion + {prom:,} prompt "
          f"({comp / len(recs):.0f} completion/item)   wall-clock {elapsed / 60:.1f} min")
    print(f"\nMATCHED-COMPUTE BASELINE TO RUN NEXT: self-consistency at K={len(agents) * a.rounds}")


if __name__ == "__main__":
    main()
