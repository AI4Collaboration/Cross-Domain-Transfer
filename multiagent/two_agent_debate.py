#!/usr/bin/env python3
"""
Two-agent debate / cooperation with agreement early-exit and logprob tie-break.

Protocol
--------
  Round 1   both agents answer INDEPENDENTLY and SIMULTANEOUSLY (neither sees the other)
            -> if the two answers agree: EXIT immediately with that answer   [agree@r1]
  Round 2   each agent receives the other's Round-1 response and critiques it
            (adversarial) or integrates it (cooperative).  No answer is emitted here.
  Round 3   each agent produces a revised answer given the full exchange
            -> if they agree: EXIT with that answer                          [agree@r3]
            -> else: repeat rounds 2-3 up to --max-cycles, then TIE-BREAK    [tiebreak]

Two prompt regimes, selected with --mode:
  debate     critical disagreement, error detection, "do not automatically converge"
  cooperate  complementary information, synthesis, "do not agree merely to reach consensus"
These are the two ends of Smit et al.'s (2311.17371) agreement-intensity axis, which they
measured as worth up to 15 accuracy points with a dataset-dependent sign.  Run both.

Five tie-breaks, selected with --tiebreak:
  logprob      mean logprob over the FINAL-ANSWER SPAN only, length-normalized
  logprob_cal  the same, z-scored per model against --calib stats   [recommended]
               (raw cross-checkpoint logprob comparison is not valid: two separately
                RL-trained models have different sharpness, so the more reward-saturated
                model wins ties on questions it gets wrong)
  confidence   the model's own verbalized **Confidence:** field
  domain       trust the expert whose domain matches item["bucket"]  <- routing baseline;
               if debate cannot beat this, debate is not earning its cost

Build --calib with:  --fit-calib calib.json   (run once on the validation split)

Requires an OpenAI-compatible endpoint that returns logprobs (vLLM does).
"""

import argparse
import collections
import concurrent.futures as futures
import itertools
import json
import math
import os
import random
import re
import statistics
import sys
import time

# NB: `openai` is imported lazily inside Client so that the parsing helpers in this module
# (answer_span / confidence / span_logprob / correct) can be imported by the offline tools
# rescore.py and import_r1.py on a machine with no openai package installed.

# ======================================================================================
# Prompts
# ======================================================================================

_ROLE = """You are one of two independent reasoning agents solving the same problem.

Your goal is to improve final answer quality through {goal}.

### Problem

{question}

### Your role

You are Agent {aid}.

First, solve the problem independently. {stance}

{focus}

{caution}"""

_DEBATE_GOAL = "critical disagreement and error detection"
_DEBATE_STANCE = ("Do not assume the other agent is correct. When you receive the other "
                  "agent's response, critically evaluate it.")
_DEBATE_FOCUS = """Focus on:

1. Incorrect assumptions
2. Logical errors
3. Missing evidence or missing steps
4. Alternative interpretations
5. Cases where the other agent is overconfident
6. Places where your own initial reasoning may also be wrong"""
_DEBATE_CAUTION = ("Do not disagree merely for the sake of disagreement. Preserve any part "
                   "of the other agent's reasoning that is well supported.")

_COOP_GOAL = ("combining complementary information, correcting mistakes, and refining the "
              "solution together")
_COOP_STANCE = ("When you receive the other agent's response, treat it as an additional "
                "source of reasoning rather than something you must defend against.")
_COOP_FOCUS = """Focus on:

1. Useful information the other agent discovered
2. Reasoning that complements your own
3. Missing considerations in your initial answer
4. Mistakes that either agent should correct
5. Ways to combine the strongest parts of both solutions
6. Remaining uncertainties that should not be hidden"""
_COOP_CAUTION = ("Do not agree with the other agent simply to reach consensus. Only "
                 "incorporate claims that improve the solution.")

R1 = """### Round 1

Produce an independent solution without seeing the other agent's answer.

Use this format exactly:

**Answer:**
{fmt}

**Reasoning:**
<your reasoning>

**Confidence:**
<a number between 0.0 and 1.0>"""

R2_DEBATE = """### Round 2

You will now receive the other agent's answer.

Other agent response:

{other}

Critically analyze the response.

Use this format exactly:

**Points I agree with:**
<agreement>

**Potential errors or weaknesses:**
<critique>

**Important disagreements:**
<disagreements>

**Evidence or reasoning supporting my critique:**
<support>"""

R2_COOP = """### Round 2

You will now receive the other agent's answer.

Other agent response:

{other}

Analyze how the two solutions can improve one another.

Use this format exactly:

**Useful information from the other agent:**
<useful information>

**What my original answer missed:**
<missing information>

**Possible errors in either solution:**
<corrections>

**How the two solutions can be combined:**
<synthesis>"""

R3_DEBATE = """### Round 3

Reconsider your own answer using the full discussion.

Do not automatically converge with the other agent.

Produce your strongest final position, using this format exactly:

**Revised answer:**
{fmt}

**Reasoning:**
<your reasoning>

**Remaining disagreement:**
<what you still disagree with, or "none">

**Confidence:**
<a number between 0.0 and 1.0>"""

R3_COOP = """### Round 3

Produce an improved solution using the strongest supported reasoning from both agents.

Do not force agreement when uncertainty remains.

Use this format exactly:

**Revised answer:**
{fmt}

**Integrated reasoning:**
<your reasoning>

**Remaining uncertainty:**
<what remains uncertain, or "none">

**Confidence:**
<a number between 0.0 and 1.0>"""

FMT_MC = "<a single option letter in parentheses, e.g. (C) -- nothing else on this line>"
FMT_OPEN = "<your final answer only, no units or explanation -- nothing else on this line>"


def _question_block(item):
    q = item["question"]
    if item.get("choices"):
        opts = "\n".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(item["choices"]))
        return f"{q}\n\n{opts}"
    return q


def build_messages(item, aid, mode, history, stage, other_text=None):
    """history holds the turns AFTER the opening Round-1 user message, which is always
    regenerated as msgs[0]; storing it in history too would duplicate it every round."""
    fmt = FMT_MC if item.get("choices") else FMT_OPEN
    if mode == "debate":
        head = _ROLE.format(goal=_DEBATE_GOAL, question=_question_block(item), aid=aid,
                            stance=_DEBATE_STANCE, focus=_DEBATE_FOCUS, caution=_DEBATE_CAUTION)
    else:
        head = _ROLE.format(goal=_COOP_GOAL, question=_question_block(item), aid=aid,
                            stance=_COOP_STANCE, focus=_COOP_FOCUS, caution=_COOP_CAUTION)
    msgs = [{"role": "user", "content": head + "\n\n" + R1.format(fmt=fmt)}]
    msgs += [{"role": r, "content": c} for r, c in history]
    if stage == "r1":
        return msgs
    if stage == "r2":
        tpl = R2_DEBATE if mode == "debate" else R2_COOP
        msgs.append({"role": "user", "content": tpl.format(other=other_text or "(no response)")})
    else:
        tpl = R3_DEBATE if mode == "debate" else R3_COOP
        msgs.append({"role": "user", "content": tpl.format(fmt=fmt)})
    return msgs

# ======================================================================================
# Parsing
# ======================================================================================

_ANS_HDR = re.compile(r"\*\*(?:revised\s+)?answer:?\*\*\s*\n?(.+)", re.I)
_CONF_HDR = re.compile(r"\*\*(?:final\s+)?confidence:?\*\*\s*\n?\s*([0-9]*\.?[0-9]+)", re.I)
_MC = re.compile(r"\(?\s*([A-J])\s*\)?")
_BOXED = re.compile(r"\\boxed\{([^}]*)\}")


def answer_span(text, is_mc):
    """Return (answer, char_start, char_end) for the LAST answer header, or (None, -1, -1)."""
    if not text:
        return None, -1, -1
    hits = list(_ANS_HDR.finditer(text))
    if hits:
        m = hits[-1]
        raw = m.group(1).strip()
        s, e = m.start(1), m.start(1) + len(m.group(1))
        if is_mc:
            mm = _MC.search(raw)
            return (mm.group(1).upper() if mm else None), s, e
        b = _BOXED.search(raw)
        return norm(b.group(1) if b else raw), s, e
    b = list(_BOXED.finditer(text))          # fallback: bare \boxed{}
    if b:
        m = b[-1]
        v = m.group(1).strip()
        return (v.upper()[:1] if is_mc else norm(v)), m.start(1), m.end(1)
    return None, -1, -1


def norm(s):
    s = s.strip().rstrip(".").replace("$", "").replace(" ", "").replace(",", "")
    s = re.sub(r"\\(text|mathrm|mbox)\{([^}]*)\}", r"\2", s)
    try:
        return str(round(float(s), 6))
    except ValueError:
        return s.lower()


def confidence(text):
    m = list(_CONF_HDR.finditer(text or ""))
    if not m:
        return None
    v = float(m[-1].group(1))
    return v / 100.0 if v > 1.0 else v


def correct(pred, gold, is_mc):
    if pred is None:
        return False
    return pred == gold.strip().upper()[:1] if is_mc else pred == norm(gold)


def span_logprob(tokens, char_start, char_end):
    """Mean logprob of the tokens overlapping [char_start, char_end).  Length-normalized
    by construction; restricted to the answer span so CoT length cannot dominate."""
    if not tokens or char_start < 0:
        return None
    lps, pos = [], 0
    for t in tokens:
        nxt = pos + len(t["token"])
        if pos < char_end and nxt > char_start:
            lps.append(t["logprob"])
        pos = nxt
        if pos >= char_end:
            break
    return sum(lps) / len(lps) if lps else None


# ======================================================================================
# Client
# ======================================================================================


class Client:
    def __init__(self, endpoints, api_key, temperature, top_p, max_tokens, extra_body=None):
        """endpoints: dict model_name -> list of base_urls. Multiple base_urls per model are
        round-robined for load balancing, so we can talk to N vLLM replicas directly and skip
        a proxy entirely (runbook §9 'dual base-url' gap). A single-url list is the old behavior."""
        from openai import OpenAI
        self.pools = {m: [OpenAI(base_url=u, api_key=api_key, timeout=600) for u in urls]
                      for m, urls in endpoints.items()}
        self._rr = {m: itertools.count() for m in endpoints}
        self.kw = dict(temperature=temperature, top_p=top_p, max_tokens=max_tokens)
        # extra_body forwards vendor args to the server, e.g. Qwen3's
        # {"chat_template_kwargs": {"enable_thinking": False}} to match the training/eval
        # regime and stop <think> blocks from eating --max-tokens (-> truncated, unparseable
        # answers).  Empty dict means "don't send it" so non-Qwen endpoints are unaffected.
        if extra_body:
            self.kw["extra_body"] = extra_body
        self.tok = collections.Counter()
        self.calls = collections.Counter()

    def __call__(self, model, messages, seed):
        pool = self.pools[model]
        cli = pool[next(self._rr[model]) % len(pool)]   # round-robin across replicas
        for attempt in range(4):
            try:
                r = cli.chat.completions.create(
                    model=model, messages=messages, seed=seed, logprobs=True, **self.kw)
                ch = r.choices[0]
                self.tok[f"{model}:prompt"] += r.usage.prompt_tokens
                self.tok[f"{model}:completion"] += r.usage.completion_tokens
                self.calls[model] += 1
                toks = None
                if getattr(ch, "logprobs", None) and getattr(ch.logprobs, "content", None):
                    toks = [{"token": t.token, "logprob": t.logprob} for t in ch.logprobs.content]
                return ch.message.content, toks
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    print(f"[warn] {model}: {e}", file=sys.stderr)
                    return None, None
                time.sleep(2 ** attempt)


# ======================================================================================
# One item
# ======================================================================================


_CACHE_LOCK = __import__("threading").Lock()


def run_item(item, models, client, mode, max_cycles, tiebreak, calib, seed, swap, cache=None):
    is_mc = bool(item.get("choices"))
    gold = str(item["answer"])
    ids = ["A", "B"]
    ms = list(models)
    if swap:                       # position-bias control: who is Agent A
        ms = ms[::-1]

    hist = [[], []]                # per-agent turns AFTER the opening R1 user message
    state = [{}, {}]
    rec = {"id": item["id"], "bucket": item.get("bucket"), "gold": gold, "is_mc": is_mc,
           "mode": mode, "agent_models": ms, "cycles": []}

    def ask(i, stage, other_text=None):
        msgs = build_messages(item, ids[i], mode, hist[i], stage, other_text)
        txt, toks = client(ms[i], msgs, seed)
        if stage != "r1":          # the R1 user message is rebuilt as msgs[0] every time
            hist[i].append(("user", msgs[-1]["content"]))
        hist[i].append(("assistant", txt or ""))
        return txt, toks

    # ---- Round 1: simultaneous, blind, and MODE-INDEPENDENT -------------------------
    # Round 1 is byte-identical across --mode debate / cooperate, so it is cached and
    # shared: run it once, then branch.  Cache is keyed by (item, model) so it survives
    # the A/B swap.  This halves the cost of the two-mode comparison.
    def r1_for(i):
        key = f"{item['id']}||{ms[i]}"
        if cache is not None:
            with _CACHE_LOCK:
                hit = cache.get(key)
            if hit is not None:
                hist[i].append(("assistant", hit["text"] or ""))
                return dict(hit)
        txt, toks = ask(i, "r1")
        a, s, e = answer_span(txt, is_mc)
        st = {"text": txt, "ans": a, "conf": confidence(txt), "lp": span_logprob(toks, s, e)}
        if cache is not None:
            with _CACHE_LOCK:
                cache[key] = st
        return st

    with futures.ThreadPoolExecutor(2) as ex:
        state = list(ex.map(r1_for, range(2)))
    rec["r1"] = [{k: v for k, v in s.items() if k != "text"} for s in state]

    if state[0]["ans"] is not None and state[0]["ans"] == state[1]["ans"]:
        return finish(rec, state[0]["ans"], "agree@r1", gold, is_mc, 0)

    # ---- Rounds 2-3, repeated up to max_cycles -------------------------------------
    for cyc in range(max_cycles):
        peer = [state[1]["text"], state[0]["text"]]
        with futures.ThreadPoolExecutor(2) as ex:
            list(ex.map(lambda i: ask(i, "r2", peer[i]), range(2)))
        with futures.ThreadPoolExecutor(2) as ex:
            out = list(ex.map(lambda i: ask(i, "r3"), range(2)))
        for i, (txt, toks) in enumerate(out):
            a, s, e = answer_span(txt, is_mc)
            state[i] = {"text": txt, "ans": a, "conf": confidence(txt),
                        "lp": span_logprob(toks, s, e)}
        rec["cycles"].append([{k: v for k, v in s.items() if k != "text"} for s in state])
        if state[0]["ans"] is not None and state[0]["ans"] == state[1]["ans"]:
            return finish(rec, state[0]["ans"], f"agree@r3c{cyc + 1}", gold, is_mc, cyc + 1)

    # ---- Tie-break ------------------------------------------------------------------
    win = break_tie(state, ms, item, tiebreak, calib)
    rec["tiebreak_winner"] = ids[win]
    return finish(rec, state[win]["ans"], "tiebreak", gold, is_mc, max_cycles)


def break_tie(state, ms, item, how, calib):
    if how == "domain":
        b = (item.get("bucket") or "").upper()
        for i, m in enumerate(ms):
            if (b == "P" and "physics" in m) or (b == "C" and "chem" in m):
                return i
        how = "logprob_cal" if calib else "logprob"      # X / N buckets fall through
    if how == "confidence":
        c = [s["conf"] if s["conf"] is not None else -1 for s in state]
        return 0 if c[0] >= c[1] else 1
    v = [s["lp"] for s in state]
    if how == "logprob_cal" and calib:
        v = [None if v[i] is None or ms[i] not in calib else
             (v[i] - calib[ms[i]]["mean"]) / max(calib[ms[i]]["std"], 1e-6) for i in range(2)]
    v = [x if x is not None else -math.inf for x in v]
    return 0 if v[0] >= v[1] else 1


def finish(rec, ans, path, gold, is_mc, cycles):
    rec.update(final=ans, path=path, cycles_used=cycles,
               final_correct=correct(ans, gold, is_mc))
    return rec


# ======================================================================================


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--models", required=True,
                   help="two comma-separated model names, e.g. physics-expert,chemistry-expert")
    p.add_argument("--mode", choices=["debate", "cooperate"], required=True)
    p.add_argument("--tiebreak", default="logprob_cal",
                   choices=["logprob", "logprob_cal", "confidence", "domain"])
    p.add_argument("--max-cycles", type=int, default=1,
                   help="repetitions of rounds 2-3 (1 = the 3-round protocol as specified)")
    p.add_argument("--out", required=True)
    p.add_argument("--cache-r1", default=None,
                   help="JSON path for the shared Round-1 cache. Round 1 is identical across "
                        "--mode, so point both mode runs at the same file and the second one "
                        "only pays for rounds 2-3 on the disagreement subset.")
    p.add_argument("--calib", default=None, help="JSON of per-model logprob mean/std")
    p.add_argument("--fit-calib", default=None,
                   help="write per-model logprob mean/std from this run and exit")
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:4000/v1"))
    p.add_argument("--endpoints", default=None,
                   help="direct multi-replica routing, bypassing any proxy. Format "
                        "'model=url1,url2;model2=urlA,urlB'. URLs per model are round-robined. "
                        "If omitted, all models use --base-url.")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "dummy"))
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no-swap", action="store_true",
                   help="disable the alternating A/B assignment (keeps position bias in)")
    p.add_argument("--enable-thinking", action="store_true",
                   help="allow Qwen3 <think> blocks. Default OFF, matching the MCQ training/eval "
                        "regime; leaving thinking on risks answers truncated past --max-tokens.")
    a = p.parse_args()

    models = [m.strip() for m in a.models.split(",")]
    assert len(models) == 2, "this script is specifically the two-agent protocol"
    calib = json.load(open(a.calib)) if a.calib else None

    items = [json.loads(l) for l in open(a.data) if l.strip()]
    if a.limit:
        items = items[: a.limit]
    random.seed(a.seed)
    extra_body = None if a.enable_thinking else {"chat_template_kwargs": {"enable_thinking": False}}
    if a.endpoints:
        endpoints = {}
        for part in a.endpoints.split(";"):
            m, urls = part.split("=", 1)
            endpoints[m.strip()] = [u.strip() for u in urls.split(",") if u.strip()]
    else:
        endpoints = {m: [a.base_url] for m in models}
    client = Client(endpoints, a.api_key, a.temperature, a.top_p, a.max_tokens, extra_body)

    cache = None
    if a.cache_r1:
        cache = json.load(open(a.cache_r1)) if os.path.exists(a.cache_r1) else {}
        print(f"round-1 cache: {len(cache)} entries loaded from {a.cache_r1}", file=sys.stderr)

    t0, recs = time.time(), []
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fo, futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        jobs = [ex.submit(run_item, it, models, client, a.mode, a.max_cycles,
                          a.tiebreak, calib, a.seed, (not a.no_swap) and (k % 2 == 1), cache)
                for k, it in enumerate(items)]
        for k, j in enumerate(futures.as_completed(jobs), 1):
            r = j.result()
            recs.append(r)
            fo.write(json.dumps(r) + "\n")
            if k % 25 == 0:
                print(f"  {k}/{len(items)}", file=sys.stderr)

    if cache is not None:
        json.dump(cache, open(a.cache_r1, "w"))
        print(f"round-1 cache: {len(cache)} entries -> {a.cache_r1}", file=sys.stderr)

    if a.fit_calib:
        stats = {}
        for i, m in enumerate(models):
            vals = [r["r1"][i]["lp"] for r in recs if r["r1"][i]["lp"] is not None]
            stats[m] = {"mean": statistics.fmean(vals),
                        "std": statistics.pstdev(vals) or 1.0, "n": len(vals)}
        json.dump(stats, open(a.fit_calib, "w"), indent=2)
        print(f"wrote calibration -> {a.fit_calib}: {stats}")

    report(recs, models, client, a, time.time() - t0)


def report(recs, models, client, a, elapsed):
    n = len(recs)
    print(f"\n=== {a.mode} / tiebreak={a.tiebreak} / n={n} ===")
    print(f"\n{'exit path':<14}{'n':>6}{'share':>8}{'acc':>8}")
    for path in ["agree@r1", "agree@r3", "tiebreak"]:
        sub = [r for r in recs if r["path"].startswith(path)]
        if sub:
            acc = 100 * sum(r["final_correct"] for r in sub) / len(sub)
            print(f"{path:<14}{len(sub):>6}{100 * len(sub) / n:>7.1f}%{acc:>8.1f}")
    overall = 100 * sum(r["final_correct"] for r in recs) / n

    # the number that actually matters: accuracy on the DISAGREEMENT subset, and what
    # debate did to it relative to each agent's own round-1 answer
    dis = [r for r in recs if not r["path"].startswith("agree@r1")]
    print(f"\noverall {overall:.1f}   |   disagreement subset n={len(dis)} "
          f"({100 * len(dis) / n:.1f}% of items)")
    if dis:
        for i, m in enumerate(models):
            # r1[i] is Agent i's slot; agent_models records which checkpoint held it
            hit = sum(correct(r["r1"][r["agent_models"].index(m)]["ans"], r["gold"], r["is_mc"])
                      for r in dis if m in r["agent_models"])
            print(f"   {m:<22} round-1 acc on disagreement subset: {100 * hit / len(dis):5.1f}")
        print(f"   {'AFTER PROTOCOL':<22} {'':<32}"
              f"{100 * sum(r['final_correct'] for r in dis) / len(dis):5.1f}")
        # an oracle that always picks the better agent bounds what any tie-break can buy
        orc = sum(any(correct(s["ans"], r["gold"], r["is_mc"]) for s in r["r1"]) for r in dis)
        print(f"   {'ORACLE (best of two)':<22} {'':<32}{100 * orc / len(dis):5.1f}"
              f"   <- ceiling for any tie-break")

    # both agents agreed on a WRONG answer -> early exit locks the error in; no protocol
    # can recover these, and they are Chen et al. (2403.02419)'s d(x) > 0 stratum
    lock = [r for r in recs if r["path"] == "agree@r1" and not r["final_correct"]]
    print(f"\nagreed-but-WRONG at round 1: {len(lock)} ({100 * len(lock) / n:.1f}%) "
          f"<- unrecoverable by any downstream protocol")

    print(f"\n{'bucket':<8}{'n':>5}{'acc':>8}{'%debated':>10}{'tiebreak%':>11}")
    for b in sorted({r.get("bucket") or "ALL" for r in recs}):
        sub = [r for r in recs if (r.get("bucket") or "ALL") == b]
        d = sum(1 for r in sub if not r["path"].startswith("agree@r1"))
        tb = sum(1 for r in sub if r["path"] == "tiebreak")
        print(f"{b:<8}{len(sub):>5}{100 * sum(r['final_correct'] for r in sub) / len(sub):>8.1f}"
              f"{100 * d / len(sub):>9.1f}%{100 * tb / len(sub):>10.1f}%")

    comp = sum(v for k, v in client.tok.items() if k.endswith(":completion"))
    calls = sum(client.calls.values())
    print(f"\ncalls {calls} ({calls / n:.2f}/item)   completion tokens {comp:,} "
          f"({comp / n:.0f}/item)   wall-clock {elapsed / 60:.1f} min")
    print(f"MATCHED-COMPUTE BASELINE: self-consistency at K={round(calls / n)}")


if __name__ == "__main__":
    main()
