#!/usr/bin/env python3
"""Single-model Round-1 eval over a buckets JSONL, using the EXACT same Round-1 prompt,
parsing, and decoding as two_agent_debate.py. This makes a standalone model's score
directly comparable to the experts' round-1 columns in the debate run (physics-only /
chemistry-only) and to cooperate/debate finals.

Used to score the `mixed` checkpoint on all_buckets.jsonl for the comparison notebook.

    python eval_single.py --data eval/all_buckets.jsonl --model mixed \
        --endpoints "mixed=http://localhost:8001/v1,http://localhost:8002/v1" \
        --out runs/mix_preds.jsonl
"""
import argparse
import concurrent.futures as futures
import json
import os
import sys
import time

from two_agent_debate import Client, answer_span, build_messages, correct


def run_item(item, model, client, seed):
    is_mc = bool(item.get("choices"))
    gold = str(item["answer"])
    msgs = build_messages(item, "A", "cooperate", [], "r1")   # r1 is mode-independent
    txt, _ = client(model, msgs, seed)
    ans, _, _ = answer_span(txt, is_mc)
    return {"id": item["id"], "bucket": item.get("bucket"), "pred": ans,
            "gold": gold, "is_mc": is_mc, "correct": correct(ans, gold, is_mc)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--endpoints", required=True, help="model=url1,url2,... (round-robined)")
    p.add_argument("--out", required=True)
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "dummy"))
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=128)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--enable-thinking", action="store_true")
    a = p.parse_args()

    endpoints = {}
    for part in a.endpoints.split(";"):
        m, urls = part.split("=", 1)
        endpoints[m.strip()] = [u.strip() for u in urls.split(",") if u.strip()]
    extra_body = None if a.enable_thinking else {"chat_template_kwargs": {"enable_thinking": False}}
    client = Client(endpoints, a.api_key, a.temperature, a.top_p, a.max_tokens, extra_body)

    items = [json.loads(l) for l in open(a.data) if l.strip()]
    if a.limit:
        items = items[: a.limit]

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0, n_ok, n = time.time(), 0, 0
    with open(a.out, "w") as fo, futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        jobs = [ex.submit(run_item, it, a.model, client, a.seed) for it in items]
        for k, j in enumerate(futures.as_completed(jobs), 1):
            r = j.result()
            fo.write(json.dumps(r) + "\n")
            n += 1
            n_ok += r["correct"]
            if k % 250 == 0:
                print(f"  {k}/{len(items)}", file=sys.stderr)
    print(f"{a.model}: {100 * n_ok / n:.2f}  ({n_ok}/{n})   "
          f"wall-clock {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
