"""Uniform offline-vLLM evaluator for MMLU-Pro / SuperGPQA / GPQA-Diamond.

One driver so decoding + answer-extraction are IDENTICAL across benchmarks and
across the baseline vs. trained checkpoints. Matches training: thinking OFF,
greedy, boxed-letter answer.

Usage:
  python eval_bench.py --benchmark mmlupro   --model_path <HF> --tp 8 --limit 150 --output_file out.json
  python eval_bench.py --benchmark supergpqa --model_path <HF> --tp 8 --limit 150 --output_file out.json
  python eval_bench.py --benchmark gpqa      --model_path <HF> --tp 8               --output_file out.json
"""
import argparse
import glob
import json
import os
import random
import re

import datasets
import pandas
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

LETTERS = list("ABCDEFGHIJ")
INSTR = ("\nPlease reason step by step, and put your final answer option within "
         "\\boxed{}. Only put the option letter in the box, e.g. \\boxed{A}. "
         "There is only one correct answer.")


def extract_last_boxed(text):
    pattern = r'\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}'
    m = list(re.finditer(pattern, text))
    return m[-1].group(1) if m else None


def get_prediction(output):
    """Extract the chosen option letter from a model response (boxed preferred)."""
    out = output
    for sw in ["</s>", "<|im_end|>", "<|endoftext|>"]:
        if sw in out:
            out = out.split(sw)[0]
    boxed = extract_last_boxed(out)
    if boxed:
        mm = re.search(r"[A-J]", boxed)
        if mm:
            return mm.group(0)
    # fallback: last "answer is X" or last standalone letter in the tail
    tail = out[-400:]
    m = re.findall(r"(?:answer|option)\s*(?:is|:)?\s*\(?([A-J])\b", tail, re.I)
    if m:
        return m[-1].upper()
    m = re.findall(r"\b([A-J])\b", tail)
    if m:
        return m[-1]
    return None


def form_options(options):
    s = "Options are:\n"
    for opt, letter in zip(options, LETTERS):
        s += f"({letter}): {opt}\n"
    return s


def _snapshot_dir(repo):
    """Locate the newest local HF-hub cache snapshot for a dataset repo (offline)."""
    hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    base = os.path.join(hub, "datasets--" + repo.replace("/", "--"), "snapshots")
    snaps = sorted(glob.glob(os.path.join(base, "*")))
    if not snaps:
        raise FileNotFoundError(f"no cached snapshot for {repo} under {base}")
    return snaps[-1]


def build_mmlupro(limit):
    snap = _snapshot_dir("TIGER-Lab/MMLU-Pro")
    files = glob.glob(os.path.join(snap, "**", "test*.parquet"), recursive=True)
    ds = datasets.load_dataset("parquet", data_files=files, split="train")
    items = []
    for e in ds:
        if MMLU_CATS and e["category"] not in MMLU_CATS:
            continue
        items.append(dict(cat=e["category"], q=e["question"] + "\n" + form_options(e["options"]),
                          gold=e["answer"]))
    return items


def build_supergpqa(limit):
    snap = _snapshot_dir("m-a-p/SuperGPQA")
    files = glob.glob(os.path.join(snap, "**", "*.jsonl"), recursive=True)
    ds = datasets.load_dataset("json", data_files=files, split="train")
    items = []
    for e in ds:
        if SG_DISCIPLINES and e["discipline"] not in SG_DISCIPLINES:
            continue
        items.append(dict(cat=e["field"], discipline=e["discipline"], field=e["field"],
                          subfield=e.get("subfield"),
                          q=e["question"] + "\n" + form_options(e["options"]),
                          gold=e["answer_letter"]))
    return items


def build_gpqa(limit):
    src = GPQA_CSV or "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"
    df = pandas.read_csv(src)
    rng = random.Random(0)
    items = []
    for _, row in df.iterrows():
        choices = [row["Correct Answer"], row["Incorrect Answer 1"],
                   row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
        perm = rng.sample(range(4), 4)
        choices = [choices[i] for i in perm]
        gold = LETTERS[choices.index(row["Correct Answer"])]
        q = row["Question"] + "\n" + form_options(choices)
        items.append(dict(cat="gpqa_diamond", q=q, gold=gold))
    return items


BUILDERS = {"mmlupro": build_mmlupro, "supergpqa": build_supergpqa, "gpqa": build_gpqa}
GPQA_CSV = None  # set from --gpqa_csv
SG_DISCIPLINES = None  # set from --sg_disciplines; restrict SuperGPQA to these disciplines
MMLU_CATS = None       # set from --mmlu_categories; restrict MMLU-Pro to these categories


def subsample_per_cat(items, limit):
    if not limit:
        return items
    rng = random.Random(0)
    by_cat = {}
    for it in items:
        by_cat.setdefault(it["cat"], []).append(it)
    out = []
    for cat, lst in by_cat.items():
        rng.shuffle(lst)
        out.extend(lst[:limit])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=list(BUILDERS))
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="max questions per category (0=all)")
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--gpqa_csv", default=None, help="local path to gpqa_diamond.csv (offline)")
    ap.add_argument("--sg_disciplines", default=None,
                    help="comma-separated SuperGPQA disciplines to keep, e.g. 'Science,Economics,Medicine,Sociology' (per-cat = field)")
    ap.add_argument("--mmlu_categories", default=None,
                    help="comma-separated MMLU-Pro categories to keep, e.g. 'physics,chemistry,biology,math,economics,health'")
    ap.add_argument("--output_file", default="outputs.json")
    args = ap.parse_args()

    GPQA_CSV = args.gpqa_csv
    SG_DISCIPLINES = set(s.strip() for s in args.sg_disciplines.split(",")) if args.sg_disciplines else None
    MMLU_CATS = set(s.strip() for s in args.mmlu_categories.split(",")) if args.mmlu_categories else None

    tok = AutoTokenizer.from_pretrained(args.model_path)
    llm = LLM(model=args.model_path, tensor_parallel_size=args.tp)

    items = subsample_per_cat(BUILDERS[args.benchmark](args.limit), args.limit)
    print(f"{args.benchmark}: {len(items)} questions across "
          f"{len(set(i['cat'] for i in items))} categories")

    prompts = []
    for it in items:
        messages = [{"role": "user", "content": it["q"] + INSTR}]
        prompts.append(tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False))

    sp = SamplingParams(temperature=0, top_p=1, max_tokens=args.max_tokens)
    outputs = llm.generate(prompts, sp)

    per_cat = {}
    results = []
    for it, o in zip(items, outputs):
        text = o.outputs[0].text
        pred = get_prediction(text)
        ok = (pred == str(it["gold"]).strip().upper())
        per_cat.setdefault(it["cat"], [0, 0])[0 if ok else 1] += 1
        results.append(dict(cat=it["cat"], discipline=it.get("discipline"), field=it.get("field"),
                            subfield=it.get("subfield"),
                            gold=it["gold"], pred=pred, ok=ok, solution=text))

    with open(args.output_file, "w") as f:
        json.dump(results, f, indent=2)

    print("\n----- Accuracy Report (" + args.benchmark + ") -----")
    cat_acc = {}
    tot_c = tot_n = 0
    for cat in sorted(per_cat):
        c, w = per_cat[cat]
        n = c + w
        acc = c / n if n else 0.0
        cat_acc[cat] = acc
        tot_c += c
        tot_n += n
        print(f"{cat}: {c}/{n} -> {acc*100:.2f}%")
    micro = tot_c / tot_n if tot_n else 0.0
    macro = sum(cat_acc.values()) / len(cat_acc) if cat_acc else 0.0
    print(f"\nMICRO {args.benchmark}: {micro*100:.2f}%  ({tot_c}/{tot_n})")
    print(f"MACRO {args.benchmark}: {macro*100:.2f}%")
    # machine-readable summary line for easy grep
    print("SUMMARY_JSON " + json.dumps(dict(
        benchmark=args.benchmark, model=args.model_path, micro=micro, macro=macro,
        n=tot_n, per_cat={k: cat_acc[k] for k in cat_acc})))
