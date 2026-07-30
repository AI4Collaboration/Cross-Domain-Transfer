"""Manual data-quality audit for the OpenSciReasoning-Physics-20K verl run.

Checks, independent of the provider-shipped contamination gate:
  (1) Data leakage:
      1a. internal train (19,800) vs val (200) exact + near-duplicate stems
      1b. external eval benchmarks (GPQA-diamond physics, MMLU-Pro physics,
          SuperGPQA physics) vs the 20k training stems (exact + near-dup)
  (2) Per-example format sanity + answer-in-prompt leakage on ALL 20k rows.

Near-dup uses word 5-shingle Jaccard with a rare-shingle inverted index so we
only compare plausibly-similar pairs. No third-party fuzzy libs required.
"""
import os, re, json, glob, hashlib, sys
from collections import defaultdict
import pandas as pd

DATA = "/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer"
TRAIN = f"{DATA}/opensci-physics/train.parquet"
VAL   = f"{DATA}/opensci-physics/test.parquet"
JSONL = f"{DATA}/OpenSciReasoning-Physics-20K/physics_20000.jsonl"
GPQA  = f"{DATA}/eval_data/gpqa_diamond.csv"
MMLU  = glob.glob(f"{DATA}/eval_data/hf_cache/hub/datasets--TIGER-Lab--MMLU-Pro/snapshots/*/data/test-*.parquet")[0]
SGPQA = glob.glob(f"{DATA}/eval_data/hf_cache/hub/datasets--m-a-p--SuperGPQA/snapshots/*/SuperGPQA-all.jsonl")[0]

OPTION_RE = re.compile(r"^\s*([A-J])\s*[:.\)]\s+", re.M)
INSTRUCTION_MARKERS = [
    "solve the following problem",
    "make sure to put the answer",
    "please reason step by step",
    "put your final answer within",
    "put the answer (and only answer)",
]

def norm(text):
    """Aggressive normalization for matching: lowercase, drop latex/markup,
    keep only alphanumerics collapsed to single spaces."""
    t = text.lower()
    t = re.sub(r"\\[a-z]+", " ", t)      # latex commands
    t = re.sub(r"[^a-z0-9]+", " ", t)    # punctuation, symbols
    return re.sub(r"\s+", " ", t).strip()

def extract_stem_and_options(content):
    """Split a physics-20k prompt into (stem_text, {letter: option_text}).
    Stem = everything before the first 'A:' option, minus instruction lines."""
    m = OPTION_RE.search(content)
    if m:
        stem_raw = content[:m.start()]
        opts_raw = content[m.start():]
    else:
        stem_raw, opts_raw = content, ""
    # strip instruction boilerplate lines from stem
    lines = []
    for ln in stem_raw.splitlines():
        low = ln.strip().lower()
        if any(mk in low for mk in INSTRUCTION_MARKERS):
            continue
        lines.append(ln)
    stem = "\n".join(lines).strip()
    # parse options
    opts = {}
    matches = list(OPTION_RE.finditer(opts_raw))
    for i, mm in enumerate(matches):
        letter = mm.group(1)
        start = mm.end()
        end = matches[i+1].start() if i+1 < len(matches) else len(opts_raw)
        opts[letter] = opts_raw[start:end].strip()
    return stem, opts

def shingles(normtext, k=5):
    w = normtext.split()
    if len(w) < k:
        return frozenset([" ".join(w)]) if w else frozenset()
    return frozenset(" ".join(w[i:i+k]) for i in range(len(w)-k+1))

# ---------- near-dup engine ----------
class NearDup:
    """Inverted index over rare shingles of a reference corpus."""
    def __init__(self, ref_stems):
        self.ref = ref_stems                       # list of (id, normtext, shingleset)
        self.index = defaultdict(list)             # shingle -> [ref_idx]
        df = defaultdict(int)
        for i, (_, _, sh) in enumerate(ref_stems):
            for s in sh:
                df[s] += 1
        # index each ref doc by its rarest ~12 shingles to bound postings
        for i, (_, _, sh) in enumerate(ref_stems):
            if not sh:
                continue
            rare = sorted(sh, key=lambda s: df[s])[:12]
            for s in rare:
                self.index[s].append(i)

    def query(self, sh):
        cands = set()
        for s in sh:
            cands.update(self.index.get(s, ()))
        best, best_j = None, 0.0
        for ci in cands:
            rsh = self.ref[ci][2]
            if not rsh or not sh:
                continue
            j = len(sh & rsh) / len(sh | rsh)
            if j > best_j:
                best_j, best = j, ci
        return best, best_j

def load_train_val():
    tr = pd.read_parquet(TRAIN); te = pd.read_parquet(VAL)
    def rows(df):
        out = []
        for _, r in df.iterrows():
            content = r["prompt"][0]["content"]
            gold = r["reward_model"]["ground_truth"]
            ei = r["extra_info"]
            out.append({"content": content, "gold": gold,
                        "src_id": ei.get("source_row_id"), "index": ei.get("index")})
        return out
    return rows(tr), rows(te)

# =====================================================================
def main():
    print("Loading train/val parquet ...", flush=True)
    train, val = load_train_val()
    print(f"train={len(train)} val={len(val)}")

    # precompute stems/options/shingles
    def enrich(rows):
        for r in rows:
            stem, opts = extract_stem_and_options(r["content"])
            r["stem"] = stem; r["opts"] = opts
            r["nstem"] = norm(stem)
            r["ninput"] = norm(r["content"])
            r["sh"] = shingles(r["nstem"])
    enrich(train); enrich(val)

    report = {}

    # ---------- (2) FORMAT + ANSWER-LEAK on all train ----------
    print("\n=== (2) FORMAT SANITY + ANSWER LEAKAGE (train 19,800) ===", flush=True)
    fmt = {"no_options": [], "gold_not_in_opts": [], "noncontiguous_opts": [],
           "too_few_opts": [], "no_instruction": [], "empty_stem": [],
           "dup_option_text": []}
    leak = {"boxed_gold_in_stem": [], "answer_is_phrase": [], "marked_correct": [],
            "gold_letter_called_out": []}
    boxed_re = re.compile(r"\\boxed\{\s*([A-J])\s*\}")
    ans_is_re = re.compile(r"\b(the )?(correct )?answer(\s+to.*?)?\s+is\b", re.I)
    marked_re = re.compile(r"\((correct|right|answer|true)\)", re.I)
    for i, r in enumerate(train):
        opts, gold, stem = r["opts"], r["gold"], r["stem"]
        letters = sorted(opts.keys())
        if not opts:
            fmt["no_options"].append(i)
        else:
            if gold not in opts:
                fmt["gold_not_in_opts"].append(i)
            if len(opts) < 2:
                fmt["too_few_opts"].append(i)
            expected = [chr(ord('A')+k) for k in range(len(letters))]
            if letters != expected:
                fmt["noncontiguous_opts"].append(i)
            texts = [norm(v) for v in opts.values() if norm(v)]
            if len(texts) != len(set(texts)):
                fmt["dup_option_text"].append(i)
        low = r["content"].lower()
        if not any(mk in low for mk in INSTRUCTION_MARKERS):
            fmt["no_instruction"].append(i)
        if not stem.strip():
            fmt["empty_stem"].append(i)
        # answer leakage: only look at the STEM (before options)
        bm = boxed_re.search(r["stem"])
        if bm and bm.group(1) == gold:
            leak["boxed_gold_in_stem"].append(i)
        if ans_is_re.search(stem):
            leak["answer_is_phrase"].append(i)
        # marked-correct annotation on the gold option specifically
        if gold in opts and marked_re.search(opts[gold]):
            leak["marked_correct"].append(i)
        # explicit "option D is correct" style call-out of the gold letter in stem
        if re.search(rf"\boption\s+{gold}\b", stem, re.I) or re.search(rf"\b{gold}\)\s*is\s+correct", stem, re.I):
            leak["gold_letter_called_out"].append(i)

    for k, v in fmt.items():
        print(f"  FORMAT {k:22s}: {len(v)}" + (f"  e.g. idx {v[:5]}" if v else ""))
    for k, v in leak.items():
        print(f"  LEAK   {k:22s}: {len(v)}" + (f"  e.g. idx {v[:5]}" if v else ""))
    report["format"] = {k: len(v) for k, v in fmt.items()}
    report["answer_leak"] = {k: len(v) for k, v in leak.items()}
    report["_leak_examples"] = {k: v[:5] for k, v in leak.items() if v}
    report["_fmt_examples"] = {k: v[:5] for k, v in fmt.items() if v}

    # option-letter distribution (sanity: should be spread across A-J)
    from collections import Counter
    dist = Counter(r["gold"] for r in train)
    print("  gold-letter distribution:", dict(sorted(dist.items())))
    report["gold_distribution"] = dict(sorted(dist.items()))

    # ---------- (1a) internal train/val leakage ----------
    print("\n=== (1a) INTERNAL train vs val leakage ===", flush=True)
    train_ninput = defaultdict(list)
    train_nstem  = defaultdict(list)
    for i, r in enumerate(train):
        train_ninput[r["ninput"]].append(i)
        train_nstem[r["nstem"]].append(i)
    exact_input = [j for j, r in enumerate(val) if r["ninput"] in train_ninput]
    exact_stem  = [j for j, r in enumerate(val) if r["nstem"] in train_nstem]
    print(f"  val rows with EXACT normalized-input match in train: {len(exact_input)}/200")
    print(f"  val rows with EXACT normalized-STEM  match in train: {len(exact_stem)}/200")
    nd = NearDup([(i, r["nstem"], r["sh"]) for i, r in enumerate(train)])
    near = []
    for j, r in enumerate(val):
        ci, jac = nd.query(r["sh"])
        if jac >= 0.6 and j not in exact_stem:
            near.append((j, ci, round(jac, 3)))
    near.sort(key=lambda x: -x[2])
    print(f"  val rows with NEAR-dup stem (Jaccard>=0.6, not exact): {len(near)}")
    for j, ci, jac in near[:10]:
        print(f"     val[{j}] ~ train[{ci}] J={jac}")
    report["internal"] = {"exact_input": len(exact_input), "exact_stem": len(exact_stem),
                          "near_dup_0.6": len(near),
                          "near_examples": [(j, ci, jac) for j, ci, jac in near[:10]]}

    # ---------- (1b) external benchmark leakage ----------
    print("\n=== (1b) EXTERNAL benchmark leakage into train (20k) ===", flush=True)
    all_train = train + val   # the full 20k is the training pool the model saw
    nd_all = NearDup([(i, r["nstem"], r["sh"]) for i, r in enumerate(all_train)])
    train_all_nstem = defaultdict(list)
    for i, r in enumerate(all_train):
        train_all_nstem[r["nstem"]].append(i)

    def check_external(name, questions):
        qs = [norm(q) for q in questions if isinstance(q, str) and q.strip()]
        exact = sum(1 for q in qs if q in train_all_nstem)
        hi = []; med = 0
        for q in qs:
            sh = shingles(q)
            ci, jac = nd_all.query(sh)
            if jac >= 0.8: hi.append((jac, ci))
            elif jac >= 0.6: med += 1
        print(f"  {name}: n={len(qs)}  exact_stem={exact}  nearJ>=0.8={len(hi)}  0.6<=J<0.8={med}")
        for jac, ci in sorted(hi, reverse=True)[:5]:
            print(f"     high-sim J={round(jac,3)} -> train[{ci}]")
        return {"n": len(qs), "exact": exact, "near_0.8": len(hi), "near_0.6": med,
                "examples": [(round(j,3), c) for j, c in sorted(hi, reverse=True)[:5]]}

    ext = {}
    # GPQA diamond -> physics subset
    g = pd.read_csv(GPQA)
    dcol = "High-level domain"
    gp = g[g[dcol].astype(str).str.contains("Physics", case=False, na=False)] if dcol in g else g
    ext["GPQA-diamond(physics)"] = check_external("GPQA-diamond(physics)", list(gp["Question"]))
    ext["GPQA-diamond(ALL)"] = check_external("GPQA-diamond(ALL)", list(g["Question"]))
    # MMLU-Pro physics
    mm = pd.read_parquet(MMLU)
    mmp = mm[mm["category"] == "physics"]
    ext["MMLU-Pro(physics)"] = check_external("MMLU-Pro(physics)", list(mmp["question"]))
    # SuperGPQA physics (field == Physics)
    sg = [json.loads(l) for l in open(SGPQA)]
    sgp = [d for d in sg if str(d.get("field", "")).lower() == "physics"]
    print(f"  (SuperGPQA physics-field rows: {len(sgp)})")
    ext["SuperGPQA(physics)"] = check_external("SuperGPQA(physics)", [d["question"] for d in sgp])
    report["external"] = ext

    os.makedirs("audit_out", exist_ok=True)
    with open("audit_out/audit_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print("\nSaved audit_out/audit_report.json")

if __name__ == "__main__":
    main()
