#!/usr/bin/env python3
"""Comparison analysis for the two-expert debate experiment.

Builds, per benchmark and per subfield, an accuracy table across methods:
    physics_only, chemistry_only, mixed, cooperate, debate, mix_cooperate, mix_debate

physics_only / chemistry_only are each expert's Round-1 answer (from the debate run,
so identical items + prompt as cooperate/debate); mixed is the mixed-dataset checkpoint
scored once with the same Round-1 prompt (runs/mix_preds.jsonl); cooperate/debate are the
two-expert (physics+chem) protocol finals; mix_cooperate/mix_debate are the SAME mixed
checkpoint served under two names (mix-a/mix-b) self-cooperating / self-debating. All are
apples-to-apples on the same items.

Data sources (code/General-Reasoner/multiagent/runs/):
    cooperate.jsonl (or cooperate.*.jsonl shards)  -> physics_only, chemistry_only, cooperate
    debate.jsonl    (or debate.*.jsonl shards)     -> debate
    mix_cooperate.jsonl / mix_debate.jsonl         -> mix_cooperate / mix_debate
    mix_preds.jsonl                                -> mixed
    ../eval/all_buckets.jsonl                       -> id -> source/field/subfield join
"""
import glob
import json
import os

import pandas as pd

from two_agent_debate import correct

MA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # code/General-Reasoner/multiagent
RUNS = os.path.join(MA, "runs")
EVAL = os.path.join(MA, "eval", "all_buckets.jsonl")

METHODS = ["base", "physics_expert", "chemistry_expert", "biology_expert",
           "physchem_mix", "physbio_mix", "chembio_mix",
           "physchem_cooperate", "physchem_debate",
           "physbio_cooperate", "physbio_debate",
           "chembio_cooperate", "chembio_debate",
           "physchem_mix_self_coop", "physchem_mix_self_debate",
           "physbio_mix_self_coop", "physbio_mix_self_debate",
           "chembio_mix_self_coop", "chembio_mix_self_debate"]
SOURCES = ["mmlupro", "supergpqa", "gpqa"]


def load_meta():
    meta = {}
    for line in open(EVAL):
        r = json.loads(line)
        meta[r["id"]] = {"source": r["source"], "field": r.get("field"),
                         "subfield": r.get("subfield") or r.get("field")}
    return meta


def _read(pattern, single):
    """Prefer the concatenated file; fall back to concatenating available shards."""
    p = os.path.join(RUNS, single)
    if os.path.exists(p) and os.path.getsize(p) > 0:
        return [json.loads(l) for l in open(p) if l.strip()]
    recs = []
    for f in sorted(glob.glob(os.path.join(RUNS, pattern))):
        recs += [json.loads(l) for l in open(f) if l.strip()]
    return recs


def _expert(rec, name):
    i = rec["agent_models"].index(name)
    return correct(rec["r1"][i]["ans"], rec["gold"], rec["is_mc"])


def load_all():
    """Per-item DataFrame: id, source, field, subfield, bucket + a 0/1 col per method.
    Methods with no data yet are simply absent (columns added only when present)."""
    meta = load_meta()
    coop = _read("cooperate.*.jsonl", "cooperate.jsonl")
    deb = _read("debate.*.jsonl", "debate.jsonl")
    # mix self-cooperate / self-debate: both agents are the mixed checkpoint served under
    # two names (mix-a/mix-b). Protocol records like coop/deb; join by id on final_correct.
    mix_coop = _read("mix_cooperate.*.jsonl", "mix_cooperate.jsonl")
    mix_deb = _read("mix_debate.*.jsonl", "mix_debate.jsonl")
    # cross-pair two-expert protocols + physbio-mix self-play (submit_pair_debate.sbatch)
    physbio_coop = _read("physbio_cooperate.*.jsonl", "physbio_cooperate.jsonl")
    physbio_deb = _read("physbio_debate.*.jsonl", "physbio_debate.jsonl")
    chembio_coop = _read("chembio_cooperate.*.jsonl", "chembio_cooperate.jsonl")
    chembio_deb = _read("chembio_debate.*.jsonl", "chembio_debate.jsonl")
    physbiomix_coop = _read("physbio_mix_self_cooperate.*.jsonl", "physbio_mix_self_cooperate.jsonl")
    physbiomix_deb = _read("physbio_mix_self_debate.*.jsonl", "physbio_mix_self_debate.jsonl")
    chembiomix_coop = _read("chembio_mix_self_cooperate.*.jsonl", "chembio_mix_self_cooperate.jsonl")
    chembiomix_deb = _read("chembio_mix_self_debate.*.jsonl", "chembio_mix_self_debate.jsonl")

    def _single(fname):   # single-model preds: id -> 0/1
        d = {}
        p = os.path.join(RUNS, fname)
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                d[r["id"]] = int(r["correct"])
        return d
    mix = _single("mix_preds.jsonl")
    base = _single("base_preds.jsonl")
    biology = _single("biology_preds.jsonl")       # biology 1-epoch single-domain expert
    physbio = _single("physbio_preds.jsonl")       # physics+biology 50/50 mixed-data model
    chembio = _single("chembio_preds.jsonl")       # chemistry+biology 50/50 mixed-data model

    rows = {}
    for rec in coop:
        i = rec["id"]
        m = meta.get(i, {})
        rows[i] = {"id": i, "source": m.get("source"), "field": m.get("field"),
                   "subfield": m.get("subfield"), "bucket": rec.get("bucket"),
                   "physics_expert": int(_expert(rec, "physics-expert")),
                   "chemistry_expert": int(_expert(rec, "chemistry-expert")),
                   "physchem_cooperate": int(rec["final_correct"])}
    for rec in deb:
        if rec["id"] in rows:
            rows[rec["id"]]["physchem_debate"] = int(rec["final_correct"])
    for rec in mix_coop:
        if rec["id"] in rows:
            rows[rec["id"]]["physchem_mix_self_coop"] = int(rec["final_correct"])
    for rec in mix_deb:
        if rec["id"] in rows:
            rows[rec["id"]]["physchem_mix_self_debate"] = int(rec["final_correct"])
    for i, v in mix.items():
        if i in rows:
            rows[i]["physchem_mix"] = v
    for i, v in base.items():
        if i in rows:
            rows[i]["base"] = v
    for name, d in (("biology_expert", biology), ("physbio_mix", physbio),
                    ("chembio_mix", chembio)):
        for i, v in d.items():
            if i in rows:
                rows[i][name] = v
    for col, recs in (("physbio_cooperate", physbio_coop), ("physbio_debate", physbio_deb),
                      ("chembio_cooperate", chembio_coop), ("chembio_debate", chembio_deb),
                      ("physbio_mix_self_coop", physbiomix_coop),
                      ("physbio_mix_self_debate", physbiomix_deb),
                      ("chembio_mix_self_coop", chembiomix_coop),
                      ("chembio_mix_self_debate", chembiomix_deb)):
        for rec in recs:
            if rec["id"] in rows:
                rows[rec["id"]][col] = int(rec["final_correct"])
    return pd.DataFrame(rows.values())


def _present_methods(df):
    return [m for m in METHODS if m in df.columns]


def table(df, source, grain="subfield"):
    """Accuracy (%) per `grain` (subfield|field) for one benchmark, cols = methods, + n.
    Rows sorted by n desc; an ALL row appended."""
    d = df[df.source == source]
    meth = _present_methods(df)
    g = d.groupby(grain)
    out = (g[meth].mean() * 100)
    out["n"] = g.size()
    out = out.sort_values("n", ascending=False)
    tot = d[meth].mean() * 100
    tot["n"] = len(d)
    out.loc["ALL"] = tot
    cols = meth + ["n"]
    return out[cols].round(1)


def overall_table(df):
    """One row per benchmark, accuracy (%) per method + n."""
    meth = _present_methods(df)
    recs = []
    for s in SOURCES:
        d = df[df.source == s]
        if not len(d):
            continue
        row = {"benchmark": s, "n": len(d)}
        row.update({m: round(d[m].mean() * 100, 1) for m in meth})
        recs.append(row)
    return pd.DataFrame(recs).set_index("benchmark")[["n"] + meth]


def style(t):
    """Styler: bold+green the best method per row; format accuracies to 1 dp, n as int."""
    meth = [m for m in METHODS if m in t.columns]
    return (t.style
            .highlight_max(subset=meth, axis=1, props="font-weight:bold;background-color:#cfe8cf")
            .format("{:.1f}", subset=meth).format("{:.0f}", subset=["n"]))


def heatmap(df, source, grain="field", save=None):
    """Sequential single-hue heatmap (accuracy = magnitude) of methods x `grain`."""
    import matplotlib.pyplot as plt
    import numpy as np
    t = table(df, source, grain)
    meth = [m for m in METHODS if m in t.columns]
    data = t[meth].values.astype(float)
    vmax = max(60.0, np.nanmax(data))
    fig, ax = plt.subplots(figsize=(1.5 * len(meth) + 2.5, 0.42 * len(t) + 1.2))
    im = ax.imshow(data, cmap="Blues", aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(meth)))
    ax.set_xticklabels(meth, rotation=30, ha="right")
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{i}  (n={int(n)})" for i, n in zip(t.index, t["n"])])
    for r in range(data.shape[0]):
        for c in range(data.shape[1]):
            v = data[r, c]
            if not np.isnan(v):
                ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 * vmax else "#222")
    ax.set_title(f"{source} — accuracy (%) by {grain}")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="accuracy %")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=130, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    df = load_all()
    print("loaded", len(df), "items; methods present:", _present_methods(df))
    print("\n=== OVERALL per benchmark ===")
    print(overall_table(df).to_string())
    for s in SOURCES:
        print(f"\n=== {s} by field ===")
        print(table(df, s, "field").to_string())
