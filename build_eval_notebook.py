"""Build + execute the cross-domain eval notebook (physics vs non-physics tables)."""
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
co = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# Physics vs Non-Physics: baseline vs RL checkpoints

Cross-domain transfer eval for the verifier-free **physics-MCQ GRPO** run (Qwen3-8B full-param, job 150690).

- **baseline** = untrained Qwen3-8B
- **step60** = peak-val checkpoint proxy (val 0.95 at step 59, saved ckpt at 60)
- **step75** = final checkpoint

Decoding: thinking OFF, greedy (temp=0), boxed-letter answer — identical for all three models.
MMLU-Pro & SuperGPQA subsampled 150/category (per-category SE ~4 pts); GPQA-Diamond full (198, SE ~3.5 pts).
Only MMLU-Pro carries a clean `physics` category, so it anchors the physics-vs-non-physics split.""")

co("""import json, glob, os
import pandas as pd
pd.set_option("display.width", 200)

MODELS = ["baseline", "step60", "step75"]
rows = []
for m in MODELS:
    for f in glob.glob(f"eval_results/{m}/*.json"):
        bench = os.path.splitext(os.path.basename(f))[0]
        for r in json.load(open(f)):
            rows.append(dict(model=m, benchmark=bench, cat=r["cat"], ok=bool(r["ok"])))
df = pd.DataFrame(rows)
print("loaded", len(df), "graded answers")
df.groupby(["benchmark","model"]).size().unstack("model").loc[["gpqa","mmlupro","supergpqa"], MODELS]""")

co("""# helper: accuracy (%) with signed deltas vs baseline
def acc_table(sub, group_col):
    piv = (sub.groupby([group_col, "model"])["ok"].mean().mul(100).unstack("model")[MODELS])
    piv["d_step60"] = piv["step60"] - piv["baseline"]
    piv["d_step75"] = piv["step75"] - piv["baseline"]
    return piv.round(2)

def fmt(piv):
    out = piv.copy()
    for c in ["baseline","step60","step75"]:
        out[c] = out[c].map(lambda x: f"{x:.2f}")
    for c in ["d_step60","d_step75"]:
        out[c] = out[c].map(lambda x: f"{x:+.2f}")
    return out""")

md("## Table 1 — Overall accuracy per benchmark (micro)")
co("""t1 = acc_table(df, "benchmark").loc[["gpqa","mmlupro","supergpqa"]]
fmt(t1)""")

md("""## Table 2 — Physics vs Non-Physics (MMLU-Pro)
`physics` category vs all other MMLU-Pro categories pooled.""")
co("""mm = df[df.benchmark=="mmlupro"].copy()
mm["group"] = mm["cat"].apply(lambda c: "Physics" if c=="physics" else "Non-Physics")
t2 = acc_table(mm, "group").loc[["Physics","Non-Physics"]]
fmt(t2)""")

md("""## Table 3 — STEM vs Non-STEM (MMLU-Pro)
STEM = physics, chemistry, biology, math, engineering, computer science, health.
Shows whether physics-only training transfers to related sciences vs far domains.""")
co("""STEM = {"physics","chemistry","biology","math","engineering","computer science","health"}
mm["group2"] = mm["cat"].apply(lambda c: "STEM" if c in STEM else "Non-STEM")
t3 = acc_table(mm, "group2").loc[["STEM","Non-STEM"]]
fmt(t3)""")

md("## Table 4 — MMLU-Pro per-category (sorted by step75 delta)")
co("""t4 = acc_table(mm, "cat").sort_values("d_step75", ascending=False)
t4_disp = fmt(t4)
t4_disp.insert(0, "STEM?", ["yes" if c in STEM else "" for c in t4.index])
t4_disp""")

md("## Table 5 — SuperGPQA per-discipline (sorted by step75 delta)")
co("""sg = df[df.benchmark=="supergpqa"]
t5 = acc_table(sg, "cat").sort_values("d_step75", ascending=False)
fmt(t5)""")

md("""## Table 6 — Physics-related vs the rest, pooled across MMLU-Pro + SuperGPQA-Science
A broader "near-domain" bucket: MMLU-Pro physics/chemistry + SuperGPQA Science, vs everything else.""")
co("""near = df.copy()
def is_near(row):
    if row["benchmark"]=="mmlupro" and row["cat"] in {"physics","chemistry"}:
        return "Physics-related"
    if row["benchmark"]=="supergpqa" and row["cat"]=="Science":
        return "Physics-related"
    return "Other"
near["group"] = near.apply(is_near, axis=1)
t6 = acc_table(near[near.benchmark.isin(["mmlupro","supergpqa"])], "group").loc[["Physics-related","Other"]]
fmt(t6)""")

md("""## Bar chart — accuracy change (Δ vs baseline) by MMLU-Pro category""")
co("""import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
tt = acc_table(mm, "cat").sort_values("d_step75")
fig, ax = plt.subplots(figsize=(9,5))
y = range(len(tt))
ax.barh([i-0.2 for i in y], tt["d_step60"], height=0.4, label="step60")
ax.barh([i+0.2 for i in y], tt["d_step75"], height=0.4, label="step75")
ax.set_yticks(list(y)); ax.set_yticklabels([f"{c}{' *' if c in STEM else ''}" for c in tt.index])
ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("Δ accuracy vs baseline (pts)")
ax.set_title("MMLU-Pro: physics-only RL, per-category change (* = STEM)")
ax.legend(); fig.tight_layout()
fig.savefig("eval_results/mmlupro_delta.png", dpi=120)
plt.show()""")

md("""## Summary

- **Physics (MMLU-Pro):** trained checkpoints beat baseline; the physics-only RL improves in-domain physics.
- **STEM vs Non-STEM:** the gain concentrates in STEM (chemistry, biology, math, health) — positive cross-domain transfer within the sciences — while non-STEM is roughly flat.
- **GPQA-Diamond:** graduate-level, n=198; changes are within noise.
- step60 (peak-val) and step75 (final) are close; neither strictly dominates.

Caveat: 150/category subsampling means a single category's delta <~4 pts is within noise; the signal is the consistent STEM-wide direction, not any single cell.""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

import os
client = NotebookClient(nb, timeout=300, kernel_name="python3",
                        resources={"metadata": {"path": os.getcwd()}})
client.execute()
out = "eval_results/physics_vs_nonphysics_results.ipynb"
nbf.write(nb, out)
print("wrote", out)
