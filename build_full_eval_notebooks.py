"""Build full-eval result notebooks (no subsampling) for the 1-epoch checkpoints.

Reads the *_full eval tags:
  baseline_full, 1ep_phys_step25_full, 1ep_chem_step25_full
- MMLU-Pro: full 12,032 (per `cat` = category)
- SuperGPQA: Science discipline only, full 9,838 (per `cat` = field: Physics/Chemistry/Biology/Math/...)
- GPQA: full 198

Emits + executes:
  eval_results/physics_1epoch_step25_full_results.ipynb
  eval_results/chemistry_1epoch_step25_full_results.ipynb
Run from the General-Reasoner repo root.
"""
import nbformat as nbf
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def build(domain, trained_tag, in_domain_cat, out_path):
    """domain: 'physics'|'chemistry'; trained_tag e.g. '1ep_phys_step25_full';
    in_domain_cat: MMLU-Pro category + SuperGPQA-Science field name to anchor on."""
    T = trained_tag
    cells = []
    cells.append(md(f"""# {domain.capitalize()} 1-epoch (step 25) — FULL eval (no subsampling)

Cross-domain transfer for the verifier-free **{domain}-MCQ GRPO** run (Qwen3-8B, 1 epoch, final `global_step_25`).

- **baseline** = untrained Qwen3-8B (`baseline_full`)
- **{T}** = {domain} 1-epoch final checkpoint

Decoding: thinking OFF, greedy, boxed-letter. **All examples, no per-category subsampling.**
- MMLU-Pro: full test (12,032), per `cat` = category.
- SuperGPQA: **Science discipline only, full (9,838)**, per `cat` = **field** (Physics/Chemistry/Biology/Mathematics/Astronomy/…).
- GPQA-Diamond: full (198).

In-domain anchor = **{in_domain_cat}** (MMLU-Pro category and SuperGPQA-Science field)."""))

    cells.append(code(f'''import json, glob, os
import pandas as pd
pd.set_option("display.width", 220)

MODELS = ["baseline_full", "{T}"]
TRAINED = [m for m in MODELS if m != "baseline_full"]
rows = []
for m in MODELS:
    for f in glob.glob(f"eval_results/{{m}}/*.json"):
        bench = os.path.splitext(os.path.basename(f))[0]
        for r in json.load(open(f)):
            rows.append(dict(model=m, benchmark=bench, cat=r["cat"],
                             field=r.get("field"), discipline=r.get("discipline"), ok=bool(r["ok"])))
df = pd.DataFrame(rows)
print("loaded", len(df), "graded answers")
df.groupby(["benchmark","model"]).size().unstack("model")[MODELS]'''))

    cells.append(code(f'''def acc_table(sub, group_col):
    piv = (sub.groupby([group_col, "model"])["ok"].mean().mul(100).unstack("model")[MODELS])
    piv["n"] = sub.groupby(group_col).size()
    for m in TRAINED:
        piv[f"d_{{m}}"] = piv[m] - piv["baseline_full"]
    return piv.round(2)

def fmt(piv):
    out = piv.copy()
    for c in MODELS:
        out[c] = out[c].map(lambda x: f"{{x:.2f}}")
    for m in TRAINED:
        out[f"d_{{m}}"] = out[f"d_{{m}}"].map(lambda x: f"{{x:+.2f}}")
    return out'''))

    cells.append(md("## Table 1 — Overall accuracy per benchmark (micro, full sets)"))
    cells.append(code('t1 = acc_table(df, "benchmark").loc[["gpqa","mmlupro","supergpqa"]]\nfmt(t1)'))

    cells.append(md(f"## Table 2 — In-domain vs rest (MMLU-Pro)\n`{in_domain_cat}` category vs all other MMLU-Pro categories pooled."))
    cells.append(code(f'''mm = df[df.benchmark=="mmlupro"].copy()
mm["group"] = mm["cat"].apply(lambda c: "{in_domain_cat}" if c=="{in_domain_cat.lower()}" else "Other MMLU-Pro")
t2 = acc_table(mm, "group")
fmt(t2)'''))

    cells.append(md("## Table 3 — SuperGPQA **Science by field** (sorted by delta)\nThe finer breakdown: Physics / Chemistry / Biology / Mathematics / Astronomy / Geology / …"))
    cells.append(code(f'''sg = df[df.benchmark=="supergpqa"].copy()
t3 = acc_table(sg, "cat").sort_values("d_{T}", ascending=False)
fmt(t3)'''))

    cells.append(md("## Table 4 — STEM vs Non-STEM (MMLU-Pro, full)"))
    cells.append(code(f'''STEM = {{"physics","chemistry","biology","math","engineering","computer science","health"}}
mm["group2"] = mm["cat"].apply(lambda c: "STEM" if c in STEM else "Non-STEM")
t4 = acc_table(mm, "group2").loc[["STEM","Non-STEM"]]
fmt(t4)'''))

    cells.append(md("## Table 5 — MMLU-Pro per-category (full, sorted by delta)"))
    cells.append(code(f'''t5 = acc_table(mm, "cat").sort_values("d_{T}", ascending=False)
t5d = fmt(t5); t5d.insert(0, "STEM?", ["yes" if c in STEM else "" for c in t5.index]); t5d'''))

    cells.append(md("## Bar chart — SuperGPQA Science: Δ by field"))
    cells.append(code(f'''import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
tt = acc_table(sg, "cat").sort_values("d_{T}")
fig, ax = plt.subplots(figsize=(9,5))
y = range(len(tt))
ax.barh(list(y), tt["d_{T}"], color="tab:{('blue' if domain=='physics' else 'green')}")
ax.set_yticks(list(y)); ax.set_yticklabels([f"{{c}} (n={{int(n)}})" for c,n in zip(tt.index, tt["n"])])
ax.axvline(0,color="k",lw=0.8); ax.set_xlabel("Δ accuracy vs baseline (pts)")
ax.set_title("SuperGPQA Science — {domain}-only RL (1 epoch), Δ by field")
fig.tight_layout(); fig.savefig("eval_results/supergpqa_science_delta_{domain}_1ep.png", dpi=120); plt.show()'''))

    cells.append(md(f"""## Summary

- **In-domain {domain}:** MMLU-Pro `{in_domain_cat}` category + SuperGPQA-Science `{in_domain_cat}` field (Tables 2, 3).
- **Full sets, no subsampling** — per-field n shown in the `n` column; SuperGPQA Science fields range from n=50 (Systems Science) to n=2845 (Physics).
- SuperGPQA note: some items are multi-select; the single-boxed-letter format can induce long degenerate outputs, adding noise on those.
"""))

    nb = nbf.v4.new_notebook(); nb["cells"] = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nbf.write(nb, out_path)
    nb2 = nbformat.read(out_path, as_version=4)
    ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(nb2, {"metadata": {"path": "."}})
    nbformat.write(nb2, out_path)
    print("built + executed", out_path)


if __name__ == "__main__":
    build("physics", "1ep_phys_step25_full", "Physics",
          "eval_results/physics_1epoch_step25_full_results.ipynb")
    build("chemistry", "1ep_chem_step25_full", "Chemistry",
          "eval_results/chemistry_1epoch_step25_full_results.ipynb")
