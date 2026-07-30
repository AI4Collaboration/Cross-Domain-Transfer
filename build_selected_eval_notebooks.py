"""Build/refresh the selected-subset eval notebooks (NO subsampling) for the
1-epoch physics & chemistry checkpoints, adding results to the domain notebooks.

Eval tags read:
  baseline_sel, 1ep_phys_step25_sel, 1ep_chem_step25_sel
Scope:
  MMLU-Pro   -> categories: health, biology, economics, chemistry, math, physics (all Q)
  SuperGPQA  -> disciplines: Science, Economics, Medicine, Sociology (all Q; per-cat = field)
  GPQA       -> standard/main set if gpqa.json present in the tag dir (optional)

Emits + executes:
  eval_results/physics_1epoch_step25_selected_results.ipynb
  eval_results/chemistry_1epoch_step25_selected_results.ipynb
Run from the General-Reasoner repo root.
"""
import nbformat as nbf
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def build(domain, trained_tag, anchor, out_path):
    T = trained_tag
    cells = []
    cells.append(md(f"""# {domain.capitalize()} 1-epoch (step 25) — selected-subset eval (no subsampling)

Cross-domain transfer for the verifier-free **{domain}-MCQ GRPO** run (Qwen3-8B, 1 epoch, final `global_step_25`).

- **baseline_sel** = untrained Qwen3-8B
- **{T}** = {domain} 1-epoch final checkpoint

Decoding: thinking OFF, greedy, boxed-letter. **All examples in scope, no per-category subsampling.**
- **MMLU-Pro** (6 categories): health, biology, economics, chemistry, math, physics.
- **SuperGPQA** (4 disciplines): Science, Economics, Medicine, Sociology — per-`cat` = **field**; Science splits into Physics/Chemistry/Biology/Mathematics/Astronomy/…
- **GPQA**: standard/main set (shown if present).

In-domain anchor = **{anchor}** (MMLU-Pro category + SuperGPQA-Science field)."""))

    cells.append(code(f'''import json, glob, os
import pandas as pd
pd.set_option("display.width", 220)

MODELS = ["baseline_sel", "{T}"]
TRAINED = [m for m in MODELS if m != "baseline_sel"]
rows = []
for m in MODELS:
    for f in glob.glob(f"eval_results/{{m}}/*.json"):
        bench = os.path.splitext(os.path.basename(f))[0]
        for r in json.load(open(f)):
            rows.append(dict(model=m, benchmark=bench, cat=r["cat"],
                             field=r.get("field"), discipline=r.get("discipline"), ok=bool(r["ok"])))
df = pd.DataFrame(rows)
print("loaded", len(df), "graded answers  | benchmarks:", sorted(df.benchmark.unique()))
df.groupby(["benchmark","model"]).size().unstack("model")[MODELS]'''))

    cells.append(code(f'''def acc_table(sub, group_col):
    piv = sub.groupby([group_col, "model"])["ok"].mean().mul(100).unstack("model")[MODELS]
    piv["n"] = sub[sub.model=="baseline_sel"].groupby(group_col).size()
    for m in TRAINED:
        piv[f"d_{{m}}"] = piv[m] - piv["baseline_sel"]
    return piv.round(2)

def fmt(piv):
    out = piv.copy()
    for c in MODELS:
        out[c] = out[c].map(lambda x: f"{{x:.2f}}")
    for m in TRAINED:
        out[f"d_{{m}}"] = out[f"d_{{m}}"].map(lambda x: f"{{x:+.2f}}")
    return out'''))

    cells.append(md("## Table 1 — Overall accuracy per benchmark (micro, full in-scope sets)"))
    cells.append(code('present=[b for b in ["gpqa","mmlupro","supergpqa"] if b in df.benchmark.unique()]\nfmt(acc_table(df, "benchmark").loc[present])'))

    cells.append(md(f"## Table 2 — MMLU-Pro per-category (6 cats, sorted by delta)\nIn-domain anchor: **{anchor.lower()}**."))
    cells.append(code(f'''mm = df[df.benchmark=="mmlupro"].copy()
fmt(acc_table(mm, "cat").sort_values("d_{T}", ascending=False))'''))

    cells.append(md("## Table 3 — SuperGPQA by discipline (Science / Economics / Medicine / Sociology)"))
    cells.append(code(f'''sg = df[df.benchmark=="supergpqa"].copy()
fmt(acc_table(sg, "discipline").sort_values("d_{T}", ascending=False))'''))

    cells.append(md("## Table 4 — SuperGPQA **Science by field** (Physics/Chemistry/Biology/Math/…)"))
    cells.append(code(f'''sci = sg[sg.discipline=="Science"].copy()
fmt(acc_table(sci, "field").sort_values("d_{T}", ascending=False))'''))

    cells.append(md(f"## Table 5 — In-domain anchor: {anchor} (MMLU-Pro cat + SuperGPQA-Science field), pooled"))
    cells.append(code(f'''anchor = "{anchor}"
indom = pd.concat([
    mm[mm.cat==anchor.lower()],
    sci[sci.field==anchor],
])
rest = pd.concat([
    mm[mm.cat!=anchor.lower()],
    sci[sci.field!=anchor],
])
indom["g"]="In-domain ("+anchor+")"; rest["g"]="Rest (MMLU6+Science)"
fmt(acc_table(pd.concat([indom,rest]), "g"))'''))

    cells.append(md("## Bar chart — SuperGPQA Science: Δ by field"))
    cells.append(code(f'''import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
tt = acc_table(sci, "field").sort_values("d_{T}")
fig, ax = plt.subplots(figsize=(9,5)); y=range(len(tt))
ax.barh(list(y), tt["d_{T}"], color="tab:{('blue' if domain=='physics' else 'green')}")
ax.set_yticks(list(y)); ax.set_yticklabels([f"{{c}} (n={{int(n)}})" for c,n in zip(tt.index, tt["n"])])
ax.axvline(0,color="k",lw=0.8); ax.set_xlabel("Δ accuracy vs baseline (pts)")
ax.set_title("SuperGPQA Science — {domain}-only RL (1 epoch), Δ by field")
fig.tight_layout(); fig.savefig("eval_results/supergpqa_science_delta_{domain}_1ep_sel.png", dpi=120); plt.show()'''))

    cells.append(md(f"""## Summary

- **In-domain {domain}:** MMLU-Pro `{anchor.lower()}` category + SuperGPQA-Science `{anchor}` field (Tables 2, 4, 5).
- **No subsampling** — per-cell n shown in the `n` column.
- SuperGPQA note: some items are multi-select; single-boxed-letter format can induce long degenerate outputs, adding noise on those.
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
    build("physics", "1ep_phys_step25_sel", "Physics",
          "eval_results/physics_1epoch_step25_selected_results.ipynb")
    build("chemistry", "1ep_chem_step25_sel", "Chemistry",
          "eval_results/chemistry_1epoch_step25_selected_results.ipynb")
