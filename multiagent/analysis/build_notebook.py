#!/usr/bin/env python3
"""Generate debate_comparison.ipynb (cooperate/debate/physics/chem/mixed comparison).
Run this to (re)create the notebook, then execute with nbconvert."""
import os

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

nb = new_notebook()
c = []

c.append(new_markdown_cell(
    "# Two-Expert Debate — method comparison\n\n"
    "Per-benchmark, per-subfield accuracy across methods, all apples-to-apples on the "
    "*same items* with the *same* Round-1 prompt (thinking-off, temp 0.7, top-p 0.95):\n\n"
    "| method | what it is |\n|---|---|\n"
    "| `physics_expert` | physics 1-epoch expert (`hf_step_25`), single Round-1 answer |\n"
    "| `chemistry_expert` | chemistry 1-epoch expert (`hf_step_25`), single Round-1 answer |\n"
    "| `biology_expert` | biology 1-epoch expert (final `hf_step`), single Round-1 answer |\n"
    "| `physchem_mix` | physics+chemistry 50/50 mixed-data 1-epoch model (`hf_step_51`), single Round-1 answer |\n"
    "| `physbio_mix` | physics+biology 50/50 mixed-data 1-epoch model, single Round-1 answer |\n"
    "| `chembio_mix` | chemistry+biology 50/50 mixed-data 1-epoch model, single Round-1 answer |\n"
    "| `physchem_cooperate` | two-expert physics+chemistry **cooperate** protocol, final answer |\n"
    "| `physchem_debate` | two-expert physics+chemistry **debate** protocol, final answer |\n"
    "| `physbio_cooperate` | two-expert physics+biology **cooperate** protocol, final answer |\n"
    "| `physbio_debate` | two-expert physics+biology **debate** protocol, final answer |\n"
    "| `chembio_cooperate` | two-expert chemistry+biology **cooperate** protocol, final answer |\n"
    "| `chembio_debate` | two-expert chemistry+biology **debate** protocol, final answer |\n"
    "| `physchem_mix_self_coop` | physchem-mix model **self-cooperate**: two independent samples of `hf_step_51` (served as mix-a/mix-b), final answer |\n"
    "| `physchem_mix_self_debate` | physchem-mix model **self-debate**: two independent samples of `hf_step_51` (served as mix-a/mix-b), final answer |\n"
    "| `physbio_mix_self_coop` | physbio-mix model **self-cooperate**: two independent samples served as a/b, final answer |\n"
    "| `physbio_mix_self_debate` | physbio-mix model **self-debate**: two independent samples served as a/b, final answer |\n"
    "| `chembio_mix_self_coop` | chembio-mix model **self-cooperate**: two independent samples served as a/b, final answer |\n"
    "| `chembio_mix_self_debate` | chembio-mix model **self-debate**: two independent samples served as a/b, final answer |\n\n"
    "The `physchem_mix_self_*` columns isolate the *protocol* effect from the *expert-diversity* effect: "
    "both agents share identical weights, so any gain over single-shot `physchem_mix` comes purely "
    "from multi-sample cooperate/debate, not from complementary specialists.\n\n"
    "Benchmarks: MMLU-Pro (all 14 categories), SuperGPQA (all disciplines), GPQA-Diamond. "
    "Best method per row is bolded/green. Source: `code/General-Reasoner/multiagent/runs/` + `eval/all_buckets.jsonl`."))

c.append(new_code_cell(
    "import sys, os\n"
    "MA = os.path.abspath(os.path.join(os.getcwd(), '..'))   # code/General-Reasoner/multiagent\n"
    "for p in (MA, os.getcwd()):\n"
    "    if p not in sys.path: sys.path.insert(0, p)\n"
    "import debate_compare as dc\n"
    "import pandas as pd, matplotlib.pyplot as plt\n"
    "df = dc.load_all()\n"
    "present = [m for m in dc.METHODS if m in df.columns]\n"
    "print('items:', len(df), '| methods present:', present)"))

c.append(new_markdown_cell("## Overall accuracy per benchmark"))
c.append(new_code_cell(
    "ov = dc.overall_table(df)\n"
    "ov.to_csv('table_overall.csv')\n"
    "dc.style(ov)"))

c.append(new_markdown_cell(
    "## Per-benchmark, by field\n"
    "Table (best method per row highlighted) + a sequential heatmap. CSVs saved alongside."))
c.append(new_code_cell(
    "for s in dc.SOURCES:\n"
    "    t = dc.table(df, s, 'field')\n"
    "    t.to_csv(f'table_{s}_field.csv')\n"
    "    print(f'--- {s} by field ({len(t)-1} fields) ---')\n"
    "    display(dc.style(t))\n"
    "    dc.heatmap(df, s, 'field', save=f'fig_{s}_field.png')\n"
    "    plt.show()"))

c.append(new_markdown_cell(
    "## Per-benchmark, by subfield (finest grain)\n"
    "SuperGPQA and GPQA carry a subfield; MMLU-Pro's finest grain is its category (= the field "
    "table above). Full subfield tables are written to CSV and displayed."))
c.append(new_code_cell(
    "for s in ['supergpqa', 'gpqa']:\n"
    "    t = dc.table(df, s, 'subfield')\n"
    "    t.to_csv(f'table_{s}_subfield.csv')\n"
    "    print(f'--- {s} by subfield ({len(t)-1} subfields) -> table_{s}_subfield.csv ---')\n"
    "    display(dc.style(t))"))

c.append(new_markdown_cell(
    "## Reading notes\n"
    "- The protocols (`cooperate`/`debate`) only differ from the experts on the **disagreement "
    "subset** (~8–10% of items); on the ~90% where both experts agree, all methods that use them "
    "collapse to the same answer, and jointly-wrong agreements are an unrecoverable ceiling.\n"
    "- Decoding here is temp 0.7 (not the greedy `eval_results/` 'sel' runs), so these numbers are "
    "self-consistent but not directly comparable to the earlier greedy tables.\n"
    "- `physics_only`/`chemistry_only` are Round-1 answers from the debate run, so they share items "
    "and prompt with `cooperate`/`debate` exactly."))

nb.cells = c
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debate_comparison.ipynb")
with open(out, "w") as f:
    nbf.write(nb, f)
print("wrote", out)
