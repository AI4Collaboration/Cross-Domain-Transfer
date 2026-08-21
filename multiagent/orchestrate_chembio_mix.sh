#!/bin/bash
# Idempotent monitor for the chembio-mix self-play run (job 236910). Safe every 10 min.
# When both output files are complete (38599 rows) -> rebuild+execute the comparison notebook,
# then git add+commit (submodule + parent).
set -uo pipefail
GR=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner
MA=$GR/multiagent
WORK=$MA/runs/orchestrate; mkdir -p "$WORK"
PY=/usr/bin/python3
EXPECTED=$(wc -l < "$MA/eval/all_buckets.jsonl")
JOB=236910
FILES="chembio_mix_self_cooperate chembio_mix_self_debate"

job_active(){ [[ -n "$1" ]] && squeue -j "$1" -h -o "%T" 2>/dev/null | grep -qE "RUNNING|PENDING|COMPLETING|CONFIGURING"; }

echo "===== chembio_mix_self $(date '+%F %T') ====="
echo "[job chembio_mix_self $JOB] $(job_active "$JOB" && echo RUNNING || echo done/absent)"
all=1
for f in $FILES; do
  r=$([[ -f "$MA/runs/$f.jsonl" ]] && wc -l <"$MA/runs/$f.jsonl" || echo 0)
  [[ "$r" -ge "$EXPECTED" ]] && s=DONE || { s="$r/$EXPECTED"; all=0; }
  echo "  $f: $s"
done

if [[ "$all" == "1" && ! -f "$WORK/.chembio_mix_self_notebook_done" ]]; then
  echo "=== both chembio_mix_self preds complete -> rebuilding + executing notebook ==="
  cd "$MA/analysis"
  $PY build_notebook.py \
    && $PY -m nbconvert --to notebook --execute --inplace \
         --ExecutePreprocessor.timeout=1800 debate_comparison.ipynb \
    && touch "$WORK/.chembio_mix_self_notebook_done" \
    && echo "NOTEBOOK REBUILT + EXECUTED (chembio_mix_self added) -> $MA/analysis/debate_comparison.ipynb" \
    || { echo "NOTEBOOK BUILD FAILED — check output above"; exit 0; }
  cd "$GR"
  git add multiagent/analysis/ multiagent/orchestrate_chembio_mix.sh
  git commit -q -m "Add chembio-mix self-play (self-cooperate/self-debate) to comparison notebook" \
    && echo "submodule commit: $(git rev-parse --short HEAD)"
  cd /storage/home/jiaruiliu/local/git-repos/cross-domain-transfer
  git add code/General-Reasoner
  git commit -q -m "Add chembio-mix self-play to comparison notebook" \
    && echo "parent commit: $(git rev-parse --short HEAD)"
else
  echo "notebook: preds_ready=$all done=$([[ -f "$WORK/.chembio_mix_self_notebook_done" ]] && echo yes || echo no)"
fi
echo "===== end chembio_mix_self ====="
