#!/bin/bash
# Idempotent monitor for the cross-pair + physbio-mix-self protocol runs. Safe every 10 min.
# When all 6 output files are complete (38599 rows) -> rebuild+execute the comparison notebook,
# then git add+commit (submodule + parent). Prints per-file status each tick.
set -uo pipefail
GR=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner
MA=$GR/multiagent
WORK=$MA/runs/orchestrate; mkdir -p "$WORK"
PY=/usr/bin/python3
EXPECTED=$(wc -l < "$MA/eval/all_buckets.jsonl")

# jobid:tag  (for failure diagnosis)
JOBS="236677:physbio 236678:chembio 236679:physbio_mix_self"
FILES="physbio_cooperate physbio_debate chembio_cooperate chembio_debate physbio_mix_self_cooperate physbio_mix_self_debate"

job_active(){ [[ -n "$1" ]] && squeue -j "$1" -h -o "%T" 2>/dev/null | grep -qE "RUNNING|PENDING|COMPLETING|CONFIGURING"; }

echo "===== protocols $(date '+%F %T') ====="
for jt in $JOBS; do
  jid=${jt%%:*}; tag=${jt##*:}
  st=$(job_active "$jid" && echo RUNNING || echo done/absent)
  echo "[job $tag $jid] $st"
done
all=1
for f in $FILES; do
  r=$([[ -f "$MA/runs/$f.jsonl" ]] && wc -l <"$MA/runs/$f.jsonl" || echo 0)
  [[ "$r" -ge "$EXPECTED" ]] && s=DONE || { s="$r/$EXPECTED"; all=0; }
  echo "  $f: $s"
done

if [[ "$all" == "1" && ! -f "$WORK/.protocols_notebook_done" ]]; then
  echo "=== all 6 protocol preds complete -> rebuilding + executing notebook ==="
  cd "$MA/analysis"
  $PY build_notebook.py \
    && $PY -m nbconvert --to notebook --execute --inplace \
         --ExecutePreprocessor.timeout=1800 debate_comparison.ipynb \
    && touch "$WORK/.protocols_notebook_done" \
    && echo "NOTEBOOK REBUILT + EXECUTED (protocols added) -> $MA/analysis/debate_comparison.ipynb" \
    || { echo "NOTEBOOK BUILD FAILED — check output above"; exit 0; }
  # commit: submodule then parent (curated: analysis + the pair sbatch + this driver)
  cd "$GR"
  git add multiagent/analysis/ multiagent/submit_pair_debate.sbatch multiagent/orchestrate_protocols.sh
  git commit -q -m "Add physbio/chembio cooperate+debate and physbio-mix self-play to comparison notebook" \
    && echo "submodule commit: $(git rev-parse --short HEAD)"
  cd /storage/home/jiaruiliu/local/git-repos/cross-domain-transfer
  git add code/General-Reasoner
  git commit -q -m "Add physbio/chembio protocols + physbio-mix self-play to comparison notebook" \
    && echo "parent commit: $(git rev-parse --short HEAD)"
else
  echo "notebook: preds_ready=$all done=$([[ -f "$WORK/.protocols_notebook_done" ]] && echo yes || echo no)"
fi
echo "===== end protocols ====="
