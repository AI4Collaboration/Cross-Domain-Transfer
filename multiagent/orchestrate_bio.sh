#!/bin/bash
# Idempotent orchestrator for the biology + bio-mix pipeline. Safe to run every 5 min.
# Per model: training done -> merge final ckpt -> score on all_buckets -> <model>_preds.jsonl.
# When all 3 preds exist -> rebuild + execute the debate comparison notebook (once).
# State/markers in runs/orchestrate/. Prints a one-line status per model each tick.
set -uo pipefail
GR=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner
MA=$GR/multiagent
CKROOT=/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/checkpoints/1epoch
WORK=$MA/runs/orchestrate; mkdir -p "$WORK"
PY=/usr/bin/python3
EXPECTED=$(wc -l < "$MA/eval/all_buckets.jsonl")   # a preds file is complete only at this many rows

# name  train_jobid  ckpt_dirname  preds_name
MODELS=(
  "biology 235628 qwen3-8b-bio-mcq-1ep-235628 biology_preds.jsonl"
  "physbio 235631 qwen3-8b-physbio-mcq-1ep-235631 physbio_preds.jsonl"
  "chembio 235632 qwen3-8b-chembio-mcq-1ep-235632 chembio_preds.jsonl"
)

job_active(){ [[ -n "$1" ]] && squeue -j "$1" -h -o "%T" 2>/dev/null | grep -qE "RUNNING|PENDING|COMPLETING|CONFIGURING"; }
latest_step(){
  local r="$1" s=""
  [[ -f "$r/latest_checkpointed_iteration.txt" ]] && s=$(tr -dc '0-9' <"$r/latest_checkpointed_iteration.txt")
  [[ -z "$s" ]] && s=$(ls -d "$r"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | tail -1)
  echo "$s"
}

echo "===== orchestrate $(date '+%F %T') ====="
for spec in "${MODELS[@]}"; do
  set -- $spec; name=$1; tjob=$2; ckdir=$3; preds=$4
  root="$CKROOT/$ckdir"; predpath="$MA/runs/$preds"

  rows=$([[ -f "$predpath" ]] && wc -l <"$predpath" || echo 0)
  if [[ "$rows" -ge "$EXPECTED" ]]; then echo "[$name] DONE eval ($rows rows)"; continue; fi
  if job_active "$tjob"; then echo "[$name] training $tjob active"; continue; fi

  step=$(latest_step "$root")
  if [[ -z "$step" ]]; then echo "[$name] WARN training ended, no checkpoint under $root"; continue; fi
  hf="$root/hf_step_${step}"

  if [[ -f "$hf/config.json" && -n "$(ls "$hf"/*.safetensors 2>/dev/null)" ]]; then
    em="$WORK/.eval.$name"; ejid=$([[ -f "$em" ]] && cat "$em" || echo "")
    if job_active "$ejid"; then echo "[$name] eval $ejid running"; continue; fi
    jid=$(sbatch --parsable --export=ALL,MODEL_PATH="$hf",MODEL_NAME="$name",OUT="runs/$preds" "$MA/submit_single_eval.sbatch")
    echo "$jid" > "$em"; echo "[$name] submitted EVAL $jid (model hf_step_${step})"; continue
  fi

  mm="$WORK/.merge.$name"; mjid=$([[ -f "$mm" ]] && cat "$mm" || echo "")
  if job_active "$mjid"; then echo "[$name] merge $mjid running"; continue; fi
  jid=$(sbatch --parsable --export=ALL,CKPT_ROOT="$root" "$GR/merge_1epoch_generic.sbatch")
  echo "$jid" > "$mm"; echo "[$name] submitted MERGE $jid (global_step_${step})"
done

# Final stage: all three preds COMPLETE -> rebuild + execute notebook once.
allpreds=1
for p in biology_preds.jsonl physbio_preds.jsonl chembio_preds.jsonl; do
  r=$([[ -f "$MA/runs/$p" ]] && wc -l <"$MA/runs/$p" || echo 0)
  [[ "$r" -ge "$EXPECTED" ]] || allpreds=0
done
if [[ "$allpreds" == "1" && ! -f "$WORK/.notebook_done" ]]; then
  echo "=== all 3 preds present -> rebuilding + executing notebook ==="
  cd "$MA/analysis"
  $PY build_notebook.py \
    && $PY -m nbconvert --to notebook --execute --inplace \
         --ExecutePreprocessor.timeout=1800 debate_comparison.ipynb \
    && touch "$WORK/.notebook_done" \
    && echo "NOTEBOOK REBUILT + EXECUTED -> $MA/analysis/debate_comparison.ipynb" \
    || echo "NOTEBOOK BUILD FAILED — check output above"
else
  echo "notebook: preds_ready=$allpreds done=$([[ -f "$WORK/.notebook_done" ]] && echo yes || echo no)"
fi
echo "===== end orchestrate ====="
