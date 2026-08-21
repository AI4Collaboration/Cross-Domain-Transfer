#!/bin/bash
#SBATCH --job-name=merge-1ep-gen
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/1epoch/merge-gen-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/1epoch/merge-gen-%j.err

# Generic FSDP->HF merge of a 1-epoch run's FINAL checkpoint.
#   sbatch --export=ALL,CKPT_ROOT=<.../qwen3-8b-...-1ep-JOBID> merge_1epoch_generic.sbatch
# Merges the step in latest_checkpointed_iteration.txt (fallback: highest global_step_*).
set -eo pipefail
REPO_ROOT="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner"
VENV_DIR="/storage/home/jiaruiliu/.venv-general-reasoner"
: "${CKPT_ROOT:?set CKPT_ROOT}"

export PATH="$VENV_DIR/bin:$HOME/.local/bin:$PATH"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
cd "$REPO_ROOT"

antlr_ver=$(python -c "import importlib.metadata as m; print(m.version('antlr4-python3-runtime'))" 2>/dev/null || echo none)
[[ "$antlr_ver" != "4.9.3" ]] && pip install --no-deps 'antlr4-python3-runtime==4.9.3' || true

STEP=""
[[ -f "$CKPT_ROOT/latest_checkpointed_iteration.txt" ]] && STEP=$(cat "$CKPT_ROOT/latest_checkpointed_iteration.txt" | tr -dc '0-9')
[[ -z "$STEP" ]] && STEP=$(ls -d "$CKPT_ROOT"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | tail -1)
[[ -z "$STEP" ]] && { echo "FATAL: no global_step_* under $CKPT_ROOT"; exit 1; }

SRC="$CKPT_ROOT/global_step_${STEP}/actor"
DST="$CKPT_ROOT/hf_step_${STEP}"
echo "=== merging global_step_${STEP} -> $DST ==="
[[ -d "$SRC" ]] || { echo "FATAL: missing $SRC"; exit 1; }
if [[ -f "$DST/config.json" && -n "$(ls $DST/*.safetensors 2>/dev/null)" ]]; then
    echo "already merged, nothing to do"; exit 0
fi
python -m verl.model_merger merge --backend fsdp --local_dir "$SRC" --target_dir "$DST"
echo "--- merged files ---"; ls -la "$DST" | grep -E "safetensors|config.json|tokenizer"
echo "MERGE DONE step ${STEP} -> $DST"
