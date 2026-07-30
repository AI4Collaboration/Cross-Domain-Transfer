#!/bin/bash
#SBATCH --job-name=merge-phys-1ep
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/1epoch/merge-phys-1ep-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/1epoch/merge-phys-1ep-%j.err

# Merge FSDP-sharded verl checkpoints (1-epoch physics run 155301) -> HuggingFace format for eval.
set -eo pipefail
REPO_ROOT="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner"
VENV_DIR="/storage/home/jiaruiliu/.venv-general-reasoner"
CKPT_ROOT="/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/checkpoints/1epoch/qwen3-8b-physics-mcq-1ep-155301"

export PATH="$VENV_DIR/bin:$HOME/.local/bin:$PATH"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
cd "$REPO_ROOT"

antlr_ver=$(python -c "import importlib.metadata as m; print(m.version('antlr4-python3-runtime'))" 2>/dev/null || echo none)
[[ "$antlr_ver" != "4.9.3" ]] && pip install --no-deps 'antlr4-python3-runtime==4.9.3' || true

for STEP in 20 25; do
    SRC="$CKPT_ROOT/global_step_${STEP}/actor"
    DST="$CKPT_ROOT/hf_step_${STEP}"
    echo "=== merging global_step_${STEP} -> $DST ==="
    [[ -d "$SRC" ]] || { echo "MISSING $SRC, skip"; continue; }
    if [[ -f "$DST/config.json" && -n "$(ls $DST/*.safetensors 2>/dev/null)" ]]; then
        echo "already merged, skipping"; continue
    fi
    python -m verl.model_merger merge --backend fsdp --local_dir "$SRC" --target_dir "$DST" \
        || { echo "MERGE FAILED for step ${STEP}"; continue; }
    echo "--- merged files ---"; ls -la "$DST" | grep -E "safetensors|config.json|tokenizer"
done
echo "ALL MERGES DONE"
