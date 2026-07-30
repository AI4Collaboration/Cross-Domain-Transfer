#!/bin/bash
#SBATCH --job-name=eval-gpqa-main
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/eval-gpqamain-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/eval-gpqamain-%j.err
set -eo pipefail
REPO_ROOT="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner"
VENV_DIR="/storage/home/jiaruiliu/.venv-general-reasoner"
: "${EVAL_MODEL_PATH:?}"; : "${EVAL_TAG:?}"
OUTDIR="$REPO_ROOT/eval_results/$EVAL_TAG"; mkdir -p "$OUTDIR"
export PATH="$VENV_DIR/bin:$HOME/.local/bin:$PATH"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN TOKENIZERS_PARALLELISM=false
EVAL_DATA="/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/eval_data"
export HF_HOME="$EVAL_DATA/hf_cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$REPO_ROOT/evaluation"
antlr_ver=$(python -c "import importlib.metadata as m; print(m.version('antlr4-python3-runtime'))" 2>/dev/null || echo none)
[[ "$antlr_ver" != "4.9.3" ]] && pip install --no-deps 'antlr4-python3-runtime==4.9.3' || true
echo "=== GPQA-MAIN model=$EVAL_MODEL_PATH tag=$EVAL_TAG ==="
python eval_bench.py --benchmark gpqa --model_path "$EVAL_MODEL_PATH" --tp 8 \
    --gpqa_csv "$EVAL_DATA/gpqa_main.csv" \
    --output_file "$OUTDIR/gpqa.json" 2>&1 | tee "$OUTDIR/gpqa.log"
grep -h SUMMARY_JSON "$OUTDIR/gpqa.log"
echo "GPQA-MAIN DONE for $EVAL_TAG"
