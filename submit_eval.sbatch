#!/bin/bash
#SBATCH --job-name=eval-mcq
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/eval-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/eval-%j.err

# Evaluate ONE model on GPQA-Diamond, MMLU-Pro, SuperGPQA (thinking OFF, greedy, boxed).
# Launch with:  sbatch --export=ALL,EVAL_MODEL_PATH=<hf>,EVAL_TAG=<tag> submit_eval.sbatch
set -eo pipefail
REPO_ROOT="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner"
VENV_DIR="/storage/home/jiaruiliu/.venv-general-reasoner"
: "${EVAL_MODEL_PATH:?set EVAL_MODEL_PATH}"
: "${EVAL_TAG:?set EVAL_TAG}"
OUTDIR="$REPO_ROOT/eval_results/$EVAL_TAG"
mkdir -p "$OUTDIR"

export PATH="$VENV_DIR/bin:$HOME/.local/bin:$PATH"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
# eval datasets are pre-downloaded into the project HF cache -> run fully offline
EVAL_DATA="/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/eval_data"
export HF_HOME="$EVAL_DATA/hf_cache"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
GPQA_CSV="$EVAL_DATA/gpqa_diamond.csv"
cd "$REPO_ROOT/evaluation"

antlr_ver=$(python -c "import importlib.metadata as m; print(m.version('antlr4-python3-runtime'))" 2>/dev/null || echo none)
[[ "$antlr_ver" != "4.9.3" ]] && pip install --no-deps 'antlr4-python3-runtime==4.9.3' || true

echo "=== EVAL model=$EVAL_MODEL_PATH tag=$EVAL_TAG ==="
TP=8

# GPQA-Diamond (198 Q, full)
python eval_bench.py --benchmark gpqa      --model_path "$EVAL_MODEL_PATH" --tp $TP --gpqa_csv "$GPQA_CSV" \
    --output_file "$OUTDIR/gpqa.json"      2>&1 | tee "$OUTDIR/gpqa.log"      || echo "=== gpqa FAILED ==="
# MMLU-Pro (cap 150/category for bounded, comparable eval)
python eval_bench.py --benchmark mmlupro   --model_path "$EVAL_MODEL_PATH" --tp $TP --limit 150 \
    --output_file "$OUTDIR/mmlupro.json"   2>&1 | tee "$OUTDIR/mmlupro.log"   || echo "=== mmlupro FAILED ==="
# SuperGPQA (cap 150/discipline)
python eval_bench.py --benchmark supergpqa --model_path "$EVAL_MODEL_PATH" --tp $TP --limit 150 \
    --output_file "$OUTDIR/supergpqa.json" 2>&1 | tee "$OUTDIR/supergpqa.log" || echo "=== supergpqa FAILED ==="

echo "=== SUMMARY for $EVAL_TAG ==="
grep -h "SUMMARY_JSON" "$OUTDIR"/*.log
echo "ALL EVALS DONE for $EVAL_TAG"
