#!/bin/bash
#SBATCH --job-name=eval-mcq-full
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=16:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/eval-full-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/eval-full-%j.err

# FULL (no subsampling) eval on GPQA-Diamond, MMLU-Pro, SuperGPQA (thinking OFF, greedy, boxed).
# SuperGPQA records discipline/field/subfield for hierarchical breakdown.
# Launch with:  sbatch --export=ALL,EVAL_MODEL_PATH=<hf>,EVAL_TAG=<tag> submit_eval_full.sbatch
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
EVAL_DATA="/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/eval_data"
export HF_HOME="$EVAL_DATA/hf_cache"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
GPQA_CSV="$EVAL_DATA/gpqa_diamond.csv"
cd "$REPO_ROOT/evaluation"

antlr_ver=$(python -c "import importlib.metadata as m; print(m.version('antlr4-python3-runtime'))" 2>/dev/null || echo none)
[[ "$antlr_ver" != "4.9.3" ]] && pip install --no-deps 'antlr4-python3-runtime==4.9.3' || true

echo "=== FULL EVAL model=$EVAL_MODEL_PATH tag=$EVAL_TAG ==="
TP=8

# GPQA-Diamond (198 Q, already full)
python eval_bench.py --benchmark gpqa      --model_path "$EVAL_MODEL_PATH" --tp $TP --gpqa_csv "$GPQA_CSV" \
    --output_file "$OUTDIR/gpqa.json"      2>&1 | tee "$OUTDIR/gpqa.log"      || echo "=== gpqa FAILED ==="
# MMLU-Pro FULL (limit 0 = all categories, all questions)
python eval_bench.py --benchmark mmlupro   --model_path "$EVAL_MODEL_PATH" --tp $TP --limit 0 \
    --output_file "$OUTDIR/mmlupro.json"   2>&1 | tee "$OUTDIR/mmlupro.log"   || echo "=== mmlupro FAILED ==="
# SuperGPQA — Science discipline only, FULL (all ~9838 Science Q; per-cat = field)
python eval_bench.py --benchmark supergpqa --model_path "$EVAL_MODEL_PATH" --tp $TP --limit 0 \
    --sg_discipline Science \
    --output_file "$OUTDIR/supergpqa.json" 2>&1 | tee "$OUTDIR/supergpqa.log" || echo "=== supergpqa FAILED ==="

echo "=== SUMMARY for $EVAL_TAG ==="
grep -h "SUMMARY_JSON" "$OUTDIR"/*.log
echo "ALL FULL EVALS DONE for $EVAL_TAG"
