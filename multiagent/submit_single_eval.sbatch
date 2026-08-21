#!/bin/bash
#SBATCH --job-name=single-eval
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent/logs/singleeval-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent/logs/singleeval-%j.err

# Generic: score one merged checkpoint on all_buckets.jsonl with the SAME Round-1 prompt /
# parsing / decoding as the debate run (thinking off, temp 0.7), for the comparison notebook.
#   sbatch --export=ALL,MODEL_PATH=<hf_step_dir>,OUT=runs/<name>_preds.jsonl submit_single_eval.sbatch
set -uo pipefail

MA="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent"
VENV="/storage/home/jiaruiliu/.venv-general-reasoner"
PY="/usr/bin/python3"
VLLM="$VENV/bin/vllm"
: "${MODEL_PATH:?set MODEL_PATH}"
: "${OUT:?set OUT (e.g. runs/biology_preds.jsonl)}"
MODEL_NAME="${MODEL_NAME:-single}"

export PATH="$HOME/.local/bin:$PATH"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
cd "$MA"; mkdir -p logs runs
SERVE_LOG="$MA/logs/singleserve-$SLURM_JOB_ID"

$PY -c "import openai" || { echo "FATAL openai missing"; exit 1; }

# serve the model as 8 single-GPU replicas
PIDS=()
for i in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$i $VLLM serve "$MODEL_PATH" --served-model-name "$MODEL_NAME" --port $((8001+i)) \
        --tensor-parallel-size 1 --max-model-len 16384 --enable-prefix-caching \
        --gpu-memory-utilization 0.90 > "$SERVE_LOG-$((8001+i)).log" 2>&1 &
    PIDS+=($!); echo "  launched $MODEL_NAME gpu=$i port=$((8001+i))"
done
cleanup() { echo "=== cleanup ==="; kill "${PIDS[@]}" 2>/dev/null; }
trap cleanup EXIT

for p in 8001 8002 8003 8004 8005 8006 8007 8008; do
    ok=0
    for _ in $(seq 1 120); do
        [[ "$(curl -s -o /dev/null -w '%{http_code}' http://localhost:$p/health)" == "200" ]] && { echo "ready $p"; ok=1; break; }
        sleep 10
    done
    [[ "$ok" == "1" ]] || { echo "FATAL: replica $p not healthy"; exit 1; }
done

EP="$MODEL_NAME=http://localhost:8001/v1,http://localhost:8002/v1,http://localhost:8003/v1,http://localhost:8004/v1,http://localhost:8005/v1,http://localhost:8006/v1,http://localhost:8007/v1,http://localhost:8008/v1"
echo "=== scoring $MODEL_NAME on all_buckets -> $OUT ==="
$PY eval_single.py --data eval/all_buckets.jsonl --model "$MODEL_NAME" --endpoints "$EP" \
    --temperature 0.7 --top-p 0.95 --max-tokens 2048 --workers 128 --out "$OUT"
echo "=== DONE -> $OUT ==="
