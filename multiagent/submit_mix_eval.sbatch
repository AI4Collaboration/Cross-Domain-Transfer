#!/bin/bash
#SBATCH --job-name=mix-eval
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent/logs/mixeval-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent/logs/mixeval-%j.err

# Score the mixed-dataset checkpoint on all_buckets.jsonl using the SAME Round-1 prompt /
# parsing / decoding (thinking off, temp 0.7) as the debate run, so the `mixed` column in the
# comparison notebook is apples-to-apples with the physics-only / chemistry-only / cooperate /
# debate columns.
set -uo pipefail

MA="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent"
VENV="/storage/home/jiaruiliu/.venv-general-reasoner"
MIX="/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/checkpoints/1epoch/qwen3-8b-mix-mcq-1ep-178552/hf_step_51"
PY="/usr/bin/python3"
VLLM="$VENV/bin/vllm"
export PATH="$HOME/.local/bin:$PATH"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
cd "$MA"; mkdir -p logs runs
SERVE_LOG="$MA/logs/mixserve-$SLURM_JOB_ID"

$PY -c "import openai" || { echo "FATAL openai missing"; exit 1; }

# serve mix as 8 single-GPU replicas
PIDS=()
for i in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$i $VLLM serve "$MIX" --served-model-name mixed --port $((8001+i)) \
        --tensor-parallel-size 1 --max-model-len 16384 --enable-prefix-caching \
        --gpu-memory-utilization 0.90 > "$SERVE_LOG-$((8001+i)).log" 2>&1 &
    PIDS+=($!); echo "  launched mixed gpu=$i port=$((8001+i))"
done
cleanup() { echo "=== cleanup ==="; kill "${PIDS[@]}" 2>/dev/null; }
trap cleanup EXIT

for p in 8001 8002 8003 8004 8005 8006 8007 8008; do
    for _ in $(seq 1 120); do
        [[ "$(curl -s -o /dev/null -w '%{http_code}' http://localhost:$p/health)" == "200" ]] && { echo "ready $p"; break; }
        sleep 10
    done
done

EP="mixed=http://localhost:8001/v1,http://localhost:8002/v1,http://localhost:8003/v1,http://localhost:8004/v1,http://localhost:8005/v1,http://localhost:8006/v1,http://localhost:8007/v1,http://localhost:8008/v1"
echo "=== scoring mixed on all_buckets ==="
$PY eval_single.py --data eval/all_buckets.jsonl --model mixed --endpoints "$EP" \
    --temperature 0.7 --top-p 0.95 --max-tokens 2048 --workers 128 \
    --out runs/mix_preds.jsonl
echo "=== DONE mix_preds -> runs/mix_preds.jsonl ==="
