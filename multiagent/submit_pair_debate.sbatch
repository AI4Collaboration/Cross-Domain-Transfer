#!/bin/bash
#SBATCH --job-name=pair-debate
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent/logs/pairdebate-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent/logs/pairdebate-%j.err

# Generic two-agent cooperate+debate over all_buckets for ANY pair (or self-play).
#   sbatch --export=ALL,MODEL_A=<hfA>,MODEL_B=<hfB>,NAME_A=<a>,NAME_B=<b>,TAG=<tag> submit_pair_debate.sbatch
# Serves A on GPU0-3, B on GPU4-7 (4 single-GPU replicas each). Self-play = pass the SAME
# path for MODEL_A/MODEL_B with two DISTINCT names (e.g. foo-a, foo-b) so the debate driver's
# per-model R1 cache + agent slotting stay independent.
# Writes runs/<TAG>_cooperate.jsonl and runs/<TAG>_debate.jsonl (+ per-source shards).
set -uo pipefail

MA="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent"
VENV="/storage/home/jiaruiliu/.venv-general-reasoner"
: "${MODEL_A:?set MODEL_A}"; : "${MODEL_B:?set MODEL_B}"
: "${NAME_A:?set NAME_A}"; : "${NAME_B:?set NAME_B}"; : "${TAG:?set TAG}"

PY="/usr/bin/python3"
VLLM="$VENV/bin/vllm"
export PATH="$HOME/.local/bin:$PATH"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
cd "$MA"; mkdir -p logs runs eval
SERVE_LOG="$MA/logs/pairserve-$SLURM_JOB_ID"

$PY -c "import openai" 2>/dev/null || $PY -m pip install --user -q openai
$PY -c "import openai; print('openai OK')" || { echo "FATAL: openai missing"; exit 1; }

[[ -f eval/all_buckets.jsonl ]] || { echo "FATAL: eval/all_buckets.jsonl missing"; exit 1; }

# --- serve A (8001-8004) and B (8005-8008) ------------------------------------------
PIDS=()
serve() {  # gpu port model_path served_name
    CUDA_VISIBLE_DEVICES=$1 $VLLM serve "$3" --served-model-name "$4" --port "$2" \
        --tensor-parallel-size 1 --max-model-len 16384 --enable-prefix-caching \
        --gpu-memory-utilization 0.90 > "$SERVE_LOG-$2.log" 2>&1 &
    PIDS+=($!); echo "  launched $4 gpu=$1 port=$2 pid=${PIDS[-1]}"
}
for i in 0 1 2 3; do serve $i $((8001+i)) "$MODEL_A" "$NAME_A"; done
for i in 0 1 2 3; do serve $((4+i)) $((8005+i)) "$MODEL_B" "$NAME_B"; done
cleanup() { echo "=== cleanup ==="; kill "${PIDS[@]}" 2>/dev/null; }
trap cleanup EXIT

wait_health() { for _ in $(seq 1 120); do [[ "$(curl -s -o /dev/null -w '%{http_code}' "$1")" == "200" ]] && { echo "ready $2"; return 0; }; sleep 10; done; echo "FATAL $2 unhealthy"; return 1; }
for p in 8001 8002 8003 8004 8005 8006 8007 8008; do wait_health "http://localhost:$p/health" "vllm:$p" || exit 1; done

A_URLS="http://localhost:8001/v1,http://localhost:8002/v1,http://localhost:8003/v1,http://localhost:8004/v1"
B_URLS="http://localhost:8005/v1,http://localhost:8006/v1,http://localhost:8007/v1,http://localhost:8008/v1"
ENDPOINTS="$NAME_A=$A_URLS;$NAME_B=$B_URLS"
SAMP="--temperature 0.7 --top-p 0.95 --max-tokens 2048"

# --- preflight parse gate -----------------------------------------------------------
echo "=== preflight parse (20) ==="
$PY two_agent_debate.py --data eval/all_buckets.jsonl --limit 20 \
    --models "$NAME_A,$NAME_B" --endpoints "$ENDPOINTS" --mode debate --tiebreak logprob \
    $SAMP --out "runs/${TAG}_preflight.jsonl"
NULL=$(grep -o '"ans": null' "runs/${TAG}_preflight.jsonl" | wc -l)
echo "  parse nulls=$NULL"
[[ "$NULL" -gt 4 ]] && { echo "FATAL: >20% parse failures (Gate 1)"; exit 1; }

# --- calibration --------------------------------------------------------------------
echo "=== calibration ==="
$PY two_agent_debate.py --data eval/valid.jsonl \
    --models "$NAME_A,$NAME_B" --endpoints "$ENDPOINTS" --mode debate --tiebreak logprob \
    $SAMP --fit-calib "runs/${TAG}_calib.json" --out "runs/${TAG}__calib_run.jsonl"
cat "runs/${TAG}_calib.json"

# --- cooperate (writes cache) then debate (reuses), sharded ------------------------
SHARDS="mmlupro supergpqa gpqa"
CACHE="runs/${TAG}_r1_cache.json"
run_mode() {  # mode
    local mode=$1
    for src in $SHARDS; do
        echo "=== $TAG / $mode / $src ==="
        $PY two_agent_debate.py --data "eval/all_buckets.$src.jsonl" \
            --models "$NAME_A,$NAME_B" --endpoints "$ENDPOINTS" --mode "$mode" --max-cycles 3 \
            --calib "runs/${TAG}_calib.json" --cache-r1 "$CACHE" $SAMP --workers 128 \
            --out "runs/${TAG}_${mode}.$src.jsonl" || echo "WARN: $TAG/$mode/$src nonzero"
    done
    cat runs/${TAG}_${mode}.*.jsonl > "runs/${TAG}_${mode}.jsonl"
}
run_mode cooperate
run_mode debate

# --- rescore ------------------------------------------------------------------------
for mode in cooperate debate; do
    echo; echo "############## RESCORE $TAG $mode ##############"
    $PY rescore.py "runs/${TAG}_${mode}.jsonl" --calib "runs/${TAG}_calib.json"
done
echo "=== DONE: runs/${TAG}_cooperate.jsonl runs/${TAG}_debate.jsonl ==="
