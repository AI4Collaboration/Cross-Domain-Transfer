#!/bin/bash
#SBATCH --job-name=mix-debate
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=3-00:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent/logs/mixdebate-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent/logs/mixdebate-%j.err

# Self-cooperate + self-debate of the MIXED-dataset checkpoint over all benchmarks.
# Both agents are the SAME weights (mix hf_step_51) served under two DISTINCT model names
# (mix-a, mix-b), 4 single-GPU vLLM replicas each. Two distinct names are load-bearing:
# the debate driver keys its Round-1 cache on f"{id}||{model}" and slots each agent via
# agent_models.index(name); a single shared name would collide -> always agree@r1 -> no
# debate. With two names the agents are independent temp-0.7 samples of the same model.
# Mirrors submit_debate.sbatch (physics/chem) but both name groups point at the mix ckpt.
# Flow: preflight -> calibration -> cooperate (writes shared R1 cache) -> debate -> rescore.
set -uo pipefail

MA="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent"
VENV="/storage/home/jiaruiliu/.venv-general-reasoner"
MIX="/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/checkpoints/1epoch/qwen3-8b-mix-mcq-1ep-178552/hf_step_51"

# venv has vllm but NOT openai; run vllm from the venv, client scripts from system python3
# (has datasets/pandas/transformers) with openai from ~/.local. See two_agent_debate memory.
PY="/usr/bin/python3"
VLLM="$VENV/bin/vllm"
export PATH="$HOME/.local/bin:$PATH"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd "$MA"
mkdir -p logs runs eval
SERVE_LOG="$MA/logs/mixdbserve-$SLURM_JOB_ID"

echo "=== client python: $PY ==="
$PY -c "import openai" 2>/dev/null || $PY -m pip install --user -q openai
$PY -c "import openai; print('openai OK')" || { echo "FATAL: openai missing"; exit 1; }

# --- 0. build the eval set if absent (offline HF cache) ------------------------------
if [[ ! -f eval/all_buckets.jsonl ]]; then
    echo "=== building eval set ==="
    $PY build_buckets.py || { echo "FATAL: build_buckets failed"; exit 1; }
fi
wc -l eval/all_buckets.jsonl eval/valid.jsonl eval/all_buckets.*.jsonl

# --- 1. launch 8 vLLM replicas: mix-a on GPU 0-3, mix-b on GPU 4-7 (same weights) ----
PIDS=()
serve() {  # gpu port served_name
    CUDA_VISIBLE_DEVICES=$1 $VLLM serve "$MIX" \
        --served-model-name "$3" --port "$2" --tensor-parallel-size 1 \
        --max-model-len 16384 --enable-prefix-caching --gpu-memory-utilization 0.90 \
        > "$SERVE_LOG-$2.log" 2>&1 &
    PIDS+=($!)
    echo "  launched $3 gpu=$1 port=$2 pid=${PIDS[-1]}"
}
for i in 0 1 2 3; do serve $i $((8001+i)) mix-a; done
for i in 0 1 2 3; do serve $((4+i)) $((8005+i)) mix-b; done

cleanup() { echo "=== cleanup: killing servers ==="; kill "${PIDS[@]}" 2>/dev/null; }
trap cleanup EXIT

# --- 2. wait for all replicas healthy ----------------------------------------------
wait_health() {  # url label
    for _ in $(seq 1 120); do
        code=$(curl -s -o /dev/null -w "%{http_code}" "$1" 2>/dev/null)
        [[ "$code" == "200" ]] && { echo "  ready: $2"; return 0; }
        sleep 10
    done
    echo "FATAL: $2 not healthy after 20min"; return 1
}
echo "=== waiting for replicas ==="
for p in 8001 8002 8003 8004 8005 8006 8007 8008; do
    wait_health "http://localhost:$p/health" "vllm:$p" || exit 1
done

# --- 3. endpoint map: talk to the 8 replicas directly, round-robined (no proxy) ------
A_URLS="http://localhost:8001/v1,http://localhost:8002/v1,http://localhost:8003/v1,http://localhost:8004/v1"
B_URLS="http://localhost:8005/v1,http://localhost:8006/v1,http://localhost:8007/v1,http://localhost:8008/v1"
ENDPOINTS="mix-a=$A_URLS;mix-b=$B_URLS"

SAMP="--temperature 0.7 --top-p 0.95 --max-tokens 2048"

# --- 4. PREFLIGHT (runbook §1) ------------------------------------------------------
echo "=== preflight 1.2/1.3 parse + logprob (20 items) ==="
$PY two_agent_debate.py --data eval/all_buckets.jsonl --limit 20 \
    --models mix-a,mix-b --endpoints "$ENDPOINTS" --mode debate --tiebreak logprob \
    $SAMP --out runs/mix_preflight_parse.jsonl
NULL=$(grep -o '"ans": null' runs/mix_preflight_parse.jsonl | wc -l)
LP=$(grep -o '"lp": [^,}]*' runs/mix_preflight_parse.jsonl | grep -v null | wc -l)
echo "  parse nulls=$NULL   non-null logprobs=$LP"
if [[ "$NULL" -gt 4 ]]; then
    echo "FATAL: >20% parse failures in preflight (Gate 1). Fix format before full run."; exit 1
fi
[[ "$LP" -eq 0 ]] && echo "WARN: no logprobs from the endpoint -> logprob tie-breaks unavailable (§1.3)"

# --- 5. CALIBRATION on the held-out valid split (runbook §4) -------------------------
echo "=== calibration ==="
$PY two_agent_debate.py --data eval/valid.jsonl \
    --models mix-a,mix-b --endpoints "$ENDPOINTS" --mode debate --tiebreak logprob \
    $SAMP --fit-calib runs/mix_calib.json --out runs/mix__calib_run.jsonl
cat runs/mix_calib.json

# --- 6. TWO SETTINGS, sharded by source, sharing one R1 cache (runbook §5) -----------
SHARDS="mmlupro supergpqa gpqa"
CACHE="runs/mix_r1_cache.json"
run_mode() {  # mode out_prefix
    local mode=$1 pref=$2
    for src in $SHARDS; do
        echo "=== $mode / $src ==="
        $PY two_agent_debate.py --data "eval/all_buckets.$src.jsonl" \
            --models mix-a,mix-b --endpoints "$ENDPOINTS" --mode "$mode" --max-cycles 3 \
            --calib runs/mix_calib.json --cache-r1 "$CACHE" $SAMP --workers 128 \
            --out "runs/$pref.$src.jsonl" || echo "WARN: $mode/$src returned nonzero"
    done
    cat runs/$pref.*.jsonl > "runs/$pref.jsonl"
}
run_mode cooperate mix_cooperate   # generates + caches Round 1
run_mode debate    mix_debate      # reuses the cache, pays only rounds 2-3 on disagreements

# --- 7. RESCORE (offline reports, runbook §7) ---------------------------------------
for pref in mix_cooperate mix_debate; do
    echo; echo "############## RESCORE $pref ##############"
    $PY rescore.py "runs/$pref.jsonl" --calib runs/mix_calib.json
    for b in P C X N; do
        echo "--- $pref bucket $b ---"
        $PY rescore.py "runs/$pref.jsonl" --calib runs/mix_calib.json --bucket $b
    done
done

echo "=== DONE. outputs: runs/mix_cooperate.jsonl runs/mix_debate.jsonl ==="
