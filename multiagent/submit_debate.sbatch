#!/bin/bash
#SBATCH --job-name=debate-coop
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=3-00:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent/logs/debate-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent/logs/debate-%j.err

# Two-expert cooperate + debate over all benchmarks (runbook docs/runbooks/two_agent_debate.md §1-§5).
# Serves the two matched 1-epoch experts as 4 single-GPU vLLM replicas each (throughput-optimal
# for an 8B model), multiplexes them behind litellm, then runs: preflight -> calibration ->
# cooperate (writes shared R1 cache) -> debate (reuses cache) -> rescore.
set -uo pipefail

MA="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/multiagent"
VENV="/storage/home/jiaruiliu/.venv-general-reasoner"
PHYS="/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/checkpoints/1epoch/qwen3-8b-physics-mcq-1ep-155301/hf_step_25"
CHEM="/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/checkpoints/1epoch/qwen3-8b-chem-mcq-1ep-155440/hf_step_25"

# The venv has vllm but NOT openai/litellm, and pip --user can't install into a venv.
# So: serve with the venv's vllm; run litellm + all client scripts under SYSTEM python3
# (which already has datasets/pandas/transformers) with openai/litellm from ~/.local.
# This also keeps litellm's deps from perturbing the vllm venv.
PY="/usr/bin/python3"
VLLM="$VENV/bin/vllm"
LITELLM="$HOME/.local/bin/litellm"
export PATH="$HOME/.local/bin:$PATH"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export OPENAI_BASE_URL="http://localhost:4000/v1"
export OPENAI_API_KEY="dummy"

cd "$MA"
mkdir -p logs runs eval
SERVE_LOG="$MA/logs/serve-$SLURM_JOB_ID"

echo "=== client python: $PY ==="
$PY -c "import openai" 2>/dev/null || $PY -m pip install --user -q openai
$PY -c "import openai; print('openai OK')" || { echo "FATAL: openai missing"; exit 1; }

# --- 0. build the eval set if absent (offline HF cache) ------------------------------
if [[ ! -f eval/all_buckets.jsonl ]]; then
    echo "=== building eval set ==="
    $PY build_buckets.py || { echo "FATAL: build_buckets failed"; exit 1; }
fi
wc -l eval/all_buckets.jsonl eval/valid.jsonl eval/all_buckets.*.jsonl

# --- 1. launch 8 vLLM replicas: physics on GPU 0-3, chemistry on GPU 4-7 -------------
PIDS=()
serve() {  # gpu port model_path served_name
    CUDA_VISIBLE_DEVICES=$1 $VLLM serve "$3" \
        --served-model-name "$4" --port "$2" --tensor-parallel-size 1 \
        --max-model-len 16384 --enable-prefix-caching --gpu-memory-utilization 0.90 \
        > "$SERVE_LOG-$2.log" 2>&1 &
    PIDS+=($!)
    echo "  launched $4 gpu=$1 port=$2 pid=${PIDS[-1]}"
}
for i in 0 1 2 3; do serve $i $((8001+i)) "$PHYS" physics-expert; done
for i in 0 1 2 3; do serve $((4+i)) $((8005+i)) "$CHEM" chemistry-expert; done

cleanup() { echo "=== cleanup: killing servers ==="; kill "${PIDS[@]}" "${LLPID:-}" 2>/dev/null; }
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
PHYS_URLS="http://localhost:8001/v1,http://localhost:8002/v1,http://localhost:8003/v1,http://localhost:8004/v1"
CHEM_URLS="http://localhost:8005/v1,http://localhost:8006/v1,http://localhost:8007/v1,http://localhost:8008/v1"
ENDPOINTS="physics-expert=$PHYS_URLS;chemistry-expert=$CHEM_URLS"

SAMP="--temperature 0.7 --top-p 0.95 --max-tokens 2048"

# --- 4. PREFLIGHT (runbook §1) ------------------------------------------------------
echo "=== preflight 1.1 chat-template parity ==="
$VENV/bin/python -c "
from transformers import AutoTokenizer
hs=[hash(AutoTokenizer.from_pretrained(p).chat_template or '') for p in ['$PHYS','$CHEM']]
print('template hashes', hs, 'MATCH' if hs[0]==hs[1] else 'MISMATCH (transcript sharing unsafe!)')" || echo "WARN: parity check skipped"

echo "=== preflight 1.2/1.3 parse + logprob (20 items) ==="
$PY two_agent_debate.py --data eval/all_buckets.jsonl --limit 20 \
    --models physics-expert,chemistry-expert --endpoints "$ENDPOINTS" --mode debate --tiebreak logprob \
    $SAMP --out runs/preflight_parse.jsonl
NULL=$(grep -o '"ans": null' runs/preflight_parse.jsonl | wc -l)
LP=$(grep -o '"lp": [^,}]*' runs/preflight_parse.jsonl | grep -v null | wc -l)
echo "  parse nulls=$NULL   non-null logprobs=$LP"
if [[ "$NULL" -gt 4 ]]; then
    echo "FATAL: >20% parse failures in preflight (Gate 1). Fix format before full run."; exit 1
fi
[[ "$LP" -eq 0 ]] && echo "WARN: no logprobs from the endpoint -> logprob tie-breaks unavailable (§1.3)"

echo "=== preflight 1.4 entropy/diversity (physics x8, 20 items) ==="
$PY run_debate.py --data eval/all_buckets.jsonl --limit 20 --base-url http://localhost:8001/v1 \
    --agents physics-expert:8 --rounds 1 $SAMP --out runs/preflight_diversity.jsonl || true

# --- 5. CALIBRATION on the held-out valid split (runbook §4) -------------------------
echo "=== calibration ==="
$PY two_agent_debate.py --data eval/valid.jsonl \
    --models physics-expert,chemistry-expert --endpoints "$ENDPOINTS" --mode debate --tiebreak logprob \
    $SAMP --fit-calib runs/calib.json --out runs/_calib_run.jsonl
cat runs/calib.json

# --- 6. TWO SETTINGS, sharded by source, sharing one R1 cache (runbook §5) -----------
SHARDS="mmlupro supergpqa gpqa"
CACHE="runs/r1_cache.json"
run_mode() {  # mode
    local mode=$1
    for src in $SHARDS; do
        echo "=== $mode / $src ==="
        $PY two_agent_debate.py --data "eval/all_buckets.$src.jsonl" \
            --models physics-expert,chemistry-expert --endpoints "$ENDPOINTS" --mode "$mode" --max-cycles 3 \
            --calib runs/calib.json --cache-r1 "$CACHE" $SAMP --workers 128 \
            --out "runs/$mode.$src.jsonl" || echo "WARN: $mode/$src returned nonzero"
    done
    cat runs/$mode.*.jsonl > "runs/$mode.jsonl"
}
run_mode cooperate      # generates + caches Round 1
run_mode debate         # reuses the cache, pays only rounds 2-3 on disagreements

# --- 7. RESCORE (offline reports, runbook §7) ---------------------------------------
for mode in cooperate debate; do
    echo; echo "############## RESCORE $mode ##############"
    $PY rescore.py "runs/$mode.jsonl" --calib runs/calib.json
    for b in P C X N; do
        echo "--- $mode bucket $b ---"
        $PY rescore.py "runs/$mode.jsonl" --calib runs/calib.json --bucket $b
    done
done

echo "=== DONE. outputs in $MA/runs/ ==="
