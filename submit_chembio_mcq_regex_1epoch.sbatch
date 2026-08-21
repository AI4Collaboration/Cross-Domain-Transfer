#!/bin/bash
#SBATCH --job-name=qwen3-8b-chembio-mcq-1ep
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=4
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/1epoch/qwen3-8b-chembio-mcq-1ep-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/1epoch/qwen3-8b-chembio-mcq-1ep-%j.err

# Train Qwen3-8B on a 50/50 SHUFFLED MIX of OpenSciReasoning-Chemistry-20K +
# Biology-20K (multiple-choice) with GRPO. Mixed train=39600, test=400.
# VERIFIER-FREE: reward is pure regex on the \boxed{} option letter
# (compute_score_mcq.py). No general-verifier server, no math-verify.
set -eo pipefail

# ============================================================
# Paths
# ============================================================
REPO_ROOT="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner"
VENV_DIR="/storage/home/jiaruiliu/.venv-general-reasoner"
MODEL_PATH="/lustre-storage/fsx_0/checkpoints/Qwen3/Qwen3-8B"
DATASET_PATH="/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/opensci-chembio-mix"
CHECKPOINT_DIR="/lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/checkpoints/1epoch"

echo "=== SLURM Job $SLURM_JOB_ID on $(hostname) ==="
echo "Date: $(date)"
echo "Nodes: $SLURM_JOB_NUM_NODES"
echo "Node list: $SLURM_JOB_NODELIST"

# ============================================================
# Environment
# ============================================================
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export NCCL_DEBUG=WARN
export RAY_DEDUP_LOGS=0
export TOKENIZERS_PARALLELISM=true
export TMPDIR="${HOME}/tmp"
mkdir -p "$TMPDIR"

# Activate venv
if [[ ! -d "$VENV_DIR" ]]; then
    echo "ERROR: venv not found at $VENV_DIR. Run setup first:"
    echo "  bash $REPO_ROOT/setup_venv.sh"
    exit 1
fi
export PATH="$VENV_DIR/bin:$HOME/.local/bin:$PATH"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

# Enforce antlr pin at runtime: the shared FSx venv gets clobbered back to 4.11 by
# concurrent jobs, but omegaconf/hydra require 4.9.*. Re-pin here right before launch.
antlr_ver=$(python -c "import importlib.metadata as m; print(m.version('antlr4-python3-runtime'))" 2>/dev/null || echo "none")
if [[ "$antlr_ver" != "4.9.3" ]]; then
    echo "antlr is $antlr_ver, re-pinning to 4.9.3..."
    pip install --no-deps 'antlr4-python3-runtime==4.9.3'
fi

# Verify critical files exist (no verifier needed)
for f in "$MODEL_PATH/config.json" "$DATASET_PATH/train.parquet" "$DATASET_PATH/test.parquet" "$REPO_ROOT/compute_score_mcq.py"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: Missing $f"
        exit 1
    fi
done

# ============================================================
# Resolve nodes
# ============================================================
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)
head_node=${nodes_array[0]}
head_node_ip=$(host "$head_node" 2>/dev/null | awk '/has address/{print $4}' | head -1)
if [[ -z "$head_node_ip" ]]; then
    head_node_ip=$(getent hosts "$head_node" 2>/dev/null | awk '{print $1}' | head -1)
fi
echo "Head node: $head_node ($head_node_ip)"

RAY_PORT=6379
export RAY_ADDRESS="$head_node_ip:$RAY_PORT"

# Build no-proxy list
ip_addresses_array=()
NODE_IPS=""
for n in "${nodes_array[@]}"; do
    ip=$(host "$n" 2>/dev/null | awk '/has address/{print $4}' | head -1)
    if [[ -z "$ip" ]]; then
        ip=$(getent hosts "$n" 2>/dev/null | awk '{print $1}' | head -1)
    fi
    ip_addresses_array+=("$ip")
    [[ -n "$ip" ]] && NODE_IPS+=",$ip"
    echo "  Resolved: $n -> $ip"
done
NOPROX="localhost,127.0.0.1,::1${NODE_IPS}"
unset HTTPS_PROXY HTTP_PROXY http_proxy https_proxy
export NO_PROXY="$NOPROX" no_proxy="$NOPROX" no_grpc_proxy="$NOPROX"

export TRITON_CACHE_DIR="/tmp/triton_cache_$(hostname)"
mkdir -p "$TRITON_CACHE_DIR"
# Per-job, per-host inductor cache on local disk. Default lands in $HOME/tmp (shared FSx),
# where concurrent jobs race on os.rename of the same kernel file -> "Text file busy" (Errno 26).
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_cache_${SLURM_JOB_ID}_$(hostname)"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

if [[ $(ulimit -Hn) == "unlimited" ]] || [[ 65535 -lt $(ulimit -Hn) ]]; then
    ulimit -Sn 65535
fi

# ============================================================
# Clean up stale Ray on all nodes
# ============================================================
echo "--- Cleaning up stale Ray on all nodes ---"
for ((i = 0; i < SLURM_JOB_NUM_NODES; i++)); do
    n=${nodes_array[$i]}
    srun --nodes=1 --ntasks=1 -w "$n" --overlap bash -c "
        export PATH=\"$VENV_DIR/bin:\$PATH\"
        ray stop --force 2>/dev/null || true
    " &
done
wait
echo "Stale Ray cleaned."

# ============================================================
# Start Ray cluster
# ============================================================
RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID}"

# Run head directly (batch script runs on head node — no srun needed)
echo "--- Starting Ray head on $head_node ($head_node_ip) ---"
if [[ "$(hostname)" == "$head_node" ]]; then
    ray start --head \
        --port=$RAY_PORT \
        --node-ip-address="$head_node_ip" \
        --num-gpus=8 \
        --num-cpus=${SLURM_CPUS_PER_TASK} \
        --min-worker-port=10002 --max-worker-port=11000 \
        --temp-dir="$RAY_TMPDIR"
    echo "Ray head started."
else
    echo "ERROR: head node mismatch — expected $(hostname) == $head_node"
    exit 1
fi

for ((i = 1; i < SLURM_JOB_NUM_NODES; i++)); do
    worker_node=${nodes_array[$i]}
    worker_ip=${ip_addresses_array[$i]}
    echo "--- Starting Ray worker on $worker_node ($worker_ip) ---"
    srun --nodes=1 --ntasks=1 -w "$worker_node" --overlap bash -c "
        export PATH=\"$VENV_DIR/bin:\$PATH\"
        export TMPDIR=\"$HOME/tmp\"
        export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
        export TRITON_CACHE_DIR=\"/tmp/triton_cache_\$(hostname)\"
        mkdir -p \"\$TRITON_CACHE_DIR\"
        export TORCHINDUCTOR_CACHE_DIR=\"/tmp/inductor_cache_${SLURM_JOB_ID}_\$(hostname)\"
        mkdir -p \"\$TORCHINDUCTOR_CACHE_DIR\"
        ray start --address='$head_node_ip:$RAY_PORT' \
            --node-ip-address='$worker_ip' \
            --num-gpus=8 \
            --num-cpus=${SLURM_CPUS_PER_TASK} \
            --min-worker-port=10002 --max-worker-port=11000 \
            --temp-dir='/tmp/ray_${SLURM_JOB_ID}'
        echo 'Ray worker started on $worker_node ($worker_ip)'
        sleep infinity
    " &
done

# Wait for workers
NUM_GPUS=$((8 * SLURM_JOB_NUM_NODES))
echo "Waiting for $NUM_GPUS GPUs across $SLURM_JOB_NUM_NODES nodes..."
for attempt in $(seq 1 30); do
    sleep 10
    status_output=$(ray status 2>/dev/null || true)
    gpu_count=$(echo "$status_output" | grep -oP '[\d.]+/[\d.]+\s+GPU' | grep -oP '[\d.]+/\K[\d.]+' | cut -d. -f1 || echo "0")
    echo "  Attempt $attempt/30: GPUs=$gpu_count/$NUM_GPUS (raw: $(echo "$status_output" | grep GPU || echo 'no GPU line'))"
    if [[ "$gpu_count" -ge "$NUM_GPUS" ]]; then
        echo "All $NUM_GPUS GPUs online!"
        break
    fi
    if [[ "$attempt" -eq 30 ]]; then
        echo "ERROR: Only $gpu_count/$NUM_GPUS GPUs after 300s."
        echo "--- ray status output ---"
        ray status
        exit 1
    fi
done
ray status

# ============================================================
# Launch training
# ============================================================
echo "--- Launching Qwen3-8B Physics+Chemistry MIX MCQ GRPO training (verifier-free) ---"
cd "$REPO_ROOT"

# RUN_NAME keys the checkpoint dir (trainer.default_local_dir). resume_mode=auto reads
# checkpoints from THAT dir, so to resume after a wall-clock death the resubmit MUST reuse
# the SAME RUN_NAME as the original job. Export RESUME_RUN_NAME to pin it; otherwise a fresh
# run keyed to this job id.
RUN_NAME="${RESUME_RUN_NAME:-qwen3-8b-chembio-mcq-1ep-${SLURM_JOB_ID}}"
echo "RUN_NAME=$RUN_NAME (checkpoint dir: $CHECKPOINT_DIR/$RUN_NAME)"
if [[ -d "$CHECKPOINT_DIR/$RUN_NAME" ]]; then
    echo "Existing checkpoints found — resume_mode=auto will resume from latest:"
    ls -d "$CHECKPOINT_DIR/$RUN_NAME"/global_step_* 2>/dev/null | sort -V | tail -3
fi
N_GPUS=8
TRAIN_BATCH_SIZE=768
MAX_PROMPT_LENGTH=1024
MAX_RESPONSE_LENGTH=12288
LEARNING_RATE=5e-7
PPO_MINI_BATCH_SIZE=256
PPO_MICRO_BATCH_SIZE=1
CLIP_RATIO=0.3
KL_LOSS_COEF=0.0001
ENTROPY_COEFF=0.001
KL_LOSS_TYPE="low_var_kl"
TEMPERATURE=0.6
TOP_P=0.95
TOP_K=20
LOG_PROB_MICRO_BATCH_SIZE=40
ROLLOUT_N=8
KL_COEF=0.001
TOTAL_EPOCHS=1
ROLLOUT_GPU_MEMORY_UTIL=0.40
TP_SIZE=4
SP_SIZE=2
# Dynamic batch size: token budget per GPU per micro-batch (>= max_prompt+max_response
# so no single sequence is rejected). Replaces the fragile static micro_batch divisibility.
PPO_MAX_TOKEN_LEN_PER_GPU=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    custom_reward_function.path=./compute_score_mcq.py \
    custom_reward_function.name=compute_score \
    reward_model.enable=False \
    data.train_files=[$DATASET_PATH/train.parquet] \
    data.val_files=[$DATASET_PATH/test.parquet] \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.val_batch_size=500 \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=$LEARNING_RATE \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$SP_SIZE \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=$SP_SIZE \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF \
    actor_rollout_ref.actor.entropy_coeff=$ENTROPY_COEFF \
    actor_rollout_ref.actor.clip_ratio=$CLIP_RATIO \
    actor_rollout_ref.actor.clip_ratio_c=10 \
    actor_rollout_ref.actor.kl_loss_type=$KL_LOSS_TYPE \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.temperature=$TEMPERATURE \
    actor_rollout_ref.rollout.top_p=$TOP_P \
    actor_rollout_ref.rollout.top_k=$TOP_K \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$TP_SIZE \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTIL \
    actor_rollout_ref.rollout.max_num_batched_tokens=13312 \
    actor_rollout_ref.rollout.max_num_seqs=44 \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=$TEMPERATURE \
    actor_rollout_ref.rollout.val_kwargs.top_p=$TOP_P \
    actor_rollout_ref.rollout.val_kwargs.top_k=$TOP_K \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    algorithm.kl_ctrl.kl_coef=$KL_COEF \
    critic.ppo_micro_batch_size_per_gpu=8 \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=chembio-mix-grpo \
    trainer.experiment_name=$RUN_NAME \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=$SLURM_JOB_NUM_NODES \
    trainer.save_freq=10 \
    trainer.test_freq=5 \
    trainer.default_local_dir=$CHECKPOINT_DIR/$RUN_NAME \
    trainer.total_epochs=$TOTAL_EPOCHS 2>&1 | tee "$REPO_ROOT/logs/1epoch/training-chembio-${SLURM_JOB_ID}.log"
