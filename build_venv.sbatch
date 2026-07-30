#!/bin/bash
#SBATCH --job-name=build-venv-general-reasoner
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/build-venv-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/build-venv-%j.err

# Build the verl v0.8.0 venv on a GPU node (flash-attn import-tests against a GPU-visible torch).
# Delegates to setup_venv.sh, which installs vllm 0.11.0 (+torch 2.8.0) -> flash-attn 2.8.3.post1
# (torch2.8 abiTRUE) -> verl -e -> deps, then runs sanity checks (incl. run_headless + verl
# async_server import) and verifies models/data are present (no re-download).
set -eo pipefail

REPO_ROOT="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner"

echo "=== Build venv job $SLURM_JOB_ID on $(hostname) ==="
echo "Date: $(date)"
nvidia-smi -L || true

# Unset proxies (FSx nodes route pip through a proxy that intermittently drops on big wheels).
unset HTTPS_PROXY HTTP_PROXY http_proxy https_proxy || true

bash "$REPO_ROOT/setup_venv.sh"

echo ""
echo "=== Build venv job $SLURM_JOB_ID DONE at $(date) ==="
