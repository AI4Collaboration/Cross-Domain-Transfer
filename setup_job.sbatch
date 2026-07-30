#!/bin/bash
#SBATCH --job-name=setup-general-reasoner
#SBATCH --partition=h100
#SBATCH --account=ar-ai-midpri
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/setup-%j.out
#SBATCH --error=/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner/logs/setup-%j.err

set -euo pipefail

VENV_DIR="/storage/home/jiaruiliu/.venv-general-reasoner"
REPO_ROOT="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner"
DATA_DIR="/storage/home/jiaruiliu/data/general-reasoner"

echo "=== Setup Job $SLURM_JOB_ID on $(hostname) ==="
echo "Date: $(date)"

# Unset proxy for downloads
unset HTTPS_PROXY HTTP_PROXY http_proxy https_proxy

# Use local /tmp for pip cache to avoid cross-device link errors
export TMPDIR="/tmp/general-reasoner-setup-$$"
mkdir -p "$TMPDIR"
export PIP_CACHE_DIR="$TMPDIR/pip-cache"

# Create venv using uv (available on all nodes)
export PATH="$HOME/.local/bin:$PATH"
if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
    rm -rf "$VENV_DIR"
    echo "Creating venv at $VENV_DIR..."
    uv venv "$VENV_DIR" --python 3.12
fi
source "$VENV_DIR/bin/activate"
uv pip install --upgrade pip

# Install everything in one shot to let pip resolve dependencies together
echo "Installing all packages..."
pip install \
    -e "$REPO_ROOT/verl" \
    "vllm==0.8.3" \
    "ray[default]" \
    hydra-core omegaconf wandb datasets tensordict \
    psutil packaging ninja wheel \
    math-verify

# Skip flash-attn: ABI incompatible with torch 2.6. Use xformers (installed with vllm) instead.
# Set VLLM_ATTENTION_BACKEND=XFORMERS in the training script.

echo "Installing flashinfer-python..."
pip install flashinfer-python

echo "=== Verifying installed versions ==="
python -c "
import torch; print(f'torch: {torch.__version__}')
import vllm; print(f'vllm: {vllm.__version__}')
import ray; print(f'ray: {ray.__version__}')
import verl; print('verl: OK')
"

echo "=== Downloading verifier and data ==="
mkdir -p "$DATA_DIR"

echo "Downloading general-verifier..."
hf download TIGER-Lab/general-verifier --local-dir "$DATA_DIR/general-verifier"

echo "Preprocessing MaCroScope-Physics dataset..."
cd "$REPO_ROOT"
python data_preprocess_physics.py --local-dir "$DATA_DIR/macroscope-physics"

# Verify everything
echo "=== Verifying setup ==="
MODEL_PATH="/lustre-storage/fsx_0/checkpoints/Qwen3/Qwen3-8B"
for f in "$MODEL_PATH/config.json" "$DATA_DIR/general-verifier/config.json" "$DATA_DIR/macroscope-physics/train.parquet" "$DATA_DIR/macroscope-physics/test.parquet"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: Missing $f"
        exit 1
    fi
    echo "OK: $f"
done

echo ""
echo "=== Setup complete at $(date) ==="
