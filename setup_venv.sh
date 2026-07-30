#!/bin/bash
# Setup venv for General-Reasoner training — verl v0.8.0 + GRPO LoRA.
# Run this on a GPU node:
#   srun --partition=h100 --gpus=1 --time=1:30:00 --pty bash
#   bash setup_venv.sh
# flash-attn compiles against a GPU-visible torch, so a GPU node is required.
set -euo pipefail

VENV_DIR="/storage/home/jiaruiliu/.venv-general-reasoner"
REPO_ROOT="/storage/home/jiaruiliu/local/git-repos/cross-domain-transfer/code/General-Reasoner"
DATA_DIR="/storage/home/jiaruiliu/data/general-reasoner"

echo "=== Setting up General-Reasoner environment (verl v0.8.0) ==="

# Create venv. FORCE a clean rebuild: this build swaps torch 2.6->2.8 and vllm 0.8.5->0.11.0.
# Overlaying 0.11.0 on the old venv risks orphaned torch-2.6 .so files (pip removes RECORD
# files on uninstall but mixed CUDA/torch artifacts have burned us before). A from-scratch
# venv is deterministic. NOTE: this wipes ONLY .venv-general-reasoner — NOT the protected
# .venv-vllm-serve used by the qwen36-serve arrays. Set KEEP_VENV=1 to skip the wipe.
if [[ -d "$VENV_DIR" && "${KEEP_VENV:-0}" != "1" ]]; then
    echo "Removing existing venv for clean rebuild: $VENV_DIR"
    rm -rf "$VENV_DIR"
fi
if [[ ! -d "$VENV_DIR" ]]; then
    echo "Creating venv at $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel

# ------------------------------------------------------------------
# Install order matters: vLLM strictly pins torch and will silently
# override it if torch is installed first (verl docs/README_vllm0.8.md,
# docs/start/install.rst L160-164). So install vLLM FIRST and let it
# pull the torch 2.8.0 it needs, then install flash-attn built against that torch.
#
# VERSION CHOICE — vLLM 0.11.0 (NOT 0.8.5): verl v0.8.0's rollout is async-only
# (ray_trainer.py hard-sets async_rollout_mode=True, "sync mode is deprecated"), which
# imports verl/workers/rollout/vllm_rollout/vllm_async_server.py, whose module top does
# `from vllm.entrypoints.cli.serve import run_headless`. run_headless FIRST appears in
# vLLM 0.9.0 — vllm 0.8.5 lacks it, so the whole architecture ImportErrors at launch
# (killed training job 135789 in 3:57). 0.11.0 is verl's own blessed pick
# (docker/verl0.6-cu128-torch2.8.0-fa2.7.4 installs vLLM v0.11.0 + torch 2.8.0 + fa
# 2.7.4.post1 + transformers 4.55.4). All module-top imports verl needs resolve at the
# v0.11.0 tag (FlexibleArgumentParser via the <=0.11.0 else-branch of vllm_async_server.py,
# build_app/init_app_state, v1 AsyncLLM). The multi-node MP-Executor assert
# (vllm_async_server.py:1118, needs >=0.11.1) does NOT fire here: it only triggers when
# data_parallel_size==1 AND per-replica nnodes>1; our rollout is TP=2 => gpus_per_replica_node=2
# => nnodes = world_size//2 = 1, so 0.11.0 is sufficient (0.11.1 would force torch 2.9.0).
# ------------------------------------------------------------------
echo "Installing vLLM 0.11.0 (pulls torch 2.8.0)..."
pip install vllm==0.11.0

echo "Installing flash-attn (prebuilt wheel for torch2.8/cu12/py3.12)..."
# Do NOT do a source build (`pip install flash-attn --no-build-isolation`): on these FSx
# nodes flash-attn's setup.py downloads the prebuilt wheel to /tmp (local disk) then
# os.rename's it into ~/.cache/pip (FSx) — a cross-device move that fails with
# `[Errno 18] Invalid cross-device link` and kills the build (job 135655). Installing the
# prebuilt wheel URL directly skips setup.py entirely (no rename), and --no-cache-dir avoids
# any wheel-cache copy.
#
# VERSION CHOICE — 2.8.3.post1 cu12torch2.8cxx11abiTRUE (ABI-VERIFIED against torch 2.8.0):
# torch flipped its default C++ ABI to NEW-ABI at 2.7 (2.6.0 wheels are manylinux1/old-ABI,
# 2.7.0+ are manylinux_2_28/new-ABI). So unlike the torch-2.6 era, the correct variant for
# torch 2.8 is abiTRUE, not abiFALSE. fa 2.7.4.post1 ships NO torch2.8 wheel (only 2.6/2.7);
# fa 2.8.3.post1 is the earliest release with a prebuilt cu12torch2.8 wheel. Its abiTRUE
# flash_attn_2_cuda.so was symbol-inspected: 27 undefined __cxx11 (new-ABI) c10 symbols,
# 0 old-ABI Ss — and the exact c10::Error ctor it needs
# (_ZN3c105ErrorC2ENS_14SourceLocationENSt7__cxx1112basic_string...) is DEFINED (T) in
# torch 2.8.0's libc10.so. All other undefined c10 syms are c10::cuda::* (served by the
# libc10_cuda.so in fa's NEEDED list). This is the OPPOSITE conclusion from the torch-2.6
# case (where 2.8.3.post1's abiFALSE asset was misbuilt) — the ABI must be re-derived from
# the target torch, never assumed. The sanity block below ACTUALLY imports flash_attn so any
# residual ABI mismatch fails the BUILD, not a 4-node training launch. If vllm's torch pin
# changes, re-derive: check the torch wheel's manylinux tag (1=old-ABI, 2_28=new-ABI) and
# pick the matching fa asset (abiFALSE / abiTRUE) with a torch<minor> wheel that exists.
FA_WHL_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
pip install --no-cache-dir "$FA_WHL_URL"

echo "Installing flashinfer..."
# vLLM 0.11.0 pins flashinfer-python==0.3.1 (see its requires_dist). Match it.
pip install flashinfer-python==0.3.1

echo "Installing verl v0.8.0 (editable; brings peft, tensordict, hydra, ray[default], etc.)..."
pip install -e "$REPO_ROOT/verl"

echo "Installing math-verify (custom reward via compute_score.py)..."
pip install math-verify

# tensordict: verl v0.8.0 needs >=0.8.0,<=0.10.0,!=0.9.0. The editable install
# should satisfy this, but re-assert in case vllm/others moved it.
echo "Asserting tensordict range..."
pip install 'tensordict>=0.8.0,<=0.10.0,!=0.9.0'

# Pin antlr: math-verify/latex2sympy2_extended pulls antlr 4.11, but
# omegaconf/hydra require 4.9.* — 4.9.3 satisfies all three.
echo "Pinning antlr to 4.9.3..."
pip install --no-deps 'antlr4-python3-runtime==4.9.3'

# ------------------------------------------------------------------
# Pin transformers + scipy to numpy<2.0-compatible versions.
# verl pins numpy<2.0.0 (requirements.txt/setup.py) -> numpy resolves to 1.26.4.
# But the LATEST scipy (1.18) is numpy-2.x-era: scipy 1.18's sparse/_sputils.py
# references np.long, which was REMOVED in numpy 1.24 and only re-added in numpy 2.0
# -> `AttributeError: module 'numpy' has no attribute 'long'` the instant vllm imports
# transformers imports scipy (killed build job 135673 in the sanity check). Pin scipy<1.14
# to stay on the numpy-1.x-compatible line.
#
# transformers 4.55.4: this is verl v0.8.0's OWN blessed version
# (docker/verl0.6-cu128-torch2.8.0-fa2.7.4/Dockerfile.base installs transformers==4.55.4)
# AND satisfies vllm 0.11.0's `transformers>=4.55.2`. It carries native Qwen3 support
# (landed 4.51.0) and is numpy-1.x-compatible (requires numpy>=1.17, tokenizers 0.21.x).
# NOTE: this REPLACES the vllm-0.8.5-era pin of 4.51.3 — 4.51.3 is BELOW vllm 0.11.0's
# floor and would be silently upgraded by the vllm install anyway. Placed LAST so nothing
# else re-bumps them before the sanity check.
# ------------------------------------------------------------------
echo "Pinning transformers==4.55.4 + scipy<1.14 (numpy<2.0 / vllm-0.11.0 compatible)..."
pip install 'transformers==4.55.4' 'scipy<1.14'

# ------------------------------------------------------------------
# Sanity checks
# ------------------------------------------------------------------
echo ""
echo "=== Sanity checks ==="
python - <<'PY'
import torch, vllm, importlib.metadata as m
print("torch        :", torch.__version__)
print("vllm         :", vllm.__version__)
print("cuda avail   :", torch.cuda.is_available())
for pkg in ("verl", "peft", "tensordict", "antlr4-python3-runtime", "flash_attn"):
    try:
        print(f"{pkg:13}:", m.version(pkg))
    except Exception as e:
        print(f"{pkg:13}: MISSING ({e})")
# ACTUALLY import flash-attn (not just its version): the wheel can install cleanly but have a
# torch C++ ABI mismatch that only detonates at import (undefined c10 symbol) — that killed
# training job 135712 at launch. Importing bert_padding here (verl's use_remove_padding path)
# makes an ABI mismatch fail the BUILD in ~10min instead of a 4-node training job in 59s.
import flash_attn
from flash_attn.bert_padding import pad_input, unpad_input  # noqa: F401
print("flash_attn import: OK (", flash_attn.__version__, ")")
# Qwen3 native support (replaces the old registry-clobber hack)
from vllm import ModelRegistry
ok = "Qwen3ForCausalLM" in ModelRegistry.get_supported_archs()
print("Qwen3 native :", ok)
assert ok, "Qwen3ForCausalLM not in vLLM registry — registration hack would be needed"
# vLLM must be new enough for verl v0.8.0's async-only rollout. verl imports
# `run_headless` (added in vLLM 0.9.0) at the top of vllm_async_server.py; vllm 0.8.5
# lacked it and ImportErrored a 4-node job at launch (135789). Assert the symbol AND
# actually import verl's rollout module here so a version regression fails the BUILD.
from vllm.entrypoints.cli.serve import run_headless  # noqa: F401
print("vllm run_headless: OK")
import verl.workers.rollout.vllm_rollout.vllm_async_server  # noqa: F401
print("verl vllm_async_server import: OK")
# verl resolves to the repo editable copy, not a stale wheel
import verl
print("verl path    :", verl.__file__)
PY

# ------------------------------------------------------------------
# Models / data — already present; verify, don't re-download.
# ------------------------------------------------------------------
echo ""
echo "=== Verifying models and data (skip download if present) ==="
MODEL_PATH="/lustre-storage/fsx_0/checkpoints/Qwen3/Qwen3-8B"
for f in "$MODEL_PATH/config.json" \
         "$DATA_DIR/general-verifier/config.json" \
         "$DATA_DIR/macroscope-physics/train.parquet" \
         "$DATA_DIR/macroscope-physics/test.parquet"; do
    if [[ -f "$f" ]]; then
        echo "  OK  $f"
    else
        echo "  MISSING  $f  (re-run the relevant download step)"
    fi
done

echo ""
echo "=== Setup complete ==="
echo "Venv:  $VENV_DIR"
echo "Model: $MODEL_PATH"
echo "Data:  $DATA_DIR/macroscope-physics"
echo ""
echo "Submit training with:"
echo "  sbatch $REPO_ROOT/submit_physics_training_sp1.sbatch"
