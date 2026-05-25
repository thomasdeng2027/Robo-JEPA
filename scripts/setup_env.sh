#!/usr/bin/env bash
# setup_env.sh — Create / update the robo-jepa conda environment.
# Usage:
#   bash scripts/setup_env.sh            # create fresh env
#   bash scripts/setup_env.sh --update   # update existing env

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="robo-jepa"

echo "=== Robo-JEPA Environment Setup ==="
echo "Repo root: $REPO_ROOT"

# ── Detect CUDA ───────────────────────────────────────────────────────────────
detect_cuda() {
    if command -v nvcc &>/dev/null; then
        CUDA_VER=$(nvcc --version | grep -oP "release \K[0-9]+\.[0-9]+" | head -1)
        CUDA_MAJOR=$(echo "$CUDA_VER" | cut -d. -f1)
        CUDA_MINOR=$(echo "$CUDA_VER" | cut -d. -f2)
        echo "Detected CUDA toolkit: $CUDA_VER"
    elif command -v nvidia-smi &>/dev/null; then
        CUDA_VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
        echo "No nvcc found; driver version: $CUDA_VER (defaulting to cu118)"
        CUDA_MAJOR=11; CUDA_MINOR=8
    else
        echo "No GPU found — installing CPU-only PyTorch"
        CUDA_MAJOR=0; CUDA_MINOR=0
    fi
}

detect_cuda

if   [[ $CUDA_MAJOR -ge 12 ]]; then TORCH_EXTRA="--index-url https://download.pytorch.org/whl/cu121"
elif [[ $CUDA_MAJOR -eq 11 && $CUDA_MINOR -ge 8 ]]; then TORCH_EXTRA="--index-url https://download.pytorch.org/whl/cu118"
elif [[ $CUDA_MAJOR -eq 11 ]]; then TORCH_EXTRA="--index-url https://download.pytorch.org/whl/cu117"
else TORCH_EXTRA=""; fi

echo "PyTorch install source: ${TORCH_EXTRA:-CPU}"

# ── Create or activate environment ────────────────────────────────────────────
if conda env list | grep -qw "$ENV_NAME"; then
    if [[ "${1:-}" == "--update" ]]; then
        echo "Activating existing env: $ENV_NAME"
    else
        echo "Env '$ENV_NAME' already exists. Use --update to update, or remove it first."
        echo "  conda env remove -n $ENV_NAME"
        exit 1
    fi
else
    echo "Creating conda env: $ENV_NAME (python=3.10)"
    conda create -y -n "$ENV_NAME" python=3.10
fi

# Activate inside the script
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

# ── PyTorch ──────────────────────────────────────────────────────────────────
echo "Installing PyTorch..."
pip install torch==2.1.2 torchvision==0.16.2 $TORCH_EXTRA

# ── Core requirements ─────────────────────────────────────────────────────────
echo "Installing core requirements..."
pip install -r "$REPO_ROOT/requirements.txt"

# ── LIBERO ────────────────────────────────────────────────────────────────────
echo "Installing LIBERO..."
if [[ -d "$REPO_ROOT/../LIBERO" ]]; then
    echo "  Found local LIBERO clone at ../LIBERO — installing in editable mode"
    pip install -e "$REPO_ROOT/../LIBERO"
else
    echo "  Installing LIBERO from GitHub..."
    pip install "git+https://github.com/Lifelong-Robot-Learning/LIBERO.git"
fi

# ── robosuite (LIBERO dependency) ─────────────────────────────────────────────
# LIBERO installs its own robosuite pin; skip if already satisfied
pip install "robosuite>=1.4.0" || true

# ── VideoSAUR (optional slot encoder) ────────────────────────────────────────
# VideoSAUR is NOT installed as a package (its pyproject.toml pins python~=3.8
# which conflicts with this env's Python 3.10). Instead, slot_encoder_interface.py
# adds cjepa/src/third_party/videosaur to sys.path at runtime — no install needed.
echo "Skipping VideoSAUR pip install (imported via sys.path at runtime)"

# ── Robo-JEPA itself ──────────────────────────────────────────────────────────
echo "Installing Robo-JEPA in editable mode..."
pip install -e "$REPO_ROOT"

echo ""
echo "=== Setup complete. ==="
echo "Activate with:  conda activate $ENV_NAME"
echo "Sanity check:   python scripts/sanity_check.py"
