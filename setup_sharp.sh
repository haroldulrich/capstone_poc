#!/bin/bash
# SHARP 3D Setup -- works with conda, venv, or bare Python
# SHARP generates 3D Gaussian splats from a single image on Apple Silicon (MPS).
# Requires Python 3.13+ and PyTorch 2.8+.

set -e

echo "=============================="
echo "SHARP 3D Setup (Apple Silicon)"
echo "=============================="

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- Detect current Python environment ---

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo "none")
PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)

ENV_TYPE="none"
ENV_NAME=""

if [ -n "$CONDA_DEFAULT_ENV" ]; then
    ENV_TYPE="conda"
    ENV_NAME="$CONDA_DEFAULT_ENV"
elif [ -n "$VIRTUAL_ENV" ]; then
    ENV_TYPE="venv"
    ENV_NAME="$(basename "$VIRTUAL_ENV")"
else
    ENV_TYPE="system"
    ENV_NAME="system python"
fi

echo ""
echo "Detected environment:"
echo "  Type:    $ENV_TYPE ($ENV_NAME)"
echo "  Python:  $PYTHON_VERSION"

# --- Check Python version ---

NEED_NEW_ENV=false

if [ "$PYTHON_VERSION" = "none" ]; then
    echo "  Status:  No python3 found"
    NEED_NEW_ENV=true
elif [ "$PYTHON_MAJOR" -lt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 13 ]); then
    echo "  Status:  Python $PYTHON_VERSION is below 3.13 (required by SHARP)"
    NEED_NEW_ENV=true
else
    echo "  Status:  Python $PYTHON_VERSION is compatible"
fi

# --- Create new env only if current one won't work ---

if [ "$NEED_NEW_ENV" = true ]; then
    echo ""
    echo "SHARP requires Python >= 3.13. Your current env has $PYTHON_VERSION."
    echo ""

    if command -v conda &> /dev/null; then
        echo "Conda detected. Creating 'sharp3d' environment..."
        conda create -n sharp3d python=3.13 -y || true
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate sharp3d
        ENV_TYPE="conda"
        ENV_NAME="sharp3d"
    elif command -v python3.13 &> /dev/null; then
        echo "Found python3.13 on PATH. Creating venv..."
        python3.13 -m venv "$SCRIPT_DIR/.venv-sharp"
        source "$SCRIPT_DIR/.venv-sharp/bin/activate"
        ENV_TYPE="venv"
        ENV_NAME=".venv-sharp"
    else
        echo "Error: No Python >= 3.13 available and no conda to create one."
        echo ""
        echo "Options:"
        echo "  1. brew install python@3.13"
        echo "  2. brew install miniconda && conda init zsh"
        echo "  3. Use pyenv: pyenv install 3.13.0 && pyenv shell 3.13.0"
        exit 1
    fi

    echo ""
    echo "Now using: $ENV_TYPE ($ENV_NAME)"
fi

# --- Install dependencies ---

echo ""
echo "Installing PyTorch (with MPS/Metal support)..."
pip install --upgrade pip
pip install torch torchvision torchaudio

# Verify MPS is available
echo ""
echo "Verifying MPS (Metal) support..."
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'MPS available: {torch.backends.mps.is_available()}')"

# Install SHARP from GitHub
echo ""
echo "Installing SHARP..."
pip install git+https://github.com/apple/ml-sharp.git

# Verify SHARP CLI is available
echo ""
echo "Verifying SHARP installation..."
if sharp --help > /dev/null 2>&1; then
    echo "SHARP CLI installed successfully."
    SHARP_PATH="$(which sharp)"
    echo "  Binary: $SHARP_PATH"
else
    echo "Error: 'sharp' command not found after installation."
    echo "Try: pip install git+https://github.com/apple/ml-sharp.git"
    exit 1
fi

# Create output directory
mkdir -p "$SCRIPT_DIR/_sharp_outputs"

echo ""
echo "=============================="
echo "SHARP Setup Complete!"
echo "=============================="
echo ""
echo "Environment: $ENV_TYPE ($ENV_NAME)"
echo ""
if [ "$ENV_TYPE" = "conda" ] && [ "$ENV_NAME" = "sharp3d" ]; then
    echo "1. Activate the environment:"
    echo "   conda activate sharp3d"
elif [ "$ENV_TYPE" = "venv" ] && [ "$ENV_NAME" = ".venv-sharp" ]; then
    echo "1. Activate the environment:"
    echo "   source $SCRIPT_DIR/.venv-sharp/bin/activate"
else
    echo "1. SHARP was installed into your current environment ($ENV_NAME)."
    echo "   No activation step needed."
fi
echo ""
echo "2. Generate a 3D Gaussian splat from an image:"
echo "   python runners/run_sharp.py --image _input_imgs/photo.png"
echo ""
echo "   Output: _sharp_outputs/photo/"
echo ""
