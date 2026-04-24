#!/bin/bash
# 3D Reconstruction Setup for Mac M2 (Apple Silicon)
# Installs Shap-E and optional cloud API tools

set -e

echo "================================"
echo "3D Reconstruction Setup (Mac M2)"
echo "================================"

# Check for conda
if ! command -v conda &> /dev/null; then
    echo "Error: conda not found."
    echo "Install Miniconda from: https://docs.conda.io/en/latest/miniconda.html"
    echo "Choose the 'macOS Apple M1 64-bit' version"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Create conda environment
echo ""
echo "Creating conda environment 'recon3d'..."
conda create -n recon3d python=3.10 -y || true

# Activate environment
echo ""
echo "Activating environment..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate recon3d

# Install PyTorch with MPS support
echo ""
echo "Installing PyTorch (with MPS/Metal support)..."
pip install --upgrade pip
pip install torch torchvision torchaudio

# Verify MPS is available
echo ""
echo "Verifying MPS (Metal) support..."
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"

# Clone and install Shap-E
echo ""
echo "Installing Shap-E..."
if [ ! -d "$SCRIPT_DIR/shap-e" ]; then
    git clone https://github.com/openai/shap-e.git "$SCRIPT_DIR/shap-e"
fi
cd "$SCRIPT_DIR/shap-e"
pip install -e .

# Install additional dependencies
echo ""
echo "Installing additional packages..."
pip install Pillow trimesh numpy scipy

# Install rembg for background removal (optional but useful)
echo ""
echo "Installing rembg for background removal..."
pip install rembg

# Install replicate for cloud API (optional)
echo ""
echo "Installing Replicate API client (for cloud-based high-quality generation)..."
pip install replicate

# Create directories
mkdir -p "$SCRIPT_DIR/_inputs"
mkdir -p "$SCRIPT_DIR/_outputs"

# Copy scripts
cp "$SCRIPT_DIR/runners/run_shap_e.py" "$SCRIPT_DIR/shap-e/" 2>/dev/null || true

echo ""
echo "================================"
echo "Setup Complete!"
echo "================================"
echo ""
echo "Your environment is ready. Here's how to use it:"
echo ""
echo "1. Activate the environment:"
echo "   conda activate recon3d"
echo ""
echo "2. LOCAL GENERATION (Shap-E - runs on your M2):"
echo "   cd $SCRIPT_DIR"
echo ""
echo "   # From text:"
echo "   python runners/run_shap_e.py --text 'a wooden chair'"
echo ""
echo "   # From image:"
echo "   python runners/run_shap_e.py --image _input_imgs/your_image.png"
echo ""
echo "3. CLOUD GENERATION (Higher quality, requires API key):"
echo "   export REPLICATE_API_TOKEN='your_token_here'"
echo "   python runners/run_cloud_3d.py --image _input_imgs/your_image.png"
echo ""
echo "Place your input images in: $SCRIPT_DIR/_inputs/"
echo "Outputs will be saved to: $SCRIPT_DIR/_outputs/"
echo ""
