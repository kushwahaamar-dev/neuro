#!/bin/bash
# Vultr GPU Setup Script for NeuroTrack Training
# Run this on the Vultr instance after SSH

set -e

echo "=========================================="
echo "  NeuroTrack Training Setup"
echo "=========================================="

# Update system
echo "[1/6] Updating system..."
apt update && apt upgrade -y

# Install essentials
echo "[2/6] Installing essentials..."
apt install -y python3-pip python3-venv git tmux htop unzip

# Verify GPU
echo "[3/6] Verifying GPU..."
nvidia-smi

# Create virtual environment
echo "[4/6] Creating Python environment..."
python3 -m venv ~/venv
source ~/venv/bin/activate

# Install PyTorch with CUDA
echo "[5/6] Installing PyTorch + CUDA..."
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
echo "[6/6] Installing dependencies..."
pip install numpy scipy scikit-learn pandas matplotlib seaborn
pip install einops tqdm pyyaml
pip install xgboost lightgbm
pip install PyWavelets

# Verify PyTorch CUDA
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"

echo ""
echo "=========================================="
echo "  Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Extract data:  tar -xzvf neurotrack_data.tar.gz"
echo "  2. Start tmux:    tmux new -s training"
echo "  3. Activate env:  source ~/venv/bin/activate"
echo "  4. Run training:  cd ~/opus && python train_ultimate.py --epochs 100"
echo ""
