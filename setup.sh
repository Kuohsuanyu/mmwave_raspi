#!/bin/bash
# setup.sh — One-time setup for Raspberry Pi
# Usage: bash setup.sh

set -e
echo "=== SimpleCNNGRU RPi Setup ==="

# Update pip
python3 -m pip install --upgrade pip

# Install dependencies
echo "[1/2] Installing Python dependencies..."
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy scipy

echo "[2/2] Verifying installation..."
python3 -c "
import torch, numpy, scipy
print(f'  torch  {torch.__version__}')
print(f'  numpy  {numpy.__version__}')
print(f'  scipy  {scipy.__version__}')
print('  OK')
"

echo ""
echo "=== Setup complete ==="
echo "Run inference: python src/infer.py"
echo "Benchmark only: python src/infer.py --benchmark"
