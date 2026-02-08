#!/bin/bash
# Setup script for VLLM-based KaniTTS in a fresh conda environment

set -e

echo "================================================"
echo "KaniTTS VLLM Environment Setup"
echo "================================================"

# Configuration
ENV_NAME="kanitts-vllm-test"
PYTHON_VERSION="3.10"

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "Error: conda is not installed or not in PATH"
    echo "Please install Anaconda or Miniconda first"
    exit 1
fi

# Remove existing environment if it exists
echo ""
echo "Checking for existing environment..."
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Environment '${ENV_NAME}' already exists"
    read -p "Do you want to remove and recreate it? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing environment..."
        conda env remove -n ${ENV_NAME} -y
    else
        echo "Using existing environment"
        conda activate ${ENV_NAME}
        echo "Environment ready!"
        exit 0
    fi
fi

# Create new conda environment
echo ""
echo "Creating new conda environment: ${ENV_NAME}"
conda create -n ${ENV_NAME} python=${PYTHON_VERSION} -y

# Activate environment
echo ""
echo "Activating environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ${ENV_NAME}

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install PyTorch with CUDA support
echo ""
echo "Installing PyTorch with CUDA 12.1..."
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install core dependencies
echo ""
echo "Installing core dependencies..."
pip install transformers>=4.40.0 peft>=0.10.0 safetensors>=0.4.0

# Install VLLM
echo ""
echo "Installing VLLM..."
pip install vllm>=0.6.0

# Install audio dependencies
echo ""
echo "Installing audio dependencies..."
pip install nemo-toolkit[tts]>=2.0.0
pip install soundfile>=0.12.0
pip install scipy>=1.10.0
pip install numpy>=1.24.0
pip install librosa>=0.10.0

# Install API server dependencies
echo ""
echo "Installing API server dependencies..."
pip install fastapi>=0.100.0
pip install "uvicorn[standard]>=0.22.0"
pip install pydantic>=2.0.0

# Install config dependencies
echo ""
echo "Installing config dependencies..."
pip install omegaconf>=2.3.0

# Install text processing dependencies
echo ""
echo "Installing text processing dependencies..."
pip install inflect>=7.0.0

# Install testing dependencies
echo ""
echo "Installing testing dependencies..."
pip install requests>=2.31.0

# Run tests
echo ""
echo "================================================"
echo "Running VLLM Implementation Tests"
echo "================================================"
python test_vllm.py

if [ $? -eq 0 ]; then
    echo ""
    echo "================================================"
    echo "✅ Setup Complete!"
    echo "================================================"
    echo ""
    echo "Environment: ${ENV_NAME}"
    echo ""
    echo "To activate this environment, run:"
    echo "  conda activate ${ENV_NAME}"
    echo ""
    echo "To start the server, run:"
    echo "  python server.py"
    echo ""
    echo "To test the API, run:"
    echo "  curl http://localhost:8002/health"
    echo ""
else
    echo ""
    echo "================================================"
    echo "❌ Tests Failed"
    echo "================================================"
    echo "Some tests failed. Please check the error messages above."
    exit 1
fi
