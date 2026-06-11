#!/bin/bash
# ClinTrialGuard — Setup Script
# Run this first in your AMD Jupyter terminal (xterm)
# Team: team-2469 | TCS AMD AI Hackathon

echo "=========================================="
echo " ClinTrialGuard — Environment Setup"
echo "=========================================="

# Step 1: Install Python dependencies
echo "[1/4] Installing Python packages..."
pip install -q \
    langchain \
    langchain-community \
    langchain-core \
    chromadb \
    pypdf \
    sentence-transformers \
    gradio \
    openai \
    httpx \
    tqdm \
    pandas \
    numpy

echo "[2/4] Installing vLLM for ROCm (AMD GPU)..."
pip install -q vllm

echo "[3/4] Verifying GPU availability..."
python3 -c "
import subprocess
result = subprocess.run(['amd-smi', 'monitor'], capture_output=True, text=True)
print(result.stdout if result.stdout else 'amd-smi not available in this context — GPU check skipped')
"

echo "[4/4] Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Start the model server:  bash serve_model.sh"
echo "  2. In a new terminal, run:  python ingest.py --pdf your_protocol.pdf"
echo "  3. Launch the UI:           python app.py"
echo "=========================================="
