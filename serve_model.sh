#!/bin/bash
# ClinTrialGuard — Model Server
# Serves Qwen3-30B via vLLM on AMD MI300X GPU
# Run this in Terminal 1 of your Jupyter environment
# Keep it running while using the app

echo "Starting Qwen3-30B model server..."
echo "This will take 2-4 minutes on first load."
echo "Server will be available at: http://localhost:8000"
echo ""

VLLM_USE_TRITON_FLASH_ATTN=0 vllm serve Qwen/Qwen3-30B \
    --served-model-name Qwen3-30B \
    --api-key clintrialguard-key \
    --port 8000 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --trust-remote-code \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.85

# Notes:
# --max-model-len 16384   : handles most clinical trial protocols (up to ~12K tokens)
# --gpu-memory-utilization 0.85 : leaves headroom for 3 parallel agent calls
# Qwen3-30B needs ~65GB VRAM — well within the 192GB MI300X budget
