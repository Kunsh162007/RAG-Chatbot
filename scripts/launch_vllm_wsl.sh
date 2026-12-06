#!/usr/bin/env bash
set -e

export HF_HUB_CACHE="/mnt/d/hf_cache"
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0

echo "Starting vLLM 0.31.0 with PagedAttention, Prefix Caching, and Speculative Decoding..."
/opt/vllm_env/bin/python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --quantization awq \
    --spec-method ngram \
    --spec-tokens 5 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.80 \
    --cpu-offload-gb 1 \
    --max-model-len 2048 \
    --max-num-batched-tokens 512 \
    --enforce-eager \
    --host 0.0.0.0 \
    --port 8000
