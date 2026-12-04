#!/usr/bin/env bash
# Локальная модель на одной выделенной карте, HTTP доступен только на сервере.
set -euo pipefail
: "${LLAMA_SERVER:?Укажите путь к llama-server}" "${NIMBUS_GGUF:?Укажите путь к проверенной модели GGUF}" "${CUDA_VISIBLE_DEVICES:?Укажите одну GPU}"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ ]] || { echo "Требуется индекс одной GPU" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
exec "$LLAMA_SERVER" --model "$NIMBUS_GGUF" --alias Qwen3-1.7B --host 127.0.0.1 --port "${NIMBUS_MODEL_PORT:-24533}" \
  --gpu-layers 99 --ctx-size 32768 --parallel 8 --batch-size 384 --ubatch-size 128 \
  --threads 4 --threads-batch 4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  --reasoning off --chat-template-kwargs '{"enable_thinking":false}' --no-webui --metrics
