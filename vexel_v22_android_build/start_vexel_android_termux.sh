#!/data/data/com.termux/files/usr/bin/bash
# One-command Android Mobile Launcher (Termux + Vexel APK Accessibility Bridge + Local LLM)
set -euo pipefail

echo "[1/4] Checking Termux packages..."
pkg update -y
pkg install -y python python-numpy

echo "[2/4] Ensuring PyTorch is available..."
python -c "import torch" 2>/dev/null || pip install torch

LLM_URL="${VEXEL_LLM_URL:-http://127.0.0.1:8080/v1/chat/completions}"
if command -v llama-server >/dev/null 2>&1 && [ -f "pretrained_llm/gguf_mobile/vexel_q4_0.gguf" ]; then
  echo "[3/4] Starting local Termux llama-server on 127.0.0.1:9931..."
  (cd pretrained_llm/gguf_mobile && bash run_termux_llama_server.sh >/dev/null 2>&1 &)
  LLM_URL="http://127.0.0.1:9931/v1/chat/completions"
else
  echo "[3/4] Using on-device LiteRT-LM / OpenAI endpoint at ${LLM_URL}..."
fi

echo "[4/4] Starting Vexel-Synapse v22 Android Multi-Agent UI (http://127.0.0.1:7860)..."
echo "Enable 'Vexel-Synapse OS Bridge' in Android Accessibility Settings for live UI/Settings control (:7861)."
python run_vexel_ui.py \
  --device cpu_first --int8-cpu \
  --real-os --os-target android \
  --android-bridge-url http://127.0.0.1:7861 \
  --llm-url "${LLM_URL}" \
  --host 127.0.0.1 --port 7860 "$@"
