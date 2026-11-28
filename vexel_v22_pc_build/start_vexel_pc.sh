#!/usr/bin/env bash
# One-command Linux / macOS PC Launcher for Vexel-Synapse v22
# Tip: Pass `--real-os --llm-url http://127.0.0.1:8080/v1/chat/completions` for real OS + multi-agent mode.
set -euo pipefail

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r requirements_pc.txt
pip install --quiet --force-reinstall --no-deps dist/vexel_synapse-22.0.0-py3-none-any.whl

echo "Starting Vexel-Synapse v22 PC Web UI at http://127.0.0.1:7860 (auto_gpu -> CUDA/MPS/CPU)..."
python run_vexel_ui.py --device auto_gpu --host 127.0.0.1 --port 7860 "$@"
