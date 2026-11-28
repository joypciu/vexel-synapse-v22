@echo off
setlocal
title Vexel-Synapse v22 PC Assistant
if not exist ".venv" (
    echo [1/3] Creating Python virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate.bat
echo [2/3] Installing Vexel-Synapse PC wheel and dependencies...
pip install --quiet --upgrade pip
pip install --quiet -r requirements_pc.txt
pip install --quiet --force-reinstall --no-deps dist\vexel_synapse-22.0.0-py3-none-any.whl
echo [3/3] Starting Vexel-Synapse v22 Web UI at http://127.0.0.1:7860 ...
echo Tip: Pass --real-os --llm-url http://127.0.0.1:8080/v1/chat/completions to enable live OS control + multi-agent LLM.
start "" http://127.0.0.1:7860
python run_vexel_ui.py --device auto_gpu --host 127.0.0.1 --port 7860 %*
pause
