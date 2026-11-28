# One-command Windows PowerShell Launcher for Vexel-Synapse v22 PC Build
# Tip: Run `.\start_vexel_windows.ps1 --real-os --llm-url http://127.0.0.1:8080/v1/chat/completions`
$ErrorActionPreference = "Stop"
if (!(Test-Path ".venv")) {
    python -m venv .venv
}
.\.venv\Scripts\Activate.ps1
pip install --quiet --upgrade pip
pip install --quiet -r requirements_pc.txt
pip install --quiet --force-reinstall --no-deps dist\vexel_synapse-22.0.0-py3-none-any.whl
Write-Host "Vexel-Synapse v22 PC Web UI starting at http://127.0.0.1:7860 (auto_gpu -> CUDA/CPU)..."
Start-Process "http://127.0.0.1:7860"
python run_vexel_ui.py --device auto_gpu --host 127.0.0.1 --port 7860 @args
