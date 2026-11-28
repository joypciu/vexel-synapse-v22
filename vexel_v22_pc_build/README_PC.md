# Vexel-Synapse v22 — PC Build (Windows, Linux, macOS)

Self-contained PC release of **Vexel-Synapse v22** with:
- **Real Generative Multi-Agent Engine:** Planner -> Specialist Agents (`researcher`, `coder`, `os_operator`, `general`) -> Verifier backed by any OpenAI-compatible LLM (`llama.cpp` server, Ollama, LM Studio, or cloud API)
- **Real PC OS & Settings Control (`--real-os`):** Native `WindowsOSBridge`, `MacOSBridge`, and `LinuxOSBridge` with UI Automation / Accessibility inspection, full keyboard/mouse/shortcut control, and real system settings (`wifi`, `bluetooth`, `volume`, `brightness`, `ms-settings:` URIs) guarded by an interactive Web UI confirmation banner
- **Pre-built Python wheel:** `dist/vexel_synapse-22.0.0-py3-none-any.whl`
- **Trained local checkpoint & exports:** `pretrained_llm/vexel_mini_v21.pt`, `mother_ai_memory.json`, GGUF v3 + 9 LoRAs, MLX safetensors

## Quickstart

### 1. Safe Simulator + Fast-Path Mode (Default)
```bash
python run_vexel_ui.py --device auto_gpu --port 7860
```

### 2. Real PC OS Control + Local `llama.cpp` Multi-Agent Mode
Start your local instruction-tuned GGUF model with `llama-server` (port `8080`, `--jinja` enabled for tool calling):
```bash
llama-server -m your-instruct-model.gguf --jinja --host 127.0.0.1 --port 8080
```
Then launch Vexel in real OS + multi-agent mode:
```bash
python run_vexel_ui.py --real-os --llm-url http://127.0.0.1:8080/v1/chat/completions --port 7860
```
- Sensitive real-OS actions (system settings, shell execution, financial/destructive actions) display an interactive **Confirm OS Action (Approve / Deny)** banner in the Web UI before executing.
- You can prefix any prompt with `/agent ...` to force the Planner -> Specialist -> Verifier loop, or reconfigure the LLM endpoint live via `POST /api/llm/config`.

### Windows One-Click Launchers
```powershell
.\start_vexel_windows.ps1 --real-os --llm-url http://127.0.0.1:8080/v1/chat/completions
```

### Verify PC Build
```bash
python verify_pc_build.py
```
