#!/usr/bin/env python3
"""Production Launcher for Vexel-Synapse v22 Multi-Agent Continuum Web Chat UI & OpenAI-Compatible API (PC + Android)."""

from __future__ import annotations

import argparse
from pathlib import Path

from vexel.chatbot import VexelChatEngine
from vexel.web_ui import VexelWebServer

SCRIPT_DIR = Path(__file__).resolve().parent


def _resolve_asset(path_str: str) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    alt = SCRIPT_DIR / path_str
    return alt if alt.exists() else p


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Vexel-Synapse v22 Continuum Production Chat UI & Multi-Agent API.")
    parser.add_argument("--ckpt", type=str, default="pretrained_llm/vexel_mini_v21.pt")
    parser.add_argument("--memory", type=str, default="pretrained_llm/mother_ai_memory.json")
    parser.add_argument("--workspace", type=str, default="vexel_workspace")
    parser.add_argument("--device", type=str, default="cpu_first", choices=["cpu_first", "auto_gpu", "cuda", "mps", "cpu"])
    parser.add_argument("--int8-cpu", action="store_true")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--terminal", action="store_true", help="Run interactive terminal chat.")

    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--sim", action="store_true", help="Use safe in-memory OS simulator (default).")
    mode_grp.add_argument("--real-os", action="store_true", help="Enable real Windows/macOS/Linux/Android OS control (with confirmation gate).")
    parser.add_argument("--os-target", type=str, default="auto", choices=["auto", "windows", "macos", "linux", "android", "sim"])
    parser.add_argument("--android-bridge-url", type=str, default=None, help="Native Android Accessibility loopback URL (default: http://127.0.0.1:7861).")
    parser.add_argument("--approval-timeout", type=float, default=60.0, help="Seconds to wait for user confirmation of sensitive real-OS actions.")

    parser.add_argument("--llm-url", type=str, default=None, help="OpenAI-compatible chat completions URL (e.g. http://127.0.0.1:8080/v1/chat/completions).")
    parser.add_argument("--llm-model", type=str, default=None, help="Model name for the LLM backend.")
    parser.add_argument("--llm-api-key", type=str, default=None, help="Optional Bearer API key for the LLM backend.")
    args = parser.parse_args()

    ws_dir = Path(args.workspace)
    ws_dir.mkdir(parents=True, exist_ok=True)
    os_mode = "real" if args.real_os else "sim"

    engine = VexelChatEngine.from_checkpoint(
        ckpt_path=_resolve_asset(args.ckpt),
        mother_memory_path=_resolve_asset(args.memory),
        workspace_dir=ws_dir,
        device_policy=args.device,
        enable_cpu_int8=args.int8_cpu,
        os_mode=os_mode,
        os_target=args.os_target,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        llm_api_key=args.llm_api_key,
        android_bridge_url=args.android_bridge_url,
        approval_timeout_s=args.approval_timeout,
    )

    llm_state = "CONNECTED" if engine.llm_client.is_available(force_check=True) else (
        f"OFFLINE ({engine.llm_client.chat_url})" if engine.llm_client.configured else "NOT CONFIGURED (fast-path mode)"
    )

    if args.terminal:
        print(f"Vexel-Synapse v22 Terminal Chat | OS={os_mode.upper()} ({engine.os_bridge.platform_name}) | LLM={llm_state}")
        print("Type 'exit' to quit.\n")
        while True:
            try:
                user_msg = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if user_msg.lower() in ("exit", "quit"):
                break
            resp = engine.chat(user_msg)
            print(f"\nVexel [{resp.compute_tier} | {resp.intent} | {resp.latency_ms}ms]> {resp.reply}\n")
        return

    server = VexelWebServer(engine, host=args.host, port=args.port)
    print(f"Vexel-Synapse v22 Continuum Web UI: http://{args.host}:{args.port}")
    print(f"OpenAI-compatible API endpoint:     http://{args.host}:{args.port}/v1/chat/completions")
    print(f"OS Bridge Mode:                     {os_mode.upper()} ({engine.os_bridge.platform_name})")
    print(f"Multi-Agent LLM Backend:            {llm_state}")
    server.serve_forever()


if __name__ == "__main__":
    main()
