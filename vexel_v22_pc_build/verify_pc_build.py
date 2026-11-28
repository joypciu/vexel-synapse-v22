#!/usr/bin/env python3
"""Standalone Verification Suite for the Vexel-Synapse v22 PC Build (Fast-Path + Multi-Agent + Real-OS Approvals)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vexel import ActionCommand, ActionType, VexelChatEngine, VexelWebServer
from vexel.export import inspect_gguf_header, inspect_safetensors_header
from vexel.os_bridge import LinuxOSBridge, MacOSBridge, WindowsOSBridge


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        return

    def do_GET(self) -> None:
        raw = json.dumps({"status": "ok", "object": "list", "data": [{"id": "verify-llm"}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(n).decode("utf-8"))
        msgs = req.get("messages", [])
        sys_msg = msgs[0]["content"] if msgs else ""

        if "Planner Agent" in sys_msg:
            msg_out = {
                "role": "assistant",
                "content": json.dumps({
                    "steps": [{"step": 1, "agent": "coder", "goal": "Compute 12 * 12 and write ma_verify.txt", "verify": "File contains 144"}]
                }),
            }
        elif "Verifier Agent" in sys_msg:
            msg_out = {
                "role": "assistant",
                "content": json.dumps({
                    "verified": True,
                    "notes": "Verified calc=144 and file written",
                    "final_answer": "Verified multi-agent workflow: 12 * 12 = 144 written to ma_verify.txt.",
                }),
            }
        elif "`coder` Specialist Agent" in sys_msg:
            has_tool = any(m.get("role") == "tool" for m in msgs)
            if not has_tool:
                msg_out = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "tc1", "type": "function", "function": {"name": "calc_eval", "arguments": json.dumps({"expr": "12 * 12"})}},
                        {"id": "tc2", "type": "function", "function": {"name": "fs_write", "arguments": json.dumps({"path": "ma_verify.txt", "content": "144"})}},
                    ],
                }
            else:
                msg_out = {"role": "assistant", "content": "Wrote 144 to ma_verify.txt."}
        else:
            msg_out = {"role": "assistant", "content": "Mock LLM response."}

        raw = json.dumps({"id": "cmpl_v", "object": "chat.completion", "model": "verify-llm", "choices": [{"index": 0, "message": msg_out, "finish_reason": "stop"}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main() -> None:
    required = [
        "dist/vexel_synapse-22.0.0-py3-none-any.whl",
        "pretrained_llm/vexel_mini_v21.pt",
        "pretrained_llm/mother_ai_memory.json",
        "pretrained_llm/gguf_pc/vexel_q4_0.gguf",
        "pretrained_llm/gguf_pc/mmproj_f16.gguf",
        "pretrained_llm/gguf_pc/run_llama_server.bat",
        "pretrained_llm/gguf_pc/run_llama_server.sh",
        "pretrained_llm/mlx_macos/model.safetensors",
        "start_vexel_windows.bat",
        "start_vexel_windows.ps1",
        "start_vexel_pc.sh",
        "Dockerfile",
        "run_vexel_ui.py",
        "run_vexel_llm.py",
        "vexel/llm_client.py",
        "vexel/multi_agent.py",
    ]
    missing = [r for r in required if not (ROOT / r).exists()]
    assert not missing, f"Missing PC build files: {missing}"

    # 1. Verify binary GGUF v3 header & MLX safetensors header
    magic, ver, n_tensors, _ = inspect_gguf_header(ROOT / "pretrained_llm" / "gguf_pc" / "vexel_q4_0.gguf")
    assert (magic, ver) == (b"GGUF", 3) and n_tensors > 10
    st_hdr = inspect_safetensors_header(ROOT / "pretrained_llm" / "mlx_macos" / "model.safetensors")
    assert st_hdr["__metadata__"]["format"] == "mlx"

    # 2. Verify Desktop Bridges (Windows, macOS, Linux) in dry_run mode
    for bridge_cls in (WindowsOSBridge, MacOSBridge, LinuxOSBridge):
        br = bridge_cls(dry_run=True)
        snap = br.capture_screen()
        for at in (ActionType.CLICK, ActionType.TYPE_TEXT, ActionType.KEY_COMBO, ActionType.OPEN_APP, ActionType.SYSTEM_SETTING):
            out = br.execute_raw_action(
                ActionCommand(at, x=0.5, y=0.5, text="test", target_label="wifi", metadata={"setting": "wifi", "value": "on"}),
                snap,
            )
            assert out.success

    # 3. Verify live PC Web UI + OpenAI API + SSE Streaming + Multi-Step Workflow + Multi-Agent LLM + Interactive Approvals
    mock_llm = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    llm_port = mock_llm.server_address[1]
    threading.Thread(target=mock_llm.serve_forever, daemon=True).start()

    try:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            eng = VexelChatEngine.from_checkpoint(
                ckpt_path=ROOT / "pretrained_llm" / "vexel_mini_v21.pt",
                mother_memory_path=ROOT / "pretrained_llm" / "mother_ai_memory.json",
                workspace_dir=ws,
                device_policy="auto_gpu",
                llm_url=f"http://127.0.0.1:{llm_port}/v1/chat/completions",
                llm_model="verify-llm",
            )
            srv = VexelWebServer(eng, host="127.0.0.1", port=0)
            host, port = srv.start_background()
            base = f"http://{host}:{port}"
            try:
                with urllib.request.urlopen(f"{base}/health") as r:
                    assert json.loads(r.read())["status"] == "ok"

                # Complex 4-step workflow over HTTP
                req = urllib.request.Request(
                    f"{base}/api/chat",
                    data=json.dumps({
                        "message": "Enable wifi, calculate (640 + 160) * 1.15, write pc_report.txt with the result, and create a saved note"
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as r:
                    res = json.loads(r.read())
                    assert res["executed"] and res["os_state"]["wifi_enabled"]
                    assert (ws / "pc_report.txt").read_text(encoding="utf-8").strip() == "920"

                # Multi-agent Planner -> Coder -> Verifier loop over HTTP
                ma_req = urllib.request.Request(
                    f"{base}/api/chat",
                    data=json.dumps({"message": "/agent Compute 12 * 12 and write ma_verify.txt"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(ma_req) as r:
                    ma_res = json.loads(r.read())
                    assert ma_res["executed"] and ma_res["intent"] == "multi_agent"
                    assert (ws / "ma_verify.txt").read_text(encoding="utf-8").strip() == "144"

                # Verify SSE streaming endpoint
                s_req = urllib.request.Request(
                    f"{base}/api/chat/stream",
                    data=json.dumps({"message": "What is -5 + 12?"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(s_req) as r:
                    sse_txt = r.read().decode("utf-8")
                    assert "**7**" in sse_txt and '"event": "done"' in sse_txt
            finally:
                srv.stop()

            # Verify deadlock-free Interactive Approval flow in Real-OS mode (Windows dry_run)
            eng_real = VexelChatEngine.from_checkpoint(
                ckpt_path=ROOT / "pretrained_llm" / "vexel_mini_v21.pt",
                mother_memory_path=ROOT / "pretrained_llm" / "mother_ai_memory.json",
                workspace_dir=ws,
                os_bridge=WindowsOSBridge(dry_run=True),
                interactive_approvals=True,
                approval_timeout_s=5.0,
            )
            srv2 = VexelWebServer(eng_real, host="127.0.0.1", port=0)
            h2, p2 = srv2.start_background()
            try:
                box = {}
                def _run():
                    rq = urllib.request.Request(
                        f"http://{h2}:{p2}/api/chat",
                        data=json.dumps({"message": "Turn on bluetooth"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(rq, timeout=10) as resp:
                        box["res"] = json.loads(resp.read())
                th = threading.Thread(target=_run)
                th.start()
                pending = []
                for _ in range(40):
                    with urllib.request.urlopen(f"http://{h2}:{p2}/api/approvals", timeout=2) as r:
                        pending = json.loads(r.read())["pending"]
                    if pending:
                        break
                    time.sleep(0.05)
                assert len(pending) == 1
                ap_req = urllib.request.Request(
                    f"http://{h2}:{p2}/api/approvals/respond",
                    data=json.dumps({"approval_id": pending[0]["approval_id"], "approved": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(ap_req, timeout=2) as r:
                    assert json.loads(r.read())["ok"] is True
                th.join(timeout=5)
                assert box["res"]["executed"] is True
            finally:
                srv2.stop()
    finally:
        mock_llm.shutdown()

    print(json.dumps({
        "build": "PC_BUILD_VERIFIED",
        "wheel": "dist/vexel_synapse-22.0.0-py3-none-any.whl",
        "gguf_v3_tensors": n_tensors,
        "mlx_safetensors": True,
        "http_sse_and_4step_workflow": True,
        "multi_agent_llm_verified": True,
        "interactive_os_approvals_verified": True,
    }, indent=2))


if __name__ == "__main__":
    main()
