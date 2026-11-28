#!/usr/bin/env python3
"""Standalone Verification Suite for the Vexel-Synapse v22 Android Mobile Build."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import urllib.request
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vexel import ActionCommand, ActionType, VexelChatEngine, VexelWebServer
from vexel.export import inspect_gguf_header
from vexel.os_bridge import AndroidOSBridge, parse_uiautomator_xml


def main() -> None:
    required = [
        "start_vexel_android_termux.sh",
        "pretrained_llm/vexel_mini_v21.pt",
        "pretrained_llm/mother_ai_memory.json",
        "pretrained_llm/litert_android/vexel_prefill_stateful.pt",
        "pretrained_llm/litert_android/vexel_decode_stateful.pt",
        "pretrained_llm/litert_android/litertlm_manifest.json",
        "pretrained_llm/executorch_mobile/executorch_manifest.json",
        "pretrained_llm/gguf_mobile/vexel_q4_0.gguf",
        "pretrained_llm/gguf_mobile/run_termux_llama_server.sh",
        "android_app/settings.gradle.kts",
        "android_app/build.gradle.kts",
        "android_app/app/build.gradle.kts",
        "android_app/app/src/main/AndroidManifest.xml",
        "android_app/app/src/main/res/xml/vexel_accessibility_config.xml",
        "android_app/app/src/main/java/com/vexel/synapse/MainActivity.kt",
        "android_app/app/src/main/java/com/vexel/synapse/VexelAccessibilityService.kt",
        "android_app/app/src/main/java/com/vexel/synapse/OnDeviceLlmRuntime.kt",
        "android_app/app/src/main/assets/models/litertlm_manifest.json",
        "vexel/llm_client.py",
        "vexel/multi_agent.py",
    ]
    missing = [r for r in required if not (ROOT / r).exists()]
    assert not missing, f"Missing Android build files: {missing}"

    # 1. Validate Android XML manifests parse cleanly
    ET.parse(ROOT / "android_app" / "app" / "src" / "main" / "AndroidManifest.xml")
    ET.parse(ROOT / "android_app" / "app" / "src" / "main" / "res" / "xml" / "vexel_accessibility_config.xml")

    # 2. Validate LiteRT-LM v0.20.0 + ExecuTorch 1.6 manifests + Mobile GGUF v3 header
    litert_m = json.loads((ROOT / "pretrained_llm" / "litert_android" / "litertlm_manifest.json").read_text())
    assert litert_m["litert_lm_target_version"] == "0.20.0"
    et_m = json.loads((ROOT / "pretrained_llm" / "executorch_mobile" / "executorch_manifest.json").read_text())
    assert et_m["target_version"] == "1.6"
    magic, ver, n_tensors, _ = inspect_gguf_header(ROOT / "pretrained_llm" / "gguf_mobile" / "vexel_q4_0.gguf")
    assert (magic, ver) == (b"GGUF", 3) and n_tensors > 10

    # 3. Validate Android UIAutomator XML parser & Native Loopback Accessibility HTTP Bridge
    sample_xml = '<hierarchy><node text="Wi-Fi" class="android.widget.Switch" clickable="true" bounds="[100,200][980,350]"/></hierarchy>'
    nodes = parse_uiautomator_xml(sample_xml, 1080, 2400)
    assert len(nodes) == 1 and nodes[0].label == "Wi-Fi"
    assert AndroidOSBridge(dry_run=True).capture_screen().platform == "android"

    dispatched = []
    class _MockA11y(BaseHTTPRequestHandler):
        def log_message(self, *args): return
        def do_GET(self):
            payload = (
                {"ok": True, "service": "VexelAccessibilityService"} if self.path == "/health"
                else {
                    "ok": True, "screen_w": 1080, "screen_h": 2400, "active_package": "com.android.settings",
                    "nodes": [{"id": "wifi_sw", "role": "Switch", "label": "Wi-Fi", "clickable": True, "x1": 0.1, "y1": 0.2, "x2": 0.9, "y2": 0.3}],
                }
            )
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            dispatched.append(body.get("action"))
            raw = json.dumps({"ok": True, "message": f"Executed {body.get('action')}"}).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockA11y)
    a_port = mock_srv.server_address[1]
    threading.Thread(target=mock_srv.serve_forever, daemon=True).start()
    try:
        ab = AndroidOSBridge(dry_run=False, bridge_url=f"http://127.0.0.1:{a_port}")
        assert ab.is_native_bridge_connected()
        snap = ab.capture_screen()
        assert snap.active_app == "com.android.settings" and len(snap.accessibility_tree) == 1
        assert ab.execute_raw_action(ActionCommand(ActionType.CLICK, target_label="Wi-Fi"), snap).success
        assert ab.execute_raw_action(ActionCommand(ActionType.TYPE_TEXT, text="vexel"), snap).success
        assert ab.control_system_setting("wifi", "on").success
        assert dispatched == ["click_node", "set_text", "open_settings"]
    finally:
        mock_srv.shutdown()

    # 4. Validate live CPU-First Dynamic INT8 Mobile Chat UI & SSE streaming
    with tempfile.TemporaryDirectory() as tmp:
        eng = VexelChatEngine.from_checkpoint(
            ckpt_path=ROOT / "pretrained_llm" / "vexel_mini_v21.pt",
            mother_memory_path=ROOT / "pretrained_llm" / "mother_ai_memory.json",
            workspace_dir=Path(tmp),
            device_policy="cpu_first",
            enable_cpu_int8=True,
        )
        srv = VexelWebServer(eng, host="127.0.0.1", port=0)
        host, port = srv.start_background()
        base = f"http://{host}:{port}"
        try:
            req = urllib.request.Request(
                f"{base}/api/chat/stream",
                data=json.dumps({"message": "Enable wifi and create a saved note"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                sse = r.read().decode("utf-8")
                assert '"executed": true' in sse and '"wifi_enabled": true' in sse
        finally:
            srv.stop()

    print(json.dumps({
        "build": "ANDROID_BUILD_VERIFIED",
        "android_studio_project": "android_app/",
        "litert_lm_version": litert_m["litert_lm_target_version"],
        "executorch_version": et_m["target_version"],
        "mobile_gguf_tensors": n_tensors,
        "native_accessibility_loopback_verified": True,
        "termux_cpu_int8_sse_verified": True,
    }, indent=2))


if __name__ == "__main__":
    main()
