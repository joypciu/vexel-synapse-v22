"""
Android OS Bridge:
1. Primary on-device mode: Localhost HTTP IPC to `VexelAccessibilityService` (`http://127.0.0.1:7861`)
   for live Accessibility Node Tree inspection, ACTION_CLICK, ACTION_SET_TEXT, GestureDescription tap/swipe,
   performGlobalAction (back/home/recents/notifications/quick_settings), App launch, and Android Settings panels.
2. Fallback mode: Live ADB screencap + UIAutomator XML parser + `adb shell input` / `svc wifi` / `am start`.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .base import ActionCommand, ActionOutcome, ActionType, OSBridgeBase, ScreenSnapshot, UIElement

BOUNDS_RE = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")


def parse_uiautomator_xml(
    xml_str: str, screen_w: int = 1080, screen_h: int = 2400
) -> List[UIElement]:
    elements: List[UIElement] = []
    root = ET.fromstring(xml_str)
    idx = 0
    for node in root.iter("node"):
        bounds = node.attrib.get("bounds", "")
        match = BOUNDS_RE.match(bounds)
        if not match:
            continue
        x1, y1, x2, y2 = (int(g) for g in match.groups())
        if x2 <= x1 or y2 <= y1:
            continue
        label = node.attrib.get("text") or node.attrib.get("content-desc") or ""
        clickable = node.attrib.get("clickable", "false").lower() == "true"
        role = node.attrib.get("class", "android.view.View").split(".")[-1]
        if label or clickable:
            elements.append(
                UIElement(
                    element_id=node.attrib.get("resource-id") or f"android_node_{idx}",
                    role=role,
                    label=label or role,
                    bbox=(
                        x1 / max(screen_w, 1),
                        y1 / max(screen_h, 1),
                        x2 / max(screen_w, 1),
                        y2 / max(screen_h, 1),
                    ),
                    clickable=clickable,
                    focused=node.attrib.get("focused", "false").lower() == "true",
                )
            )
            idx += 1
    return elements


class AndroidOSBridge(OSBridgeBase):
    platform_name = "android"

    def __init__(
        self,
        device_serial: Optional[str] = None,
        screen_w: int = 1080,
        screen_h: int = 2400,
        image_size: int = 224,
        dry_run: bool = True,
        bridge_url: Optional[str] = None,
        timeout_s: float = 4.0,
    ):
        super().__init__(image_size=image_size, dry_run=dry_run)
        self.device_serial = device_serial
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.bridge_url = (bridge_url or os.environ.get("VEXEL_ANDROID_BRIDGE_URL") or "http://127.0.0.1:7861").rstrip("/")
        self.timeout_s = timeout_s

    def _adb_prefix(self) -> List[str]:
        cmd = ["adb"]
        if self.device_serial:
            cmd.extend(["-s", self.device_serial])
        return cmd

    def _http_get(self, path: str) -> Optional[Dict[str, Any]]:
        try:
            with urllib.request.urlopen(f"{self.bridge_url}{path}", timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def _http_post(self, path: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            req = urllib.request.Request(
                f"{self.bridge_url}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def is_native_bridge_connected(self) -> bool:
        if self.dry_run:
            return False
        health = self._http_get("/health")
        return bool(health and health.get("ok"))

    def capture_screen(self) -> ScreenSnapshot:
        frame = torch.zeros((1, 3, self.image_size, self.image_size), dtype=torch.float32)
        tree: List[UIElement] = []
        w, h = self.screen_w, self.screen_h
        active_app = "android"

        if not self.dry_run:
            native_tree = self._http_get("/tree")
            if native_tree and native_tree.get("ok"):
                w = int(native_tree.get("screen_w", w)) or w
                h = int(native_tree.get("screen_h", h)) or h
                active_app = str(native_tree.get("active_package") or "android")
                for idx, n in enumerate(native_tree.get("nodes", [])):
                    tree.append(
                        UIElement(
                            element_id=str(n.get("id") or f"a11y_{idx}"),
                            role=str(n.get("role") or "View"),
                            label=str(n.get("label") or ""),
                            bbox=(
                                float(n.get("x1", 0.0)),
                                float(n.get("y1", 0.0)),
                                float(n.get("x2", 0.0)),
                                float(n.get("y2", 0.0)),
                            ),
                            clickable=bool(n.get("clickable", False)),
                            focused=bool(n.get("focused", False)),
                            extra={"editable": bool(n.get("editable", False))},
                        )
                    )
                return ScreenSnapshot(
                    frame=frame, width=w, height=h, platform=self.platform_name,
                    active_app=active_app, accessibility_tree=tree,
                )

            if shutil.which("adb"):
                try:
                    from PIL import Image  # type: ignore

                    raw_png = subprocess.check_output(
                        self._adb_prefix() + ["exec-out", "screencap", "-p"], timeout=5
                    )
                    img = Image.open(io.BytesIO(raw_png)).convert("RGB")
                    w, h = img.size
                    t = torch.from_numpy(np.array(img)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                    frame = F.interpolate(t, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)

                    xml_bytes = subprocess.check_output(
                        self._adb_prefix() + ["exec-out", "uiautomator", "dump", "/dev/tty"], timeout=5
                    )
                    xml_txt = xml_bytes.decode("utf-8", errors="ignore")
                    if "<hierarchy" in xml_txt:
                        tree = parse_uiautomator_xml(xml_txt[xml_txt.index("<hierarchy") :], w, h)
                except Exception:
                    pass

        return ScreenSnapshot(
            frame=frame, width=w, height=h, platform=self.platform_name, active_app=active_app, accessibility_tree=tree
        )

    def _execute_via_native_bridge(
        self, command: ActionCommand, snapshot: ScreenSnapshot, coords: Optional[Tuple[int, int]]
    ) -> Optional[ActionOutcome]:
        payload: Dict[str, Any] = {"action": command.action_type.value}
        if command.action_type in (ActionType.CLICK, ActionType.DOUBLE_CLICK):
            if command.target_label:
                payload["action"] = "click_node"
                payload["target_label"] = command.target_label
            else:
                payload["action"] = "tap"
            if coords is not None:
                payload["x"], payload["y"] = coords[0], coords[1]
        elif command.action_type == ActionType.SWIPE:
            payload["action"] = "swipe"
            start = coords or (snapshot.width // 2, int(snapshot.height * 0.7))
            end = self.norm_to_pixels(command.end_x, command.end_y, snapshot) or (snapshot.width // 2, int(snapshot.height * 0.3))
            payload.update({"x1": start[0], "y1": start[1], "x2": end[0], "y2": end[1], "duration_ms": 300})
        elif command.action_type == ActionType.TYPE_TEXT:
            payload["action"] = "set_text"
            payload["text"] = command.text or ""
            if command.target_label:
                payload["target_label"] = command.target_label
        elif command.action_type == ActionType.GLOBAL_ACTION:
            payload["action"] = "global_action"
            payload["name"] = (command.text or command.target_label or "home").lower()
        elif command.action_type == ActionType.OPEN_APP:
            payload["action"] = "open_app"
            payload["package"] = (command.text or command.target_label or "").strip()
        elif command.action_type == ActionType.SYSTEM_SETTING:
            payload["action"] = "open_settings"
            payload["setting"] = str(command.metadata.get("setting") or command.target_label or "main").lower()
            payload["value"] = command.metadata.get("value")
        else:
            return None

        res = self._http_post("/action", payload)
        if res is None:
            return None
        ok = bool(res.get("ok", False))
        msg = str(res.get("message") or f"Native Android bridge executed {payload['action']}")
        if command.action_type == ActionType.SYSTEM_SETTING and ok:
            self.settings_state[payload["setting"]] = payload.get("value", "opened")
        return ActionOutcome(ok, self.platform_name, coords, msg, data=res)

    def execute_raw_action(self, command: ActionCommand, snapshot: ScreenSnapshot) -> ActionOutcome:
        nx, ny = self.fuse_accessibility_target(command, snapshot)
        coords = self.norm_to_pixels(nx, ny, snapshot)

        if self.dry_run:
            if command.action_type == ActionType.SYSTEM_SETTING:
                s = str(command.metadata.get("setting") or command.target_label or "settings")
                self.settings_state[s] = command.metadata.get("value")
            return ActionOutcome(True, self.platform_name, coords, f"[dry_run] Android {command.action_type.value} at {coords}")

        native_outcome = self._execute_via_native_bridge(command, snapshot, coords)
        if native_outcome is not None:
            return native_outcome

        if not shutil.which("adb"):
            return ActionOutcome(
                False, self.platform_name, coords,
                f"Neither native Accessibility bridge ({self.bridge_url}) nor adb is reachable.",
            )

        if command.action_type == ActionType.CLICK and coords is not None:
            subprocess.run(self._adb_prefix() + ["shell", "input", "tap", str(coords[0]), str(coords[1])], check=False)
            return ActionOutcome(True, self.platform_name, coords, f"adb tap {coords}")

        if command.action_type == ActionType.SWIPE and coords is not None:
            end = self.norm_to_pixels(command.end_x, command.end_y, snapshot) or (coords[0], max(0, coords[1] - 400))
            subprocess.run(self._adb_prefix() + ["shell", "input", "swipe", str(coords[0]), str(coords[1]), str(end[0]), str(end[1]), "300"], check=False)
            return ActionOutcome(True, self.platform_name, end, f"adb swipe {coords} -> {end}")

        if command.action_type == ActionType.TYPE_TEXT and command.text:
            escaped = command.text.replace(" ", "%s")
            subprocess.run(self._adb_prefix() + ["shell", "input", "text", escaped], check=False)
            return ActionOutcome(True, self.platform_name, coords, "adb input text")

        if command.action_type == ActionType.GLOBAL_ACTION:
            key_map = {"back": "4", "home": "3", "recents": "187"}
            kc = key_map.get((command.text or "home").lower(), "3")
            subprocess.run(self._adb_prefix() + ["shell", "input", "keyevent", kc], check=False)
            return ActionOutcome(True, self.platform_name, coords, f"adb keyevent {kc}")

        if command.action_type == ActionType.SYSTEM_SETTING:
            s = str(command.metadata.get("setting") or command.target_label or "main").lower()
            v = str(command.metadata.get("value") or "").lower()
            if s in ("wifi", "wi-fi"):
                op = "disable" if v in ("off", "disable", "false", "0") else "enable"
                subprocess.run(self._adb_prefix() + ["shell", "svc", "wifi", op], check=False)
                self.settings_state["wifi"] = (op == "enable")
                return ActionOutcome(True, self.platform_name, coords, f"adb svc wifi {op}")
            action_map = {
                "bluetooth": "android.settings.BLUETOOTH_SETTINGS",
                "display": "android.settings.DISPLAY_SETTINGS",
                "brightness": "android.settings.DISPLAY_SETTINGS",
                "volume": "android.settings.SOUND_SETTINGS",
                "sound": "android.settings.SOUND_SETTINGS",
            }
            intent = action_map.get(s, "android.settings.SETTINGS")
            subprocess.run(self._adb_prefix() + ["shell", "am", "start", "-a", intent], check=False)
            return ActionOutcome(True, self.platform_name, coords, f"adb am start -a {intent}")

        if command.action_type == ActionType.OPEN_APP and (command.text or command.target_label):
            pkg = (command.text or command.target_label or "").strip()
            subprocess.run(self._adb_prefix() + ["shell", "monkey", "-p", pkg, "-c", "android.intent.category.LAUNCHER", "1"], check=False)
            return ActionOutcome(True, self.platform_name, coords, f"adb launched {pkg}")

        return ActionOutcome(True, self.platform_name, coords, f"Dispatched {command.action_type.value}")
