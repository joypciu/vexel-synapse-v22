"""Headless Interactive OS Simulator with Verifiable App State (Wi-Fi, Bluetooth, Volume, Brightness, Notes)."""

from __future__ import annotations

from typing import Any, Dict, List

import torch

from .base import ActionCommand, ActionOutcome, ActionType, OSBridgeBase, ScreenSnapshot, UIElement


class HeadlessOSSimulatorBridge(OSBridgeBase):
    platform_name = "headless_sim"

    def __init__(self, image_size: int = 224):
        super().__init__(image_size=image_size, dry_run=False)
        self.state = "home"
        self.wifi_enabled: bool = False
        self.bluetooth_enabled: bool = False
        self.volume_level: int = 50
        self.brightness_level: int = 70
        self.note_draft: str = ""
        self.saved_notes: List[str] = []
        self.history: List[str] = []
        self._screens: Dict[str, List[UIElement]] = {
            "home": [
                UIElement("btn_settings", "Button", "Open Settings", (0.10, 0.15, 0.45, 0.30)),
                UIElement("btn_notes", "Button", "New Note", (0.55, 0.15, 0.90, 0.30)),
                UIElement("btn_pay", "Button", "Confirm Order Pay", (0.20, 0.70, 0.80, 0.85)),
            ],
            "settings": [
                UIElement("btn_wifi", "Switch", "Toggle Wi-Fi", (0.15, 0.25, 0.85, 0.40)),
                UIElement("btn_back", "Button", "Back Home", (0.05, 0.05, 0.25, 0.15)),
            ],
            "notes": [
                UIElement("txt_body", "TextField", "Note Editor", (0.10, 0.20, 0.90, 0.70)),
                UIElement("btn_save", "Button", "Save Note", (0.60, 0.78, 0.90, 0.90)),
            ],
        }
        self._state_colors: Dict[str, tuple[float, float, float]] = {
            "home": (0.15, 0.20, 0.30),
            "settings": (0.25, 0.35, 0.20),
            "notes": (0.35, 0.25, 0.15),
        }

    def _render_frame(self) -> torch.Tensor:
        h = w = self.image_size
        r, g, b = self._state_colors[self.state]
        frame = torch.zeros((1, 3, h, w), dtype=torch.float32)
        frame[0, 0], frame[0, 1], frame[0, 2] = r, g, b
        for idx, elem in enumerate(self._screens[self.state]):
            x1, y1, x2, y2 = elem.bbox
            ix1, ix2, iy1, iy2 = int(x1 * w), int(x2 * w), int(y1 * h), int(y2 * h)
            if elem.element_id == "btn_wifi" and self.wifi_enabled:
                frame[0, 0, iy1:iy2, ix1:ix2] = 0.20
                frame[0, 1, iy1:iy2, ix1:ix2] = 0.95
                frame[0, 2, iy1:iy2, ix1:ix2] = 0.35
            else:
                frame[0, 0, iy1:iy2, ix1:ix2] = 0.85 - 0.15 * (idx % 3)
                frame[0, 1, iy1:iy2, ix1:ix2] = 0.75
                frame[0, 2, iy1:iy2, ix1:ix2] = 0.90
        return frame

    def capture_screen(self) -> ScreenSnapshot:
        return ScreenSnapshot(
            frame=self._render_frame(),
            width=1080,
            height=1080,
            platform=self.platform_name,
            active_app=f"sim_{self.state}",
            accessibility_tree=list(self._screens[self.state]),
        )

    def _apply_sim_setting(self, setting: str, value: Any) -> ActionOutcome:
        s = setting.lower().strip()
        v = str(value).lower().strip() if value is not None else "toggle"
        if s in ("wifi", "wi-fi"):
            if v in ("on", "enable", "true", "1"):
                self.wifi_enabled = True
            elif v in ("off", "disable", "false", "0"):
                self.wifi_enabled = False
            else:
                self.wifi_enabled = not self.wifi_enabled
            self.settings_state["wifi"] = self.wifi_enabled
            self.history.append(f"setting:wifi={self.wifi_enabled}")
            return ActionOutcome(True, self.platform_name, None, f"[sim] Wi-Fi set to {'ON' if self.wifi_enabled else 'OFF'}")
        if s == "bluetooth":
            if v in ("on", "enable", "true", "1"):
                self.bluetooth_enabled = True
            elif v in ("off", "disable", "false", "0"):
                self.bluetooth_enabled = False
            else:
                self.bluetooth_enabled = not self.bluetooth_enabled
            self.settings_state["bluetooth"] = self.bluetooth_enabled
            self.history.append(f"setting:bluetooth={self.bluetooth_enabled}")
            return ActionOutcome(True, self.platform_name, None, f"[sim] Bluetooth set to {'ON' if self.bluetooth_enabled else 'OFF'}")
        if s == "volume":
            if v == "mute":
                self.volume_level = 0
            elif v == "unmute":
                self.volume_level = max(self.volume_level, 50)
            elif v == "up":
                self.volume_level = min(100, self.volume_level + 10)
            elif v == "down":
                self.volume_level = max(0, self.volume_level - 10)
            else:
                try:
                    self.volume_level = max(0, min(100, int(float(v.rstrip("%")))))
                except ValueError:
                    pass
            self.settings_state["volume"] = self.volume_level
            return ActionOutcome(True, self.platform_name, None, f"[sim] Volume set to {self.volume_level}%")
        if s == "brightness":
            try:
                self.brightness_level = max(0, min(100, int(float(v.rstrip("%")))))
            except ValueError:
                pass
            self.settings_state["brightness"] = self.brightness_level
            return ActionOutcome(True, self.platform_name, None, f"[sim] Brightness set to {self.brightness_level}%")
        if s in ("settings", "open_settings"):
            self.state = "settings"
            return ActionOutcome(True, self.platform_name, None, "[sim] Opened Settings")
        return ActionOutcome(True, self.platform_name, None, f"[sim] Updated setting {s}={value}")

    def execute_raw_action(self, command: ActionCommand, snapshot: ScreenSnapshot) -> ActionOutcome:
        nx, ny = self.fuse_accessibility_target(command, snapshot)
        coords = self.norm_to_pixels(nx, ny, snapshot)

        if command.action_type == ActionType.SYSTEM_SETTING:
            setting = str(command.metadata.get("setting") or command.target_label or "settings")
            value = command.metadata.get("value")
            return self._apply_sim_setting(setting, value)

        if command.action_type == ActionType.CLICK and nx is not None and ny is not None:
            for elem in self._screens[self.state]:
                x1, y1, x2, y2 = elem.bbox
                if x1 <= nx <= x2 and y1 <= ny <= y2:
                    self.history.append(f"click:{elem.element_id}")
                    if elem.element_id == "btn_settings":
                        self.state = "settings"
                    elif elem.element_id == "btn_wifi":
                        self.wifi_enabled = not self.wifi_enabled
                    elif elem.element_id == "btn_notes":
                        self.state = "notes"
                    elif elem.element_id == "btn_back":
                        self.state = "home"
                    elif elem.element_id == "btn_save":
                        self.saved_notes.append(self.note_draft or "untitled_note")
                        self.note_draft = ""
                        self.state = "home"
                    return ActionOutcome(
                        True, self.platform_name, coords,
                        f"Clicked {elem.label} -> state={self.state}, wifi={self.wifi_enabled}",
                    )
            return ActionOutcome(False, self.platform_name, coords, "Click missed all UI elements")

        if command.action_type == ActionType.TYPE_TEXT:
            txt = command.text or ""
            self.note_draft = (self.note_draft + " " + txt).strip() if self.note_draft else txt
            self.history.append(f"type:{txt}")
            return ActionOutcome(True, self.platform_name, coords, f"Typed '{txt}'")

        return ActionOutcome(True, self.platform_name, coords, f"Executed {command.action_type.value}")
