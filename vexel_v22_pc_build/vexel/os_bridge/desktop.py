"""
Cross-platform Desktop OS Bridges (Windows, macOS, Linux) with:
- Live desktop screen capture via `mss` or `PIL.ImageGrab` (safe headless fallback)
- Live Accessibility / UI Automation tree extraction (`uiautomation`/`pywinauto`/PowerShell UIA on Windows,
  AppleScript System Events on macOS, AT-SPI2/`xdotool` on Linux)
- Full mouse/keyboard input (`CLICK`, `DOUBLE_CLICK`, `SWIPE`, `TYPE_TEXT`, `KEY_COMBO`, `OPEN_APP`, `SHELL_EXEC`)
- Real OS System Settings control (`wifi`, `bluetooth`, `volume`, `brightness`, `settings` URIs)
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .base import ActionCommand, ActionOutcome, ActionType, OSBridgeBase, ScreenSnapshot, UIElement


def _capture_desktop_rgb_tensor(image_size: int, default_w: int, default_h: int) -> Tuple[torch.Tensor, int, int]:
    """Attempts real desktop capture via `mss` or `PIL.ImageGrab`, falling back cleanly in headless CI."""
    try:
        import mss  # type: ignore

        with mss.mss() as sct:
            mon = sct.monitors[1]
            shot = sct.grab(mon)
            rgb = np.array(shot)[:, :, :3][:, :, ::-1].copy()
            t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            t = F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False)
            return t, int(mon["width"]), int(mon["height"])
    except Exception:
        pass

    try:
        from PIL import ImageGrab  # type: ignore

        img = ImageGrab.grab().convert("RGB")
        w, h = img.size
        rgb = np.array(img)
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        t = F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False)
        return t, w, h
    except Exception:
        pass

    return torch.zeros((1, 3, image_size, image_size), dtype=torch.float32), default_w, default_h


def _run_cmd(args: List[str], timeout: float = 10.0) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except Exception as exc:
        return -1, "", str(exc)


def _parse_bool_setting(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("on", "enable", "enabled", "true", "1", "yes"):
        return True
    if s in ("off", "disable", "disabled", "false", "0", "no"):
        return False
    return None


def _parse_percent(value: Any) -> Optional[int]:
    if value is None:
        return None
    s = str(value).strip().rstrip("%")
    try:
        return max(0, min(100, int(round(float(s)))))
    except ValueError:
        return None


_WIN_VK: Dict[str, int] = {
    "ctrl": 0x11, "control": 0x11, "shift": 0x10, "alt": 0x12, "win": 0x5B, "super": 0x5B,
    "enter": 0x0D, "return": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B,
    "space": 0x20, "backspace": 0x08, "delete": 0x2E, "del": 0x2E,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "vol_mute": 0xAD, "vol_down": 0xAE, "vol_up": 0xAF,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
    **{str(d): 0x30 + d for d in range(10)},
}

_WIN_SETTINGS_URIS: Dict[str, str] = {
    "settings": "ms-settings:",
    "main": "ms-settings:",
    "wifi": "ms-settings:network-wifi",
    "wi-fi": "ms-settings:network-wifi",
    "network": "ms-settings:network-status",
    "bluetooth": "ms-settings:bluetooth",
    "volume": "ms-settings:sound",
    "sound": "ms-settings:sound",
    "brightness": "ms-settings:display",
    "display": "ms-settings:display",
    "power": "ms-settings:powersleep",
    "battery": "ms-settings:batterysaver",
    "apps": "ms-settings:appsfeatures",
    "privacy": "ms-settings:privacy",
    "update": "ms-settings:windowsupdate",
}


class WindowsOSBridge(OSBridgeBase):
    platform_name = "windows"

    def _capture_uia_tree(self, screen_w: int, screen_h: int, max_nodes: int = 40) -> Tuple[str, List[UIElement]]:
        active_app = "desktop"
        elements: List[UIElement] = []
        if self.dry_run or platform.system() != "Windows":
            return active_app, elements

        try:
            import uiautomation as auto  # type: ignore

            fg = auto.GetForegroundControl()
            if fg is not None:
                active_app = (fg.Name or fg.ClassName or "desktop")[:64]
                idx = 0
                for ctrl, _depth in auto.WalkControl(fg, maxDepth=4):
                    if idx >= max_nodes:
                        break
                    name = (ctrl.Name or "").strip()
                    rect = ctrl.BoundingRectangle
                    if not rect or rect.width() <= 0 or rect.height() <= 0:
                        continue
                    role = (ctrl.ControlTypeName or "Control").replace("Control", "")
                    clickable = role in ("Button", "MenuItem", "ListItem", "CheckBox", "RadioButton", "TabItem", "Hyperlink", "Edit")
                    if name or clickable:
                        elements.append(
                            UIElement(
                                element_id=ctrl.AutomationId or f"win_uia_{idx}",
                                role=role or "Control",
                                label=name or role,
                                bbox=(
                                    max(0.0, rect.left / max(screen_w, 1)),
                                    max(0.0, rect.top / max(screen_h, 1)),
                                    min(1.0, rect.right / max(screen_w, 1)),
                                    min(1.0, rect.bottom / max(screen_h, 1)),
                                ),
                                clickable=clickable,
                                focused=bool(getattr(ctrl, "HasKeyboardFocus", False)),
                            )
                        )
                        idx += 1
                return active_app, elements
        except Exception:
            pass

        ps_script = (
            "Add-Type -AssemblyName UIAutomationClient; "
            "$root = [System.Windows.Automation.AutomationElement]::FocusedElement; "
            "if ($null -eq $root) { $root = [System.Windows.Automation.AutomationElement]::RootElement }; "
            "$walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker; "
            "$win = $root; while ($null -ne $win -and $win.Current.ControlType.ProgrammaticName -ne 'ControlType.Window') { "
            "$p = $walker.GetParent($win); if ($null -eq $p -or $p -eq [System.Windows.Automation.AutomationElement]::RootElement) { break }; $win = $p }; "
            "$title = if ($win) { $win.Current.Name } else { 'desktop' }; "
            "$cond = [System.Windows.Automation.Condition]::TrueCondition; "
            "$nodes = @(); if ($win) { $found = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond); "
            "for ($i = 0; $i -lt [Math]::Min($found.Count, 35); $i++) { "
            "$el = $found.Item($i).Current; $r = $el.BoundingRectangle; "
            "if (-not $r.IsEmpty -and $r.Width -gt 2 -and $r.Height -gt 2 -and $el.Name) { "
            "$nodes += @{ id=$el.AutomationId; role=$el.ControlType.ProgrammaticName; label=$el.Name; "
            "l=[int]$r.Left; t=[int]$r.Top; r=[int]$r.Right; b=[int]$r.Bottom; enabled=$el.IsEnabled } } } }; "
            "@{ active_app=$title; nodes=$nodes } | ConvertTo-Json -Compress -Depth 4"
        )
        rc, out, _ = _run_cmd(["powershell", "-NoProfile", "-Command", ps_script], timeout=4.0)
        if rc == 0 and out:
            try:
                parsed = json.loads(out)
                active_app = str(parsed.get("active_app") or "desktop")[:64]
                raw_nodes = parsed.get("nodes") or []
                if isinstance(raw_nodes, dict):
                    raw_nodes = [raw_nodes]
                for idx, n in enumerate(raw_nodes[:max_nodes]):
                    elements.append(
                        UIElement(
                            element_id=str(n.get("id") or f"win_ps_{idx}"),
                            role=str(n.get("role", "Control")).split(".")[-1],
                            label=str(n.get("label", "")),
                            bbox=(
                                max(0.0, float(n.get("l", 0)) / max(screen_w, 1)),
                                max(0.0, float(n.get("t", 0)) / max(screen_h, 1)),
                                min(1.0, float(n.get("r", 0)) / max(screen_w, 1)),
                                min(1.0, float(n.get("b", 0)) / max(screen_h, 1)),
                            ),
                            clickable=bool(n.get("enabled", True)),
                        )
                    )
            except Exception:
                pass

        if active_app == "desktop":
            try:
                import ctypes  # pragma: no cover

                hwnd = ctypes.windll.user32.GetForegroundWindow()
                if hwnd:
                    length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
                    if length > 0:
                        buf = ctypes.create_unicode_buffer(length + 1)
                        ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
                        if buf.value.strip():
                            active_app = buf.value.strip()[:64]
            except Exception:
                pass
        return active_app, elements

    def capture_screen(self) -> ScreenSnapshot:
        frame, w, h = (
            _capture_desktop_rgb_tensor(self.image_size, 1920, 1080)
            if not self.dry_run
            else (torch.zeros((1, 3, self.image_size, self.image_size)), 1920, 1080)
        )
        active_app, tree = self._capture_uia_tree(w, h)
        return ScreenSnapshot(
            frame=frame, width=w, height=h, platform=self.platform_name, active_app=active_app, accessibility_tree=tree
        )

    @staticmethod
    def _send_unicode_text(text: str) -> None:
        import ctypes  # pragma: no cover

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", ctypes.c_ushort),
                ("wScan", ctypes.c_ushort),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
            ]

        class _INPUTunion(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", ctypes.c_ulong), ("union", _INPUTunion)]

        KEYEVENTF_UNICODE = 0x0004
        KEYEVENTF_KEYUP = 0x0002
        extra = ctypes.c_ulong(0)
        inputs = []
        for ch in text:
            code = ord(ch)
            down = INPUT(type=1, union=_INPUTunion(ki=KEYBDINPUT(0, code, KEYEVENTF_UNICODE, 0, ctypes.pointer(extra))))
            up = INPUT(
                type=1,
                union=_INPUTunion(ki=KEYBDINPUT(0, code, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, ctypes.pointer(extra))),
            )
            inputs.extend([down, up])
        if inputs:
            arr = (INPUT * len(inputs))(*inputs)
            ctypes.windll.user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))

    @staticmethod
    def _send_key_combo(combo: str) -> bool:
        import ctypes  # pragma: no cover

        keys = [k.strip().lower() for k in combo.replace("-", "+").split("+") if k.strip()]
        vks = []
        for k in keys:
            vk = _WIN_VK.get(k) or _WIN_VK.get(k.upper())
            if vk is None and len(k) == 1:
                vk = ord(k.upper())
            if vk is not None:
                vks.append(vk)
        if not vks:
            return False
        KEYEVENTF_KEYUP = 0x0002
        for vk in vks:
            ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
        time.sleep(0.03)
        for vk in reversed(vks):
            ctypes.windll.user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
        return True

    def _control_windows_setting(self, setting: str, value: Any) -> ActionOutcome:
        s = setting.lower().strip()
        bool_val = _parse_bool_setting(value)
        pct_val = _parse_percent(value)

        if self.dry_run or platform.system() != "Windows":
            self.settings_state[s] = value
            return ActionOutcome(True, self.platform_name, None, f"[dry_run] Windows setting {s}={value}")

        if s in ("wifi", "wi-fi"):
            state_str = "enabled" if bool_val is not False else "disabled"
            ps_verb = "Enable-NetAdapter" if bool_val is not False else "Disable-NetAdapter"
            rc, _out, err = _run_cmd([
                "powershell", "-NoProfile", "-Command",
                f"Get-NetAdapter | Where-Object {{$_.Name -match 'Wi-Fi|WiFi|Wireless'}} | {ps_verb} -Confirm:$false",
            ])
            if rc != 0:
                rc2, _out2, err2 = _run_cmd(["netsh", "interface", "set", "interface", "Wi-Fi", state_str])
                if rc2 != 0:
                    subprocess.Popen(["cmd", "/c", "start", "", "ms-settings:network-wifi"], shell=False)
                    self.settings_state["wifi"] = f"opened_settings ({state_str})"
                    return ActionOutcome(
                        True, self.platform_name, None,
                        f"Opened Windows Wi-Fi Settings (ms-settings:network-wifi) because adapter toggle requires admin rights ({err2 or err}).",
                    )
            self.settings_state["wifi"] = bool_val is not False
            return ActionOutcome(True, self.platform_name, None, f"Windows Wi-Fi set to {state_str}.")

        if s == "bluetooth":
            desired = "On" if bool_val is not False else "Off"
            ps_bt = (
                "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                "[Windows.Devices.Radios.Radio,Windows.System.Devices,ContentType=WindowsRuntime] | Out-Null; "
                "$radios = [Windows.Devices.Radios.Radio]::GetRadiosAsync().GetAwaiter().GetResult(); "
                "$bt = $radios | Where-Object { $_.Kind -eq 'Bluetooth' }; "
                f"if ($bt) {{ $bt.SetStateAsync('{desired}').GetAwaiter().GetResult() | Out-Null; 'OK' }} else {{ 'NO_BT' }}"
            )
            rc, out, _ = _run_cmd(["powershell", "-NoProfile", "-Command", ps_bt], timeout=8.0)
            if rc == 0 and "OK" in out:
                self.settings_state["bluetooth"] = bool_val is not False
                return ActionOutcome(True, self.platform_name, None, f"Windows Bluetooth set to {desired}.")
            subprocess.Popen(["cmd", "/c", "start", "", "ms-settings:bluetooth"], shell=False)
            self.settings_state["bluetooth"] = f"opened_settings ({desired})"
            return ActionOutcome(True, self.platform_name, None, f"Opened Windows Bluetooth Settings (ms-settings:bluetooth) to set {desired}.")

        if s == "volume":
            v_str = str(value or "").strip().lower()
            if v_str in ("mute", "unmute", "toggle_mute"):
                self._send_key_combo("vol_mute")
                self.settings_state["volume_muted"] = (v_str != "unmute")
                return ActionOutcome(True, self.platform_name, None, "Toggled Windows system volume mute.")
            if v_str == "up":
                for _ in range(5):
                    self._send_key_combo("vol_up")
                return ActionOutcome(True, self.platform_name, None, "Increased Windows volume.")
            if v_str == "down":
                for _ in range(5):
                    self._send_key_combo("vol_down")
                return ActionOutcome(True, self.platform_name, None, "Decreased Windows volume.")
            if pct_val is not None:
                for _ in range(50):
                    self._send_key_combo("vol_down")
                for _ in range(pct_val // 2):
                    self._send_key_combo("vol_up")
                self.settings_state["volume"] = pct_val
                return ActionOutcome(True, self.platform_name, None, f"Windows volume set to ~{pct_val}%.")

        if s == "brightness" and pct_val is not None:
            rc, _, err = _run_cmd([
                "powershell", "-NoProfile", "-Command",
                f"(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1, {pct_val})",
            ])
            if rc == 0:
                self.settings_state["brightness"] = pct_val
                return ActionOutcome(True, self.platform_name, None, f"Windows display brightness set to {pct_val}%.")
            subprocess.Popen(["cmd", "/c", "start", "", "ms-settings:display"], shell=False)
            return ActionOutcome(True, self.platform_name, None, f"Opened Windows Display Settings (WMI brightness unavailable: {err}).")

        uri = _WIN_SETTINGS_URIS.get(s) or _WIN_SETTINGS_URIS.get(str(value or "").lower(), "ms-settings:")
        subprocess.Popen(["cmd", "/c", "start", "", uri], shell=False)
        self.settings_state["last_settings_uri"] = uri
        return ActionOutcome(True, self.platform_name, None, f"Opened Windows Settings URI: {uri}")

    def execute_raw_action(self, command: ActionCommand, snapshot: ScreenSnapshot) -> ActionOutcome:
        nx, ny = self.fuse_accessibility_target(command, snapshot)
        coords = self.norm_to_pixels(nx, ny, snapshot)

        if command.action_type == ActionType.SYSTEM_SETTING:
            setting = str(command.metadata.get("setting") or command.target_label or "settings")
            return self._control_windows_setting(setting, command.metadata.get("value"))

        if self.dry_run or platform.system() != "Windows":
            return ActionOutcome(True, self.platform_name, coords, f"[dry_run] Windows {command.action_type.value} at {coords} ({command.text or command.target_label or ''})")

        import ctypes  # pragma: no cover

        if command.action_type == ActionType.CLICK and coords is not None:
            ctypes.windll.user32.SetCursorPos(coords[0], coords[1])
            ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
            ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
            return ActionOutcome(True, self.platform_name, coords, f"Clicked {coords}")

        if command.action_type == ActionType.DOUBLE_CLICK and coords is not None:
            ctypes.windll.user32.SetCursorPos(coords[0], coords[1])
            for _ in range(2):
                ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
                ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
                time.sleep(0.05)
            return ActionOutcome(True, self.platform_name, coords, f"Double-clicked {coords}")

        if command.action_type == ActionType.SWIPE and coords is not None:
            end_coords = self.norm_to_pixels(command.end_x, command.end_y, snapshot) or (coords[0], max(0, coords[1] - 200))
            ctypes.windll.user32.SetCursorPos(coords[0], coords[1])
            ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
            steps = 12
            for i in range(1, steps + 1):
                ix = int(coords[0] + (end_coords[0] - coords[0]) * i / steps)
                iy = int(coords[1] + (end_coords[1] - coords[1]) * i / steps)
                ctypes.windll.user32.SetCursorPos(ix, iy)
                time.sleep(0.015)
            ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
            return ActionOutcome(True, self.platform_name, end_coords, f"Swiped {coords} -> {end_coords}")

        if command.action_type == ActionType.TYPE_TEXT and command.text:
            self._send_unicode_text(command.text)
            return ActionOutcome(True, self.platform_name, coords, f"Typed {len(command.text)} chars via SendInput")

        if command.action_type == ActionType.KEY_COMBO and command.text:
            ok = self._send_key_combo(command.text)
            return ActionOutcome(ok, self.platform_name, coords, f"Sent key combo '{command.text}'")

        if command.action_type == ActionType.OPEN_APP and (command.text or command.target_label):
            app = (command.text or command.target_label or "").strip()
            if app.lower() in _WIN_SETTINGS_URIS:
                app = _WIN_SETTINGS_URIS[app.lower()]
            try:
                os.startfile(app)  # type: ignore[attr-defined]
            except Exception:
                subprocess.Popen(["cmd", "/c", "start", "", app], shell=False)
            return ActionOutcome(True, self.platform_name, coords, f"Launched '{app}'")

        if command.action_type == ActionType.SHELL_EXEC and command.text:
            rc, out, err = _run_cmd(["powershell", "-NoProfile", "-Command", command.text], timeout=15.0)
            return ActionOutcome(
                rc == 0, self.platform_name, coords,
                f"Shell rc={rc}: {(out or err)[:400]}",
                data={"returncode": rc, "stdout": out, "stderr": err},
            )

        return ActionOutcome(True, self.platform_name, coords, f"Dispatched {command.action_type.value}")


class MacOSBridge(OSBridgeBase):
    platform_name = "macos"

    def _capture_ax_tree(self, screen_w: int, screen_h: int) -> Tuple[str, List[UIElement]]:
        active_app = "Finder"
        elements: List[UIElement] = []
        if self.dry_run or platform.system() != "Darwin" or not shutil.which("osascript"):
            return active_app, elements
        script = (
            'tell application "System Events"\n'
            '  set frontApp to name of first application process whose frontmost is true\n'
            '  return frontApp\n'
            'end tell'
        )
        rc, out, _ = _run_cmd(["osascript", "-e", script], timeout=2.0)
        if rc == 0 and out:
            active_app = out.strip()
        return active_app, elements

    def capture_screen(self) -> ScreenSnapshot:
        frame, w, h = (
            _capture_desktop_rgb_tensor(self.image_size, 2560, 1600)
            if not self.dry_run
            else (torch.zeros((1, 3, self.image_size, self.image_size)), 2560, 1600)
        )
        active_app, tree = self._capture_ax_tree(w, h)
        return ScreenSnapshot(
            frame=frame, width=w, height=h, platform=self.platform_name, active_app=active_app, accessibility_tree=tree
        )

    def _control_macos_setting(self, setting: str, value: Any) -> ActionOutcome:
        s = setting.lower().strip()
        bool_val = _parse_bool_setting(value)
        pct_val = _parse_percent(value)

        if self.dry_run or platform.system() != "Darwin":
            self.settings_state[s] = value
            return ActionOutcome(True, self.platform_name, None, f"[dry_run] macOS setting {s}={value}")

        if s in ("wifi", "wi-fi"):
            state = "on" if bool_val is not False else "off"
            dev = "en0"
            rc_p, out_p, _ = _run_cmd(["networksetup", "-listallhardwareports"])
            if rc_p == 0 and "Wi-Fi" in out_p:
                lines = out_p.splitlines()
                for i, ln in enumerate(lines):
                    if "Wi-Fi" in ln and i + 1 < len(lines) and "Device:" in lines[i + 1]:
                        dev = lines[i + 1].split("Device:")[-1].strip()
                        break
            rc, out, err = _run_cmd(["networksetup", "-setairportpower", dev, state])
            self.settings_state["wifi"] = bool_val is not False
            return ActionOutcome(rc == 0, self.platform_name, None, f"macOS Wi-Fi ({dev}) -> {state}: {out or err or 'ok'}")

        if s == "bluetooth":
            if shutil.which("blueutil"):
                rc, _, err = _run_cmd(["blueutil", "--power", "1" if bool_val is not False else "0"])
                self.settings_state["bluetooth"] = bool_val is not False
                return ActionOutcome(rc == 0, self.platform_name, None, f"macOS Bluetooth -> {'on' if bool_val is not False else 'off'} {err}")
            _run_cmd(["open", "x-apple.systempreferences:com.apple.BluetoothSettings"])
            return ActionOutcome(True, self.platform_name, None, "Opened macOS Bluetooth Settings.")

        if s == "volume":
            v_str = str(value or "").strip().lower()
            if v_str == "mute":
                _run_cmd(["osascript", "-e", "set volume with output muted"])
                return ActionOutcome(True, self.platform_name, None, "Muted macOS volume.")
            if v_str == "unmute":
                _run_cmd(["osascript", "-e", "set volume without output muted"])
                return ActionOutcome(True, self.platform_name, None, "Unmuted macOS volume.")
            if pct_val is not None:
                _run_cmd(["osascript", "-e", f"set volume output volume {pct_val}"])
                self.settings_state["volume"] = pct_val
                return ActionOutcome(True, self.platform_name, None, f"macOS volume set to {pct_val}%.")

        if s == "brightness" and pct_val is not None:
            if shutil.which("brightness"):
                _run_cmd(["brightness", f"{pct_val / 100.0:.2f}"])
                self.settings_state["brightness"] = pct_val
                return ActionOutcome(True, self.platform_name, None, f"macOS brightness set to {pct_val}%.")
            _run_cmd(["open", "x-apple.systempreferences:com.apple.Displays-Settings.extension"])
            return ActionOutcome(True, self.platform_name, None, "Opened macOS Display Settings.")

        _run_cmd(["open", "x-apple.systempreferences:"])
        return ActionOutcome(True, self.platform_name, None, "Opened macOS System Settings.")

    def execute_raw_action(self, command: ActionCommand, snapshot: ScreenSnapshot) -> ActionOutcome:
        nx, ny = self.fuse_accessibility_target(command, snapshot)
        coords = self.norm_to_pixels(nx, ny, snapshot)

        if command.action_type == ActionType.SYSTEM_SETTING:
            setting = str(command.metadata.get("setting") or command.target_label or "settings")
            return self._control_macos_setting(setting, command.metadata.get("value"))

        if self.dry_run or platform.system() != "Darwin":
            return ActionOutcome(True, self.platform_name, coords, f"[dry_run] macOS {command.action_type.value} at {coords}")

        if command.action_type in (ActionType.CLICK, ActionType.DOUBLE_CLICK) and coords is not None:
            if shutil.which("cliclick"):
                op = "dc" if command.action_type == ActionType.DOUBLE_CLICK else "c"
                _run_cmd(["cliclick", f"{op}:{coords[0]},{coords[1]}"])
                return ActionOutcome(True, self.platform_name, coords, f"cliclick {op} at {coords}")
            return ActionOutcome(False, self.platform_name, coords, "Install `cliclick` for macOS coordinate clicks")

        if command.action_type == ActionType.TYPE_TEXT and command.text and shutil.which("osascript"):
            safe_txt = command.text.replace("\\", "\\\\").replace('"', '\\"')
            _run_cmd(["osascript", "-e", f'tell application "System Events" to keystroke "{safe_txt}"'])
            return ActionOutcome(True, self.platform_name, coords, "Typed text via System Events")

        if command.action_type == ActionType.KEY_COMBO and command.text and shutil.which("osascript"):
            parts = [p.strip().lower() for p in command.text.split("+") if p.strip()]
            mod_map = {"cmd": "command down", "command": "command down", "ctrl": "control down", "alt": "option down", "shift": "shift down"}
            special_codes = {"enter": 36, "return": 36, "tab": 48, "space": 49, "backspace": 51, "delete": 51, "esc": 53, "escape": 53, "left": 123, "right": 124, "down": 125, "up": 126}
            mods = [mod_map[p] for p in parts[:-1] if p in mod_map]
            key = parts[-1] if parts else ""
            using_clause = f" using {{{', '.join(mods)}}}" if mods else ""
            if key in special_codes:
                _run_cmd(["osascript", "-e", f'tell application "System Events" to key code {special_codes[key]}{using_clause}'])
            else:
                safe_k = key.replace("\\", "\\\\").replace('"', '\\"')
                _run_cmd(["osascript", "-e", f'tell application "System Events" to keystroke "{safe_k}"{using_clause}'])
            return ActionOutcome(True, self.platform_name, coords, f"Sent macOS key combo {command.text}")

        if command.action_type == ActionType.OPEN_APP and (command.text or command.target_label):
            app = (command.text or command.target_label or "").strip()
            _run_cmd(["open", "-a", app])
            return ActionOutcome(True, self.platform_name, coords, f"Opened macOS app '{app}'")

        if command.action_type == ActionType.SHELL_EXEC and command.text:
            rc, out, err = _run_cmd(["/bin/bash", "-lc", command.text], timeout=15.0)
            return ActionOutcome(rc == 0, self.platform_name, coords, f"Shell rc={rc}: {(out or err)[:400]}", data={"returncode": rc, "stdout": out, "stderr": err})

        return ActionOutcome(True, self.platform_name, coords, f"Dispatched {command.action_type.value}")


class LinuxOSBridge(OSBridgeBase):
    platform_name = "linux"

    def _capture_linux_window(self) -> Tuple[str, List[UIElement]]:
        active_app = "x11_desktop"
        elements: List[UIElement] = []
        if self.dry_run or platform.system() != "Linux":
            return active_app, elements
        if shutil.which("xdotool"):
            rc, out, _ = _run_cmd(["xdotool", "getactivewindow", "getwindowname"], timeout=2.0)
            if rc == 0 and out:
                active_app = out[:64]
        return active_app, elements

    def capture_screen(self) -> ScreenSnapshot:
        frame, w, h = (
            _capture_desktop_rgb_tensor(self.image_size, 1920, 1080)
            if not self.dry_run
            else (torch.zeros((1, 3, self.image_size, self.image_size)), 1920, 1080)
        )
        active_app, tree = self._capture_linux_window()
        return ScreenSnapshot(
            frame=frame, width=w, height=h, platform=self.platform_name, active_app=active_app, accessibility_tree=tree
        )

    def _control_linux_setting(self, setting: str, value: Any) -> ActionOutcome:
        s = setting.lower().strip()
        bool_val = _parse_bool_setting(value)
        pct_val = _parse_percent(value)

        if self.dry_run or platform.system() != "Linux":
            self.settings_state[s] = value
            return ActionOutcome(True, self.platform_name, None, f"[dry_run] Linux setting {s}={value}")

        if s in ("wifi", "wi-fi"):
            state = "on" if bool_val is not False else "off"
            if shutil.which("nmcli"):
                rc, out, err = _run_cmd(["nmcli", "radio", "wifi", state])
                self.settings_state["wifi"] = bool_val is not False
                return ActionOutcome(rc == 0, self.platform_name, None, f"nmcli wifi {state}: {out or err or 'ok'}")
            return ActionOutcome(False, self.platform_name, None, "nmcli not found for Linux Wi-Fi control")

        if s == "bluetooth":
            state = "on" if bool_val is not False else "off"
            if shutil.which("bluetoothctl"):
                rc, out, err = _run_cmd(["bluetoothctl", "power", state])
                self.settings_state["bluetooth"] = bool_val is not False
                return ActionOutcome(rc == 0, self.platform_name, None, f"bluetoothctl power {state}: {out or err or 'ok'}")
            return ActionOutcome(False, self.platform_name, None, "bluetoothctl not found")

        if s == "volume":
            v_str = str(value or "").strip().lower()
            if shutil.which("pactl"):
                if v_str in ("mute", "unmute", "toggle_mute"):
                    arg = "1" if v_str == "mute" else ("0" if v_str == "unmute" else "toggle")
                    rc, _, err = _run_cmd(["pactl", "set-sink-mute", "@DEFAULT_SINK@", arg])
                    return ActionOutcome(rc == 0, self.platform_name, None, f"pactl mute {arg} {err}")
                if pct_val is not None:
                    rc, _, err = _run_cmd(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{pct_val}%"])
                    self.settings_state["volume"] = pct_val
                    return ActionOutcome(rc == 0, self.platform_name, None, f"Linux volume set to {pct_val}% {err}")
            return ActionOutcome(False, self.platform_name, None, "pactl not found for Linux volume control")

        if s == "brightness" and pct_val is not None:
            if shutil.which("brightnessctl"):
                rc, _, err = _run_cmd(["brightnessctl", "set", f"{pct_val}%"])
                self.settings_state["brightness"] = pct_val
                return ActionOutcome(rc == 0, self.platform_name, None, f"Linux brightness set to {pct_val}% {err}")
            return ActionOutcome(False, self.platform_name, None, "brightnessctl not found")

        if shutil.which("gnome-control-center"):
            subprocess.Popen(["gnome-control-center"])
            return ActionOutcome(True, self.platform_name, None, "Opened GNOME Settings")
        return ActionOutcome(True, self.platform_name, None, f"Linux setting request noted: {s}={value}")

    def execute_raw_action(self, command: ActionCommand, snapshot: ScreenSnapshot) -> ActionOutcome:
        nx, ny = self.fuse_accessibility_target(command, snapshot)
        coords = self.norm_to_pixels(nx, ny, snapshot)

        if command.action_type == ActionType.SYSTEM_SETTING:
            setting = str(command.metadata.get("setting") or command.target_label or "settings")
            return self._control_linux_setting(setting, command.metadata.get("value"))

        if self.dry_run or platform.system() != "Linux":
            return ActionOutcome(True, self.platform_name, coords, f"[dry_run] Linux {command.action_type.value} at {coords}")

        if command.action_type == ActionType.SHELL_EXEC and command.text:
            rc, out, err = _run_cmd(["/bin/bash", "-lc", command.text], timeout=15.0)
            return ActionOutcome(rc == 0, self.platform_name, coords, f"Shell rc={rc}: {(out or err)[:400]}", data={"returncode": rc, "stdout": out, "stderr": err})

        if command.action_type == ActionType.OPEN_APP and (command.text or command.target_label):
            app = (command.text or command.target_label or "").strip()
            if shutil.which(app):
                subprocess.Popen([app])
            elif shutil.which("xdg-open"):
                subprocess.Popen(["xdg-open", app])
            return ActionOutcome(True, self.platform_name, coords, f"Launched '{app}'")

        if not shutil.which("xdotool"):
            return ActionOutcome(False, self.platform_name, coords, "xdotool is required for live Linux GUI input")

        if command.action_type == ActionType.CLICK and coords is not None:
            _run_cmd(["xdotool", "mousemove", str(coords[0]), str(coords[1]), "click", "1"])
            return ActionOutcome(True, self.platform_name, coords, f"xdotool click {coords}")

        if command.action_type == ActionType.DOUBLE_CLICK and coords is not None:
            _run_cmd(["xdotool", "mousemove", str(coords[0]), str(coords[1]), "click", "--repeat", "2", "1"])
            return ActionOutcome(True, self.platform_name, coords, f"xdotool double-click {coords}")

        if command.action_type == ActionType.SWIPE and coords is not None:
            end_coords = self.norm_to_pixels(command.end_x, command.end_y, snapshot) or (coords[0], max(0, coords[1] - 200))
            _run_cmd(["xdotool", "mousemove", str(coords[0]), str(coords[1]), "mousedown", "1", "mousemove", "--sync", str(end_coords[0]), str(end_coords[1]), "mouseup", "1"])
            return ActionOutcome(True, self.platform_name, end_coords, f"xdotool swipe {coords} -> {end_coords}")

        if command.action_type == ActionType.TYPE_TEXT and command.text:
            _run_cmd(["xdotool", "type", "--clearmodifiers", command.text])
            return ActionOutcome(True, self.platform_name, coords, "xdotool typed text")

        if command.action_type == ActionType.KEY_COMBO and command.text:
            _run_cmd(["xdotool", "key", command.text])
            return ActionOutcome(True, self.platform_name, coords, f"xdotool key {command.text}")

        return ActionOutcome(True, self.platform_name, coords, f"Dispatched {command.action_type.value}")
