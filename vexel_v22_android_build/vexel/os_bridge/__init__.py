"""Cross-platform OS Bridge package."""

from __future__ import annotations

import platform
from typing import Optional

from .android import AndroidOSBridge, parse_uiautomator_xml
from .base import ActionCommand, ActionOutcome, ActionType, OSBridgeBase, RiskLevel, ScreenSnapshot, UIElement
from .desktop import LinuxOSBridge, MacOSBridge, WindowsOSBridge
from .safety import AuditRecord, InteractiveApprovalManager, PendingApproval, SafetyPolicyGate
from .simulator import HeadlessOSSimulatorBridge


def create_os_bridge(
    target: str = "auto",
    image_size: int = 224,
    dry_run: bool = True,
    android_bridge_url: Optional[str] = None,
) -> OSBridgeBase:
    t = target.lower()
    if t in ("sim", "simulator"):
        return HeadlessOSSimulatorBridge(image_size=image_size)
    if t == "android":
        return AndroidOSBridge(image_size=image_size, dry_run=dry_run, bridge_url=android_bridge_url)
    if t == "windows":
        return WindowsOSBridge(image_size=image_size, dry_run=dry_run)
    if t == "macos":
        return MacOSBridge(image_size=image_size, dry_run=dry_run)
    if t == "linux":
        return LinuxOSBridge(image_size=image_size, dry_run=dry_run)

    sys_name = platform.system()
    if sys_name == "Windows":
        return WindowsOSBridge(image_size=image_size, dry_run=dry_run)
    if sys_name == "Darwin":
        return MacOSBridge(image_size=image_size, dry_run=dry_run)
    return LinuxOSBridge(image_size=image_size, dry_run=dry_run)


__all__ = [
    "ActionType", "RiskLevel", "UIElement", "ScreenSnapshot", "ActionCommand",
    "ActionOutcome", "OSBridgeBase", "SafetyPolicyGate", "AuditRecord",
    "InteractiveApprovalManager", "PendingApproval",
    "WindowsOSBridge", "MacOSBridge", "LinuxOSBridge", "AndroidOSBridge",
    "parse_uiautomator_xml", "HeadlessOSSimulatorBridge", "create_os_bridge",
]
