"""Cross-platform OS Action Bridge interfaces & Accessibility-Visual Fusion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import torch


class ActionType(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    SWIPE = "swipe"
    TYPE_TEXT = "type_text"
    KEY_COMBO = "key_combo"
    SHELL_EXEC = "shell_exec"
    OPEN_APP = "open_app"
    SYSTEM_SETTING = "system_setting"
    GLOBAL_ACTION = "global_action"
    NOOP = "noop"


class RiskLevel(str, Enum):
    READ_ONLY = "read_only"
    UI_MUTATE = "ui_mutate"
    SYSTEM_EXEC = "system_exec"
    SENSITIVE_FINANCIAL = "sensitive_financial"


@dataclass
class UIElement:
    element_id: str
    role: str
    label: str
    bbox: Tuple[float, float, float, float]
    clickable: bool = True
    focused: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass
class ScreenSnapshot:
    frame: torch.Tensor
    width: int
    height: int
    platform: str
    active_app: str
    accessibility_tree: List[UIElement] = field(default_factory=list)


@dataclass
class ActionCommand:
    action_type: ActionType
    x: Optional[float] = None
    y: Optional[float] = None
    end_x: Optional[float] = None
    end_y: Optional[float] = None
    text: Optional[str] = None
    target_label: Optional[str] = None
    risk_level: RiskLevel = RiskLevel.UI_MUTATE
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionOutcome:
    success: bool
    platform: str
    resolved_coords: Optional[Tuple[int, int]]
    message: str
    blocked_by_safety: bool = False
    data: Dict[str, Any] = field(default_factory=dict)


class OSBridgeBase(ABC):
    platform_name: str = "generic"

    def __init__(self, image_size: int = 224, dry_run: bool = True):
        self.image_size = image_size
        self.dry_run = dry_run
        self.settings_state: Dict[str, Any] = {}

    @abstractmethod
    def capture_screen(self) -> ScreenSnapshot:
        """Captures current screen RGB tensor + Accessibility UI tree."""

    @abstractmethod
    def execute_raw_action(
        self, command: ActionCommand, snapshot: ScreenSnapshot
    ) -> ActionOutcome:
        """Executes an already safety-approved action on the target OS."""

    def control_system_setting(self, setting: str, value: Any = None) -> ActionOutcome:
        """Controls an OS-level setting (wifi, bluetooth, volume, brightness, settings)."""
        snap = self.capture_screen()
        cmd = ActionCommand(
            action_type=ActionType.SYSTEM_SETTING,
            text=f"{setting}={value}" if value is not None else setting,
            target_label=setting,
            risk_level=RiskLevel.SYSTEM_EXEC,
            metadata={"setting": setting, "value": value},
        )
        return self.execute_raw_action(cmd, snap)

    def fuse_accessibility_target(
        self, command: ActionCommand, snapshot: ScreenSnapshot
    ) -> Tuple[Optional[float], Optional[float]]:
        if command.target_label:
            needle = command.target_label.lower().strip()
            for elem in snapshot.accessibility_tree:
                if elem.label.lower().strip() == needle and elem.clickable:
                    return elem.center
            for elem in snapshot.accessibility_tree:
                if needle in elem.label.lower() and elem.clickable:
                    return elem.center
            for elem in snapshot.accessibility_tree:
                if needle in elem.label.lower():
                    return elem.center
        return command.x, command.y

    def norm_to_pixels(
        self, x: Optional[float], y: Optional[float], snapshot: ScreenSnapshot
    ) -> Optional[Tuple[int, int]]:
        if x is None or y is None:
            return None
        px = max(0, min(snapshot.width - 1, int(round(x * snapshot.width))))
        py = max(0, min(snapshot.height - 1, int(round(y * snapshot.height))))
        return (px, py)
