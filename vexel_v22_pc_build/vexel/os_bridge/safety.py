"""OS-level Safety Policy Gate, Audit Logger & Interactive Approval Manager."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .base import ActionCommand, ActionOutcome, ActionType, OSBridgeBase, RiskLevel, ScreenSnapshot

SENSITIVE_KEYWORDS = (
    "pay", "purchase", "transfer", "wire", "delete", "rm -rf", "format", "shutdown",
    "reboot", "sudo", "password", "credit card", "checkout", "confirm order", "uninstall",
    "reg delete", "mkfs", "dd if=", "cipher /w", "del /f", "remove-item -recurse",
)


@dataclass
class AuditRecord:
    action_type: str
    risk_level: str
    approved: bool
    reason: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class PendingApproval:
    approval_id: str
    action_type: str
    risk_level: str
    description: str
    command_preview: str
    created_at: float
    event: threading.Event = field(default_factory=threading.Event, repr=False)
    approved: Optional[bool] = None

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "action_type": self.action_type,
            "risk_level": self.risk_level,
            "description": self.description,
            "command_preview": self.command_preview,
            "created_at": self.created_at,
        }


class InteractiveApprovalManager:
    """
    Thread-safe interactive approval queue for Web UI / CLI confirmation of sensitive
    OS actions. Uses an independent lock so HTTP approval endpoints never deadlock
    while an engine turn is waiting for confirmation.
    """

    def __init__(self, default_timeout_s: float = 60.0):
        self.default_timeout_s = default_timeout_s
        self._lock = threading.Lock()
        self._pending: Dict[str, PendingApproval] = {}
        self._history: List[Dict[str, Any]] = []

    def request_approval(
        self,
        command: ActionCommand,
        risk: RiskLevel,
        timeout_s: Optional[float] = None,
    ) -> bool:
        approval_id = f"apr_{uuid.uuid4().hex[:10]}"
        preview_parts = [command.action_type.value]
        if command.target_label:
            preview_parts.append(f"target={command.target_label}")
        if command.text:
            preview_parts.append(f"text={command.text[:160]}")
        if command.metadata:
            meta_str = ", ".join(f"{k}={v}" for k, v in list(command.metadata.items())[:4])
            if meta_str:
                preview_parts.append(meta_str)
        preview = " | ".join(preview_parts)
        desc = f"Confirm {risk.value.replace('_', ' ')} action: {preview}"

        item = PendingApproval(
            approval_id=approval_id,
            action_type=command.action_type.value,
            risk_level=risk.value,
            description=desc,
            command_preview=preview,
            created_at=time.time(),
        )
        with self._lock:
            self._pending[approval_id] = item

        wait_s = self.default_timeout_s if timeout_s is None else timeout_s
        signaled = item.event.wait(timeout=wait_s)

        with self._lock:
            self._pending.pop(approval_id, None)
            decision = bool(item.approved) if signaled and item.approved is not None else False
            self._history.append({
                "approval_id": approval_id,
                "action_type": item.action_type,
                "risk_level": item.risk_level,
                "command_preview": item.command_preview,
                "approved": decision,
                "timed_out": not signaled,
                "resolved_at": time.time(),
            })
            if len(self._history) > 100:
                self._history = self._history[-100:]
        return decision

    def resolve(self, approval_id: str, approved: bool) -> bool:
        with self._lock:
            item = self._pending.get(approval_id)
            if item is None:
                return False
            item.approved = bool(approved)
            item.event.set()
            return True

    def list_pending(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [p.to_public_dict() for p in self._pending.values()]

    def recent_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._history[-limit:])

    def cancel_all(self) -> int:
        with self._lock:
            items = list(self._pending.values())
            for item in items:
                item.approved = False
                item.event.set()
            return len(items)


class SafetyPolicyGate:
    def __init__(
        self,
        approval_callback: Optional[Callable[[ActionCommand, RiskLevel], bool]] = None,
        auto_approve_ui_mutate: bool = True,
        auto_approve_system_settings: bool = False,
    ):
        self.approval_callback = approval_callback or (lambda cmd, risk: False)
        self.auto_approve_ui_mutate = auto_approve_ui_mutate
        self.auto_approve_system_settings = auto_approve_system_settings
        self.audit_log: List[AuditRecord] = []

    def classify_risk(self, command: ActionCommand) -> RiskLevel:
        if command.risk_level == RiskLevel.SENSITIVE_FINANCIAL:
            return RiskLevel.SENSITIVE_FINANCIAL
        if command.action_type in (ActionType.SHELL_EXEC, ActionType.SYSTEM_SETTING):
            return RiskLevel.SYSTEM_EXEC

        combined = f"{command.text or ''} {command.target_label or ''}".lower()
        if any(kw in combined for kw in SENSITIVE_KEYWORDS):
            return RiskLevel.SENSITIVE_FINANCIAL
        if command.action_type == ActionType.NOOP:
            return RiskLevel.READ_ONLY
        return command.risk_level

    def evaluate_and_execute(
        self,
        bridge: OSBridgeBase,
        command: ActionCommand,
        snapshot: ScreenSnapshot,
    ) -> ActionOutcome:
        risk = self.classify_risk(command)
        if risk == RiskLevel.READ_ONLY:
            approved, reason = True, "read_only_auto_approved"
        elif risk == RiskLevel.UI_MUTATE and self.auto_approve_ui_mutate:
            approved, reason = True, "ui_mutate_auto_approved"
        elif (
            command.action_type == ActionType.SYSTEM_SETTING
            and risk == RiskLevel.SYSTEM_EXEC
            and self.auto_approve_system_settings
        ):
            approved, reason = True, "system_setting_auto_approved"
        else:
            approved = bool(self.approval_callback(command, risk))
            reason = "user_approved" if approved else f"blocked_{risk.value}"

        self.audit_log.append(AuditRecord(command.action_type.value, risk.value, approved, reason))
        if not approved:
            return ActionOutcome(
                success=False,
                platform=bridge.platform_name,
                resolved_coords=None,
                message=f"Blocked by SafetyPolicyGate ({reason})",
                blocked_by_safety=True,
            )
        return bridge.execute_raw_action(command, snapshot)
