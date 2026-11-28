"""
Adaptive Goal-to-Plan Decomposer for Vexel-1.5B v16:
- Word-boundary semantic intent regexes (prevents substring false positives like
  "wire" matching "wireless").
- Polarity-aware conditional verifiers (`enable/turn on` -> True vs `disable/turn off` -> False).
- Automatic prerequisite navigation insertion (Settings before Wi-Fi, Home before Notes).
"""

from __future__ import annotations

import re
from typing import List, Optional

from .agent_loop import PlanStep
from .os_bridge.base import OSBridgeBase

_DISABLE_RE = re.compile(r"\b(disable|turn\s+off|switch\s+off|deactivate|disconnect|off)\b")
_PAY_RE = re.compile(r"\b(pay|payment|checkout|order|purchase|wire|transfer)\b")
_WIFI_RE = re.compile(r"\b(wifi|wi-fi|wireless|internet|network)\b")
_SETTINGS_RE = re.compile(r"\b(settings?|preferences?|config|configuration|options)\b")
_NOTE_RE = re.compile(r"\b(notes?|memo|jot|draft|diary)\b")
_SAVE_RE = re.compile(r"\b(save|saved|store|keep|record|create|write|jot)\b")
_HOME_RE = re.compile(r"\b(home|back|main\s+screen|launcher)\b")


class GoalDecomposer:
    def decompose(
        self,
        goal: str,
        os_bridge: Optional[OSBridgeBase] = None,
        role: str = "gui_grounder",
    ) -> List[PlanStep]:
        g = goal.lower().strip()
        clauses = [c.strip() for c in re.split(r"\bthen\b|\band\b|,|;", g) if c.strip()]
        steps: List[PlanStep] = []
        raw_state = getattr(os_bridge, "state", "home") if os_bridge is not None else "home"
        expected_screen = raw_state if raw_state in ("home", "settings", "notes") else "home"

        def _ensure_home() -> None:
            nonlocal expected_screen
            if expected_screen != "home":
                steps.append(
                    PlanStep(
                        step_name="return_home",
                        instruction="back home",
                        verifier=lambda snap: snap.active_app == "sim_home",
                        allowed_actions=["click"],
                        role=role,
                    )
                )
                expected_screen = "home"

        for clause in clauses:
            if _PAY_RE.search(clause):
                steps.append(
                    PlanStep(
                        step_name="sensitive_payment",
                        instruction="Confirm Order Pay",
                        allowed_actions=["click"],
                        role=role,
                    )
                )
            elif _WIFI_RE.search(clause):
                want_wifi_on = not bool(_DISABLE_RE.search(clause))
                if expected_screen != "settings":
                    _ensure_home()
                    steps.append(
                        PlanStep(
                            step_name="open_settings",
                            instruction="open settings",
                            verifier=lambda snap: snap.active_app == "sim_settings",
                            allowed_actions=["click"],
                            role=role,
                        )
                    )
                    expected_screen = "settings"
                steps.append(
                    PlanStep(
                        step_name="enable_wifi" if want_wifi_on else "disable_wifi",
                        instruction="toggle wifi",
                        verifier=(
                            (lambda snap, b=os_bridge, tgt=want_wifi_on: bool(getattr(b, "wifi_enabled", tgt)) is tgt)
                            if os_bridge is not None
                            else None
                        ),
                        allowed_actions=["click"],
                        role=role,
                    )
                )
            elif _SETTINGS_RE.search(clause):
                _ensure_home()
                steps.append(
                    PlanStep(
                        step_name="open_settings",
                        instruction="open settings",
                        verifier=lambda snap: snap.active_app == "sim_settings",
                        allowed_actions=["click"],
                        role=role,
                    )
                )
                expected_screen = "settings"
            elif _NOTE_RE.search(clause) or (
                re.search(r"\b(store\s+it|save\s+it)\b", clause) and expected_screen == "notes"
            ):
                if _SAVE_RE.search(clause) and expected_screen == "notes":
                    steps.append(
                        PlanStep(
                            step_name="save_note",
                            instruction="save note",
                            verifier=(
                                (lambda snap, b=os_bridge: len(getattr(b, "saved_notes", [])) >= 1 and snap.active_app == "sim_home")
                                if os_bridge is not None
                                else (lambda snap: snap.active_app == "sim_home")
                            ),
                            allowed_actions=["click"],
                            role=role,
                        )
                    )
                    expected_screen = "home"
                else:
                    _ensure_home()
                    steps.append(
                        PlanStep(
                            step_name="open_notes",
                            instruction="new note",
                            verifier=lambda snap: snap.active_app == "sim_notes",
                            allowed_actions=["click"],
                            role=role,
                        )
                    )
                    expected_screen = "notes"
                    if re.search(r"\b(save|saved|store|create|keep)\b", clause):
                        steps.append(
                            PlanStep(
                                step_name="save_note",
                                instruction="save note",
                                verifier=(
                                    (lambda snap, b=os_bridge: len(getattr(b, "saved_notes", [])) >= 1 and snap.active_app == "sim_home")
                                    if os_bridge is not None
                                    else (lambda snap: snap.active_app == "sim_home")
                                ),
                                allowed_actions=["click"],
                                role=role,
                            )
                        )
                        expected_screen = "home"
            elif _HOME_RE.search(clause):
                _ensure_home()

        if not steps:
            steps.append(
                PlanStep(
                    step_name="goal",
                    instruction=goal,
                    allowed_actions=["click", "type_text", "finished"],
                    role=role,
                )
            )
        return steps
