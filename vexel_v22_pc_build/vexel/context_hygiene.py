"""
Anti-Pollution Multi-Turn Context Hygiene (inspired by arXiv:2611.00518, Oct 31 2026)
for Vexel-1.5B v21 (Vexel-Synapse Continuum):
Solves multi-turn LLM degradation caused by context pollution (stale assistant guesses,
failed tool attempts, or abandoned topic detours anchoring later reasoning):
  - Detects explicit self-corrections / retractions ("scratch that", "never mind",
    "forget my preference for ...", "switch topic").
  - Marks polluted / failed assistant turns as `pruned_for_hygiene=True` in active
    working context (while keeping 100% lossless records in `LosslessGrepLog`).
  - Tracks clean active turn window & pollution events neutralized.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


_RETRACTION_RE = re.compile(
    r"\b(scratch that|never\s*mind|ignore\s+(?:that|my last|previous)|cancel that|disregard that|switch topic|new topic)\b",
    re.I,
)
_FORGET_FACT_RE = re.compile(
    r"\b(?:forget|delete|remove|clear|erase)\s+(?:my\s+)?(name|preference|project|active project|memory|everything|all facts)(?:\s+(?:for|about)\s+(.+))?",
    re.I,
)


@dataclass
class HygieneTurn:
    turn_id: int
    role: str
    intent: str
    text: str
    succeeded: bool = True
    pruned_for_hygiene: bool = False
    prune_reason: Optional[str] = None


@dataclass
class HygieneAction:
    kind: str                    # "none", "retract_last_turn", "forget_fact", "prune_failed_detour"
    target_field: Optional[str] = None
    target_detail: Optional[str] = None
    pruned_count: int = 0


class ContextHygieneManager:
    """Keeps active multi-turn conversational context free of polluting assistant detours."""

    def __init__(self, max_clean_turns: int = 16):
        self.max_clean_turns = max_clean_turns
        self._turns: List[HygieneTurn] = []
        self.polluted_turns_pruned: int = 0

    def inspect_user_message(self, user_text: str) -> HygieneAction:
        """Checks if user is retracting a previous detour or requesting fact deletion."""
        m_forget = _FORGET_FACT_RE.search(user_text.strip())
        if m_forget:
            field = m_forget.group(1).strip().lower()
            detail = (m_forget.group(2) or "").strip().rstrip(".!?") or None
            return HygieneAction(kind="forget_fact", target_field=field, target_detail=detail)

        if _RETRACTION_RE.search(user_text.strip()):
            pruned = self.prune_last_exchange(reason="user_retraction_or_topic_switch")
            return HygieneAction(kind="retract_last_turn", pruned_count=pruned)

        return HygieneAction(kind="none")

    def record_turn(self, turn_id: int, role: str, intent: str, text: str, succeeded: bool = True) -> None:
        item = HygieneTurn(turn_id=turn_id, role=role, intent=intent, text=text, succeeded=succeeded)
        # Immediately quarantine failed/fallback assistant outputs from anchoring future turns
        if role == "assistant" and not succeeded and intent in ("safety_refusal", "error"):
            item.pruned_for_hygiene = True
            item.prune_reason = f"quarantined_{intent}"
            self.polluted_turns_pruned += 1
        self._turns.append(item)

    def prune_last_exchange(self, reason: str = "retracted") -> int:
        """Marks the most recent user+assistant exchange as pruned from active context."""
        pruned = 0
        for item in reversed(self._turns):
            if not item.pruned_for_hygiene:
                item.pruned_for_hygiene = True
                item.prune_reason = reason
                pruned += 1
                self.polluted_turns_pruned += 1
                if pruned >= 2:
                    break
        return pruned

    def clean_active_turns(self) -> List[HygieneTurn]:
        clean = [t for t in self._turns if not t.pruned_for_hygiene]
        return clean[-self.max_clean_turns :]

    def reset(self) -> None:
        self._turns.clear()
        self.polluted_turns_pruned = 0
