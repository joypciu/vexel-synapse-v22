"""
Continuum Execution State Manager (inspired by Continuum Memory Architectures,
arXiv:2601.09913 & Memory as Execution State Management, arXiv:2606.06090, 2026)
for Vexel-1.5B v21 (Vexel-Synapse Continuum):
Provides persistent, mutable cross-turn execution state so the chatbot & agent can:
  1. Resolve cross-turn pronouns & references ("add 80 to that", "multiply it by 2",
     "write summary.txt with the result", "tell me more about that") reliably.
  2. Manage multi-turn, long-horizon Missions / Checklists with pause, resume,
     step-by-step execution, and disk checkpointing (`save()` / `load()`).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class MissionStep:
    index: int
    instruction: str
    status: str = "pending"      # "pending", "done", "failed", "skipped"
    result_summary: str = ""


@dataclass
class ActiveMission:
    mission_id: str
    title: str
    steps: List[MissionStep] = field(default_factory=list)
    paused: bool = False
    created_at: float = field(default_factory=time.time)

    @property
    def completed_count(self) -> int:
        return sum(1 for s in self.steps if s.status == "done")

    @property
    def is_complete(self) -> bool:
        return len(self.steps) > 0 and all(s.status in ("done", "skipped") for s in self.steps)

    def next_pending(self) -> Optional[MissionStep]:
        for s in self.steps:
            if s.status == "pending":
                return s
        return None


class ContinuumExecutionState:
    """Persistent, mutable cross-turn working memory & long-horizon mission state."""

    def __init__(self) -> None:
        self.last_calc: Optional[float | int] = None
        self.last_calc_expr: Optional[str] = None
        self.last_file_path: Optional[str] = None
        self.last_file_content: Optional[str] = None
        self.loaded_files: Dict[str, str] = {}
        self.last_topic_entry_id: Optional[str] = None
        self.last_topic_category: Optional[str] = None
        self.last_intent: str = "chat"
        self.active_mission: Optional[ActiveMission] = None
        self.completed_missions: List[str] = []
        self._mission_seq: int = 0

    def start_mission(self, title: str, step_instructions: List[str]) -> ActiveMission:
        self._mission_seq += 1
        mission = ActiveMission(
            mission_id=f"mission_{self._mission_seq:03d}",
            title=title.strip(),
            steps=[MissionStep(index=i + 1, instruction=inst.strip()) for i, inst in enumerate(step_instructions) if inst.strip()],
        )
        self.active_mission = mission
        return mission

    def pause_mission(self) -> bool:
        if self.active_mission is None:
            return False
        self.active_mission.paused = True
        return True

    def resume_mission(self) -> bool:
        if self.active_mission is None:
            return False
        self.active_mission.paused = False
        return True

    def mark_step_done(self, step: MissionStep, summary: str) -> None:
        step.status = "done"
        step.result_summary = summary[:160]
        if self.active_mission is not None and self.active_mission.is_complete:
            self.completed_missions.append(self.active_mission.mission_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "last_calc": self.last_calc,
            "last_calc_expr": self.last_calc_expr,
            "last_file_path": self.last_file_path,
            "loaded_files": sorted(self.loaded_files.keys()),
            "last_topic_entry_id": self.last_topic_entry_id,
            "last_intent": self.last_intent,
            "active_mission": (
                {
                    "mission_id": self.active_mission.mission_id,
                    "title": self.active_mission.title,
                    "paused": self.active_mission.paused,
                    "progress": f"{self.active_mission.completed_count}/{len(self.active_mission.steps)}",
                    "steps": [asdict(s) for s in self.active_mission.steps],
                }
                if self.active_mission is not None
                else None
            ),
            "completed_missions": len(self.completed_missions),
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    def reset(self) -> None:
        self.last_calc = None
        self.last_calc_expr = None
        self.last_file_path = None
        self.last_file_content = None
        self.loaded_files.clear()
        self.last_topic_entry_id = None
        self.last_topic_category = None
        self.last_intent = "chat"
        self.active_mission = None
