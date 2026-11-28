"""
EvoMemState: Evolving Relational Memory State for Personal Agents
(Vexel-1.5B v20 Production):
  1. Persistent Facts (`MemoryFact`) with temporal superseding (updating a fact
     marks the previous version inactive rather than creating contradictions).
  2. Relational Links (`MemoryRelation`) connecting facts across turns.
  3. Request-Specific Reasoning State (`ReasoningState`) assembling only active,
     relevant facts for the current turn.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class MemoryFact:
    fact_id: str
    subject: str
    predicate: str
    value: str
    scope: str = "global"
    active: bool = True
    version: int = 1
    updated_at: float = field(default_factory=time.time)
    superseded_by: Optional[str] = None


@dataclass
class MemoryRelation:
    source_key: str
    relation: str
    target_key: str
    created_at: float = field(default_factory=time.time)


@dataclass
class ReasoningState:
    query: str
    active_facts: List[MemoryFact]
    relations: List[MemoryRelation]
    guidance_summary: str


# Case-insensitive trigger with capitalized or explicit name capture!
_NAME_RE = re.compile(
    r"(?:(?i:\b(?:my name is|call me|i am|i'm)\s+))([A-Z][a-zA-Z0-9_\-']{1,28})\b"
)
_PREF_RE = re.compile(
    r"\b(?:i prefer|my preferred|i like|switch to)\s+([a-zA-Z0-9_\-\s]{2,32}?)(?:\s*(?:,|and|then|\.|$))",
    re.I,
)
_PROJECT_RE = re.compile(
    r"\b(?:working on|my (?:active\s+)?project is|building|developing)\s+([a-zA-Z0-9_\-\s]{2,36}?)(?:\s*(?:,|and|then|\.|$))",
    re.I,
)
_REMEMBER_RE = re.compile(r"\bremember\s+(?:that\s+)?(.{3,140})$", re.I)

_NAME_STOPWORDS = {
    "vexel", "a", "an", "the", "working", "building", "developing", "trying",
    "asking", "here", "ready", "good", "fine", "happy", "looking", "using", "on",
}


class EvoMemState:
    """State-centric evolving personal & long-horizon task memory."""
    def __init__(self) -> None:
        self._facts: Dict[str, MemoryFact] = {}
        self._history: List[MemoryFact] = []
        self._relations: List[MemoryRelation] = []
        self._seq: int = 0

    def upsert_fact(
        self, subject: str, predicate: str, value: str, scope: str = "global"
    ) -> MemoryFact:
        key = f"{subject.lower()}:{predicate.lower()}:{scope.lower()}"
        val_clean = value.strip().rstrip(".!?,")
        self._seq += 1
        fid = f"fact_{self._seq:04d}"

        prev = self._facts.get(key)
        next_ver = 1
        if prev is not None:
            prev.active = False
            prev.superseded_by = fid
            self._history.append(prev)
            next_ver = prev.version + 1

        fact = MemoryFact(
            fact_id=fid,
            subject=subject.lower(),
            predicate=predicate.lower(),
            value=val_clean,
            scope=scope.lower(),
            active=True,
            version=next_ver,
        )
        self._facts[key] = fact
        self.add_relation(subject.lower(), predicate.lower(), val_clean.lower())
        return fact

    def add_relation(self, source_key: str, relation: str, target_key: str) -> None:
        for r in self._relations:
            if r.source_key == source_key and r.relation == relation and r.target_key == target_key:
                return
        self._relations.append(MemoryRelation(source_key, relation, target_key))

    def get_fact(self, subject: str, predicate: str, scope: str = "global") -> Optional[MemoryFact]:
        return self._facts.get(f"{subject.lower()}:{predicate.lower()}:{scope.lower()}")

    def forget_fact(self, subject: str, predicate: str, scope: str = "global") -> Optional[MemoryFact]:
        """Marks an active fact retracted/inactive and archives it cleanly."""
        key = f"{subject.lower()}:{predicate.lower()}:{scope.lower()}"
        prev = self._facts.pop(key, None)
        if prev is not None:
            prev.active = False
            prev.superseded_by = "retracted_by_user"
            self._history.append(prev)
        return prev

    def clear_all(self) -> int:
        count = len(self._facts)
        for f in self._facts.values():
            f.active = False
            f.superseded_by = "cleared_by_user"
            self._history.append(f)
        self._facts.clear()
        return count

    def extract_and_evolve(self, user_text: str) -> List[MemoryFact]:
        """Automatically extracts & evolves personal facts/preferences from natural user chat."""
        updated: List[MemoryFact] = []
        txt = user_text.strip()

        m_name = _NAME_RE.search(txt)
        if m_name:
            cand = m_name.group(1).strip()
            if cand.lower() not in _NAME_STOPWORDS:
                updated.append(self.upsert_fact("user", "name", cand))

        m_proj = _PROJECT_RE.search(txt)
        if m_proj:
            proj = m_proj.group(1).strip().rstrip(".!?,")
            if len(proj) >= 2:
                updated.append(self.upsert_fact("user", "active_project", proj))

        m_pref = _PREF_RE.search(txt)
        if m_pref and not re.search(r"\b(wifi|settings|note|file|calculate)\b", txt, re.I):
            pref = m_pref.group(1).strip().rstrip(".!?,")
            if len(pref) >= 2:
                updated.append(self.upsert_fact("user", "preference", pref))

        m_rem = _REMEMBER_RE.search(txt)
        if m_rem:
            note_val = m_rem.group(1).strip().rstrip(".")
            updated.append(self.upsert_fact("user", f"note_{self._seq + 1}", note_val))

        return updated

    def assemble_reasoning_state(self, query: str) -> ReasoningState:
        q_words = set(re.findall(r"[a-z0-9]+", query.lower()))
        active = [f for f in self._facts.values() if f.active]

        selected: List[MemoryFact] = []
        for f in active:
            f_words = set(re.findall(r"[a-z0-9]+", f"{f.subject} {f.predicate} {f.value}".lower()))
            if (f.predicate in ("name", "active_project", "preference")) or (q_words & f_words):
                selected.append(f)

        rel_targets = {f.value.lower() for f in selected} | {f.subject.lower() for f in selected}
        rels = [r for r in self._relations if r.source_key in rel_targets or r.target_key in rel_targets]

        guidance = (
            "Active memory: " + "; ".join(f"{f.subject}.{f.predicate}={f.value}" for f in selected)
            if selected
            else "No active personal facts stored yet."
        )
        return ReasoningState(query=query, active_facts=selected, relations=rels, guidance_summary=guidance)

    def active_facts(self) -> List[MemoryFact]:
        return [f for f in self._facts.values() if f.active]

    def superseded_count(self) -> int:
        return len(self._history)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_facts": [asdict(f) for f in self._facts.values()],
            "superseded_history": [asdict(f) for f in self._history],
            "relations": [asdict(r) for r in self._relations],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "EvoMemState":
        data = json.loads(path.read_text(encoding="utf-8"))
        st = cls()
        for item in data.get("active_facts", []):
            f = MemoryFact(**item)
            st._facts[f"{f.subject}:{f.predicate}:{f.scope}"] = f
        st._history = [MemoryFact(**item) for item in data.get("superseded_history", [])]
        st._relations = [MemoryRelation(**item) for item in data.get("relations", [])]
        st._seq = len(st._facts) + len(st._history)
        return st
