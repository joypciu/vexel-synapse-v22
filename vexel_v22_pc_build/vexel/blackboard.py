"""
Versioned Multi-Agent Shared Blackboard & Event Span Tracer for Vexel-1.5B v10:
Solves the #1 production multi-agent failure mode (state collision & stale handoffs):
  - Optimistic Concurrency Control (CAS): every key has a monotonic version; writers
    may pass `expected_version` so conflicting concurrent sub-agent updates are
    detected instead of silently overwriting each other.
  - Structured Artifact provenance: tracks `author_agent`, `role`, `version`, and `span_id`.
  - Per-sub-agent `AgentEventSpan` observability tree for debugging multi-agent workflows.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class BlackboardEntry:
    key: str
    value: Any
    version: int
    author_agent: str
    author_role: str
    timestamp: float
    span_id: Optional[str] = None


@dataclass
class AgentEventSpan:
    span_id: str
    parent_span_id: Optional[str]
    agent_id: str
    role: str
    event_type: str
    status: str
    started_at: float
    ended_at: float
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return round((self.ended_at - self.started_at) * 1000.0, 2)


class StateCollisionError(RuntimeError):
    """Raised when a sub-agent attempts to overwrite a stale Blackboard key version."""


class SharedBlackboard:
    """Thread-safe-style versioned key-value artifact store shared across agents."""
    def __init__(self) -> None:
        self._entries: Dict[str, BlackboardEntry] = {}
        self._spans: List[AgentEventSpan] = []
        self._span_seq: int = 0
        self.collision_count: int = 0

    def write(
        self,
        key: str,
        value: Any,
        author_agent: str,
        author_role: str,
        expected_version: Optional[int] = None,
        span_id: Optional[str] = None,
    ) -> BlackboardEntry:
        cur = self._entries.get(key)
        cur_ver = cur.version if cur is not None else 0
        if expected_version is not None and expected_version != cur_ver:
            self.collision_count += 1
            raise StateCollisionError(
                f"Blackboard collision on '{key}': expected v{expected_version}, found v{cur_ver} "
                f"(last written by {cur.author_agent if cur else 'none'})"
            )
        entry = BlackboardEntry(
            key=key,
            value=value,
            version=cur_ver + 1,
            author_agent=author_agent,
            author_role=author_role,
            timestamp=time.time(),
            span_id=span_id,
        )
        self._entries[key] = entry
        return entry

    def read(self, key: str, default: Any = None) -> Any:
        entry = self._entries.get(key)
        return entry.value if entry is not None else default

    def read_with_version(self, key: str) -> Tuple[Any, int]:
        entry = self._entries.get(key)
        if entry is None:
            return None, 0
        return entry.value, entry.version

    def snapshot_dict(self) -> Dict[str, Any]:
        return {k: e.value for k, e in self._entries.items()}

    def keys(self) -> List[str]:
        return sorted(self._entries.keys())

    def record_span(
        self,
        agent_id: str,
        role: str,
        event_type: str,
        status: str,
        started_at: float,
        parent_span_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> AgentEventSpan:
        self._span_seq += 1
        span = AgentEventSpan(
            span_id=f"span_{self._span_seq:04d}",
            parent_span_id=parent_span_id,
            agent_id=agent_id,
            role=role,
            event_type=event_type,
            status=status,
            started_at=started_at,
            ended_at=time.time(),
            details=details or {},
        )
        self._spans.append(span)
        return span

    @property
    def spans(self) -> List[AgentEventSpan]:
        return list(self._spans)
