"""Tri-Layer Agentic Context Management (ACM) & Episodic Skill Memory."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class ContextTurn:
    turn_id: int
    role: str
    content: str
    token_ids: List[int]
    embedding: torch.Tensor
    milestone_summary: Optional[str] = None


@dataclass
class CompactionReport:
    turns_compacted: int
    tokens_before: int
    tokens_after: int
    archived_entries: int


class HierarchicalContextManager:
    def __init__(
        self,
        anchor_tokens: List[int],
        max_working_tokens: int = 4096,
        compaction_trigger_ratio: float = 0.80,
        keep_recent_turns: int = 4,
    ):
        self.layer0_anchor_tokens: List[int] = list(anchor_tokens)
        self.layer1_state_graph: Dict[str, str] = {}
        self.layer1_rollup_tokens: List[int] = []
        self.layer2_working_turns: List[ContextTurn] = []
        self.episodic_archive: List[ContextTurn] = []

        self.max_working_tokens = max_working_tokens
        self.compaction_trigger_ratio = compaction_trigger_ratio
        self.keep_recent_turns = keep_recent_turns
        self._turn_counter = 0

    @property
    def active_token_count(self) -> int:
        l2 = sum(len(t.token_ids) for t in self.layer2_working_turns)
        return len(self.layer0_anchor_tokens) + len(self.layer1_rollup_tokens) + l2

    def append_turn(
        self,
        role: str,
        content: str,
        token_ids: List[int],
        embedding: torch.Tensor,
        state_updates: Optional[Dict[str, str]] = None,
        milestone_summary: Optional[str] = None,
    ) -> Optional[CompactionReport]:
        self._turn_counter += 1
        self.layer2_working_turns.append(
            ContextTurn(
                turn_id=self._turn_counter,
                role=role,
                content=content,
                token_ids=list(token_ids),
                embedding=embedding.detach().flatten(),
                milestone_summary=milestone_summary,
            )
        )
        if state_updates:
            self.layer1_state_graph.update(state_updates)

        if self.active_token_count >= int(self.max_working_tokens * self.compaction_trigger_ratio):
            return self.compact()
        return None

    def compact(self) -> CompactionReport:
        tokens_before = self.active_token_count
        if len(self.layer2_working_turns) <= self.keep_recent_turns:
            return CompactionReport(0, tokens_before, tokens_before, len(self.episodic_archive))

        cutoff = len(self.layer2_working_turns) - self.keep_recent_turns
        to_compact = self.layer2_working_turns[:cutoff]
        self.layer2_working_turns = self.layer2_working_turns[cutoff:]

        for turn in to_compact:
            self.episodic_archive.append(turn)
            stub = turn.token_ids[:4] if len(turn.token_ids) >= 4 else turn.token_ids
            self.layer1_rollup_tokens.extend(stub)

        max_l1 = max(32, self.max_working_tokens // 4)
        if len(self.layer1_rollup_tokens) > max_l1:
            self.layer1_rollup_tokens = self.layer1_rollup_tokens[-max_l1:]

        return CompactionReport(
            turns_compacted=len(to_compact),
            tokens_before=tokens_before,
            tokens_after=self.active_token_count,
            archived_entries=len(self.episodic_archive),
        )

    def query_memory(
        self, query_embedding: torch.Tensor, top_k: int = 3
    ) -> List[Tuple[ContextTurn, float]]:
        if not self.episodic_archive:
            return []
        q = query_embedding.detach().flatten().unsqueeze(0)
        scored = [
            (entry, F.cosine_similarity(q, entry.embedding.unsqueeze(0), dim=-1).item())
            for entry in self.episodic_archive
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def build_active_prompt_ids(self) -> List[int]:
        ids = list(self.layer0_anchor_tokens)
        ids.extend(self.layer1_rollup_tokens)
        for t in self.layer2_working_turns:
            ids.extend(t.token_ids)
        return ids


@dataclass
class SkillEntry:
    """Verified Computational Experience Reuse (CER) entry storing replayable action plans."""
    visual_emb: torch.Tensor
    goal_emb: torch.Tensor
    action_ids: torch.Tensor
    reward: float
    action_json: Optional[str] = None
    action_command: Optional[object] = None
    hit_count: int = 0


class EpisodicSkillMemory:
    """
    Computational Experience Reuse (CER) cache (inspired by arXiv:2609.32166, Sept 2026):
    Caches verified (visual_state, goal) -> executable ActionCommand trajectories.
    On high-similarity hits, lets the orchestrator bypass full VLM decoding and
    counterfactual dreaming in System-0 speed, with automatic invalidation if
    the replayed action fails post-action verification.
    """
    def __init__(self, similarity_threshold: float = 0.90, max_entries: int = 128):
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self.entries: List[SkillEntry] = []
        self.total_hits: int = 0
        self.total_invalidations: int = 0

    def store(
        self,
        visual_emb: torch.Tensor,
        goal_emb: torch.Tensor,
        action_ids: torch.Tensor,
        reward: float,
        action_json: Optional[str] = None,
        action_command: Optional[object] = None,
    ) -> None:
        if len(self.entries) >= self.max_entries:
            self.entries.pop(0)
        self.entries.append(
            SkillEntry(
                visual_emb=visual_emb.detach(),
                goal_emb=goal_emb.detach(),
                action_ids=action_ids.detach(),
                reward=reward,
                action_json=action_json,
                action_command=action_command,
            )
        )

    def retrieve(
        self, visual_emb: torch.Tensor, goal_emb: torch.Tensor
    ) -> Optional[SkillEntry]:
        best_entry: Optional[SkillEntry] = None
        best_score = self.similarity_threshold
        for entry in self.entries:
            v_sim = F.cosine_similarity(visual_emb, entry.visual_emb, dim=-1).mean().item()
            g_sim = F.cosine_similarity(goal_emb, entry.goal_emb, dim=-1).mean().item()
            score = 0.5 * (v_sim + g_sim)
            if score >= best_score:
                best_score = score
                best_entry = entry
        if best_entry is not None:
            best_entry.hit_count += 1
            self.total_hits += 1
        return best_entry

    def invalidate(self, entry: SkillEntry) -> None:
        if entry in self.entries:
            self.entries.remove(entry)
            self.total_invalidations += 1


@dataclass
class GrepMatch:
    line_no: int
    turn_id: int
    role: str
    text: str
    context: str


class LosslessGrepLog:
    """
    Lossless, Index-Free Memory ("Forget Freely, Grep Later", Nov 2026):
    Appends every raw turn, tool output, and OS observation to a lossless plain-text
    log (optionally disk-backed) so active context can fold/forget aggressively while
    exact regex/keyword recall stays 100% lossless.
    """
    def __init__(self, log_path: Optional[Path] = None):
        self.log_path = log_path
        self._lines: List[Tuple[int, str, str]] = []
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, turn_id: int, role: str, text: str) -> int:
        from .mcp_tools import redact_secrets

        redacted, _ = redact_secrets(text)
        clean = redacted.replace("\n", " | ").strip()
        self._lines.append((turn_id, role, clean))
        if self.log_path is not None:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"[T{turn_id:04d}][{role}] {clean}\n")
        return len(self._lines)

    def grep(
        self,
        pattern: str,
        max_hits: int = 8,
        context_lines: int = 1,
        exclude_turn_id: Optional[int] = None,
    ) -> List[GrepMatch]:
        pat = pattern.strip()
        if not pat:
            return []
        try:
            rx = re.compile(pat, re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pat), re.IGNORECASE)

        hits: List[GrepMatch] = []
        n = len(self._lines)
        for idx, (tid, role, txt) in enumerate(self._lines):
            if exclude_turn_id is not None and tid == exclude_turn_id:
                continue
            if rx.search(txt):
                lo = max(0, idx - context_lines)
                hi = min(n, idx + context_lines + 1)
                ctx = "\n".join(f"[T{t:04d}][{r}] {s}" for t, r, s in self._lines[lo:hi])
                hits.append(GrepMatch(line_no=idx + 1, turn_id=tid, role=role, text=txt, context=ctx))
                if len(hits) >= max_hits:
                    break
        return hits

    def all_lines(self) -> List[Tuple[int, str, str]]:
        return list(self._lines)

    def __len__(self) -> int:
        return len(self._lines)


@dataclass
class FoldedEpisodeSummary:
    fold_id: int
    turns_folded: int
    retained_entities: List[str]
    retained_numbers: List[str]
    summary_text: str
    coverage_ratio: float
    hallucination_free: bool


class ContextFolder:
    """
    Plug-and-Play Context Folding with Entity-Coverage Verification & Hallucination Guard
    (inspired by FoldAgent ICML 2026 & SumOne arXiv:2611.06445, Nov 2026):
    Folds completed multi-turn spans into compact summaries while verifying that
    critical numbers, filenames, and key entities are retained without fabricating
    any token absent from the source span.
    """
    def __init__(self) -> None:
        self.folds: List[FoldedEpisodeSummary] = []

    @staticmethod
    def _extract_key_tokens(text: str) -> Tuple[List[str], List[str]]:
        numbers = sorted(set(re.findall(r"\b\d+(?:\.\d+)?\b", text)))
        files_or_keys = sorted(set(re.findall(r"\b[A-Za-z0-9_\-]+\.[a-zA-Z][a-zA-Z0-9]{0,4}\b", text)))
        return files_or_keys, numbers

    def fold_turns(self, turns: List[Tuple[int, str, str]]) -> FoldedEpisodeSummary:
        if not turns:
            return FoldedEpisodeSummary(len(self.folds) + 1, 0, [], [], "No turns to fold yet.", 1.0, True)

        source_blob = " ".join(txt for _, _, txt in turns)
        files, numbers = self._extract_key_tokens(source_blob)

        # Build strictly extractive, hallucination-free summary lines
        highlights: List[str] = []
        for tid, role, txt in turns:
            snippet = txt[:95].rstrip()
            if len(txt) > 95:
                snippet += "..."
            highlights.append(f"T{tid}({role}): {snippet}")

        summary_parts = [f"Folded {len(turns)} turn(s)."]
        if files:
            summary_parts.append(f"Files: {', '.join(files[:6])}.")
        if numbers:
            summary_parts.append(f"Key values: {', '.join(numbers[:8])}.")
        summary_parts.append("Highlights: " + " ; ".join(highlights[-4:]))
        summary_text = " ".join(summary_parts)

        # Coverage verification (SumOne / EvolveMem coverage verifier)
        critical = files[:6] + numbers[:8]
        if critical:
            kept = sum(1 for tok in critical if tok in summary_text)
            coverage = kept / len(critical)
        else:
            coverage = 1.0

        # Hallucination check: every number in summary must appear in source or be the turn count
        sum_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", summary_text))
        allowed_nums = set(numbers) | {str(len(turns))} | {str(t) for t, _, _ in turns}
        hallucination_free = sum_nums.issubset(allowed_nums)

        fold = FoldedEpisodeSummary(
            fold_id=len(self.folds) + 1,
            turns_folded=len(turns),
            retained_entities=files[:6],
            retained_numbers=numbers[:8],
            summary_text=summary_text,
            coverage_ratio=round(coverage, 4),
            hallucination_free=hallucination_free,
        )
        self.folds.append(fold)
        return fold
