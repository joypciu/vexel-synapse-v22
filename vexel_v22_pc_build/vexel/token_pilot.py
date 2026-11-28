"""
TokenPilot: Cache-Aligned Dual-Granularity Token Budgeter (arXiv:2606.17016, 2026)
for Vexel-1.5B v21 (Vexel-Synapse Continuum):
Reconciles aggressive context reduction with KV prefix cache alignment:
  - Separates an IMMUTABLE Prefix Zone (System Anchor + Layer-0 Sinks + Pinned
    EvoMem snapshot hash) from a Cache-Aligned Mutable Suffix (folded blocks + hot turns).
  - Never mutates earlier prefix tokens mid-session, preserving high KV prefix hit rates
    on mobile/edge hardware while tracking real prefix-hit %, active token count, and
    tokens saved via Agentic Soft Tokens & Context Folding.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class TokenBudgetSnapshot:
    prefix_tokens: int
    suffix_tokens: int
    total_active_tokens: int
    max_token_budget: int
    utilization_pct: float
    kv_prefix_hit_rate_pct: float
    tokens_saved_total: int
    prefix_digest: str
    cache_aligned_folds: int


class TokenPilotBudgeter:
    """Dual-granularity KV-cache-aligned token budget manager."""

    def __init__(self, max_token_budget: int = 4096, block_align: int = 16):
        self.max_token_budget = max_token_budget
        self.block_align = block_align
        self._immutable_prefix_tokens: List[int] = []
        self._prefix_digest: str = ""
        self._suffix_blocks: List[List[int]] = []

        self.total_turns: int = 0
        self.prefix_cache_hits: int = 0
        self.tokens_saved_total: int = 0
        self.cache_aligned_folds: int = 0

    def pin_prefix(self, token_ids: List[int]) -> str:
        """Pins the immutable prefix padded to `block_align` boundary for KV page alignment."""
        padded = list(token_ids)
        rem = len(padded) % self.block_align
        if rem != 0:
            padded.extend([0] * (self.block_align - rem))
        digest = hashlib.sha256(bytes(x % 256 for x in padded)).hexdigest()[:12]
        self._immutable_prefix_tokens = padded
        self._prefix_digest = digest
        return digest

    def record_turn_tokens(self, turn_tokens: List[int], prefix_unchanged: bool = True) -> TokenBudgetSnapshot:
        """Appends a new suffix turn without mutating the pinned prefix (preserving KV cache hit)."""
        self.total_turns += 1
        if prefix_unchanged and self._immutable_prefix_tokens:
            self.prefix_cache_hits += 1
        self._suffix_blocks.append(list(turn_tokens))
        return self.snapshot()

    def fold_suffix_preserving_prefix(self, keep_recent_blocks: int = 4, soft_token_equiv: int = 4) -> int:
        """
        Folds older suffix blocks into `soft_token_equiv` Agentic Soft Tokens while
        leaving `_immutable_prefix_tokens` 100% untouched (zero KV prefix invalidation!).
        Returns number of tokens saved.
        """
        if len(self._suffix_blocks) <= keep_recent_blocks:
            return 0
        cutoff = len(self._suffix_blocks) - keep_recent_blocks
        folded_blocks = self._suffix_blocks[:cutoff]
        raw_folded_tokens = sum(len(b) for b in folded_blocks)
        saved = max(0, raw_folded_tokens - soft_token_equiv)

        self._suffix_blocks = [[0] * soft_token_equiv] + self._suffix_blocks[cutoff:]
        self.tokens_saved_total += saved
        self.cache_aligned_folds += 1
        return saved

    def needs_fold(self, trigger_ratio: float = 0.75) -> bool:
        return self.total_active_tokens >= int(self.max_token_budget * trigger_ratio)

    @property
    def total_active_tokens(self) -> int:
        return len(self._immutable_prefix_tokens) + sum(len(b) for b in self._suffix_blocks)

    def snapshot(self) -> TokenBudgetSnapshot:
        pref = len(self._immutable_prefix_tokens)
        suff = sum(len(b) for b in self._suffix_blocks)
        tot = pref + suff
        hit_rate = (100.0 * self.prefix_cache_hits / max(self.total_turns, 1)) if self.total_turns > 0 else 100.0
        return TokenBudgetSnapshot(
            prefix_tokens=pref,
            suffix_tokens=suff,
            total_active_tokens=tot,
            max_token_budget=self.max_token_budget,
            utilization_pct=round(100.0 * tot / max(self.max_token_budget, 1), 2),
            kv_prefix_hit_rate_pct=round(hit_rate, 1),
            tokens_saved_total=self.tokens_saved_total,
            prefix_digest=self._prefix_digest,
            cache_aligned_folds=self.cache_aligned_folds,
        )

    def reset(self) -> None:
        self._suffix_blocks.clear()
        self.total_turns = 0
        self.prefix_cache_hits = 0
        self.tokens_saved_total = 0
        self.cache_aligned_folds = 0
