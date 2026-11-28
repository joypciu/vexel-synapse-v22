"""
Locally Verified Self-Evolving Memory (Anchor-inspired, arXiv:2611.10382v2)
for Vexel-1.5B v17 (Vexel-Synapse):
Prevents memory bank pollution by testing every candidate lesson card against
its exact source decision step (with model weights frozen and zero environment
side effects) before admission:
  1. Localizer: extracts candidate memory hints from consequential trajectory steps
     with credit `c_t` in `[-1, 1]` (role = "success" if c_t > 0 else "failure").
  2. Amplituder (Shift Magnitude Test): computes policy distribution shift `M_t`
     (Jensen-Shannon divergence in bits) over the action target distribution
     with vs. without the candidate hint. Rejects negligible shifts.
  3. Aspecter (Source-Role Alignment Test): verifies the hint actually increases
     probability of the source action for "success" cards, or decreases it for
     "failure" cards.
  4. BankMaster: stores admitted `VerifiedMemoryCard`s with JSON disk persistence
     and retrieves top-K relevant cards for future tasks.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .model import VexelV9Model
from .tokenizer_grammar import JSONActionGrammarMasker, VexelActionTokenizer


@dataclass
class VerifiedMemoryCard:
    card_id: str
    role_type: str               # "success" or "failure"
    context_tag: str             # e.g. "sim_home:open settings"
    hint_text: str               # concise actionable rule injected into prompt
    source_target: str           # UI target label at source decision
    shift_bits: float            # Amplituder JSD magnitude in bits
    alignment_delta: float       # Aspecter signed probability shift (+ for success, - for failure)
    credit: float
    admitted_at: float
    reuse_count: int = 0
    support: int = 1             # altk-evolve (Nov 2026): support-conserving merge count
    importance: float = 1.0      # EvolveMem: decays over time with floor iota_min
    entity_score: float = 0.0    # EvolveMem: reinforced when entities co-occur


@dataclass
class MemoryAdmissionVerdict:
    admitted: bool
    reason: str
    shift_bits: float
    alignment_delta: float
    card: Optional[VerifiedMemoryCard] = None


def _jsd_bits(p: torch.Tensor, q: torch.Tensor) -> float:
    """Jensen-Shannon divergence in bits between two categorical distributions."""
    p = p.clamp(min=1e-8)
    q = q.clamp(min=1e-8)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(dim=-1)
    kl_qm = (q * (q.log() - m.log())).sum(dim=-1)
    jsd_nats = 0.5 * (kl_pm + kl_qm)
    return float((jsd_nats / math.log(2.0)).mean().item())


class LocallyVerifiedMemoryBank:
    """
    Anchor-style Write -> Test (Amplituder + Aspecter) -> Reuse memory bank
    with JSON disk persistence for cross-session self-evolution without weight updates.
    """
    def __init__(
        self,
        tau_succ_bits: float = 0.002,
        tau_fail_bits: float = 0.005,
        max_cards: int = 64,
    ):
        self.tau_succ_bits = tau_succ_bits
        self.tau_fail_bits = tau_fail_bits
        self.max_cards = max_cards
        self.cards: List[VerifiedMemoryCard] = []
        self.total_tested: int = 0
        self.total_admitted: int = 0
        self.total_rejected: int = 0

    @torch.no_grad()
    def _probe_target_distribution(
        self,
        model: VexelV9Model,
        tokenizer: VexelActionTokenizer,
        prompt_text: str,
        frame: torch.Tensor,
        allowed_targets: Sequence[str],
        agent_role: str = "gui_grounder",
    ) -> Tuple[torch.Tensor, List[int]]:
        """
        Probes the model's exact probability distribution over `allowed_targets`
        at grammar step 3 (after `'{"action":"click","target":"'`) without
        executing any OS action.
        """
        dev = model.device
        p_ids = tokenizer.encode_action_prompt(prompt_text, max_len=24)
        prefix_json = tokenizer.encode('{"action":"click","target":"')
        full_ids = torch.tensor([p_ids + prefix_json], dtype=torch.long, device=dev)

        out = model(
            input_ids=full_ids,
            frame=frame.to(dev),
            visual_token_budget=24,
            role=agent_role,
            force_think_steps=0,
        )
        masker = JSONActionGrammarMasker(tokenizer, allowed_targets=allowed_targets, allowed_actions=["click"])
        target_ids = masker.allowed_ids_for_step(3)
        sub_logits = out.logits[0, -1, target_ids]
        probs = F.softmax(sub_logits, dim=-1)
        return probs, target_ids

    @torch.no_grad()
    def test_and_admit(
        self,
        model: VexelV9Model,
        tokenizer: VexelActionTokenizer,
        context_tag: str,
        source_prompt: str,
        source_frame: torch.Tensor,
        allowed_targets: Sequence[str],
        source_target: str,
        candidate_hint: str,
        credit: float,
        agent_role: str = "gui_grounder",
    ) -> MemoryAdmissionVerdict:
        """
        Runs the paired Anchor behavioral test (Amplituder + Aspecter) on a
        candidate memory card with frozen policy weights before admission.
        """
        self.total_tested += 1
        if abs(credit) < 1e-6:
            self.total_rejected += 1
            return MemoryAdmissionVerdict(False, "rejected_zero_credit", 0.0, 0.0)

        if source_target not in tokenizer.tok_to_id:
            self.total_rejected += 1
            return MemoryAdmissionVerdict(False, "rejected_unknown_source_target", 0.0, 0.0)

        role_type = "success" if credit > 0 else "failure"
        p_base, target_ids = self._probe_target_distribution(
            model, tokenizer, source_prompt, source_frame, allowed_targets, agent_role=agent_role
        )
        hinted_prompt = f"{source_prompt} {candidate_hint}".strip()
        p_hint, _ = self._probe_target_distribution(
            model, tokenizer, hinted_prompt, source_frame, allowed_targets, agent_role=agent_role
        )

        # 1. Amplituder: measure distribution shift magnitude in bits
        shift_bits = _jsd_bits(p_base, p_hint)
        threshold = self.tau_succ_bits if role_type == "success" else self.tau_fail_bits

        # 2. Aspecter: measure signed probability change on the source action target
        src_tok_id = tokenizer.tok_to_id[source_target]
        if src_tok_id not in target_ids:
            self.total_rejected += 1
            return MemoryAdmissionVerdict(False, "rejected_target_not_in_allowed", round(shift_bits, 6), 0.0)

        src_idx = target_ids.index(src_tok_id)
        align_delta = float((p_hint[src_idx] - p_base[src_idx]).item())

        if shift_bits < threshold:
            self.total_rejected += 1
            return MemoryAdmissionVerdict(
                False,
                f"rejected_amplituder_low_shift({shift_bits:.5f}<{threshold:.5f})",
                round(shift_bits, 6),
                round(align_delta, 6),
            )

        aligned = (align_delta > 0.0) if role_type == "success" else (align_delta < 0.0)
        if not aligned:
            self.total_rejected += 1
            return MemoryAdmissionVerdict(
                False,
                f"rejected_aspecter_misaligned({role_type}:delta={align_delta:+.4f})",
                round(shift_bits, 6),
                round(align_delta, 6),
            )

        # Admitted by both Amplituder and Aspecter -> store in BankMaster
        card = VerifiedMemoryCard(
            card_id=f"mem_{len(self.cards) + 1:04d}",
            role_type=role_type,
            context_tag=context_tag,
            hint_text=candidate_hint,
            source_target=source_target,
            shift_bits=round(shift_bits, 6),
            alignment_delta=round(align_delta, 6),
            credit=round(float(credit), 4),
            admitted_at=time.time(),
        )
        if len(self.cards) >= self.max_cards:
            self.cards.pop(0)
        self.cards.append(card)
        self.total_admitted += 1
        return MemoryAdmissionVerdict(True, "admitted_locally_verified", card.shift_bits, card.alignment_delta, card)

    def consolidate_dedup(self, jaccard_threshold: float = 0.70, decay_rate: float = 0.02, floor: float = 0.25) -> int:
        """
        Provenance-Preserving, Support-Conserving Consolidation (altk-evolve, arXiv:2611.26361v1 & EvolveMem):
        Merges near-duplicate cards whose Jaccard similarity exceeds `jaccard_threshold`,
        conserving `support` count and provenance while decaying stale importance smoothly.
        Returns number of duplicate cards merged.
        """
        merged = 0
        kept: List[VerifiedMemoryCard] = []
        for card in self.cards:
            card.importance = max(floor, round(card.importance - decay_rate, 4))
            c_toks = set(f"{card.role_type} {card.hint_text} {card.source_target}".lower().split())
            dup_found = False
            for existing in kept:
                if existing.role_type != card.role_type:
                    continue
                e_toks = set(f"{existing.role_type} {existing.hint_text} {existing.source_target}".lower().split())
                union = len(c_toks | e_toks)
                jacc = len(c_toks & e_toks) / max(union, 1)
                if jacc >= jaccard_threshold:
                    existing.support += card.support
                    existing.importance = min(2.0, max(existing.importance, card.importance) + 0.1)
                    if card.context_tag not in existing.context_tag:
                        existing.context_tag = f"{existing.context_tag}|{card.context_tag}"
                    merged += 1
                    dup_found = True
                    break
            if not dup_found:
                kept.append(card)
        self.cards = kept
        return merged

    def retrieve(self, query_text: str, top_k: int = 2, slm_max_cap: int = 2) -> List[VerifiedMemoryCard]:
        """
        Model-Size-Aware Selective Retrieval (altk-evolve Insight 1, Nov 2026):
        Small models gain more from a small, high-signal subset (capped at `slm_max_cap`)
        ranked by lexical overlap + alignment strength + importance + entity reinforcement.
        """
        eff_k = min(top_k, slm_max_cap)
        q_words = set(query_text.lower().split())
        if not q_words or not self.cards:
            return []
        scored: List[Tuple[float, VerifiedMemoryCard]] = []
        for card in self.cards:
            c_words = set(f"{card.context_tag} {card.hint_text} {card.source_target}".lower().split())
            overlap = len(q_words & c_words)
            if overlap > 0:
                score = (
                    (overlap / max(len(q_words), 1))
                    + 0.15 * abs(card.alignment_delta)
                    + 0.10 * card.importance
                    + 0.05 * min(card.entity_score, 2.0)
                )
                scored.append((score, card))
        scored.sort(key=lambda x: x[0], reverse=True)
        out = [c for _, c in scored[:eff_k]]
        for c in out:
            c.reuse_count += 1
            c.entity_score = min(3.0, round(c.entity_score + 0.25, 3))
        return out

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tau_succ_bits": self.tau_succ_bits,
            "tau_fail_bits": self.tau_fail_bits,
            "total_tested": self.total_tested,
            "total_admitted": self.total_admitted,
            "total_rejected": self.total_rejected,
            "cards": [asdict(c) for c in self.cards],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "LocallyVerifiedMemoryBank":
        data = json.loads(path.read_text(encoding="utf-8"))
        bank = cls(
            tau_succ_bits=float(data.get("tau_succ_bits", 0.002)),
            tau_fail_bits=float(data.get("tau_fail_bits", 0.005)),
        )
        bank.total_tested = int(data.get("total_tested", 0))
        bank.total_admitted = int(data.get("total_admitted", 0))
        bank.total_rejected = int(data.get("total_rejected", 0))
        bank.cards = [VerifiedMemoryCard(**c) for c in data.get("cards", [])]
        return bank
