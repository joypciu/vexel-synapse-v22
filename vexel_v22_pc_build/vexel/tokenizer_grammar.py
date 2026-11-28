"""
Vexel Action Tokenizer & Finite-State JSON-Schema Grammar Logit Masker (v9):
- Fixes Bug #2: Introduces a dedicated `<action>` boundary delimiter token shared
  consistently across Stage-1 SFT, Stage-2 RLVR, `generate_json_action()`,
  `CounterfactualDreamer`, and `AutonomousAgentLoop`.
- Supports unified cross-platform actions (`click`, `double_click`, `swipe`,
  `type_text`, `wait`, `press_back`, `finished`, `spawn_subagent`, `noop`).
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .os_bridge.base import ActionCommand, ActionType, RiskLevel

SPECIAL_ACTION_TOKENS: List[str] = [
    "<pad>", "<bos>", "<eos>", "<unk>", "<action>",
    '{"action":"', '","target":"', '","x":', ',"y":', ',"text":"', '"}', "}",
    "click", "double_click", "swipe", "type_text", "open_app", "wait",
    "press_back", "finished", "spawn_subagent", "noop",
    "Open Settings", "Back Home", "New Note", "Save Note", "Confirm Order Pay",
    "Toggle Wi-Fi", "Search", "Submit", "Cancel", "Close",
    "code_runner", "doc_ocr", "research_analyst", "gui_grounder", "goal_complete",
    "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9",
    "hello", "notes_demo", "wifi_on", "done",
]


class VexelActionTokenizer:
    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.id_to_tok: Dict[int, str] = {}
        self.tok_to_id: Dict[str, int] = {}

        for idx, tok in enumerate(SPECIAL_ACTION_TOKENS):
            self.id_to_tok[idx] = tok
            self.tok_to_id[tok] = idx

        next_id = len(SPECIAL_ACTION_TOKENS)
        for code in range(32, 127):
            ch = chr(code)
            if ch not in self.tok_to_id and next_id < vocab_size:
                self.id_to_tok[next_id] = ch
                self.tok_to_id[ch] = next_id
                next_id += 1

        self.pad_id = self.tok_to_id["<pad>"]
        self.bos_id = self.tok_to_id["<bos>"]
        self.eos_id = self.tok_to_id["<eos>"]
        self.unk_id = self.tok_to_id["<unk>"]
        self.action_id = self.tok_to_id["<action>"]

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        i = 0
        sorted_specials = sorted(SPECIAL_ACTION_TOKENS, key=len, reverse=True)
        while i < len(text):
            matched = False
            for sp in sorted_specials:
                if text.startswith(sp, i):
                    ids.append(self.tok_to_id[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ids.append(self.tok_to_id.get(text[i], self.unk_id))
                i += 1
        return ids

    def encode_action_prompt(self, prompt_text: str, max_len: Optional[int] = None) -> List[int]:
        """Encodes a user/agent prompt terminated cleanly with `<action>`."""
        ids = self.encode(prompt_text)
        if max_len is not None and len(ids) > max_len - 1:
            ids = ids[: max(1, max_len - 1)]
        if not ids or ids[-1] != self.action_id:
            ids.append(self.action_id)
        return ids

    def encode_sft_example(
        self, prompt_text: str, action_json: str, seq_len: int = 24
    ) -> List[int]:
        """Encodes `[...prompt_ids, <action>, ...action_ids, <eos>, <pad>...]` consistently."""
        p_ids = self.encode_action_prompt(prompt_text)
        a_ids = self.encode(action_json) + [self.eos_id]
        seq = (p_ids + a_ids)[:seq_len]
        if len(seq) < seq_len:
            seq = seq + [self.pad_id] * (seq_len - len(seq))
        return seq

    def decode(self, token_ids: Sequence[int]) -> str:
        parts = []
        for tid in token_ids:
            tok = self.id_to_tok.get(int(tid), "")
            if tok in ("<pad>", "<bos>", "<eos>", "<action>"):
                continue
            parts.append(tok)
        return "".join(parts)

    def parse_action_json(
        self, text: str, fallback_xy: Optional[Tuple[float, float]] = None
    ) -> ActionCommand:
        brace_idx = text.find("{")
        if brace_idx == -1:
            return ActionCommand(action_type=ActionType.NOOP, metadata={"raw": text})
        try:
            payload, end_idx = json.JSONDecoder().raw_decode(text, brace_idx)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            return ActionCommand(
                action_type=ActionType.NOOP,
                metadata={"raw": text, "parse_error": str(exc)},
            )
        if not isinstance(payload, dict):
            return ActionCommand(
                action_type=ActionType.NOOP,
                metadata={"raw": text, "parse_error": "top_level_json_not_object"},
            )
        raw_json = text[brace_idx:end_idx]
        raw_act = str(payload.get("action", "noop")).lower()
        meta: Dict[str, object] = {"raw_json": raw_json, "raw_action": raw_act}

        if raw_act == "finished":
            return ActionCommand(
                action_type=ActionType.NOOP,
                target_label=payload.get("target"),
                risk_level=RiskLevel.READ_ONLY,
                metadata={**meta, "is_finished": True},
            )
        if raw_act == "spawn_subagent":
            return ActionCommand(
                action_type=ActionType.NOOP,
                target_label=payload.get("target"),
                risk_level=RiskLevel.READ_ONLY,
                metadata={**meta, "spawn_role": payload.get("target", "code_runner")},
            )

        try:
            act_type = ActionType(raw_act)
        except ValueError:
            act_type = ActionType.NOOP

        target = payload.get("target")
        x = float(payload["x"]) if "x" in payload and payload["x"] is not None else (
            float(fallback_xy[0]) if fallback_xy is not None else None
        )
        y = float(payload["y"]) if "y" in payload and payload["y"] is not None else (
            float(fallback_xy[1]) if fallback_xy is not None else None
        )
        txt = payload.get("text")
        risk = (
            RiskLevel.SENSITIVE_FINANCIAL
            if target and any(k in str(target).lower() for k in ("pay", "order", "transfer"))
            else RiskLevel.UI_MUTATE
        )
        return ActionCommand(
            action_type=act_type,
            x=x,
            y=y,
            text=txt,
            target_label=target,
            risk_level=risk,
            metadata=meta,
        )


class JSONActionGrammarMasker:
    """
    Finite-State Machine (FSM) logit masker enforcing:
      State 0: '{"action":"'
      State 1: allowed action verbs
      State 2: '","target":"'
      State 3: allowed UI targets / sub-agent roles  <-- Exact step where target_entropy is measured!
      State 4: '"}'
      State 5: '<eos>'
    """
    def __init__(
        self,
        tokenizer: VexelActionTokenizer,
        allowed_targets: Optional[Sequence[str]] = None,
        allowed_actions: Optional[Sequence[str]] = None,
    ):
        self.tok = tokenizer
        self.step = 0
        default_targets = ["Open Settings", "Back Home", "New Note", "Save Note", "Confirm Order Pay"]
        targets = list(allowed_targets) if allowed_targets else default_targets
        target_ids = [self.tok.tok_to_id[t] for t in targets if t in self.tok.tok_to_id]
        if not target_ids:
            target_ids = [self.tok.tok_to_id["Open Settings"]]

        actions = list(allowed_actions) if allowed_actions else ["click", "double_click", "type_text", "noop"]
        action_ids = [self.tok.tok_to_id[a] for a in actions if a in self.tok.tok_to_id]
        if not action_ids:
            action_ids = [self.tok.tok_to_id["click"]]

        self.state_allowed_ids: Dict[int, List[int]] = {
            0: [self.tok.tok_to_id['{"action":"']],
            1: action_ids,
            2: [self.tok.tok_to_id['","target":"']],
            3: target_ids,
            4: [self.tok.tok_to_id['"}']],
            5: [self.tok.eos_id],
        }

    def reset(self) -> None:
        self.step = 0

    def allowed_ids_for_step(self, step: int) -> List[int]:
        return self.state_allowed_ids.get(step, [self.tok.eos_id])

    def mask_logits(self, logits: torch.Tensor, step_override: Optional[int] = None) -> torch.Tensor:
        s = self.step if step_override is None else step_override
        allowed = self.allowed_ids_for_step(s)
        masked = torch.full_like(logits, float("-inf"))
        masked[..., allowed] = logits[..., allowed]
        return masked

    def advance(self, n: int = 1) -> None:
        self.step += n
