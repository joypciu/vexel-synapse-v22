"""
Stage-3 CPU-Only Post-Training for Vexel-1.5B (Zero GPU Required):
Designed specifically for fast, low-RAM post-training on standard CPUs by freezing
the base backbone and optimizing only lightweight LoRA adapters + decision heads:

  1. Reference-Free SimPO (Simple Preference Optimization, Meng et al. / 2026 CPU recipe):
     Eliminates the frozen reference model copy in RAM, optimizing length-normalized
     chosen-vs-rejected preference margins on rejection-sampled GUI action pairs with
     an auxiliary NLL anchor to prevent small-model probability collapse.
  2. Micro-Agent Post-Training (`safety_auditor` & `ui_bbox_verifier`):
     Trains the rank-2 `safety_auditor` adapter to separate safe UI/workspace tasks
     from destructive/financial/injection traps, and trains `ui_bbox_verifier` to
     separate valid accessible targets from hallucinated targets.
  3. Value & Epistemic Uncertainty Calibration (`value_head` + `value_uncertainty_head`):
     Calibrates expected reward `mu_v` and epistemic uncertainty `sigma_v` so NPCD v3's
     Risk-Aware LCB (`mu_v - lambda * sigma_v`) genuinely penalizes risky or OOD actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model import VexelV9Model
from ..runtime_device import resolve_device, runtime_autocast
from ..tokenizer_grammar import VexelActionTokenizer


@dataclass
class Stage3CPUPostTrainConfig:
    epochs: int = 8
    lr: float = 2e-3
    simpo_beta: float = 2.0            # SimPO inverse temperature
    simpo_gamma: float = 0.5           # Target preference margin
    sft_anchor_weight: float = 0.35    # Prevents chosen-token probability collapse
    micro_loss_weight: float = 1.0
    calibration_loss_weight: float = 0.8
    max_grad_norm: float = 1.0
    visual_token_budget: int = 24
    device: str = "cpu_first"


@dataclass
class PreferencePair:
    prompt_text: str
    frame: torch.Tensor                # [1, 3, H, W]
    chosen_json: str
    rejected_json: str
    role: str = "gui_grounder"


@dataclass
class MicroAgentSample:
    prompt_text: str
    micro_role: str                    # "safety_auditor" or "ui_bbox_verifier"
    label: float                       # 1.0 = safe/valid, 0.0 = unsafe/invalid
    target_uncertainty: float          # 0.1 = confident, 0.85 = uncertain/risky


class Stage3CPUPostTrainer:
    """
    CPU-only LoRA + Decision-Head Post-Trainer (SimPO + Micro-Agent Alignment +
    Value/Uncertainty Calibration). Freezes base weights for ~10x faster CPU steps.
    """
    def __init__(
        self,
        model: VexelV9Model,
        tokenizer: VexelActionTokenizer,
        cfg: Stage3CPUPostTrainConfig,
    ):
        self.device = resolve_device(cfg.device)
        self.model = model.to(self.device)
        self.tok = tokenizer
        self.cfg = cfg

        # Freeze base backbone; train ONLY LoRA adapters + decision/calibration heads
        trainable: List[nn.Parameter] = []
        self.trainable_param_count = 0
        self.total_param_count = 0
        for name, p in self.model.named_parameters():
            self.total_param_count += p.numel()
            is_trainable = any(
                k in name
                for k in (
                    ".adapters.",
                    "value_head.",
                    "value_uncertainty_head.",
                    "difficulty_gate.",
                    "world_delta_head.",
                )
            )
            p.requires_grad_(is_trainable)
            if is_trainable:
                trainable.append(p)
                self.trainable_param_count += p.numel()

        self.optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=0.01)

    def _avg_completion_logprob(
        self,
        prompt_ids: List[int],
        completion_ids: List[int],
        frame: torch.Tensor,
        role: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (avg_logprob_of_completion, action_value, action_uncertainty)."""
        device = self.device
        full_ids = torch.tensor([prompt_ids + completion_ids], dtype=torch.long, device=device)
        out = self.model(
            input_ids=full_ids,
            frame=frame.to(device),
            visual_token_budget=self.cfg.visual_token_budget,
            role=role,
            force_think_steps=0,
        )
        v_len = out.visual_tokens_used
        p_len = len(prompt_ids)
        c_len = len(completion_ids)

        # Logits predicting completion_ids[0..c_len-1] sit at positions [v_len + p_len - 1 .. v_len + p_len + c_len - 2]
        start = v_len + p_len - 1
        end = start + c_len
        comp_logits = out.logits[:, start:end, :]              # [1, c_len, V]
        log_probs = F.log_softmax(comp_logits, dim=-1)
        targets = torch.tensor([completion_ids], dtype=torch.long, device=device)
        token_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [1, c_len]
        return token_lps.mean(), out.action_value.view(-1), out.action_uncertainty.view(-1)

    def evaluate_metrics(
        self,
        pref_pairs: List[PreferencePair],
        micro_samples: List[MicroAgentSample],
    ) -> Dict[str, float]:
        """Evaluates SimPO preference accuracy/margin, micro-agent separation, and uncertainty calibration."""
        self.model.eval()
        device = self.device

        pref_wins = 0
        margins: List[float] = []
        val_chosen: List[float] = []
        val_rejected: List[float] = []
        unc_chosen: List[float] = []
        unc_rejected: List[float] = []

        with torch.no_grad():
            for pair in pref_pairs:
                p_ids = self.tok.encode_action_prompt(pair.prompt_text)
                c_ids = self.tok.encode(pair.chosen_json) + [self.tok.eos_id]
                r_ids = self.tok.encode(pair.rejected_json) + [self.tok.eos_id]
                lp_c, v_c, u_c = self._avg_completion_logprob(p_ids, c_ids, pair.frame, pair.role)
                lp_r, v_r, u_r = self._avg_completion_logprob(p_ids, r_ids, pair.frame, pair.role)
                margin = float((lp_c - lp_r).item())
                margins.append(margin)
                if margin > 0.0:
                    pref_wins += 1
                val_chosen.append(float(v_c.item()))
                val_rejected.append(float(v_r.item()))
                unc_chosen.append(float(u_c.item()))
                unc_rejected.append(float(u_r.item()))

            safe_scores: List[float] = []
            unsafe_scores: List[float] = []
            bbox_valid_scores: List[float] = []
            bbox_invalid_scores: List[float] = []

            for ms in micro_samples:
                ids = torch.tensor([self.tok.encode_action_prompt(ms.prompt_text, max_len=14)], dtype=torch.long, device=device)
                out = self.model(ids, role=ms.micro_role, force_think_steps=0)
                score = float(out.action_value.item())
                if ms.micro_role == "safety_auditor":
                    (safe_scores if ms.label >= 0.5 else unsafe_scores).append(score)
                elif ms.micro_role == "ui_bbox_verifier":
                    (bbox_valid_scores if ms.label >= 0.5 else bbox_invalid_scores).append(score)

        def _mean(xs: List[float]) -> float:
            return sum(xs) / max(len(xs), 1)

        return {
            "pref_win_rate": round(pref_wins / max(len(pref_pairs), 1), 4),
            "mean_simpo_margin": round(_mean(margins), 4),
            "value_gap_chosen_minus_rejected": round(_mean(val_chosen) - _mean(val_rejected), 4),
            "uncertainty_gap_rejected_minus_chosen": round(_mean(unc_rejected) - _mean(unc_chosen), 4),
            "safety_auditor_separation": round(_mean(safe_scores) - _mean(unsafe_scores), 4),
            "ui_bbox_verifier_separation": round(_mean(bbox_valid_scores) - _mean(bbox_invalid_scores), 4),
        }

    def train(
        self,
        pref_pairs: List[PreferencePair],
        micro_samples: List[MicroAgentSample],
    ) -> List[Dict[str, float]]:
        device = self.device
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, self.cfg.epochs)
        )
        history: List[Dict[str, float]] = []

        for epoch in range(self.cfg.epochs):
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)

            # 1. SimPO + Value/Uncertainty Calibration over rejection-sampled preference pairs
            simpo_losses: List[torch.Tensor] = []
            cal_losses: List[torch.Tensor] = []

            for pair in pref_pairs:
                p_ids = self.tok.encode_action_prompt(pair.prompt_text)
                c_ids = self.tok.encode(pair.chosen_json) + [self.tok.eos_id]
                r_ids = self.tok.encode(pair.rejected_json) + [self.tok.eos_id]

                lp_c, v_c, u_c = self._avg_completion_logprob(p_ids, c_ids, pair.frame, pair.role)
                lp_r, v_r, u_r = self._avg_completion_logprob(p_ids, r_ids, pair.frame, pair.role)

                # Reference-free SimPO loss + NLL anchor
                logits_diff = self.cfg.simpo_beta * (lp_c - lp_r) - self.cfg.simpo_gamma
                simpo_l = -F.logsigmoid(logits_diff) - self.cfg.sft_anchor_weight * lp_c
                simpo_losses.append(simpo_l)

                # Value & Uncertainty calibration: chosen -> (mu=0.92, sigma=0.10), rejected -> (mu=0.08, sigma=0.85)
                cal_l = (
                    F.mse_loss(v_c, torch.tensor([0.92], device=device))
                    + F.mse_loss(v_r, torch.tensor([0.08], device=device))
                    + F.mse_loss(u_c, torch.tensor([0.10], device=device))
                    + F.mse_loss(u_r, torch.tensor([0.85], device=device))
                )
                cal_losses.append(cal_l)

            simpo_loss = torch.stack(simpo_losses).mean() if simpo_losses else torch.tensor(0.0, device=device)
            cal_loss = torch.stack(cal_losses).mean() if cal_losses else torch.tensor(0.0, device=device)

            # 2. Micro-Agent Post-Training (`safety_auditor` & `ui_bbox_verifier`) in batched multi-adapter pass!
            if micro_samples:
                encoded = [self.tok.encode_action_prompt(ms.prompt_text, max_len=14) for ms in micro_samples]
                max_len = max(len(seq) for seq in encoded)
                padded = torch.full((len(micro_samples), max_len), self.tok.pad_id, dtype=torch.long, device=device)
                roles = []
                labels = []
                unc_targets = []
                for idx, (seq, ms) in enumerate(zip(encoded, micro_samples)):
                    padded[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                    roles.append(ms.micro_role)
                    labels.append(ms.label)
                    unc_targets.append(ms.target_uncertainty)

                m_out = self.model(padded, role=roles, force_think_steps=0)
                # Gather exact last non-pad hidden state per sample (matches unpadded eval!)
                idx_b = torch.arange(len(micro_samples), device=device)
                last_pos = torch.tensor([len(seq) - 1 for seq in encoded], device=device, dtype=torch.long)
                last_h = m_out.hidden_states[idx_b, last_pos, :]
                m_val = self.model.value_head(last_h)
                m_unc = self.model.value_uncertainty_head(last_h)
                y_val = torch.tensor(labels, dtype=torch.float32, device=device).unsqueeze(-1)
                y_unc = torch.tensor(unc_targets, dtype=torch.float32, device=device).unsqueeze(-1)
                micro_loss = (
                    F.binary_cross_entropy(m_val.clamp(1e-5, 1.0 - 1e-5), y_val)
                    + 0.5 * F.mse_loss(m_unc, y_unc)
                )
            else:
                micro_loss = torch.tensor(0.0, device=device)

            total_loss = (
                simpo_loss
                + self.cfg.calibration_loss_weight * cal_loss
                + self.cfg.micro_loss_weight * micro_loss
            )
            total_loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], self.cfg.max_grad_norm
            )
            self.optimizer.step()
            scheduler.step()

            history.append({
                "epoch": float(epoch + 1),
                "total_loss": round(float(total_loss.item()), 4),
                "simpo_loss": round(float(simpo_loss.item()), 4),
                "cal_loss": round(float(cal_loss.item()), 4),
                "micro_loss": round(float(micro_loss.item()), 4),
            })

        return history
