"""
Neuro-Plastic Counterfactual Dreaming v3 (NPCD v3) — Vexel-1.5B v9 (Vexel-Synapse):
1. Risk-Aware Confidence-Gated Multi-Step Counterfactual Tree Search (`CounterfactualDreamer`):
   - Confidence Gate: bypasses tree search in System-1 speed when policy entropy
     is below `dream_confidence_threshold`.
   - Risk-Aware LCB/UCB Scoring: evaluates each branch using both expected value
     `mu_v` and epistemic uncertainty `sigma_v` (`mu_v - lambda * sigma_v` in safe
     exploitation mode, or `mu_v + beta * sigma_v` in exploration mode).
   - Counterfactual Regret Pruning: prunes dominated branches early before
     expanding deeper rollout steps, saving on-device compute.
2. Replay-Buffered WorldAgen Joint aTTT (`DreamReplayBuffer` + `NoveltyGatedTTT`):
   - Stores novel transitions `(prompt_ids, prev_frame, actual_delta, reward)` in
     a compact 16-slot ring buffer.
   - Runs mini-batch **joint World-Model Delta + Action-Value aTTT** on the rank-2
     `ephemeral_ttt` adapter (preventing single-sample overfitting), gated by
     trajectory novelty to block stuck-loop reinforcement.
   - Privileged Retrospective Sleep Consolidation merges verified high-reward
     adaptations into persistent specialist LoRAs via damped EMA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from .kv_radix import HybridAgentCache
from .model import VexelV9Model
from .os_bridge.base import ActionCommand
from .primitives import QuantizedMicroLoRALinear
from .tokenizer_grammar import VexelActionTokenizer


@dataclass
class DreamBranch:
    action_json: str
    action_command: ActionCommand
    action_tokens: List[int]
    expected_value: float
    epistemic_uncertainty: float
    risk_adjusted_score: float
    predicted_next_visual: torch.Tensor
    predicted_visual_delta: torch.Tensor
    rollout_depth: int
    pruned_early: bool = False
    bypassed_via_confidence_gate: bool = False


@dataclass
class ReplayTransition:
    prompt_ids: torch.Tensor
    prev_frame: torch.Tensor
    actual_delta: torch.Tensor
    reward: float


class DreamReplayBuffer:
    """Compact ring buffer of recent novel transitions for WorldAgen-style mini-batch aTTT."""
    def __init__(self, capacity: int = 16):
        self.capacity = capacity
        self._buf: List[ReplayTransition] = []

    def add(self, item: ReplayTransition) -> None:
        if len(self._buf) >= self.capacity:
            self._buf.pop(0)
        self._buf.append(item)

    def sample(self, batch_size: int) -> List[ReplayTransition]:
        if len(self._buf) <= batch_size:
            return list(self._buf)
        # Always include the latest transition + most recent window
        return self._buf[-batch_size:]

    def clear(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)


@dataclass
class TTTUpdateReport:
    performed: bool
    novelty_score: float
    replay_batch_used: int
    pre_error: float
    post_error: float
    reason: str


@dataclass
class ConsolidationReport:
    consolidated: bool
    target_role: str
    episode_reward: float
    layers_updated: int
    delta_norm: float
    reason: str


class CounterfactualDreamer:
    """Risk-Aware Confidence-Gated Multi-Step Latent Counterfactual Tree Search."""
    def __init__(self, model: VexelV9Model, tokenizer: VexelActionTokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @torch.no_grad()
    def _latent_rollout_value_and_unc(
        self,
        z_start: torch.Tensor,
        action_tok_ids: List[int],
        depth: int,
        discount: float,
    ) -> Tuple[float, float]:
        z_cur = z_start
        action_emb = self.model.tok_emb(
            torch.tensor([action_tok_ids], device=z_start.device, dtype=torch.long)
        ).mean(dim=1)

        total_val = 0.0
        total_unc = 0.0
        gamma = discount
        for _ in range(max(1, depth - 1)):
            z_cur, _ = self.model.imagine_next_latent(z_cur, action_emb)
            total_val += gamma * float(self.model.value_head(z_cur).mean().item())
            total_unc += gamma * float(self.model.value_uncertainty_head(z_cur).mean().item())
            gamma *= discount
        return total_val, total_unc

    @torch.no_grad()
    def dream_and_select(
        self,
        prompt_ids: torch.Tensor,
        parent_cache: HybridAgentCache,
        current_visual_emb: torch.Tensor,
        allowed_targets: List[str],
        allowed_actions: Optional[List[str]] = None,
        role: str = "gui_grounder",
        branch_factor: Optional[int] = None,
        dream_depth: Optional[int] = None,
        risk_aversion: Optional[float] = None,
        force_dream: bool = False,
        use_ttt: bool = False,
    ) -> Tuple[DreamBranch, List[DreamBranch]]:
        depth = dream_depth or self.model.cfg.dream_depth
        discount = self.model.cfg.dream_discount
        lam = risk_aversion if risk_aversion is not None else self.model.cfg.dream_risk_aversion
        prune_margin = self.model.cfg.dream_regret_prune_margin

        # 1. Confidence Gate probe on a zero-copy fork (using calibrated Step-3 target entropy!)
        probe_fork = parent_cache.fork()
        act_str, tok_ids, pred_vis, pred_delta, val_1, unc_1, entropy, g_xy = self.model.generate_json_action(
            prompt_ids=prompt_ids,
            tokenizer=self.tokenizer,
            cache=probe_fork,
            role=role,
            allowed_targets=allowed_targets,
            allowed_actions=allowed_actions,
            use_ttt=use_ttt,
        )

        if not force_dream and entropy < self.model.cfg.dream_confidence_threshold:
            fast_branch = DreamBranch(
                action_json=act_str,
                action_command=self.tokenizer.parse_action_json(act_str, fallback_xy=g_xy),
                action_tokens=tok_ids,
                expected_value=val_1,
                epistemic_uncertainty=unc_1,
                risk_adjusted_score=val_1 - lam * unc_1,
                predicted_next_visual=pred_vis,
                predicted_visual_delta=pred_delta,
                rollout_depth=1,
                bypassed_via_confidence_gate=True,
            )
            return fast_branch, [fast_branch]

        # 2. Uncertain state -> Risk-Aware Multi-Step Tree Search with Regret Pruning
        b_factor = min(branch_factor or self.model.cfg.dream_branch_factor, max(1, len(allowed_targets)))
        candidate_targets = allowed_targets[:b_factor] if allowed_targets else ["Open Settings"]

        # Stage A: Score depth-1 roots
        stage1_items = []
        best_v1 = -1e9
        for target in candidate_targets:
            fork = parent_cache.fork()
            a_str, t_ids, p_vis, p_delta, v1, u1, _, b_xy = self.model.generate_json_action(
                prompt_ids=prompt_ids,
                tokenizer=self.tokenizer,
                cache=fork,
                role=role,
                allowed_targets=[target],
                allowed_actions=allowed_actions,
                use_ttt=use_ttt,
            )
            best_v1 = max(best_v1, v1)
            stage1_items.append((a_str, t_ids, p_vis, p_delta, v1, u1, b_xy))

        # Stage B: Expand unpruned branches to depth D
        branches: List[DreamBranch] = []
        for a_str, t_ids, p_vis, p_delta, v1, u1, b_xy in stage1_items:
            if (best_v1 - v1) > prune_margin and len(stage1_items) > 1:
                branches.append(
                    DreamBranch(
                        action_json=a_str,
                        action_command=self.tokenizer.parse_action_json(a_str, fallback_xy=b_xy),
                        action_tokens=t_ids,
                        expected_value=v1,
                        epistemic_uncertainty=u1,
                        risk_adjusted_score=v1 - lam * u1,
                        predicted_next_visual=p_vis,
                        predicted_visual_delta=p_delta,
                        rollout_depth=1,
                        pruned_early=True,
                    )
                )
                continue

            z_1 = self.model.latent_norm(current_visual_emb + p_delta)
            fut_val, fut_unc = self._latent_rollout_value_and_unc(z_1, t_ids, depth=depth, discount=discount)
            tot_val = v1 + fut_val
            tot_unc = u1 + fut_unc
            branches.append(
                DreamBranch(
                    action_json=a_str,
                    action_command=self.tokenizer.parse_action_json(a_str, fallback_xy=b_xy),
                    action_tokens=t_ids,
                    expected_value=tot_val,
                    epistemic_uncertainty=tot_unc,
                    risk_adjusted_score=tot_val - lam * tot_unc,
                    predicted_next_visual=p_vis,
                    predicted_visual_delta=p_delta,
                    rollout_depth=depth,
                    pruned_early=False,
                )
            )

        branches.sort(key=lambda br: br.risk_adjusted_score, reverse=True)
        return branches[0], branches


class NoveltyGatedTTT:
    """
    Replay-Buffered Novelty-Gated WorldAgen Joint aTTT + Sleep Consolidation.
    Jointly adapts `ephemeral_ttt` on Action-Induced Visual Delta + Observed Reward
    over a mini-batch from `DreamReplayBuffer` so single-step noise cannot overfit.
    """
    def __init__(
        self,
        model: VexelV9Model,
        novelty_threshold: Optional[float] = None,
        lr: Optional[float] = None,
        max_history: int = 8,
    ):
        self.model = model
        self.novelty_threshold = (
            novelty_threshold if novelty_threshold is not None else model.cfg.ttt_novelty_threshold
        )
        self.lr = lr if lr is not None else model.cfg.ttt_lr
        self.max_history = max_history
        self._recent_obs: List[torch.Tensor] = []
        self.replay_buffer = DreamReplayBuffer(capacity=model.cfg.ttt_replay_capacity)

    def reset_episode(self) -> None:
        self._recent_obs.clear()
        self.replay_buffer.clear()
        self.model.reset_ephemeral_ttt()

    def compute_novelty(self, obs_tokens: torch.Tensor) -> float:
        """Patch-level spatial cosine distance (sensitive to UI layout/button changes)."""
        # obs_tokens: [1, N_patches, D] or [1, D]
        patches = obs_tokens.detach().reshape(-1, obs_tokens.shape[-1])
        if not self._recent_obs:
            return 1.0
        min_dist = min(
            float((1.0 - F.cosine_similarity(patches, prev, dim=-1)).mean().item())
            for prev in self._recent_obs
        )
        return max(0.0, min_dist)

    def adapt_on_observation(
        self,
        prompt_ids: torch.Tensor,
        prev_frame: torch.Tensor,
        actual_next_frame: torch.Tensor,
        observed_reward: float = 1.0,
        role: str = "gui_grounder",
        steps: int = 2,
        replay_batch_size: int = 3,
    ) -> TTTUpdateReport:
        with torch.no_grad():
            prev_vis_toks, _ = self.model.vision.encode_coarse(prev_frame)
            prev_vis_emb = prev_vis_toks.mean(dim=1).detach()
            actual_vis_toks, _ = self.model.vision.encode_coarse(actual_next_frame)
            actual_vis_emb = actual_vis_toks.mean(dim=1).detach()
            actual_delta = (actual_vis_emb - prev_vis_emb).detach()
            novelty = self.compute_novelty(actual_vis_toks)

        if novelty < self.novelty_threshold:
            return TTTUpdateReport(
                performed=False,
                novelty_score=round(novelty, 4),
                replay_batch_used=0,
                pre_error=0.0,
                post_error=0.0,
                reason="skipped_low_novelty_stuck_guard",
            )

        self._recent_obs.append(actual_vis_toks.detach().reshape(-1, actual_vis_toks.shape[-1]))
        if len(self._recent_obs) > self.max_history:
            self._recent_obs.pop(0)

        self.replay_buffer.add(
            ReplayTransition(
                prompt_ids=prompt_ids.detach(),
                prev_frame=prev_frame.detach(),
                actual_delta=actual_delta.detach(),
                reward=float(max(0.0, min(1.0, observed_reward))),
            )
        )
        batch = self.replay_buffer.sample(replay_batch_size)

        ttt_params = self.model.ephemeral_ttt_parameters()
        orig_flags = {p: p.requires_grad for p in self.model.parameters()}
        for p in self.model.parameters():
            p.requires_grad_(False)
        for p in ttt_params:
            p.requires_grad_(True)

        optimizer = torch.optim.SGD(ttt_params, lr=self.lr)
        was_training = self.model.training
        self.model.train()

        pre_err = 0.0
        post_err = 0.0
        try:
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                step_losses = []
                for tr in batch:
                    out = self.model(
                        input_ids=tr.prompt_ids,
                        frame=tr.prev_frame,
                        visual_token_budget=16,
                        role=role,
                        force_think_steps=0,
                        use_ttt=True,
                    )
                    delta_loss = 1.0 - F.cosine_similarity(
                        out.predicted_visual_delta, tr.actual_delta, dim=-1
                    ).mean()
                    val_loss = F.mse_loss(
                        out.action_value.view(-1),
                        torch.tensor([tr.reward], device=out.action_value.device),
                    )
                    step_losses.append(delta_loss + 0.25 * val_loss)

                loss = torch.stack(step_losses).mean()
                if step == 0:
                    pre_err = float(loss.item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ttt_params, 1.0)
                optimizer.step()

            with torch.no_grad():
                eval_losses = []
                for tr in batch:
                    out_after = self.model(
                        input_ids=tr.prompt_ids,
                        frame=tr.prev_frame,
                        visual_token_budget=16,
                        role=role,
                        force_think_steps=0,
                        use_ttt=True,
                    )
                    dl = 1.0 - F.cosine_similarity(
                        out_after.predicted_visual_delta, tr.actual_delta, dim=-1
                    ).mean()
                    vl = F.mse_loss(
                        out_after.action_value.view(-1),
                        torch.tensor([tr.reward], device=out_after.action_value.device),
                    )
                    eval_losses.append(dl + 0.25 * vl)
                post_err = float(torch.stack(eval_losses).mean().item())
        finally:
            for p, flag in orig_flags.items():
                p.requires_grad_(flag)
            self.model.train(was_training)

        return TTTUpdateReport(
            performed=True,
            novelty_score=round(novelty, 4),
            replay_batch_used=len(batch),
            pre_error=round(pre_err, 4),
            post_error=round(post_err, 4),
            reason="adapted_ephemeral_ttt_worldagen_replay",
        )

    @torch.no_grad()
    def consolidate_to_specialist(
        self,
        target_role: str,
        episode_reward: float,
        min_reward: Optional[float] = None,
        ema_rate: Optional[float] = None,
    ) -> ConsolidationReport:
        thresh = min_reward if min_reward is not None else self.model.cfg.ttt_min_consolidation_reward
        alpha = ema_rate if ema_rate is not None else self.model.cfg.ttt_consolidation_ema
        ttt_role = self.model.cfg.ttt_role

        if episode_reward < thresh:
            self.reset_episode()
            return ConsolidationReport(
                consolidated=False,
                target_role=target_role,
                episode_reward=round(episode_reward, 4),
                layers_updated=0,
                delta_norm=0.0,
                reason="discarded_below_reward_threshold",
            )

        updated_layers = 0
        total_delta_norm = 0.0
        for module in self.model.modules():
            if isinstance(module, QuantizedMicroLoRALinear):
                if ttt_role in module.adapters and target_role in module.adapters:
                    ttt_down, ttt_up = module.adapters[ttt_role][0], module.adapters[ttt_role][1]
                    tgt_down, tgt_up = module.adapters[target_role][0], module.adapters[target_role][1]

                    r_copy = min(ttt_down.weight.shape[0], tgt_down.weight.shape[0])
                    scale_ratio = module.scales[ttt_role] / max(module.scales[target_role], 1e-6)
                    delta_down = alpha * (ttt_down.weight[:r_copy] - tgt_down.weight[:r_copy])
                    delta_up = alpha * scale_ratio * ttt_up.weight[:, :r_copy]

                    tgt_down.weight[:r_copy].add_(delta_down)
                    tgt_up.weight[:, :r_copy].add_(delta_up)
                    total_delta_norm += float(delta_up.norm().item())
                    updated_layers += 1

        self.reset_episode()
        return ConsolidationReport(
            consolidated=True,
            target_role=target_role,
            episode_reward=round(episode_reward, 4),
            layers_updated=updated_layers,
            delta_norm=round(total_delta_norm, 6),
            reason="consolidated_into_specialist_lora",
        )
