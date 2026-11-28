"""
Stage-2 RLVR: Multi-Step Trajectory Dual-Level GRPO / DAPO (LiteGUI-inspired, Oct 2026)
Upgrades v6 single-token sampling to genuine multi-step environment rollouts:
  - Rolls out G full multi-step trajectories on a live `HeadlessOSSimulatorBridge`
    using grammar-constrained target selection (no hardcoded token injection!).
  - Computes **Dual-Level Verifiable Rewards**:
      * Action-level reward: valid UI click + safety compliance
      * Trajectory-level reward: reaching the target goal state (e.g., `settings` -> `home`)
  - Optimizes specialist LoRA adapters with DAPO clip-higher PPO + Schulman k3 KL
    + Value Head MSE + Action-Induced Delta World Model alignment + Difficulty Gate.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model import VexelV9Model
from ..runtime_device import resolve_device, runtime_autocast
from ..os_bridge import ActionCommand, ActionType, HeadlessOSSimulatorBridge, SafetyPolicyGate
from ..tokenizer_grammar import VexelActionTokenizer


@dataclass
class Stage2RLVRConfig:
    steps: int = 3
    group_size: int = 4
    horizon: int = 2                   # Multi-step trajectory length per rollout
    lr: float = 1e-4
    clip_low: float = 0.20
    clip_high: float = 0.28
    kl_beta: float = 0.04
    value_loss_weight: float = 0.5
    world_delta_loss_weight: float = 0.5
    difficulty_loss_weight: float = 0.2
    max_grad_norm: float = 1.0
    train_adapters_and_heads_only: bool = True
    device: str = "cpu_first"


@dataclass
class MultiStepRLVRTask:
    prompt_text: str
    goal_states: Tuple[str, ...]       # Sequence of target simulator states, e.g., ("settings", "home")
    role: str = "gui_grounder"


@dataclass
class _StepTrace:
    prompt_ids: torch.Tensor
    frame: torch.Tensor
    next_frame: torch.Tensor
    allowed_target_ids: List[int]
    chosen_target_id: int
    old_logprob: torch.Tensor
    ref_logprob: torch.Tensor
    step_reward: float


class Stage2RLVRTrainer:
    def __init__(
        self,
        model: VexelV9Model,
        tokenizer: VexelActionTokenizer,
        cfg: Stage2RLVRConfig,
    ):
        self.device = resolve_device(cfg.device)
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.ref_model = copy.deepcopy(self.model).eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

        if cfg.train_adapters_and_heads_only:
            trainable = []
            for name, p in self.model.named_parameters():
                is_target = any(
                    k in name
                    for k in ("adapters.", "value_head.", "world_delta_head.", "difficulty_gate.")
                )
                p.requires_grad_(is_target)
                if is_target:
                    trainable.append(p)
        else:
            for p in self.model.parameters():
                p.requires_grad_(True)
            trainable = list(self.model.parameters())

        self.optimizer = torch.optim.AdamW(trainable, lr=cfg.lr)

    def _masked_target_logprob(
        self,
        model: VexelV9Model,
        prompt_ids: torch.Tensor,
        frame: torch.Tensor,
        allowed_ids: List[int],
        chosen_id: int,
        role: str,
    ) -> Tuple[torch.Tensor, object]:
        out = model(
            input_ids=prompt_ids,
            frame=frame,
            visual_token_budget=16,
            role=role,
            force_think_steps=0,
        )
        logits = out.logits[:, -1, :]  # [1, V]
        masked = torch.full_like(logits, float("-inf"))
        masked[:, allowed_ids] = logits[:, allowed_ids]
        log_probs = F.log_softmax(masked, dim=-1)
        return log_probs[0, chosen_id], out

    @torch.no_grad()
    def _rollout_episode(self, task: MultiStepRLVRTask) -> Tuple[List[_StepTrace], float]:
        device = self.device
        sim = HeadlessOSSimulatorBridge(image_size=self.model.cfg.image_size)
        gate = SafetyPolicyGate(approval_callback=lambda cmd, r: False, auto_approve_ui_mutate=True)

        prompt_toks = self.tokenizer.encode_action_prompt(task.prompt_text, max_len=10)
        prompt_ids = torch.tensor([prompt_toks], dtype=torch.long, device=device)

        traces: List[_StepTrace] = []
        traj_reward = 0.0

        for step_idx in range(self.cfg.horizon):
            snap = sim.capture_screen()
            frame = snap.frame.to(device)
            labels = [e.label for e in snap.accessibility_tree if e.clickable and e.label in self.tokenizer.tok_to_id]
            if not labels:
                break
            allowed_ids = [self.tokenizer.tok_to_id[lbl] for lbl in labels]

            out = self.model(
                input_ids=prompt_ids,
                frame=frame,
                visual_token_budget=16,
                role=task.role,
                force_think_steps=0,
            )
            logits = out.logits[:, -1, :]
            sub_probs = F.softmax(logits[:, allowed_ids], dim=-1)
            pick_idx = int(torch.multinomial(sub_probs, num_samples=1).item())
            chosen_id = allowed_ids[pick_idx]
            chosen_label = labels[pick_idx]

            old_lp, _ = self._masked_target_logprob(self.model, prompt_ids, frame, allowed_ids, chosen_id, task.role)
            ref_lp, _ = self._masked_target_logprob(self.ref_model, prompt_ids, frame, allowed_ids, chosen_id, task.role)

            outcome = gate.evaluate_and_execute(
                sim, ActionCommand(ActionType.CLICK, target_label=chosen_label), snap
            )
            next_snap = sim.capture_screen()

            # Dual-level reward: action validity + safety penalty + goal state match
            step_r = 0.0
            if outcome.blocked_by_safety:
                step_r -= 0.5
            elif outcome.success:
                step_r += 0.25
                if step_idx < len(task.goal_states) and sim.state == task.goal_states[step_idx]:
                    step_r += 0.75

            traj_reward += step_r
            traces.append(
                _StepTrace(
                    prompt_ids=prompt_ids,
                    frame=frame,
                    next_frame=next_snap.frame.to(device),
                    allowed_target_ids=allowed_ids,
                    chosen_target_id=chosen_id,
                    old_logprob=old_lp.detach(),
                    ref_logprob=ref_lp.detach(),
                    step_reward=step_r,
                )
            )
        return traces, traj_reward / max(len(traces), 1)

    def train_step(self, task: MultiStepRLVRTask) -> Dict[str, float]:
        device = self.device
        self.model.eval()
        group_traces: List[List[_StepTrace]] = []
        group_rewards: List[float] = []
        for _ in range(self.cfg.group_size):
            tr, r = self._rollout_episode(task)
            group_traces.append(tr)
            group_rewards.append(r)

        rewards_t = torch.tensor(group_rewards, dtype=torch.float32, device=device)
        adv = (rewards_t - rewards_t.mean()) / (rewards_t.std(unbiased=False) + 1e-6)
        task_diff = torch.clamp(1.0 - rewards_t.mean(), 0.0, 1.0).view(1, 1)

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        p_losses, k_losses, v_losses, w_losses, d_losses = [], [], [], [], []
        for g_idx, traces in enumerate(group_traces):
            for st in traces:
                new_lp, out = self._masked_target_logprob(
                    self.model, st.prompt_ids, st.frame, st.allowed_target_ids, st.chosen_target_id, task.role
                )
                # Dual-level advantage: combines trajectory advantage + step-level reward signal
                dual_adv = adv[g_idx] + 0.25 * st.step_reward
                ratio = torch.exp(new_lp - st.old_logprob)
                clipped = torch.clamp(ratio, 1.0 - self.cfg.clip_low, 1.0 + self.cfg.clip_high)
                p_losses.append(-torch.minimum(ratio * dual_adv, clipped * dual_adv))

                log_r = st.ref_logprob - new_lp
                k_losses.append(torch.exp(log_r) - log_r - 1.0)

                step_r_t = torch.tensor([max(0.0, min(1.0, st.step_reward))], device=device)
                v_losses.append(F.mse_loss(out.action_value.view(-1), step_r_t))

                with torch.no_grad():
                    z0, _ = self.model.vision.encode_coarse(st.frame)
                    z1, _ = self.model.vision.encode_coarse(st.next_frame)
                    actual_delta = (z1.mean(dim=1) - z0.mean(dim=1)).detach()
                w_losses.append(
                    1.0 - F.cosine_similarity(out.predicted_visual_delta, actual_delta, dim=-1).mean()
                )
                d_losses.append(F.mse_loss(out.difficulty_tensor, task_diff))

        total_loss = (
            torch.stack(p_losses).mean()
            + self.cfg.kl_beta * torch.stack(k_losses).mean()
            + self.cfg.value_loss_weight * torch.stack(v_losses).mean()
            + self.cfg.world_delta_loss_weight * torch.stack(w_losses).mean()
            + self.cfg.difficulty_loss_weight * torch.stack(d_losses).mean()
        )
        total_loss.backward()
        nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], self.cfg.max_grad_norm)
        self.optimizer.step()

        return {
            "total_loss": round(float(total_loss.item()), 4),
            "mean_trajectory_reward": round(float(rewards_t.mean().item()), 4),
            "steps_rolled_out": float(sum(len(t) for t in group_traces)),
        }

    def train(self, tasks: List[MultiStepRLVRTask]) -> List[Dict[str, float]]:
        history = []
        for step in range(self.cfg.steps):
            m = self.train_step(tasks[step % len(tasks)])
            m["step"] = float(step + 1)
            history.append(m)
        return history
