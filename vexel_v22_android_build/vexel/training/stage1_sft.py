"""
Stage-1 Multimodal SFT for Vexel-1.5B v9:
Jointly trains:
  1. Causal LM cross-entropy (with `ignore_index=pad_id` — fixes Bug #3!)
  2. EAGLE feature-fusion draft distillation (with `ignore_index=pad_id`)
  3. Autonomous ROI Proposal (L1 bbox + BCE zoom confidence)
  4. Coordinate-Free `PatchGroundingHead` supervision (L1 against target `(cx, cy)`)
  5. Action-Aware Contrastive World-Model Delta Loss (InfoNCE)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..model import VexelV9Model
from ..runtime_device import resolve_device, runtime_autocast


@dataclass
class Stage1SFTConfig:
    epochs: int = 2
    batch_size: int = 4
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    pad_id: int = 0
    lm_loss_weight: float = 1.0
    eagle_loss_weight: float = 0.5
    roi_loss_weight: float = 0.5
    grounding_xy_weight: float = 0.3
    contrastive_delta_weight: float = 0.4
    visual_token_budget: int = 24
    device: str = "cpu_first"


class SyntheticMultimodalTrajectoryDataset(Dataset):
    def __init__(
        self,
        num_samples: int = 16,
        vocab_size: int = 512,
        seq_len: int = 12,
        image_size: int = 224,
        roles: tuple[str, ...] = ("gui_grounder", "doc_ocr", "code_runner"),
        seed: int = 42,
    ):
        g = torch.Generator().manual_seed(seed)
        self.num_samples = num_samples
        self.roles = roles
        self.frames = torch.rand((num_samples, 3, image_size, image_size), generator=g)
        self.next_frames = torch.clamp(
            self.frames + 0.35 * torch.randn((num_samples, 3, image_size, image_size), generator=g),
            0.0,
            1.0,
        )
        base_tokens = torch.randint(5, min(40, vocab_size - 1), (num_samples, 4), generator=g)
        self.input_ids = base_tokens.repeat(1, max(1, seq_len // 4))[:, :seq_len]
        self.roi_targets = torch.rand((num_samples, 5), generator=g)
        self.roi_targets[:, 4] = (self.roi_targets[:, 4] > 0.5).float()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return {
            "frame": self.frames[idx],
            "next_frame": self.next_frames[idx],
            "input_ids": self.input_ids[idx],
            "roi_target": self.roi_targets[idx],
            "xy_target": self.roi_targets[idx, :2],
            "role": self.roles[idx % len(self.roles)],
        }


class Stage1SFTTrainer:
    def __init__(self, model: VexelV9Model, cfg: Stage1SFTConfig):
        self.device = resolve_device(cfg.device)
        self.model = model.to(self.device)
        self.cfg = cfg
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def compute_batch_loss(self, batch: Dict[str, object]) -> Dict[str, torch.Tensor]:
        device = self.device
        frames = batch["frame"].to(device)
        next_frames = batch["next_frame"].to(device)
        input_ids = batch["input_ids"].to(device)
        roi_target = batch["roi_target"].to(device)
        roles = list(batch["role"])

        out = self.model(
            input_ids=input_ids,
            frame=frames,
            visual_token_budget=self.cfg.visual_token_budget,
            role=roles,
            force_think_steps=0,
        )
        v_len = out.visual_tokens_used
        text_logits = out.logits[:, v_len:, :]
        text_hidden = out.hidden_states[:, v_len:, :]

        # 1. Causal LM loss (ignoring <pad> tokens!)
        lm_loss = F.cross_entropy(
            text_logits[:, :-1, :].reshape(-1, text_logits.size(-1)),
            input_ids[:, 1:].reshape(-1),
            ignore_index=self.cfg.pad_id,
        )

        # 2. EAGLE draft distillation (ignoring <pad> targets!)
        if input_ids.shape[1] >= 3:
            h_prev = text_hidden[:, :-2, :].detach()
            next_emb = self.model.tok_emb(input_ids[:, 1:-1]).detach()
            draft_h = self.model.eagle_draft(h_prev, next_emb)
            feat_loss = F.smooth_l1_loss(draft_h, text_hidden[:, 1:-1, :].detach())
            tok_loss = F.cross_entropy(
                self.model.lm_head(draft_h).reshape(-1, text_logits.size(-1)),
                input_ids[:, 2:].reshape(-1),
                ignore_index=self.cfg.pad_id,
            )
            eagle_loss = feat_loss + 0.5 * tok_loss
        else:
            eagle_loss = torch.tensor(0.0, device=device)

        # 3. ROI Proposal loss
        if out.roi_pred is not None:
            roi_loss = F.l1_loss(out.roi_pred[:, :4], roi_target[:, :4]) + F.binary_cross_entropy(
                out.roi_pred[:, 4].clamp(1e-5, 1.0 - 1e-5), roi_target[:, 4]
            )
        else:
            roi_loss = torch.tensor(0.0, device=device)

        # 4. Coordinate-Free Patch Grounding Head loss
        if out.grounded_xy is not None and "xy_target" in batch:
            xy_target = batch["xy_target"].to(device)
            grounding_loss = F.l1_loss(out.grounded_xy, xy_target)
        else:
            grounding_loss = torch.tensor(0.0, device=device)

        # 5. Action-Aware Contrastive World-Model Delta Loss (InfoNCE)
        with torch.no_grad():
            z0, _ = self.model.vision.encode_coarse(frames)
            z1, _ = self.model.vision.encode_coarse(next_frames)
            true_delta = F.normalize(z1.mean(dim=1) - z0.mean(dim=1), dim=-1)

        pred_delta = F.normalize(out.predicted_visual_delta, dim=-1)
        temp = max(self.model.cfg.world_delta_temperature, 1e-3)
        sim_matrix = torch.matmul(pred_delta, true_delta.transpose(0, 1)) / temp
        labels = torch.arange(sim_matrix.shape[0], device=device)
        contrastive_loss = F.cross_entropy(sim_matrix, labels)

        total = (
            self.cfg.lm_loss_weight * lm_loss
            + self.cfg.eagle_loss_weight * eagle_loss
            + self.cfg.roi_loss_weight * roi_loss
            + self.cfg.grounding_xy_weight * grounding_loss
            + self.cfg.contrastive_delta_weight * contrastive_loss
        )
        return {
            "total_loss": total,
            "lm_loss": lm_loss,
            "eagle_loss": eagle_loss,
            "roi_loss": roi_loss,
            "grounding_loss": grounding_loss,
            "contrastive_delta_loss": contrastive_loss,
        }

    def train(self, dataset: Dataset) -> List[Dict[str, float]]:
        loader = DataLoader(dataset, batch_size=self.cfg.batch_size, shuffle=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, len(loader) * self.cfg.epochs)
        )
        self.model.train()
        history: List[Dict[str, float]] = []
        for epoch in range(self.cfg.epochs):
            sums = {
                "total_loss": 0.0,
                "lm_loss": 0.0,
                "eagle_loss": 0.0,
                "roi_loss": 0.0,
                "grounding_loss": 0.0,
                "contrastive_delta_loss": 0.0,
            }
            steps = 0
            for batch in loader:
                self.optimizer.zero_grad(set_to_none=True)
                losses = self.compute_batch_loss(batch)
                losses["total_loss"].backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()
                scheduler.step()
                for k in sums:
                    sums[k] += float(losses[k].item())
                steps += 1
            metrics = {k: round(v / max(steps, 1), 4) for k, v in sums.items()}
            metrics["epoch"] = float(epoch + 1)
            history.append(metrics)
        return history
