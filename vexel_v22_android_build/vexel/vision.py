"""Elastic Foveated Vision Encoder (SpecVLM-style adaptive token pruning + Auto-ROI Zoom)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import VexelV9Config
from .primitives import RMSNorm


class ElasticFoveatedVisionEncoder(nn.Module):
    def __init__(self, cfg: VexelV9Config):
        super().__init__()
        self.cfg = cfg
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, groups=16),
            nn.Conv2d(16, 3, kernel_size=1),
            nn.SiLU(),
        )
        self.coarse_proj = nn.Conv2d(
            3, cfg.d_model, kernel_size=cfg.coarse_patch_size, stride=cfg.coarse_patch_size
        )
        self.roi_proj = nn.Conv2d(
            3, cfg.d_model, kernel_size=cfg.roi_patch_size, stride=cfg.roi_patch_size
        )
        n_coarse = (cfg.image_size // cfg.coarse_patch_size) ** 2
        n_roi = (cfg.roi_size // cfg.roi_patch_size) ** 2
        self.coarse_pos = nn.Parameter(torch.randn(1, n_coarse, cfg.d_model) * 0.02)
        self.roi_pos = nn.Parameter(torch.randn(1, n_roi, cfg.d_model) * 0.02)
        self.norm = RMSNorm(cfg.d_model)

        self.vis_scorer = nn.Linear(cfg.d_model, cfg.d_model // 4, bias=False)
        self.qry_scorer = nn.Linear(cfg.d_model, cfg.d_model // 4, bias=False)

        self.roi_proposer = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.SiLU(),
            nn.Linear(cfg.d_model // 2, 5),
        )

    def encode_coarse(
        self,
        frame: torch.Tensor,
        prev_frame: Optional[torch.Tensor] = None,
        cached_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, bool]:
        if prev_frame is not None and cached_tokens is not None and not torch.jit.is_tracing():
            if (frame - prev_frame).abs().mean().item() < self.cfg.motion_threshold:
                return cached_tokens, True

        feat = frame + self.stem(frame)
        x = self.coarse_proj(feat).flatten(2).transpose(1, 2)
        return self.norm(x + self.coarse_pos), False

    def elastic_prune(
        self,
        visual_tokens: torch.Tensor,
        query_emb: Optional[torch.Tensor] = None,
        target_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        b, n, d = visual_tokens.shape
        if target_tokens is None or target_tokens >= n:
            return visual_tokens
        keep_k = max(self.cfg.elastic_min_visual_tokens, min(target_tokens, n))
        if keep_k >= n:
            return visual_tokens

        v_proj = F.normalize(self.vis_scorer(visual_tokens), dim=-1)
        if query_emb is not None:
            q_vec = F.normalize(self.qry_scorer(query_emb.mean(dim=1, keepdim=True)), dim=-1)
            scores = (v_proj * q_vec).sum(dim=-1)
        else:
            scores = visual_tokens.norm(dim=-1)

        _, top_idx = torch.topk(scores, k=keep_k - 1, dim=-1, sorted=False)
        top_idx_sorted, _ = torch.sort(top_idx, dim=-1)
        idx_exp = top_idx_sorted.unsqueeze(-1).expand(-1, -1, d)
        kept = torch.gather(visual_tokens, 1, idx_exp)

        mask = torch.ones((b, n), dtype=torch.bool, device=visual_tokens.device)
        mask.scatter_(1, top_idx_sorted, False)
        dropped_weights = mask.float().unsqueeze(-1)
        bg_summary = (visual_tokens * dropped_weights).sum(dim=1, keepdim=True) / dropped_weights.sum(
            dim=1, keepdim=True
        ).clamp(min=1.0)
        return torch.cat([kept, bg_summary], dim=1)

    def predict_roi_tensor(self, coarse_tokens: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.roi_proposer(coarse_tokens.mean(dim=1)))

    def propose_roi(
        self, coarse_tokens: torch.Tensor
    ) -> Tuple[Tuple[float, float, float, float], float]:
        pred = self.predict_roi_tensor(coarse_tokens)[0]
        cx, cy, bw, bh, conf = [p.item() for p in pred]
        bw = max(0.15, min(0.8, bw))
        bh = max(0.15, min(0.8, bh))
        x1 = max(0.0, cx - bw / 2.0)
        y1 = max(0.0, cy - bh / 2.0)
        x2 = min(1.0, x1 + bw)
        y2 = min(1.0, y1 + bh)
        return (x1, y1, x2, y2), conf

    def encode_roi(
        self, frame: torch.Tensor, box: Tuple[float, float, float, float]
    ) -> torch.Tensor:
        _, _, h, w = frame.shape
        x1, y1, x2, y2 = box
        nx1, nx2 = max(0.0, min(x1, x2)), min(1.0, max(x1, x2))
        ny1, ny2 = max(0.0, min(y1, y2)), min(1.0, max(y1, y2))
        ix1 = max(0, min(w - 2, int(round(nx1 * w))))
        iy1 = max(0, min(h - 2, int(round(ny1 * h))))
        ix2 = max(ix1 + 1, min(w, int(round(nx2 * w))))
        iy2 = max(iy1 + 1, min(h, int(round(ny2 * h))))

        crop = frame[:, :, iy1:iy2, ix1:ix2]
        resized = F.interpolate(
            crop, size=(self.cfg.roi_size, self.cfg.roi_size), mode="bilinear", align_corners=False
        )
        x = self.roi_proj(resized).flatten(2).transpose(1, 2)
        return self.norm(x + self.roi_pos)
