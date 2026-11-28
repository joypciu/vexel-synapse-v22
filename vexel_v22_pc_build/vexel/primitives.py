"""Core neural primitives: RMSNorm, YaRN RoPE (exact pos_ids, JIT-clean), SwiGLU, QuantizedMicroLoRALinear."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class YaRNRotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        base_seq_len: int = 8192,
        max_seq_len: int = 131072,
        base: float = 10000.0,
        yarn_scale: float = 16.0,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.mscale = float(0.1 * math.log(max(yarn_scale, 1.0)) + 1.0) if yarn_scale > 1.0 else 1.0

        dim_indices = torch.arange(0, head_dim, 2).float()
        pos_freqs = base ** (dim_indices / head_dim)
        inv_freq_extrap = 1.0 / pos_freqs
        inv_freq_interp = 1.0 / (yarn_scale * pos_freqs)

        wavelengths = 2.0 * math.pi * pos_freqs
        r = base_seq_len / wavelengths
        ramp = ((r - beta_slow) / max(beta_fast - beta_slow, 1e-6)).clamp(0.0, 1.0)
        inv_freq = inv_freq_interp * (1.0 - ramp) + inv_freq_extrap * ramp

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(min(max_seq_len, 4096))

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos() * self.mscale, persistent=False)
        self.register_buffer("sin_cached", emb.sin() * self.mscale, persistent=False)

    def _ensure_capacity(self, max_pos_plus_one: int) -> None:
        if max_pos_plus_one > self.cos_cached.shape[0]:
            self._build_cache(max(max_pos_plus_one, self.cos_cached.shape[0] * 2))

    def apply_rope(
        self,
        x: torch.Tensor,
        pos_offset: int = 0,
        pos_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pos_ids is not None:
            if not torch.jit.is_tracing():
                max_idx = int(pos_ids.max().item()) + 1
                self._ensure_capacity(max_idx)
            cos = self.cos_cached[pos_ids].to(x.dtype)[None, None, :, :]
            sin = self.sin_cached[pos_ids].to(x.dtype)[None, None, :, :]
        else:
            needed = pos_offset + x.shape[2]
            if not torch.jit.is_tracing():
                self._ensure_capacity(needed)
            cos = self.cos_cached[pos_offset:needed].to(x.dtype)[None, None, :, :]
            sin = self.sin_cached[pos_offset:needed].to(x.dtype)[None, None, :, :]

        d2 = x.shape[-1] // 2
        rot = torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)
        return (x * cos) + (rot * sin)


class QuantizedMicroLoRALinear(nn.Module):
    """
    Single resident base weight (optionally fake-INT4 STE quantized for QAT)
    supporting:
      - Multi-tier LoRA ranks (rank-8 Sub-Agents, rank-2 Micro-Agents, rank-2 Ephemeral aTTT)
      - Additive ephemeral TTT overlay (can combine a specialist role + ephemeral_ttt!)
      - Per-sample batched multi-adapter dispatch in ONE fused forward pass
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        role_ranks: Dict[str, int],
        alpha: float = 16.0,
        qat_int4: bool = False,
        bias: bool = False,
    ):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.qat_int4 = qat_int4
        self.scales: Dict[str, float] = {}
        self.adapters = nn.ModuleDict()
        for role, rank in role_ranks.items():
            down = nn.Linear(in_features, rank, bias=False)
            up = nn.Linear(rank, out_features, bias=False)
            nn.init.kaiming_uniform_(down.weight, a=math.sqrt(5))
            nn.init.zeros_(up.weight)
            self.adapters[role] = nn.Sequential(down, up)
            self.scales[role] = alpha / max(rank, 1)

    def reset_adapter(self, role: str) -> None:
        if role in self.adapters:
            down, up = self.adapters[role][0], self.adapters[role][1]
            nn.init.kaiming_uniform_(down.weight, a=math.sqrt(5))
            nn.init.zeros_(up.weight)

    def _quantized_base_weight(self) -> torch.Tensor:
        w = self.base.weight
        if not self.qat_int4:
            return w
        scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
        w_q = torch.round(w / scale).clamp(-7.0, 7.0) * scale
        return w + (w_q - w).detach()

    @torch.no_grad()
    def freeze_qat_for_inference(self) -> bool:
        """Snaps base weights once to their INT4 grid and disables per-step fake-quant overhead."""
        if not self.qat_int4:
            return False
        self.base.weight.copy_(self._quantized_base_weight())
        self.qat_int4 = False
        return True

    def forward(
        self,
        x: torch.Tensor,
        role: Optional[Union[str, Sequence[Optional[str]]]] = None,
        use_ttt: bool = False,
    ) -> torch.Tensor:
        out = F.linear(x, self._quantized_base_weight(), self.base.bias)

        if role is not None:
            if isinstance(role, str):
                if role in self.adapters:
                    out = out + self.scales[role] * self.adapters[role](x)
            else:
                if len(role) != x.shape[0]:
                    raise ValueError(f"Expected {x.shape[0]} roles for batch, got {len(role)}")
                delta = torch.zeros_like(out)
                role_to_indices: Dict[str, List[int]] = {}
                for idx, r in enumerate(role):
                    if r is not None and r in self.adapters:
                        role_to_indices.setdefault(r, []).append(idx)
                for r, indices in role_to_indices.items():
                    idx_t = torch.tensor(indices, device=x.device, dtype=torch.long)
                    delta.index_add_(
                        0, idx_t, self.scales[r] * self.adapters[r](x.index_select(0, idx_t))
                    )
                out = out + delta

        if use_ttt and "ephemeral_ttt" in self.adapters:
            out = out + self.scales["ephemeral_ttt"] * self.adapters["ephemeral_ttt"](x)
        return out


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        role_ranks: Optional[Dict[str, int]] = None,
        alpha: float = 16.0,
        qat_int4: bool = False,
    ):
        super().__init__()
        self.use_lora = role_ranks is not None and len(role_ranks) > 0
        if self.use_lora:
            self.w_gate = QuantizedMicroLoRALinear(d_model, hidden_dim, role_ranks, alpha, qat_int4)
            self.w_up = QuantizedMicroLoRALinear(d_model, hidden_dim, role_ranks, alpha, qat_int4)
            self.w_down = QuantizedMicroLoRALinear(hidden_dim, d_model, role_ranks, alpha, qat_int4)
        else:
            self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
            self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
            self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        role: Optional[Union[str, Sequence[Optional[str]]]] = None,
        use_ttt: bool = False,
    ) -> torch.Tensor:
        if self.use_lora:
            return self.w_down(
                F.silu(self.w_gate(x, role, use_ttt)) * self.w_up(x, role, use_ttt),
                role,
                use_ttt,
            )
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
