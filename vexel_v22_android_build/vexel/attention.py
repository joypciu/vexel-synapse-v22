"""
Hybrid 3:1 Backbone Blocks for Vexel-1.5B v7:
- GatedDeltaNet2Block (75% of layers):
    * Decoupled channel-selective erase gate b_t + write gate w_t + scalar decay alpha_t.
    * Exact Chunkwise Parallel WY Solver (`torch.linalg.solve_triangular`) for fast prefill/training.
    * Split `forward_prefill_stateless()` and `forward_decode_stateless()` eliminate ALL
      `torch.jit.TracerWarning`s during LiteRT-LM export.
- CompressedMLABlock (25% of layers):
    * Base-shared INT8 latent KV + exact logical pos_ids YaRN RoPE indexing.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import VexelV9Config
from .kv_radix import HybridAgentCache
from .primitives import QuantizedMicroLoRALinear, RMSNorm, SwiGLU, YaRNRotaryEmbedding

RoleArg = Optional[Union[str, Sequence[Optional[str]]]]


class GatedDeltaNet2Block(nn.Module):
    def __init__(self, cfg: VexelV9Config, role_ranks: Dict[str, int]):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.delta_heads
        self.head_dim = cfg.d_model // cfg.delta_heads
        self.conv_k = cfg.delta_conv_kernel
        self.chunk_size = cfg.delta_chunk_size

        self.norm1 = RMSNorm(cfg.d_model)
        self.short_conv = nn.Conv1d(
            cfg.d_model, cfg.d_model, kernel_size=self.conv_k, groups=cfg.d_model, bias=True
        )
        self.q_proj = QuantizedMicroLoRALinear(cfg.d_model, cfg.d_model, role_ranks, cfg.lora_alpha, cfg.qat_int4)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.alpha_proj = nn.Linear(cfg.d_model, self.n_heads, bias=True)
        self.erase_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.write_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.erase_proj.bias, -1.0)
        nn.init.constant_(self.write_proj.bias, -1.0)

        self.o_proj = QuantizedMicroLoRALinear(cfg.d_model, cfg.d_model, role_ranks, cfg.lora_alpha, cfg.qat_int4)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, int(cfg.d_model * cfg.mlp_ratio), role_ranks, cfg.lora_alpha, cfg.qat_int4)

    def _apply_causal_short_conv(
        self,
        h: torch.Tensor,
        prev_conv: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, d = h.shape
        h_t = h.transpose(1, 2)
        pad_len = self.conv_k - 1
        if prev_conv is None:
            prev_conv = torch.zeros((b, d, pad_len), device=h.device, dtype=h.dtype)
        conv_in = torch.cat([prev_conv, h_t], dim=2)
        next_conv = conv_in[:, :, -pad_len:]
        conv_out = F.silu(self.short_conv(conv_in)).transpose(1, 2)
        return conv_out, next_conv

    def _solve_wy_single_chunk(
        self,
        q_c: torch.Tensor,
        k_c: torch.Tensor,
        ke_c: torch.Tensor,
        vw_c: torch.Tensor,
        a_c: torch.Tensor,
        state: torch.Tensor,
        eye_c: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a_safe = a_c.clamp(min=1e-4)
        gamma = torch.exp(torch.cumsum(torch.log(a_safe), dim=-1))
        v_hat = vw_c / gamma.unsqueeze(-1)

        gram = torch.matmul(ke_c, k_c.transpose(-2, -1))
        L = torch.tril(gram, diagonal=-1)
        M = eye_c + L

        rhs = v_hat - torch.matmul(ke_c, state)
        U = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)

        qk = torch.tril(torch.matmul(q_c, k_c.transpose(-2, -1)))
        o_c = gamma.unsqueeze(-1) * (torch.matmul(q_c, state) + torch.matmul(qk, U))
        gamma_end = gamma[:, :, -1].unsqueeze(-1).unsqueeze(-1)
        next_state = gamma_end * (state + torch.matmul(k_c.transpose(-2, -1), U))
        return o_c, next_state

    def _chunkwise_parallel_wy(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        k_erase: torch.Tensor,
        v_write: torch.Tensor,
        alpha: torch.Tensor,
        state: torch.Tensor,
        static_seq_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t = static_seq_len if static_seq_len is not None else int(q.shape[2])
        outs = []
        eye_cache: Dict[int, torch.Tensor] = {}

        for start in range(0, t, self.chunk_size):
            end = start + self.chunk_size
            if end > t:
                end = t
            c = end - start
            if c not in eye_cache:
                eye_cache[c] = torch.eye(c, device=q.device, dtype=q.dtype)
            o_c, state = self._solve_wy_single_chunk(
                q[:, :, start:end, :],
                k[:, :, start:end, :],
                k_erase[:, :, start:end, :],
                v_write[:, :, start:end, :],
                alpha[:, :, start:end],
                state,
                eye_cache[c],
            )
            outs.append(o_c)
        return torch.cat(outs, dim=2), state

    def _recurrent_step_1tok(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        k_erase: torch.Tensor,
        v_write: torch.Tensor,
        alpha: torch.Tensor,
        state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_t = q[:, :, 0, :]
        k_t = k[:, :, 0, :]
        ke_t = k_erase[:, :, 0, :]
        vw_t = v_write[:, :, 0, :]
        a_t = alpha[:, :, 0].unsqueeze(-1).unsqueeze(-1)

        decayed = a_t * state
        v_old = torch.einsum("bhk,bhkv->bhv", ke_t, decayed)
        state = decayed + torch.einsum("bhk,bhv->bhkv", k_t, vw_t - v_old)
        o_t = torch.einsum("bhk,bhkv->bhv", q_t, state).unsqueeze(2)
        return o_t, state

    def _project_qkv_gates(
        self, h: torch.Tensor, role: RoleArg, use_ttt: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = h.shape
        q = F.normalize(self.q_proj(h, role, use_ttt).view(b, t, self.n_heads, self.head_dim), dim=-1).transpose(1, 2)
        k = F.normalize(self.k_proj(h).view(b, t, self.n_heads, self.head_dim), dim=-1).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        alpha = torch.sigmoid(self.alpha_proj(h)).transpose(1, 2)
        b_gate = torch.sigmoid(self.erase_proj(h).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        w_gate = torch.sigmoid(self.write_proj(h).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        return q, k, b_gate * k, w_gate * v, alpha

    def forward_prefill_stateless(
        self,
        x: torch.Tensor,
        prev_delta: torch.Tensor,
        prev_conv: torch.Tensor,
        static_seq_len: int,
        role: RoleArg = None,
        use_ttt: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """TracerWarning-free static prefill path for LiteRT-LM export."""
        b, _, d = x.shape
        h, next_conv = self._apply_causal_short_conv(self.norm1(x), prev_conv)
        q, k, k_erase, v_write, alpha = self._project_qkv_gates(h, role, use_ttt)
        out_h, next_delta = self._chunkwise_parallel_wy(
            q, k, k_erase, v_write, alpha, prev_delta, static_seq_len=static_seq_len
        )
        out = out_h.transpose(1, 2).contiguous().view(b, static_seq_len, d)
        x = x + self.o_proj(out, role, use_ttt)
        x = x + self.mlp(self.norm2(x), role, use_ttt)
        return x, next_delta, next_conv

    def forward_decode_stateless(
        self,
        x: torch.Tensor,
        prev_delta: torch.Tensor,
        prev_conv: torch.Tensor,
        role: RoleArg = None,
        use_ttt: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """TracerWarning-free single-token decode path for LiteRT-LM export."""
        b, _, d = x.shape
        h, next_conv = self._apply_causal_short_conv(self.norm1(x), prev_conv)
        q, k, k_erase, v_write, alpha = self._project_qkv_gates(h, role, use_ttt)
        out_h, next_delta = self._recurrent_step_1tok(q, k, k_erase, v_write, alpha, prev_delta)
        out = out_h.transpose(1, 2).contiguous().view(b, 1, d)
        x = x + self.o_proj(out, role, use_ttt)
        x = x + self.mlp(self.norm2(x), role, use_ttt)
        return x, next_delta, next_conv

    def forward(
        self,
        x: torch.Tensor,
        rope: YaRNRotaryEmbedding,
        role: RoleArg = None,
        cache: Optional[HybridAgentCache] = None,
        layer_idx: int = 0,
        pos_offset: int = 0,
        use_ttt: bool = False,
    ) -> torch.Tensor:
        del rope, pos_offset
        b, t, d = x.shape
        prev_delta = cache.get_delta_state(layer_idx) if cache is not None else None
        if prev_delta is None:
            prev_delta = torch.zeros((b, self.n_heads, self.head_dim, self.head_dim), device=x.device, dtype=x.dtype)
        prev_conv = cache.get_conv_state(layer_idx) if cache is not None else None
        if prev_conv is None:
            prev_conv = torch.zeros((b, d, self.conv_k - 1), device=x.device, dtype=x.dtype)

        if t == 1:
            x_out, next_delta, next_conv = self.forward_decode_stateless(
                x, prev_delta, prev_conv, role=role, use_ttt=use_ttt
            )
        else:
            x_out, next_delta, next_conv = self.forward_prefill_stateless(
                x, prev_delta, prev_conv, static_seq_len=int(t), role=role, use_ttt=use_ttt
            )

        if cache is not None:
            cache.set_delta_state(layer_idx, next_delta)
            cache.set_conv_state(layer_idx, next_conv.detach())
        return x_out


class CompressedMLABlock(nn.Module):
    def __init__(self, cfg: VexelV9Config, role_ranks: Dict[str, int]):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        self.norm1 = RMSNorm(cfg.d_model)
        self.q_proj = QuantizedMicroLoRALinear(cfg.d_model, cfg.d_model, role_ranks, cfg.lora_alpha, cfg.qat_int4)
        self.kv_down = nn.Linear(cfg.d_model, cfg.kv_latent_dim, bias=False)
        self.kv_norm = RMSNorm(cfg.kv_latent_dim)
        self.k_up = nn.Linear(cfg.kv_latent_dim, cfg.d_model, bias=False)
        self.v_up = nn.Linear(cfg.kv_latent_dim, cfg.d_model, bias=False)
        self.o_proj = QuantizedMicroLoRALinear(cfg.d_model, cfg.d_model, role_ranks, cfg.lora_alpha, cfg.qat_int4)

        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, int(cfg.d_model * cfg.mlp_ratio), role_ranks, cfg.lora_alpha, cfg.qat_int4)

    def forward_stateless(
        self,
        x: torch.Tensor,
        rope: YaRNRotaryEmbedding,
        prev_c_kv: Optional[torch.Tensor],
        q_pos_ids: torch.Tensor,
        k_pos_ids_prev: Optional[torch.Tensor],
        role: RoleArg = None,
        use_ttt: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h, role, use_ttt).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q = rope.apply_rope(q, pos_ids=q_pos_ids)

        c_kv_new = self.kv_norm(self.kv_down(h))
        if prev_c_kv is not None and k_pos_ids_prev is not None:
            c_kv_all = torch.cat([prev_c_kv, c_kv_new], dim=1)
            k_pos_ids = torch.cat([k_pos_ids_prev, q_pos_ids], dim=0)
        else:
            c_kv_all = c_kv_new
            k_pos_ids = q_pos_ids

        t_total = c_kv_all.shape[1]
        k = self.k_up(c_kv_all).view(b, t_total, self.n_heads, self.head_dim).transpose(1, 2)
        k = rope.apply_rope(k, pos_ids=k_pos_ids)
        v = self.v_up(c_kv_all).view(b, t_total, self.n_heads, self.head_dim).transpose(1, 2)

        allowed = (k_pos_ids.unsqueeze(0) <= q_pos_ids.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
        # Fused SDPA: FlashAttention / Memory-Efficient on CUDA GPU, AVX/NEON kernel on CPU
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.o_proj(out, role, use_ttt)
        x = x + self.mlp(self.norm2(x), role, use_ttt)
        return x, c_kv_all

    def forward(
        self,
        x: torch.Tensor,
        rope: YaRNRotaryEmbedding,
        role: RoleArg = None,
        cache: Optional[HybridAgentCache] = None,
        layer_idx: int = 0,
        pos_offset: int = 0,
        use_ttt: bool = False,
    ) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)

        q_pos_ids = torch.arange(pos_offset, pos_offset + t, device=x.device, dtype=torch.long)
        q = self.q_proj(h, role, use_ttt).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q = rope.apply_rope(q, pos_ids=q_pos_ids)

        c_kv_new = self.kv_norm(self.kv_down(h))
        if cache is not None:
            c_kv_all, k_pos_ids = cache.update_mla(layer_idx, c_kv_new, q_pos_ids)
        else:
            c_kv_all, k_pos_ids = c_kv_new, q_pos_ids

        t_total = c_kv_all.shape[1]
        k = self.k_up(c_kv_all).view(b, t_total, self.n_heads, self.head_dim).transpose(1, 2)
        k = rope.apply_rope(k, pos_ids=k_pos_ids)
        v = self.v_up(c_kv_all).view(b, t_total, self.n_heads, self.head_dim).transpose(1, 2)

        allowed = (k_pos_ids.unsqueeze(0) <= q_pos_ids.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
        # Fused SDPA: FlashAttention / Memory-Efficient on CUDA GPU, AVX/NEON kernel on CPU
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.o_proj(out, role, use_ttt)
        x = x + self.mlp(self.norm2(x), role, use_ttt)
        return x
