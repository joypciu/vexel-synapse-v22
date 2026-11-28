"""
Vexel-1.5B v9 (Vexel-Synapse Production Release) Model:
- Fixes Bug #1: `generate_json_action()` captures the EXACT hidden state at
  grammar step 3 (right before selecting the UI target token) so `target_entropy`
  accurately reflects target confidence for the NPCD v3 Confidence Gate!
- Fixes Bug #2: `generate_json_action()` aligns cleanly with the unified `<action>`
  boundary token shared with Stage-1 SFT and `AutonomousAgentLoop`.
- Adds `PatchGroundingHead` (GUI-Actor-style coordinate-free visual patch
  attention grounding): attends from the action hidden state directly over the
  8x8 visual grid to produce normalized `(x, y)` click coordinates in `[0, 1]^2`
  even when an app has NO Accessibility Tree (canvas apps, games, webviews).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CompressedMLABlock, GatedDeltaNet2Block, RoleArg
from .config import VexelV9Config
from .kv_radix import HybridAgentCache
from .primitives import QuantizedMicroLoRALinear, RMSNorm, YaRNRotaryEmbedding
from .runtime_device import get_model_device, runtime_autocast, to_device
from .tokenizer_grammar import JSONActionGrammarMasker, VexelActionTokenizer
from .vision import ElasticFoveatedVisionEncoder


@dataclass
class VexelV9Output:
    logits: torch.Tensor                  # [B, T_total, V]
    hidden_states: torch.Tensor           # [B, T_total, D]
    action_value: torch.Tensor            # [B, 1] expected reward mu_v in [0, 1]
    action_uncertainty: torch.Tensor      # [B, 1] epistemic std sigma_v in (0, 1)
    predicted_next_visual: torch.Tensor   # [B, D]
    predicted_visual_delta: torch.Tensor  # [B, D] action-induced delta (z_{t+1} - z_t)
    grounded_xy: Optional[torch.Tensor]   # [B, 2] coordinate-free patch-grounded (x, y) in [0, 1]
    roi_pred: Optional[torch.Tensor]      # [B, 5]
    difficulty_tensor: torch.Tensor       # [B, 1]
    difficulty_score: float
    think_steps_used: int
    layers_executed: int
    early_exited: bool
    reused_visual_cache: bool
    visual_tokens_used: int
    used_roi_box: Optional[Tuple[float, float, float, float]]


class EAGLEDraftHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model, bias=False),
            nn.SiLU(),
            RMSNorm(d_model),
            nn.Linear(d_model, d_model, bias=False),
            RMSNorm(d_model),
        )

    def forward(self, prev_hidden: torch.Tensor, tok_emb: torch.Tensor) -> torch.Tensor:
        return prev_hidden + self.fuse(torch.cat([prev_hidden, tok_emb], dim=-1))



class AgenticSoftTokenCompressor(nn.Module):
    """
    In-Model Context Compression with Agentic Soft Tokens (arXiv:2610.41291):
    Compresses an arbitrary-length hidden-state span `[B, T, D]` into `n_soft_tokens`
    continuous soft memory tokens `[B, M, D]` via learned cross-attention queries.
    """
    def __init__(self, d_model: int, n_soft_tokens: int = 4):
        super().__init__()
        self.n_soft_tokens = n_soft_tokens
        self.queries = nn.Parameter(torch.randn(1, n_soft_tokens, d_model) * 0.02)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_norm = RMSNorm(d_model)
        self.scale = 1.0 / math.sqrt(max(d_model, 1))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b = hidden_states.shape[0]
        q = self.queries.expand(b, -1, -1)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        return self.out_norm(torch.matmul(attn, v))


class PatchGroundingHead(nn.Module):
    """
    Coordinate-free visual grounding head (GUI-Actor inspired):
    Computes dot-product attention between the action query vector and the coarse
    8x8 visual patch tokens, returning expected normalized `(x, y)` in `[0, 1]^2`.
    """
    def __init__(self, d_model: int, grid_size: int = 8):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model // 2, bias=False)
        self.k_proj = nn.Linear(d_model, d_model // 2, bias=False)
        self.scale = 1.0 / math.sqrt(max(d_model // 2, 1))

        # Normalized patch center coordinates on [grid_size x grid_size]
        centers = (torch.arange(grid_size, dtype=torch.float32) + 0.5) / float(grid_size)
        gy, gx = torch.meshgrid(centers, centers, indexing="ij")
        coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # [N_patches, 2]
        self.register_buffer("patch_coords", coords, persistent=False)

    def forward(
        self, action_hidden: torch.Tensor, coarse_visual_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # action_hidden: [B, D], coarse_visual_tokens: [B, N_patches, D]
        q = self.q_proj(action_hidden).unsqueeze(1)               # [B, 1, D/2]
        k = self.k_proj(coarse_visual_tokens)                     # [B, N, D/2]
        attn_logits = torch.matmul(q, k.transpose(-2, -1)).squeeze(1) * self.scale  # [B, N]
        attn_weights = F.softmax(attn_logits, dim=-1)             # [B, N]
        coords = self.patch_coords[: coarse_visual_tokens.shape[1]].to(attn_weights.dtype)
        xy = torch.matmul(attn_weights, coords)                   # [B, 2] in [0, 1]
        return xy, attn_weights


class VexelV9Model(nn.Module):
    def __init__(self, cfg: VexelV9Config):
        super().__init__()
        self.cfg = cfg
        self.role_ranks: Dict[str, int] = {r: cfg.role_rank(r) for r in cfg.all_roles}

        self.vision = ElasticFoveatedVisionEncoder(cfg)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = YaRNRotaryEmbedding(
            head_dim=cfg.d_model // cfg.n_heads,
            base_seq_len=cfg.base_seq_len,
            max_seq_len=cfg.max_seq_len,
            base=cfg.rope_base,
            yarn_scale=cfg.yarn_scale,
        )

        self.layers = nn.ModuleList([
            CompressedMLABlock(cfg, self.role_ranks)
            if ((i + 1) % cfg.mla_every == 0)
            else GatedDeltaNet2Block(cfg, self.role_ranks)
            for i in range(cfg.n_layers)
        ])

        self.difficulty_gate = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.SiLU(),
            nn.Linear(cfg.d_model // 2, 1),
            nn.Sigmoid(),
        )
        self.think_step_emb = nn.Embedding(cfg.max_think_steps, cfg.d_model)
        self.early_exit_norm = RMSNorm(cfg.d_model)

        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.eagle_draft = EAGLEDraftHead(cfg.d_model)

        # Coordinate-Free Patch Grounding Head (GUI-Actor inspired)
        grid_size = cfg.image_size // cfg.coarse_patch_size
        self.patch_grounding_head = PatchGroundingHead(cfg.d_model, grid_size=grid_size)
        self.soft_token_compressor = AgenticSoftTokenCompressor(cfg.d_model, n_soft_tokens=4)

        # NPCD v3 Value + Epistemic Uncertainty Heads
        self.value_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.SiLU(),
            nn.Linear(cfg.d_model // 2, 1),
            nn.Sigmoid(),
        )
        self.value_uncertainty_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.SiLU(),
            nn.Linear(cfg.d_model // 2, 1),
            nn.Sigmoid(),
        )

        # World-Model Heads
        self.world_model_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.world_delta_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.latent_transition_head = nn.Sequential(
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.latent_norm = RMSNorm(cfg.d_model)

    @property
    def device(self) -> torch.device:
        return get_model_device(self)

    @torch.no_grad()
    def compress_context_to_soft_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compresses absorbed context hidden states `[B, T, D]` into `[B, 4, D]` Agentic Soft Tokens."""
        return self.soft_token_compressor(hidden_states.to(self.device))

    @torch.no_grad()
    def encode_matryoshka_embedding(
        self, input_ids: torch.Tensor, role: str = "research_analyst", trunc_dim: Optional[int] = None
    ) -> torch.Tensor:
        """Returns L2-normalized embedding optionally truncated to Matryoshka dimension (e.g., 32/64/128)."""
        out = self.forward(input_ids, role=role, force_think_steps=0)
        emb = out.hidden_states[:, -1, :].float()
        if trunc_dim is not None and 0 < trunc_dim < emb.shape[-1]:
            emb = emb[:, :trunc_dim]
        return F.normalize(emb, dim=-1)

    def make_cache(self) -> HybridAgentCache:
        return HybridAgentCache(
            quantize_int8=self.cfg.quantize_kv_int8,
            sink_tokens=self.cfg.attention_sink_tokens,
            mla_active_window=self.cfg.mla_active_window,
            is_fork=False,
        )

    def reset_ephemeral_ttt(self) -> None:
        for module in self.modules():
            if isinstance(module, QuantizedMicroLoRALinear):
                module.reset_adapter(self.cfg.ttt_role)

    def ephemeral_ttt_parameters(self) -> List[nn.Parameter]:
        return [p for name, p in self.named_parameters() if f".adapters.{self.cfg.ttt_role}." in name]

    @torch.no_grad()
    def optimize_for_cpu_inference(self) -> int:
        """Freezes QAT fake-quant overhead across all QuantizedMicroLoRALinear layers for fast CPU decode."""
        frozen = 0
        for module in self.modules():
            if isinstance(module, QuantizedMicroLoRALinear):
                if module.freeze_qat_for_inference():
                    frozen += 1
        self.cfg.qat_int4 = False
        self.eval()
        return frozen

    def imagine_next_latent(
        self, current_latent: torch.Tensor, action_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        delta_z = self.latent_transition_head(torch.cat([current_latent, action_emb], dim=-1))
        next_z = self.latent_norm(current_latent + delta_z)
        return next_z, delta_z

    @staticmethod
    def compute_action_entropy(logits: torch.Tensor, allowed_ids: Optional[List[int]] = None) -> float:
        if allowed_ids is not None and len(allowed_ids) > 1:
            sub = logits[..., allowed_ids]
            probs = F.softmax(sub, dim=-1).clamp(min=1e-8)
            ent = -(probs * probs.log()).sum(dim=-1).mean().item()
            max_ent = math.log(float(len(allowed_ids)))
            return float(ent / max(max_ent, 1e-6))
        if allowed_ids is not None and len(allowed_ids) <= 1:
            return 0.0
        probs = F.softmax(logits, dim=-1).clamp(min=1e-8)
        ent = -(probs * probs.log()).sum(dim=-1).mean().item()
        max_ent = math.log(float(logits.shape[-1]))
        return float(ent / max(max_ent, 1e-6))

    def forward(
        self,
        input_ids: torch.Tensor,
        frame: Optional[torch.Tensor] = None,
        prev_frame: Optional[torch.Tensor] = None,
        cached_visual_tokens: Optional[torch.Tensor] = None,
        visual_token_budget: Optional[int] = None,
        roi_box: Optional[Tuple[float, float, float, float]] = None,
        auto_zoom: bool = False,
        role: RoleArg = None,
        cache: Optional[HybridAgentCache] = None,
        force_think_steps: Optional[int] = None,
        use_ttt: bool = False,
        allow_early_exit: bool = False,
        early_exit_threshold: Optional[float] = None,
        soft_memory_tokens: Optional[torch.Tensor] = None,
    ) -> VexelV9Output:
        if not torch.jit.is_tracing():
            dev = self.device
            input_ids = to_device(input_ids, dev)  # type: ignore[assignment]
            frame = to_device(frame, dev)
            prev_frame = to_device(prev_frame, dev)
            cached_visual_tokens = to_device(cached_visual_tokens, dev)
        text_emb = self.tok_emb(input_ids)
        tokens_list: List[torch.Tensor] = []
        reused_cache = False
        used_roi = roi_box
        vis_count = 0
        roi_pred: Optional[torch.Tensor] = None
        full_coarse_for_grounding: Optional[torch.Tensor] = None

        if frame is not None:
            coarse_toks, reused_cache = self.vision.encode_coarse(
                frame, prev_frame, cached_visual_tokens
            )
            full_coarse_for_grounding = coarse_toks
            roi_pred = self.vision.predict_roi_tensor(coarse_toks)
            if visual_token_budget is not None:
                coarse_toks = self.vision.elastic_prune(
                    coarse_toks, query_emb=text_emb, target_tokens=visual_token_budget
                )
            tokens_list.append(coarse_toks)
            vis_count += coarse_toks.shape[1]

            if used_roi is None and auto_zoom and not torch.jit.is_tracing():
                proposed_box, conf = self.vision.propose_roi(coarse_toks)
                if conf >= self.cfg.auto_zoom_threshold:
                    used_roi = proposed_box
            if used_roi is not None:
                roi_toks = self.vision.encode_roi(frame, used_roi)
                tokens_list.append(roi_toks)
                vis_count += roi_toks.shape[1]

        if soft_memory_tokens is not None:
            tokens_list.append(to_device(soft_memory_tokens, text_emb.device))  # type: ignore[arg-type]
        tokens_list.append(text_emb)
        x = torch.cat(tokens_list, dim=1)

        pos_offset = cache.seq_len if cache is not None else 0
        n = len(self.layers)
        mid_start, mid_end = n // 4, (3 * n) // 4
        exit_idx = min(max(mid_start, self.cfg.early_exit_layer), n - 1)
        ee_thresh = early_exit_threshold if early_exit_threshold is not None else self.cfg.early_exit_threshold

        layers_run = 0
        early_exited = False

        for i in range(0, mid_start):
            x = self.layers[i](x, self.rope, role, cache, i, pos_offset, use_ttt=use_ttt)
            layers_run += 1

        diff_tensor = self.difficulty_gate(x[:, -1, :])
        difficulty = 0.0 if torch.jit.is_tracing() else float(diff_tensor.mean().item())
        if force_think_steps is not None:
            think_steps = min(force_think_steps, self.cfg.max_think_steps)
        elif difficulty >= self.cfg.think_threshold and cache is None and not torch.jit.is_tracing():
            think_steps = self.cfg.max_think_steps
        else:
            think_steps = 0

        for step in range(think_steps):
            step_vec = self.think_step_emb(torch.tensor(step, device=x.device)).view(1, 1, -1)
            x = x + step_vec
            for i in range(mid_start, mid_end):
                x = self.layers[i](x, self.rope, role, None, i, pos_offset, use_ttt=use_ttt)
                layers_run += 1

        for i in range(mid_start, n):
            x = self.layers[i](x, self.rope, role, cache, i, pos_offset, use_ttt=use_ttt)
            layers_run += 1
            if (
                allow_early_exit
                and cache is None
                and think_steps == 0
                and i == exit_idx - 1
                and not torch.jit.is_tracing()
            ):
                probe_x = self.early_exit_norm(x)
                probe_logits = self.lm_head(probe_x[:, -1, :])
                max_prob = float(F.softmax(probe_logits, dim=-1).max(dim=-1).values.mean().item())
                if max_prob >= ee_thresh:
                    x = probe_x
                    early_exited = True
                    break

        if cache is not None:
            cache.seq_len += x.shape[1]

        if not early_exited:
            x = self.final_norm(x)
        last_hidden = x[:, -1, :]

        grounded_xy: Optional[torch.Tensor] = None
        if full_coarse_for_grounding is not None:
            grounded_xy, _ = self.patch_grounding_head(last_hidden, full_coarse_for_grounding)

        return VexelV9Output(
            logits=self.lm_head(x),
            hidden_states=x,
            action_value=self.value_head(last_hidden),
            action_uncertainty=self.value_uncertainty_head(last_hidden),
            predicted_next_visual=self.world_model_head(last_hidden),
            predicted_visual_delta=self.world_delta_head(last_hidden),
            grounded_xy=grounded_xy,
            roi_pred=roi_pred,
            difficulty_tensor=diff_tensor,
            difficulty_score=difficulty,
            think_steps_used=think_steps,
            layers_executed=layers_run,
            early_exited=early_exited,
            reused_visual_cache=reused_cache,
            visual_tokens_used=vis_count,
            used_roi_box=used_roi,
        )

    @torch.no_grad()
    def speculative_decode_k(
        self,
        last_hidden: torch.Tensor,
        cache: HybridAgentCache,
        role: Optional[str] = None,
        draft_k: Optional[int] = None,
        grammar_masker: Optional[JSONActionGrammarMasker] = None,
        use_ttt: bool = False,
    ) -> Tuple[List[int], torch.Tensor, torch.Tensor]:
        """Returns (accepted_ids, next_hidden, per_step_pre_hiddens [1, len(accepted), D])."""
        k_steps = draft_k or self.cfg.speculative_draft_k
        base_step = grammar_masker.step if grammar_masker is not None else 0

        logits_1 = self.lm_head(last_hidden)
        if grammar_masker is not None:
            logits_1 = grammar_masker.mask_logits(logits_1, step_override=base_step)
        t1 = logits_1.argmax(dim=-1, keepdim=True)

        draft_tokens = [t1]
        cur_hidden = last_hidden
        cur_tok = t1
        for offset in range(1, k_steps):
            cur_emb = self.tok_emb(cur_tok.squeeze(1))
            cur_hidden = self.eagle_draft(cur_hidden, cur_emb)
            d_logits = self.lm_head(cur_hidden)
            if grammar_masker is not None:
                d_logits = grammar_masker.mask_logits(d_logits, step_override=base_step + offset)
            cur_tok = d_logits.argmax(dim=-1, keepdim=True)
            draft_tokens.append(cur_tok)

        draft_seq = torch.cat(draft_tokens, dim=1)
        snap = cache.snapshot()
        verify_out = self.forward(
            input_ids=draft_seq, role=role, cache=cache, force_think_steps=0, use_ttt=use_ttt
        )

        accepted_ids = [int(t1.item())]
        for idx in range(k_steps - 1):
            v_logits = verify_out.logits[:, idx, :]
            if grammar_masker is not None:
                v_logits = grammar_masker.mask_logits(v_logits, step_override=base_step + idx + 1)
            verified_next = int(v_logits.argmax(dim=-1).item())
            if verified_next == int(draft_tokens[idx + 1].item()):
                accepted_ids.append(verified_next)
            else:
                break

        if grammar_masker is not None:
            grammar_masker.advance(len(accepted_ids))

        if len(accepted_ids) == k_steps:
            pre_hiddens = torch.cat(
                [last_hidden.unsqueeze(1), verify_out.hidden_states[:, :-1, :]], dim=1
            )
            return accepted_ids, verify_out.hidden_states[:, -1, :], pre_hiddens

        cache.restore(snap)
        accepted_tensor = torch.tensor([accepted_ids], device=last_hidden.device, dtype=torch.long)
        replay_out = self.forward(
            input_ids=accepted_tensor, role=role, cache=cache, force_think_steps=0, use_ttt=use_ttt
        )
        if len(accepted_ids) > 1:
            pre_hiddens = torch.cat(
                [last_hidden.unsqueeze(1), replay_out.hidden_states[:, :-1, :]], dim=1
            )
        else:
            pre_hiddens = last_hidden.unsqueeze(1)
        return accepted_ids, replay_out.hidden_states[:, -1, :], pre_hiddens

    @torch.no_grad()
    def speculative_decode_tree(
        self,
        last_hidden: torch.Tensor,
        cache: HybridAgentCache,
        role: Optional[str] = None,
        draft_k: Optional[int] = None,
        tree_width: Optional[int] = None,
        grammar_masker: Optional[JSONActionGrammarMasker] = None,
        use_ttt: bool = False,
    ) -> Tuple[List[int], torch.Tensor, int, torch.Tensor]:
        """
        EAGLE-3-style Multi-Branch Speculative Tree Verification.
        Returns: (accepted_ids, next_hidden, branches_evaluated, per_step_pre_hiddens)
        """
        k_steps = draft_k or self.cfg.speculative_draft_k
        width = max(1, tree_width or self.cfg.speculative_tree_width)
        if k_steps <= 1 or width == 1:
            acc, h, pre_h = self.speculative_decode_k(
                last_hidden, cache, role=role, draft_k=k_steps, grammar_masker=grammar_masker, use_ttt=use_ttt
            )
            return acc, h, 1, pre_h

        base_step = grammar_masker.step if grammar_masker is not None else 0
        logits_1 = self.lm_head(last_hidden)
        if grammar_masker is not None:
            logits_1 = grammar_masker.mask_logits(logits_1, step_override=base_step)
        t1 = logits_1.argmax(dim=-1, keepdim=True)

        h_after_1 = self.eagle_draft(last_hidden, self.tok_emb(t1.squeeze(1)))
        d_logits_2 = self.lm_head(h_after_1)
        if grammar_masker is not None:
            d_logits_2 = grammar_masker.mask_logits(d_logits_2, step_override=base_step + 1)

        valid_count = int(torch.isfinite(d_logits_2).sum().item())
        eff_width = max(1, min(width, valid_count))
        top_t2 = torch.topk(d_logits_2, k=eff_width, dim=-1).indices[0]

        branches: List[List[int]] = []
        for w_idx in range(eff_width):
            seq = [int(t1.item()), int(top_t2[w_idx].item())]
            cur_h = h_after_1
            cur_tok = top_t2[w_idx].view(1, 1)
            for offset in range(2, k_steps):
                cur_h = self.eagle_draft(cur_h, self.tok_emb(cur_tok.squeeze(1)))
                dl = self.lm_head(cur_h)
                if grammar_masker is not None:
                    dl = grammar_masker.mask_logits(dl, step_override=base_step + offset)
                cur_tok = dl.argmax(dim=-1, keepdim=True)
                seq.append(int(cur_tok.item()))
            branches.append(seq)

        snap = cache.snapshot()
        best_accepted = [int(t1.item())]
        best_hidden: Optional[torch.Tensor] = None
        best_all_hiddens: Optional[torch.Tensor] = None
        best_full_match_cache: Optional[HybridAgentCache] = None

        for seq in branches:
            branch_cache = cache.fork() if cache.is_fork else cache
            if branch_cache is cache:
                cache.restore(snap)
            seq_t = torch.tensor([seq], device=last_hidden.device, dtype=torch.long)
            v_out = self.forward(
                input_ids=seq_t, role=role, cache=branch_cache, force_think_steps=0, use_ttt=use_ttt
            )
            acc = [seq[0]]
            for idx in range(len(seq) - 1):
                vl = v_out.logits[:, idx, :]
                if grammar_masker is not None:
                    vl = grammar_masker.mask_logits(vl, step_override=base_step + idx + 1)
                ver_next = int(vl.argmax(dim=-1).item())
                if ver_next == seq[idx + 1]:
                    acc.append(ver_next)
                else:
                    break
            if len(acc) > len(best_accepted) or best_hidden is None:
                best_accepted = acc
                best_hidden = v_out.hidden_states[:, len(acc) - 1, :]
                best_all_hiddens = v_out.hidden_states[:, : len(acc), :]
                if len(acc) == len(seq):
                    best_full_match_cache = branch_cache
                    break

        if grammar_masker is not None:
            grammar_masker.advance(len(best_accepted))

        if best_full_match_cache is cache and best_hidden is not None and best_all_hiddens is not None:
            pre_h = torch.cat([last_hidden.unsqueeze(1), best_all_hiddens[:, :-1, :]], dim=1)
            return best_accepted, best_hidden, len(branches), pre_h

        cache.restore(snap)
        acc_t = torch.tensor([best_accepted], device=last_hidden.device, dtype=torch.long)
        replay_out = self.forward(
            input_ids=acc_t, role=role, cache=cache, force_think_steps=0, use_ttt=use_ttt
        )
        if len(best_accepted) > 1:
            pre_h = torch.cat([last_hidden.unsqueeze(1), replay_out.hidden_states[:, :-1, :]], dim=1)
        else:
            pre_h = last_hidden.unsqueeze(1)
        return best_accepted, replay_out.hidden_states[:, -1, :], len(branches), pre_h

    @torch.no_grad()
    def generate_json_action(
        self,
        prompt_ids: torch.Tensor,
        tokenizer: VexelActionTokenizer,
        cache: HybridAgentCache,
        role: str = "gui_grounder",
        allowed_targets: Optional[List[str]] = None,
        allowed_actions: Optional[List[str]] = None,
        frame: Optional[torch.Tensor] = None,
        use_tree_speculation: bool = True,
        use_ttt: bool = False,
        ensure_action_delimiter: bool = True,
    ) -> Tuple[str, List[int], torch.Tensor, torch.Tensor, float, float, float, Optional[Tuple[float, float]]]:
        """
        Autonomously decodes a 100% schema-valid JSON action string using
        EAGLE-3 Tree Speculative Decoding + Finite-State JSON Grammar Masking.
        - Fixes Bug #1: Captures `target_entropy` at EXACT grammar step 3 (right
          before selecting the UI target token).
        - Fixes Bug #2: Ensures the prompt ends with the unified `<action>` token.
        - Computes coordinate-free `grounded_xy` when `frame` is provided.
        Returns: (json_str, tok_ids, pred_vis, pred_delta, mu_val, sigma_unc, step3_target_entropy, grounded_xy)
        """
        prompt_ids = to_device(prompt_ids, self.device)  # type: ignore[assignment]
        frame = to_device(frame, self.device)
        if ensure_action_delimiter and int(prompt_ids[0, -1].item()) != tokenizer.action_id:
            delim = torch.tensor([[tokenizer.action_id]], device=self.device, dtype=torch.long)
            prompt_ids = torch.cat([prompt_ids, delim], dim=1)

        masker = JSONActionGrammarMasker(
            tokenizer, allowed_targets=allowed_targets, allowed_actions=allowed_actions
        )
        out = self.forward(
            input_ids=prompt_ids,
            frame=frame,
            visual_token_budget=24 if frame is not None else None,
            role=role,
            cache=cache,
            force_think_steps=0,
            use_ttt=use_ttt,
        )
        cur_hidden = out.hidden_states[:, -1, :]
        grounded_xy: Optional[Tuple[float, float]] = None
        if out.grounded_xy is not None:
            grounded_xy = (float(out.grounded_xy[0, 0].item()), float(out.grounded_xy[0, 1].item()))

        generated: List[int] = []
        step3_entropy: Optional[float] = None

        while masker.step <= 5 and len(generated) < 8:
            step_start = masker.step
            k_rem = min(self.cfg.speculative_draft_k, 6 - step_start)
            if use_tree_speculation:
                accepted, cur_hidden, _, pre_hiddens = self.speculative_decode_tree(
                    cur_hidden, cache=cache, role=role, draft_k=k_rem, grammar_masker=masker, use_ttt=use_ttt
                )
            else:
                accepted, cur_hidden, pre_hiddens = self.speculative_decode_k(
                    cur_hidden, cache=cache, role=role, draft_k=k_rem, grammar_masker=masker, use_ttt=use_ttt
                )

            # Bug #1 fix: capture exact target entropy at grammar step 3!
            if step3_entropy is None and step_start <= 3 < step_start + len(accepted):
                offset = 3 - step_start
                h_at_step3 = pre_hiddens[:, offset, :]
                step3_entropy = self.compute_action_entropy(
                    self.lm_head(h_at_step3), allowed_ids=masker.allowed_ids_for_step(3)
                )

            generated.extend(accepted)
            if tokenizer.eos_id in accepted:
                break

        if step3_entropy is None:
            step3_entropy = self.compute_action_entropy(
                self.lm_head(cur_hidden), allowed_ids=masker.allowed_ids_for_step(3)
            )

        action_str = tokenizer.decode(generated)
        pred_next_vis = self.world_model_head(cur_hidden)
        pred_vis_delta = self.world_delta_head(cur_hidden)
        val_score = float(self.value_head(cur_hidden).mean().item())
        unc_score = float(self.value_uncertainty_head(cur_hidden).mean().item())
        return (
            action_str,
            generated,
            pred_next_vis,
            pred_vis_delta,
            val_score,
            unc_score,
            step3_entropy,
            grounded_xy,
        )


VexelV8Model = VexelV9Model
VexelV8Output = VexelV9Output
VexelV7Model = VexelV9Model
VexelV7Output = VexelV9Output
VexelV6Model = VexelV9Model
VexelV6Output = VexelV9Output
