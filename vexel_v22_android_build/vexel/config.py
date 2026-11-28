"""Configuration presets for Vexel-1.5B v9 (Vexel-Synapse Production Release)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class VexelV9Config:
    # Core backbone dimensions (1.5B production default)
    vocab_size: int = 32000
    d_model: int = 2048
    n_heads: int = 16
    delta_heads: int = 16              # Heads for Gated DeltaNet-2 recurrent layers
    delta_conv_kernel: int = 4         # Short causal depthwise conv kernel
    delta_chunk_size: int = 16         # Chunk size C for chunkwise parallel WY solver
    kv_latent_dim: int = 256           # 8x compressed MLA latent dim
    n_layers: int = 24
    mlp_ratio: float = 2.75            # SwiGLU hidden ratio
    mla_every: int = 4                 # 3:1 ratio -> 75% Gated DeltaNet-2, 25% MLA

    # Long-context & YaRN RoPE scaling (128K-256K tokens)
    base_seq_len: int = 8192
    max_seq_len: int = 131072
    rope_base: float = 10000.0
    yarn_scale: float = 16.0
    attention_sink_tokens: int = 16    # Layer-0 pinned sink tokens
    mla_active_window: int = 16384     # Max MLA cache window before sink-preserving eviction
    quantize_kv_int8: bool = True      # Symmetric INT8 quantization for MLA latent KV cache

    # Elastic Foveated Vision Encoder
    image_size: int = 224
    coarse_patch_size: int = 28        # 8x8 = 64 coarse tokens
    roi_size: int = 112
    roi_patch_size: int = 14           # 8x8 = 64 sharp ROI tokens
    motion_threshold: float = 0.015
    auto_zoom_threshold: float = 0.65
    elastic_min_visual_tokens: int = 16

    # Multi-tier LoRA adapters (Sub-Agents + Micro-Agents + Ephemeral aTTT Plasticity)
    subagent_roles: Tuple[str, ...] = (
        "gui_grounder",
        "code_runner",
        "doc_ocr",
        "research_analyst",
    )
    microagent_roles: Tuple[str, ...] = (
        "ui_bbox_verifier",
        "json_repair",
        "safety_auditor",
        "context_compactor",
    )
    ttt_role: str = "ephemeral_ttt"
    subagent_lora_rank: int = 8
    microagent_lora_rank: int = 2
    ttt_lora_rank: int = 2
    lora_alpha: float = 16.0
    qat_int4: bool = False

    # Fast Inference: Tree-Attention Speculative Decoding + Dynamic Early-Exit
    max_think_steps: int = 3
    think_threshold: float = 0.55
    speculative_draft_k: int = 3
    speculative_tree_width: int = 2
    early_exit_layer: int = 12
    early_exit_threshold: float = 0.92

    # NPCD v3: Risk-Aware UCB/LCB Dreaming + Replay-Buffered WorldAgen aTTT + Sleep Consolidation
    dream_branch_factor: int = 3
    dream_depth: int = 2
    dream_discount: float = 0.85
    dream_confidence_threshold: float = 0.35
    dream_risk_aversion: float = 0.50
    dream_regret_prune_margin: float = 0.25
    ttt_novelty_threshold: float = 0.15
    ttt_lr: float = 5e-3
    ttt_replay_capacity: int = 16
    ttt_consolidation_ema: float = 0.10
    ttt_min_consolidation_reward: float = 0.70
    world_delta_temperature: float = 0.10

    # Multi-Agent Spawning & KV-Cache Integrity Guard
    max_spawn_depth: int = 3
    max_kv_norm_bound: float = 500.0
    latent_handoff_min_prefix: int = 4

    @property
    def all_roles(self) -> Tuple[str, ...]:
        return self.subagent_roles + self.microagent_roles + (self.ttt_role,)

    def role_rank(self, role: str) -> int:
        if role == self.ttt_role:
            return self.ttt_lora_rank
        if role in self.microagent_roles:
            return self.microagent_lora_rank
        return self.subagent_lora_rank

    @classmethod
    def production_1_5b_128k(cls, qat_int4: bool = True) -> "VexelV9Config":
        return cls(qat_int4=qat_int4)

    @classmethod
    def tiny_test_preset(cls, qat_int4: bool = False) -> "VexelV9Config":
        return cls(
            vocab_size=512,
            d_model=128,
            n_heads=4,
            delta_heads=4,
            delta_conv_kernel=4,
            delta_chunk_size=8,
            kv_latent_dim=32,
            n_layers=8,
            mlp_ratio=2.0,
            mla_every=4,
            base_seq_len=64,
            max_seq_len=1024,
            yarn_scale=16.0,
            attention_sink_tokens=4,
            mla_active_window=64,
            quantize_kv_int8=True,
            subagent_lora_rank=4,
            microagent_lora_rank=2,
            ttt_lora_rank=2,
            lora_alpha=8.0,
            qat_int4=qat_int4,
            speculative_draft_k=3,
            speculative_tree_width=2,
            early_exit_layer=4,
            early_exit_threshold=0.92,
        )


VexelV8Config = VexelV9Config
VexelV7Config = VexelV9Config
VexelV6Config = VexelV9Config
