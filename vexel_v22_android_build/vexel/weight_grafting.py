"""
Pretrained Open-Weight Backbone Grafting Loader for Vexel-1.5B v7:
Warm-starts Vexel-1.5B from open-weight 2026 edge backbones (Qwen3.5 / Gemma-4-E2B)
stored in Hugging Face `.safetensors` format:
  - Maps `model.embed_tokens.weight`, `lm_head.weight`, `model.norm.weight`
  - Maps `q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` into Vexel's
    `QuantizedMicroLoRALinear.base.weight`
  - Uses truncated SVD to compress standard pretrained `(k_proj, v_proj)` weights
    into Vexel's Compressed MLA `(kv_down, k_up, v_up)` layers cleanly!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from .attention import CompressedMLABlock, GatedDeltaNet2Block
from .export.mlx_builder import inspect_safetensors_header, write_safetensors
from .model import VexelV9Model


@dataclass
class GraftingReport:
    source_arch: str
    tensors_grafted: int
    mla_svd_layers_compressed: int
    skipped_keys: List[str]


def load_safetensors_dict(path: Path) -> Dict[str, torch.Tensor]:
    """Zero-dependency `.safetensors` reader returning PyTorch float32 tensors."""
    header = inspect_safetensors_header(path)
    import struct

    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        data_start = 8 + header_len
        dtype_map = {
            "F32": np.float32,
            "F16": np.float16,
            "I8": np.int8,
            "U8": np.uint8,
            "U32": np.uint32,
            "I32": np.int32,
        }
        tensors: Dict[str, torch.Tensor] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            arr = np.frombuffer(raw, dtype=dtype_map[meta["dtype"]]).reshape(meta["shape"]).copy()
            tensors[name] = torch.from_numpy(arr).to(torch.float32)
    return tensors


@torch.no_grad()
def _svd_graft_kv_to_mla(
    k_weight: torch.Tensor,   # [D, D]
    v_weight: torch.Tensor,   # [D, D]
    mla_block: CompressedMLABlock,
) -> None:
    """
    Compresses concatenated pretrained [K_proj; V_proj] ([2D, D]) into Vexel's
    Compressed MLA `(kv_down [d_c, D], k_up [D, d_c], v_up [D, d_c])` via SVD:
      [K; V] ≈ U_r @ S_r @ V_r^T  =>  kv_down = V_r^T,  [k_up; v_up] = U_r @ S_r
    """
    d_c = mla_block.kv_down.weight.shape[0]
    kv_cat = torch.cat([k_weight, v_weight], dim=0)  # [2D, D]
    U, S, Vh = torch.linalg.svd(kv_cat, full_matrices=False)
    U_r = U[:, :d_c] * S[:d_c].unsqueeze(0)          # [2D, d_c]
    Vh_r = Vh[:d_c, :]                               # [d_c, D]

    d = k_weight.shape[0]
    mla_block.kv_down.weight.copy_(Vh_r)
    mla_block.k_up.weight.copy_(U_r[:d, :])
    mla_block.v_up.weight.copy_(U_r[d:, :])


@torch.no_grad()
def graft_pretrained_weights(
    model: VexelV9Model,
    hf_state: Dict[str, torch.Tensor],
    source_arch: str = "qwen35",
) -> GraftingReport:
    """Grafts Hugging Face Qwen3.5 / Gemma-4-E2B weights into a VexelV9Model."""
    grafted = 0
    svd_layers = 0
    skipped: List[str] = []

    def _copy_if_match(dst: torch.Tensor, key: str) -> bool:
        nonlocal grafted
        if key in hf_state and tuple(hf_state[key].shape) == tuple(dst.shape):
            dst.copy_(hf_state[key].to(dst.dtype))
            grafted += 1
            return True
        if key in hf_state:
            skipped.append(f"{key}:shape_mismatch")
        return False

    _copy_if_match(model.tok_emb.weight, "model.embed_tokens.weight")
    _copy_if_match(model.lm_head.weight, "lm_head.weight")
    _copy_if_match(model.final_norm.weight, "model.norm.weight")

    for idx, layer in enumerate(model.layers):
        p = f"model.layers.{idx}"
        _copy_if_match(layer.norm1.weight, f"{p}.input_layernorm.weight")
        _copy_if_match(layer.norm2.weight, f"{p}.post_attention_layernorm.weight")
        _copy_if_match(layer.q_proj.base.weight, f"{p}.self_attn.q_proj.weight")
        _copy_if_match(layer.o_proj.base.weight, f"{p}.self_attn.o_proj.weight")
        _copy_if_match(layer.mlp.w_gate.base.weight, f"{p}.mlp.gate_proj.weight")
        _copy_if_match(layer.mlp.w_up.base.weight, f"{p}.mlp.up_proj.weight")
        _copy_if_match(layer.mlp.w_down.base.weight, f"{p}.mlp.down_proj.weight")

        if isinstance(layer, GatedDeltaNet2Block):
            _copy_if_match(layer.k_proj.weight, f"{p}.self_attn.k_proj.weight")
            _copy_if_match(layer.v_proj.weight, f"{p}.self_attn.v_proj.weight")
        elif isinstance(layer, CompressedMLABlock):
            k_key = f"{p}.self_attn.k_proj.weight"
            v_key = f"{p}.self_attn.v_proj.weight"
            if k_key in hf_state and v_key in hf_state:
                kw, vw = hf_state[k_key], hf_state[v_key]
                if kw.shape == (model.cfg.d_model, model.cfg.d_model) and vw.shape == kw.shape:
                    _svd_graft_kv_to_mla(kw, vw, layer)
                    grafted += 3
                    svd_layers += 1

    return GraftingReport(
        source_arch=source_arch,
        tensors_grafted=grafted,
        mla_svd_layers_compressed=svd_layers,
        skipped_keys=skipped,
    )


def create_synthetic_hf_checkpoint(
    cfg_d_model: int,
    cfg_vocab_size: int,
    cfg_n_layers: int,
    cfg_mlp_hidden: int,
    output_path: Path,
    arch: str = "qwen35",
) -> Path:
    """Generates a valid Hugging Face Qwen3.5/Gemma-4-style `.safetensors` checkpoint for CI."""
    rng = np.random.default_rng(123)
    tensors: Dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.normal(0, 0.02, (cfg_vocab_size, cfg_d_model)).astype(np.float32),
        "lm_head.weight": rng.normal(0, 0.02, (cfg_vocab_size, cfg_d_model)).astype(np.float32),
        "model.norm.weight": np.ones((cfg_d_model,), dtype=np.float32),
    }
    for i in range(cfg_n_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = np.ones((cfg_d_model,), dtype=np.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = np.ones((cfg_d_model,), dtype=np.float32)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            tensors[f"{p}.self_attn.{proj}.weight"] = rng.normal(0, 0.02, (cfg_d_model, cfg_d_model)).astype(np.float32)
        tensors[f"{p}.mlp.gate_proj.weight"] = rng.normal(0, 0.02, (cfg_mlp_hidden, cfg_d_model)).astype(np.float32)
        tensors[f"{p}.mlp.up_proj.weight"] = rng.normal(0, 0.02, (cfg_mlp_hidden, cfg_d_model)).astype(np.float32)
        tensors[f"{p}.mlp.down_proj.weight"] = rng.normal(0, 0.02, (cfg_d_model, cfg_mlp_hidden)).astype(np.float32)
    return write_safetensors(output_path, tensors, metadata={"arch": arch})
