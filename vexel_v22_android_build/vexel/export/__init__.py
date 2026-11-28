"""Cross-platform export builders (GGUF v3 Q4_0, MLX uint32 safetensors, LiteRT-LM stateful)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from ..config import VexelV9Config
from ..model import VexelV9Model
from .executorch_builder import build_executorch_artifacts
from .gguf_builder import build_gguf_artifacts, inspect_gguf_header, quantize_q4_0_blocks, write_gguf_v3
from .litert_builder import VexelLiteRTStatefulDecode, VexelLiteRTStatefulPrefill, build_litert_artifacts
from .mlx_builder import (
    build_mlx_artifacts,
    dequantize_mlx_uint32_4bit,
    inspect_safetensors_header,
    quantize_mlx_uint32_4bit,
    write_safetensors,
)


def estimate_kv_cache_mb(cfg: VexelV9Config, seq_len: int) -> Dict[str, float]:
    head_dim = cfg.d_model // cfg.n_heads
    n_mla = cfg.n_layers // cfg.mla_every
    n_delta = cfg.n_layers - n_mla

    baseline_kv_heads = max(1, cfg.n_heads // 4)
    baseline_bytes = cfg.n_layers * 2 * baseline_kv_heads * head_dim * seq_len * 2

    delta_bytes = n_delta * (
        cfg.delta_heads * (cfg.d_model // cfg.delta_heads) ** 2 * 2
        + cfg.d_model * (cfg.delta_conv_kernel - 1) * 2
    )
    effective_mla_len = min(seq_len, cfg.mla_active_window)
    mla_bytes_per_tok = cfg.kv_latent_dim * (1 if cfg.quantize_kv_int8 else 2) + (2 if cfg.quantize_kv_int8 else 0)
    mla_bytes_full = n_mla * seq_len * mla_bytes_per_tok
    mla_bytes_windowed = n_mla * effective_mla_len * mla_bytes_per_tok

    mb = 1024.0 * 1024.0
    return {
        "seq_len": float(seq_len),
        "baseline_gqa_fp16_mb": round(baseline_bytes / mb, 2),
        "vexel_full_mb": round((delta_bytes + mla_bytes_full) / mb, 2),
        "vexel_sink_windowed_mb": round((delta_bytes + mla_bytes_windowed) / mb, 2),
        "compression_ratio_vs_gqa": round(baseline_bytes / max(delta_bytes + mla_bytes_full, 1), 1),
    }


def export_all_platforms(model: VexelV9Model, output_dir: Path) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    gguf_info = build_gguf_artifacts(model, output_dir)
    mlx_info = build_mlx_artifacts(model, output_dir)
    litert_info = build_litert_artifacts(model, output_dir)
    et_info = build_executorch_artifacts(model, output_dir)

    summary = {
        "model": "Vexel-1.5B v21 (Vexel-Synapse Continuum)",
        "kv_estimates_1_5b": {
            "32k": estimate_kv_cache_mb(VexelV9Config.production_1_5b_128k(), 32768),
            "128k": estimate_kv_cache_mb(VexelV9Config.production_1_5b_128k(), 131072),
            "256k": estimate_kv_cache_mb(VexelV9Config.production_1_5b_128k(), 262144),
        },
        "pc_gguf": gguf_info,
        "macos_mlx": mlx_info,
        "android_litert": litert_info,
        "mobile_executorch": et_info,
    }
    (output_dir / "export_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


__all__ = [
    "estimate_kv_cache_mb", "quantize_q4_0_blocks", "write_gguf_v3", "inspect_gguf_header",
    "build_gguf_artifacts", "quantize_mlx_uint32_4bit", "dequantize_mlx_uint32_4bit",
    "write_safetensors", "inspect_safetensors_header", "build_mlx_artifacts",
    "VexelLiteRTStatefulPrefill", "VexelLiteRTStatefulDecode", "build_litert_artifacts",
    "build_executorch_artifacts", "export_all_platforms",
]
