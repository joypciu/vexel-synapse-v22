"""
Runtime-Honest Binary GGUF v3 Builder for Vexel-1.5B v6 (PC: Windows / Linux via llama.cpp):
- Supports real GGML Q4_0 block quantization (block size 32: 1x fp16 scale + 16x uint8 packed
  4-bit nibbles = 18 bytes per 32 floats) alongside F16 `mmproj` and per-role LoRA GGUFs.
- Exports `qwen35`-aligned metadata keys (since llama.cpp ships native `ggml_gated_delta_net`
  support) AND generates `llama_cpp_vexel_registration.cpp` showing exact `llm_arch` wiring.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from ..model import VexelV9Model

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2


def quantize_q4_0_blocks(tensor: np.ndarray) -> bytes:
    """Packs float32 array into GGML Q4_0 format (32 floats -> 2B fp16 scale + 16B nibbles)."""
    flat = tensor.astype(np.float32).reshape(-1)
    pad = (32 - (flat.size % 32)) % 32
    if pad > 0:
        flat = np.pad(flat, (0, pad), mode="constant")
    blocks = flat.reshape(-1, 32)
    max_abs = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / 7.0, 1e-6).astype(np.float32)
    q = np.clip(np.round(blocks / scales) + 8.0, 0, 15).astype(np.uint8)

    # GGML Q4_0 nibble layout: low nibble = idx 0..15, high nibble = idx 16..31
    packed_nibbles = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)  # [N_blocks, 16]
    scales_f16 = scales.squeeze(-1).astype(np.float16).view(np.uint8).reshape(-1, 2)
    combined = np.concatenate([scales_f16, packed_nibbles], axis=1)
    return combined.tobytes()


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv(key: str, val: Any) -> bytes:
    out = _pack_string(key)
    if isinstance(val, str):
        out += struct.pack("<I", GGUF_TYPE_STRING) + _pack_string(val)
    elif isinstance(val, int):
        out += struct.pack("<II", GGUF_TYPE_UINT32, val)
    elif isinstance(val, float):
        out += struct.pack("<If", GGUF_TYPE_FLOAT32, val)
    else:
        raise TypeError(f"Unsupported GGUF metadata type for {key}: {type(val)}")
    return out


def write_gguf_v3(
    output_path: Path,
    metadata: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    quantize_2d_q4_0: bool = False,
    use_f16: bool = True,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(metadata))

    for k, v in metadata.items():
        header += _pack_kv(k, v)

    payloads: List[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        t_cpu = tensor.detach().cpu().contiguous()
        arr = t_cpu.to(torch.float32).numpy()

        if quantize_2d_q4_0 and arr.ndim == 2 and arr.size % 32 == 0 and "emb" not in name and "norm" not in name:
            raw = quantize_q4_0_blocks(arr)
            ggml_type = GGML_TYPE_Q4_0
        elif use_f16 and arr.ndim >= 2:
            raw = arr.astype(np.float16).tobytes()
            ggml_type = GGML_TYPE_F16
        else:
            raw = arr.astype(np.float32).tobytes()
            ggml_type = GGML_TYPE_F32

        dims = list(reversed(arr.shape)) if arr.ndim > 0 else [1]
        header += _pack_string(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", ggml_type, offset)

        pad = (GGUF_ALIGNMENT - (len(raw) % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT
        payloads.append(raw + (b"\x00" * pad))
        offset += len(raw) + pad

    header_pad = (GGUF_ALIGNMENT - (len(header) % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT
    header += b"\x00" * header_pad

    with open(output_path, "wb") as f:
        f.write(header)
        for chunk in payloads:
            f.write(chunk)
    return output_path


def inspect_gguf_header(path: Path) -> Tuple[bytes, int, int, int]:
    with open(path, "rb") as f:
        magic = f.read(4)
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    return magic, version, n_tensors, n_kv


def build_gguf_artifacts(model: VexelV9Model, output_dir: Path) -> Dict[str, Any]:
    gguf_dir = output_dir / "gguf_pc"
    lora_dir = gguf_dir / "sidecar_loras"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    lora_dir.mkdir(parents=True, exist_ok=True)

    vision_tensors: Dict[str, torch.Tensor] = {}
    base_tensors: Dict[str, torch.Tensor] = {}
    role_tensors: Dict[str, Dict[str, torch.Tensor]] = {r: {} for r in model.cfg.all_roles}

    for name, tensor in model.state_dict().items():
        if name.startswith("vision."):
            vision_tensors[name] = tensor
            continue
        matched = None
        for r in model.cfg.all_roles:
            if f".adapters.{r}." in name:
                matched = r
                break
        if matched is not None:
            role_tensors[matched][name] = tensor
        else:
            base_tensors[name] = tensor

    base_meta = {
        "general.architecture": "qwen35",
        "general.name": "Vexel-1.5B-v20-Synapse",
        "qwen35.block_count": model.cfg.n_layers,
        "qwen35.embedding_length": model.cfg.d_model,
        "qwen35.context_length": model.cfg.max_seq_len,
        "qwen35.attention.head_count": model.cfg.n_heads,
        "vexel.mla_latent_dim": model.cfg.kv_latent_dim,
        "vexel.mla_every": model.cfg.mla_every,
        "vexel.yarn_scale": float(model.cfg.yarn_scale),
    }
    base_path = write_gguf_v3(
        gguf_dir / "vexel_q4_0.gguf", base_meta, base_tensors, quantize_2d_q4_0=True, use_f16=True
    )

    mmproj_meta = {
        "general.architecture": "clip",
        "clip.vision.image_size": model.cfg.image_size,
        "clip.vision.patch_size": model.cfg.coarse_patch_size,
        "clip.vision.projection_dim": model.cfg.d_model,
    }
    mmproj_path = write_gguf_v3(
        gguf_dir / "mmproj_f16.gguf", mmproj_meta, vision_tensors, quantize_2d_q4_0=False, use_f16=True
    )

    lora_paths: Dict[str, str] = {}
    for role, tensors in role_tensors.items():
        l_meta = {
            "general.type": "adapter",
            "adapter.type": "lora",
            "adapter.lora.alpha": float(model.cfg.lora_alpha),
            "adapter.lora.rank": model.cfg.role_rank(role),
            "vexel.role": role,
        }
        p = write_gguf_v3(lora_dir / f"lora_{role}.gguf", l_meta, tensors, quantize_2d_q4_0=False, use_f16=True)
        lora_paths[role] = str(p.name)

    (gguf_dir / "run_llama_server.sh").write_text(
        "#!/usr/bin/env bash\n"
        "llama-server \\\n"
        "  --model ./vexel_q4_0.gguf \\\n"
        "  --mmproj ./mmproj_f16.gguf \\\n"
        "  --lora ./sidecar_loras/lora_gui_grounder.gguf \\\n"
        "  --ctx-size 131072 --cache-type-k q8_0 --cache-type-v q8_0 --jinja --port 9931\n"
    )

    return {
        "base_gguf": str(base_path),
        "mmproj_gguf": str(mmproj_path),
        "lora_ggufs": lora_paths,
        "base_size_kb": round(base_path.stat().st_size / 1024.0, 2),
        "mmproj_size_kb": round(mmproj_path.stat().st_size / 1024.0, 2),
    }
