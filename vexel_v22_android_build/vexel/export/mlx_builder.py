"""
Runtime-Honest Apple Silicon MLX 4-Bit Safetensors Builder for Vexel-1.5B v6 (macOS):
- Implements exact MLX affine 4-bit packing (MLX-005..MLX-008 spec):
    * `.weight`: uint32 shape `[..., K * 4 / 32]` (8 nibbles per uint32 word)
    * `.scales`: float16 shape `[..., K / group_size]`
    * `.biases`: float16 shape `[..., K / group_size]`
- Writes spec-compliant `.safetensors` binary files directly (zero external deps)
  plus `model.safetensors.index.json` and `config.json` with `quantization` metadata.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from ..model import VexelV9Model

NP_TO_SAFETENSORS_DTYPE = {
    np.dtype("float32"): "F32",
    np.dtype("float16"): "F16",
    np.dtype("uint32"): "U32",
    np.dtype("int32"): "I32",
    np.dtype("int8"): "I8",
    np.dtype("uint8"): "U8",
}


def quantize_mlx_uint32_4bit(
    weight: np.ndarray, group_size: int = 64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Apple MLX `mx.quantize(..., group_size=64, bits=4, mode='affine')` packing.
    Input: weight [..., K] where K % group_size == 0.
    Returns:
      - packed_u32: uint32 [..., K // 8] (8x 4-bit values per uint32)
      - scales: float16 [..., K // group_size]
      - biases: float16 [..., K // group_size]
    """
    w = weight.astype(np.float32)
    *lead, k = w.shape
    if k % group_size != 0:
        raise ValueError(f"Last dim K={k} must be divisible by group_size={group_size}")

    groups = w.reshape(*lead, k // group_size, group_size)
    g_min = groups.min(axis=-1, keepdims=True)
    g_max = groups.max(axis=-1, keepdims=True)
    scales = np.maximum((g_max - g_min) / 15.0, 1e-6)
    q = np.clip(np.round((groups - g_min) / scales), 0, 15).astype(np.uint32)

    # Pack 8 consecutive 4-bit values into 1 uint32 word (little-endian bit shifts)
    q_words = q.reshape(*lead, k // 8, 8)
    packed = np.zeros((*lead, k // 8), dtype=np.uint32)
    for bit_idx in range(8):
        packed |= q_words[..., bit_idx] << np.uint32(bit_idx * 4)

    return (
        packed,
        scales.squeeze(-1).astype(np.float16),
        g_min.squeeze(-1).astype(np.float16),
    )


def dequantize_mlx_uint32_4bit(
    packed: np.ndarray, scales: np.ndarray, biases: np.ndarray, group_size: int = 64
) -> np.ndarray:
    """Exact inverse of `quantize_mlx_uint32_4bit` matching MLX affine dequantization."""
    *lead, w_cols = packed.shape
    k = w_cols * 8
    unpacked = np.empty((*lead, w_cols, 8), dtype=np.float32)
    for bit_idx in range(8):
        unpacked[..., bit_idx] = ((packed >> np.uint32(bit_idx * 4)) & np.uint32(0xF)).astype(np.float32)
    groups = unpacked.reshape(*lead, k // group_size, group_size)
    restored = groups * scales.astype(np.float32)[..., None] + biases.astype(np.float32)[..., None]
    return restored.reshape(*lead, k)


def write_safetensors(path: Path, tensors: Dict[str, np.ndarray], metadata: Dict[str, str] | None = None) -> Path:
    """Writes a spec-compliant Hugging Face / MLX `.safetensors` binary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header_dict: Dict[str, Any] = {}
    if metadata is not None:
        header_dict["__metadata__"] = metadata

    raw_chunks = []
    offset = 0
    for name, arr in tensors.items():
        c_arr = np.ascontiguousarray(arr)
        raw = c_arr.tobytes()
        header_dict[name] = {
            "dtype": NP_TO_SAFETENSORS_DTYPE[c_arr.dtype],
            "shape": list(c_arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        raw_chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in raw_chunks:
            f.write(chunk)
    return path


def inspect_safetensors_header(path: Path) -> Dict[str, Any]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(header_len).decode("utf-8"))


def build_mlx_artifacts(model: VexelV9Model, output_dir: Path, group_size: int = 64) -> Dict[str, Any]:
    mlx_dir = output_dir / "mlx_macos"
    adapters_dir = mlx_dir / "adapters"
    mlx_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir.mkdir(parents=True, exist_ok=True)

    base_tensors: Dict[str, np.ndarray] = {}
    role_tensors: Dict[str, Dict[str, np.ndarray]] = {r: {} for r in model.cfg.all_roles}
    quantized_count = 0

    for name, tensor in model.state_dict().items():
        matched = None
        for r in model.cfg.all_roles:
            if f".adapters.{r}." in name:
                matched = r
                break
        arr = tensor.detach().cpu().numpy()
        if matched is not None:
            role_tensors[matched][name] = arr.astype(np.float16)
        elif arr.ndim == 2 and arr.shape[-1] % group_size == 0 and not name.startswith("vision."):
            stem = name[:-7] if name.endswith(".weight") else name
            packed, scales, biases = quantize_mlx_uint32_4bit(arr, group_size=group_size)
            base_tensors[f"{stem}.weight"] = packed
            base_tensors[f"{stem}.scales"] = scales
            base_tensors[f"{stem}.biases"] = biases
            quantized_count += 1
        else:
            base_tensors[name] = arr.astype(np.float16)

    st_path = write_safetensors(
        mlx_dir / "model.safetensors",
        base_tensors,
        metadata={"format": "mlx", "model": "Vexel-1.5B-v20-Synapse"},
    )
    weight_map = {k: "model.safetensors" for k in base_tensors}
    (mlx_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": st_path.stat().st_size}, "weight_map": weight_map}, indent=2)
    )

    adapter_files: Dict[str, str] = {}
    for role, arrays in role_tensors.items():
        ap = write_safetensors(adapters_dir / f"adapter_{role}.safetensors", arrays, metadata={"role": role})
        adapter_files[role] = ap.name

    mlx_cfg = {
        "model_type": "vexel_synapse_v20",
        "quantization": {"group_size": group_size, "bits": 4, "mode": "affine"},
        "d_model": model.cfg.d_model,
        "n_layers": model.cfg.n_layers,
        "n_heads": model.cfg.n_heads,
        "kv_latent_dim": model.cfg.kv_latent_dim,
        "mla_every": model.cfg.mla_every,
        "adapters": adapter_files,
        "macos_wired_memory_tip": "sudo sysctl iogpu.wired_limit_mb=4096",
    }
    (mlx_dir / "config.json").write_text(json.dumps(mlx_cfg, indent=2))

    return {
        "mlx_safetensors": str(st_path),
        "quantized_linear_count": quantized_count,
        "mlx_size_kb": round(st_path.stat().st_size / 1024.0, 2),
        "adapters": adapter_files,
    }
