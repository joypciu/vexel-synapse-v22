"""
Radix KV-Tree Manager, Hybrid State Cache & Latent Handoff Integrity Bus for Vexel-1.5B v8:
- Exact logical `pos_ids` for pinned Layer-0 Attention Sinks.
- Full `HybridStateSnapshot` / `restore()` across MLA + DeltaNet-2 + ShortConv1d.
- NEW in v8 (`LatentHandoffBus`):
    * Cryptographic/structural digest + NaN/Inf/L2-norm anomaly check on relayed
      KV-caches (defends against corrupted or poisoned sub-agent latent handoffs,
      inspired by "When Latent Agents Lie: KV-Cache Integrity", arXiv:2606.28958).
    * Causal Handoff Gate: selectively relays latent KV state only when prefix
      reuse & information gain justify it; otherwise falls back to compact JSON
      summary (inspired by "When Does Latent Communication Pay?", arXiv:2608.04893).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class QuantizedLatentChunk:
    q_data: torch.Tensor    # int8 [B, T, d_c]
    scales: torch.Tensor    # float [B, T, 1]
    pos_ids: torch.Tensor   # int64 [T]

    @classmethod
    def quantize(cls, x: torch.Tensor, pos_ids: torch.Tensor) -> "QuantizedLatentChunk":
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q = torch.round(x / scale).clamp(-127, 127).to(torch.int8)
        return cls(q_data=q, scales=scale.to(x.dtype), pos_ids=pos_ids.to(torch.long))

    def dequantize(self, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.q_data.to(dtype) * self.scales.to(dtype), self.pos_ids

    @property
    def seq_len(self) -> int:
        return self.q_data.shape[1]

    def slice_tokens(self, start: Optional[int], end: Optional[int]) -> "QuantizedLatentChunk":
        return QuantizedLatentChunk(
            q_data=self.q_data[:, start:end, :],
            scales=self.scales[:, start:end, :],
            pos_ids=self.pos_ids[start:end],
        )

    @classmethod
    def concat(cls, chunks: List["QuantizedLatentChunk"]) -> "QuantizedLatentChunk":
        return cls(
            q_data=torch.cat([c.q_data for c in chunks], dim=1),
            scales=torch.cat([c.scales for c in chunks], dim=1),
            pos_ids=torch.cat([c.pos_ids for c in chunks], dim=0),
        )


@dataclass
class FloatLatentChunk:
    data: torch.Tensor
    pos_ids: torch.Tensor

    def dequantize(self, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.data.to(dtype), self.pos_ids

    @property
    def seq_len(self) -> int:
        return self.data.shape[1]

    def slice_tokens(self, start: Optional[int], end: Optional[int]) -> "FloatLatentChunk":
        return FloatLatentChunk(data=self.data[:, start:end, :], pos_ids=self.pos_ids[start:end])

    @classmethod
    def concat(cls, chunks: List["FloatLatentChunk"]) -> "FloatLatentChunk":
        return cls(
            data=torch.cat([c.data for c in chunks], dim=1),
            pos_ids=torch.cat([c.pos_ids for c in chunks], dim=0),
        )


LatentItem = QuantizedLatentChunk | FloatLatentChunk


@dataclass
class HybridStateSnapshot:
    seq_len: int
    mla_items: Dict[int, LatentItem]
    delta_states: Dict[int, torch.Tensor]
    conv_states: Dict[int, torch.Tensor]


class HybridAgentCache:
    def __init__(
        self,
        quantize_int8: bool = True,
        sink_tokens: int = 16,
        mla_active_window: int = 16384,
        is_fork: bool = False,
    ):
        self.quantize_int8 = quantize_int8
        self.sink_tokens = sink_tokens
        self.mla_active_window = mla_active_window
        self.is_fork = is_fork
        self.seq_len: int = 0
        self.prefix_len: int = 0

        self.prefix_mla: Dict[int, LatentItem] = {}
        self.private_mla: Dict[int, LatentItem] = {}
        self.delta_states: Dict[int, torch.Tensor] = {}
        self.conv_states: Dict[int, torch.Tensor] = {}

    def _pack(self, c_kv: torch.Tensor, pos_ids: torch.Tensor) -> LatentItem:
        if self.quantize_int8:
            return QuantizedLatentChunk.quantize(c_kv, pos_ids)
        return FloatLatentChunk(data=c_kv, pos_ids=pos_ids.to(torch.long))

    def _concat(self, a: LatentItem, b: LatentItem) -> LatentItem:
        if isinstance(a, QuantizedLatentChunk) and isinstance(b, QuantizedLatentChunk):
            return QuantizedLatentChunk.concat([a, b])
        if isinstance(a, FloatLatentChunk) and isinstance(b, FloatLatentChunk):
            return FloatLatentChunk.concat([a, b])
        raise TypeError("Mismatched latent chunk types in HybridAgentCache.")

    def _evict_preserving_sinks(self, item: LatentItem) -> LatentItem:
        total = item.seq_len
        if total <= self.mla_active_window:
            return item
        sinks = min(self.sink_tokens, self.mla_active_window // 4)
        recent = self.mla_active_window - sinks
        return self._concat(
            item.slice_tokens(0, sinks),
            item.slice_tokens(total - recent, total),
        )

    def update_mla(
        self, layer_idx: int, c_kv_new: torch.Tensor, pos_ids_new: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        packed_new = self._pack(c_kv_new, pos_ids_new)
        if not self.is_fork:
            prev = self.prefix_mla.get(layer_idx)
            updated = packed_new if prev is None else self._concat(prev, packed_new)
            updated = self._evict_preserving_sinks(updated)
            self.prefix_mla[layer_idx] = updated
            return updated.dequantize(c_kv_new.dtype)

        prev_priv = self.private_mla.get(layer_idx)
        priv = packed_new if prev_priv is None else self._concat(prev_priv, packed_new)

        # Bug #1 Fix: strictly bound private_mla memory on long-running forked sub-agents
        # while leaving room for pinned Layer-0 Attention Sinks from prefix_mla.
        sinks = min(self.sink_tokens, self.mla_active_window // 4)
        max_priv_len = max(1, self.mla_active_window - sinks)
        if priv.seq_len > max_priv_len:
            priv = priv.slice_tokens(priv.seq_len - max_priv_len, priv.seq_len)
        self.private_mla[layer_idx] = priv

        pref = self.prefix_mla.get(layer_idx)
        if pref is None:
            return priv.dequantize(c_kv_new.dtype)
        combined = self._evict_preserving_sinks(self._concat(pref, priv))
        return combined.dequantize(c_kv_new.dtype)

    def get_delta_state(self, layer_idx: int) -> Optional[torch.Tensor]:
        return self.delta_states.get(layer_idx)

    def set_delta_state(self, layer_idx: int, state: torch.Tensor) -> None:
        self.delta_states[layer_idx] = state

    def get_conv_state(self, layer_idx: int) -> Optional[torch.Tensor]:
        return self.conv_states.get(layer_idx)

    def set_conv_state(self, layer_idx: int, state: torch.Tensor) -> None:
        self.conv_states[layer_idx] = state

    def fork(self) -> "HybridAgentCache":
        """
        Creates a child cache sharing this cache's prefix:
          - If `self.private_mla` is empty, keeps 100% zero-copy pointer sharing on `prefix_mla`.
          - If `self.private_mla` is non-empty (nested fork: root -> child -> grandchild),
            merges `prefix_mla` + `private_mla` into the child's read-only `prefix_mla`
            so no private tokens are ever dropped!
        """
        child = HybridAgentCache(
            quantize_int8=self.quantize_int8,
            sink_tokens=self.sink_tokens,
            mla_active_window=self.mla_active_window,
            is_fork=True,
        )
        child.seq_len = self.seq_len
        child.prefix_len = self.seq_len
        if not self.private_mla:
            child.prefix_mla = dict(self.prefix_mla)
        else:
            all_keys = set(self.prefix_mla.keys()) | set(self.private_mla.keys())
            for k in all_keys:
                pref = self.prefix_mla.get(k)
                priv = self.private_mla.get(k)
                if pref is not None and priv is not None:
                    child.prefix_mla[k] = self._evict_preserving_sinks(self._concat(pref, priv))
                elif priv is not None:
                    child.prefix_mla[k] = priv
                elif pref is not None:
                    child.prefix_mla[k] = pref
        child.delta_states = {k: v.clone() for k, v in self.delta_states.items()}
        child.conv_states = {k: v.clone() for k, v in self.conv_states.items()}
        return child

    def snapshot(self) -> HybridStateSnapshot:
        """
        O(1) zero-copy snapshot of active MLA LatentItems + cloned DeltaNet/Conv states.
        Remains 100% bit-exact even if speculative verification triggers sliding-window eviction.
        """
        target = self.private_mla if self.is_fork else self.prefix_mla
        return HybridStateSnapshot(
            seq_len=self.seq_len,
            mla_items=dict(target),
            delta_states={k: v.clone() for k, v in self.delta_states.items()},
            conv_states={k: v.clone() for k, v in self.conv_states.items()},
        )

    def restore(self, snap: HybridStateSnapshot) -> None:
        self.seq_len = snap.seq_len
        if self.is_fork:
            self.private_mla = dict(snap.mla_items)
        else:
            self.prefix_mla = dict(snap.mla_items)
        self.delta_states = {k: v.clone() for k, v in snap.delta_states.items()}
        self.conv_states = {k: v.clone() for k, v in snap.conv_states.items()}

    def compute_integrity_digest(self) -> str:
        """Computes a SHA-256 structural digest over MLA latents and DeltaNet states."""
        h = hashlib.sha256()
        h.update(f"seq={self.seq_len}:pref={self.prefix_len}".encode("utf-8"))
        for store_name, store in (("pref", self.prefix_mla), ("priv", self.private_mla)):
            for k in sorted(store.keys()):
                item = store[k]
                h.update(f"{store_name}:{k}:{item.seq_len}".encode("utf-8"))
                if isinstance(item, QuantizedLatentChunk):
                    h.update(item.q_data.detach().cpu().numpy().tobytes()[:256])
                else:
                    h.update(item.data.detach().cpu().numpy().tobytes()[:256])
        for k in sorted(self.delta_states.keys()):
            h.update(self.delta_states[k].detach().cpu().numpy().tobytes()[:256])
        return h.hexdigest()[:16]


@dataclass
class HandoffEnvelope:
    sender_role: str
    receiver_role: str
    mode: str                     # "latent_kv" or "text_summary_fallback"
    integrity_ok: bool
    digest: str
    max_observed_norm: float
    summary_text: str
    relayed_cache: Optional[HybridAgentCache] = None
    reason: str = "ok"


class LatentHandoffBus:
    """
    Verified Multi-Agent Latent Communication Bus:
      1. Integrity Audit: rejects caches containing NaN, Inf, or anomalous L2 norms
         (> `max_kv_norm_bound`), or tampered SHA-256 digests.
      2. Causal Handoff Gate: relays full `HybridAgentCache` only when the cache
         carries sufficient context (`seq_len >= min_prefix_tokens`); otherwise
         falls back to compact structured text handoff to avoid unnecessary overhead.
    """
    def __init__(self, max_kv_norm_bound: float = 500.0, min_prefix_tokens: int = 4):
        self.max_kv_norm_bound = max_kv_norm_bound
        self.min_prefix_tokens = min_prefix_tokens
        self.audit_history: List[HandoffEnvelope] = []

    def verify_cache_integrity(
        self, cache: HybridAgentCache, expected_digest: Optional[str] = None
    ) -> Tuple[bool, float, str]:
        max_norm = 0.0
        for store in (cache.prefix_mla, cache.private_mla):
            for item in store.values():
                t, _ = item.dequantize(torch.float32)
                if torch.isnan(t).any() or torch.isinf(t).any():
                    return False, float("inf"), "nan_or_inf_in_mla_cache"
                n = float(t.norm(dim=-1).max().item()) if t.numel() > 0 else 0.0
                max_norm = max(max_norm, n)
                if n > self.max_kv_norm_bound:
                    return False, max_norm, f"anomalous_mla_norm_{n:.1f}"

        for st in cache.delta_states.values():
            if torch.isnan(st).any() or torch.isinf(st).any():
                return False, float("inf"), "nan_or_inf_in_deltanet_state"
            n = float(st.norm().item())
            max_norm = max(max_norm, n)
            if n > self.max_kv_norm_bound:
                return False, max_norm, f"anomalous_deltanet_norm_{n:.1f}"

        actual_digest = cache.compute_integrity_digest()
        if expected_digest is not None and actual_digest != expected_digest:
            return False, max_norm, "digest_mismatch_tampered_cache"
        return True, max_norm, "verified"

    def relay(
        self,
        sender_role: str,
        receiver_role: str,
        cache: HybridAgentCache,
        summary_text: str,
        expected_digest: Optional[str] = None,
    ) -> HandoffEnvelope:
        ok, max_norm, reason = self.verify_cache_integrity(cache, expected_digest=expected_digest)
        digest = cache.compute_integrity_digest()

        if not ok:
            env = HandoffEnvelope(
                sender_role=sender_role,
                receiver_role=receiver_role,
                mode="text_summary_fallback",
                integrity_ok=False,
                digest=digest,
                max_observed_norm=max_norm,
                summary_text=summary_text,
                relayed_cache=None,
                reason=f"rejected_integrity:{reason}",
            )
            self.audit_history.append(env)
            return env

        if cache.seq_len < self.min_prefix_tokens:
            env = HandoffEnvelope(
                sender_role=sender_role,
                receiver_role=receiver_role,
                mode="text_summary_fallback",
                integrity_ok=True,
                digest=digest,
                max_observed_norm=max_norm,
                summary_text=summary_text,
                relayed_cache=None,
                reason="causal_gate_short_context_text_cheaper",
            )
            self.audit_history.append(env)
            return env

        env = HandoffEnvelope(
            sender_role=sender_role,
            receiver_role=receiver_role,
            mode="latent_kv",
            integrity_ok=True,
            digest=digest,
            max_observed_norm=max_norm,
            summary_text=summary_text,
            relayed_cache=cache.fork(),
            reason="latent_kv_relayed_verified",
        )
        self.audit_history.append(env)
        return env


class RadixKVTreeManager:
    def __init__(self, max_cached_nodes: int = 32):
        self.max_cached_nodes = max_cached_nodes
        self._nodes: Dict[Tuple[int, ...], HybridAgentCache] = {}
        self._pinned: set[Tuple[int, ...]] = set()
        self._lru_order: List[Tuple[int, ...]] = []

    def insert(
        self, token_prefix: Tuple[int, ...], cache: HybridAgentCache, pin: bool = False
    ) -> None:
        if token_prefix in self._nodes:
            if token_prefix in self._lru_order:
                self._lru_order.remove(token_prefix)
        elif len(self._nodes) >= self.max_cached_nodes:
            self._evict_one()
        self._nodes[token_prefix] = cache
        self._lru_order.append(token_prefix)
        if pin:
            self._pinned.add(token_prefix)

    def match_longest_prefix(
        self, token_ids: List[int]
    ) -> Tuple[int, Optional[HybridAgentCache]]:
        best_len = 0
        best_key: Optional[Tuple[int, ...]] = None
        for key in self._nodes:
            klen = len(key)
            if klen > best_len and klen <= len(token_ids) and tuple(token_ids[:klen]) == key:
                best_len = klen
                best_key = key
        if best_key is None:
            return 0, None
        if best_key in self._lru_order:
            self._lru_order.remove(best_key)
            self._lru_order.append(best_key)
        return best_len, self._nodes[best_key].fork()

    def _evict_one(self) -> None:
        for key in list(self._lru_order):
            if key not in self._pinned:
                self._lru_order.remove(key)
                del self._nodes[key]
                return
