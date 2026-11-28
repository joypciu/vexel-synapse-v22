"""Inference Speed, Early-Exit FLOP Savings, and Tree-Speculation Benchmark Harness for Vexel-1.5B v8."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict

import torch

from .export import estimate_kv_cache_mb
from .model import VexelV9Model
from .tokenizer_grammar import JSONActionGrammarMasker, VexelActionTokenizer


@dataclass
class InferenceBenchmarkReport:
    prefill_ms: float
    decode_tokens_per_sec: float
    tree_spec_avg_accepted_per_step: float
    early_exit_layers_saved_pct: float
    kv_128k_compression_vs_gqa: float


@torch.no_grad()
def run_inference_benchmark(model: VexelV9Model, n_decode_steps: int = 8) -> InferenceBenchmarkReport:
    model.eval()
    cfg = model.cfg
    tok = VexelActionTokenizer(vocab_size=cfg.vocab_size)
    frame = torch.rand(1, 3, cfg.image_size, cfg.image_size)
    prompt = torch.randint(4, 32, (1, 16))

    # 1. Measure Prefill latency (elastic 24 visual tokens + 16 text tokens)
    cache = model.make_cache()
    t0 = time.perf_counter()
    out = model(prompt, frame=frame, visual_token_budget=24, cache=cache, force_think_steps=0)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Measure 1-token autoregressive decode throughput
    cur_h = out.hidden_states[:, -1, :]
    t1 = time.perf_counter()
    for _ in range(n_decode_steps):
        nxt = model.lm_head(cur_h).argmax(dim=-1, keepdim=True)
        step_out = model(nxt, cache=cache, force_think_steps=0)
        cur_h = step_out.hidden_states[:, -1, :]
    decode_elapsed = max(time.perf_counter() - t1, 1e-6)
    tok_per_sec = n_decode_steps / decode_elapsed

    # 3. Measure EAGLE-3 Tree Speculative Decoding acceptance rate on grammar-constrained JSON
    tree_cache = model.make_cache()
    t_out = model(prompt, cache=tree_cache, force_think_steps=0)
    masker = JSONActionGrammarMasker(tok, allowed_targets=["Open Settings", "New Note"])
    h_cur = t_out.hidden_states[:, -1, :]
    total_acc = 0
    tree_calls = 0
    while masker.step <= 5 and tree_calls < 6:
        acc, h_cur, _, _ = model.speculative_decode_tree(
            h_cur, tree_cache, role="gui_grounder", draft_k=min(3, 6 - masker.step), grammar_masker=masker
        )
        total_acc += len(acc)
        tree_calls += 1
    avg_acc = total_acc / max(tree_calls, 1)

    # 4. Measure Dynamic Early-Exit layer savings (threshold=0.0 triggers exit to measure savings)
    ee_out = model(prompt, allow_early_exit=True, early_exit_threshold=0.0, force_think_steps=0)
    layers_saved_pct = (1.0 - (ee_out.layers_executed / max(cfg.n_layers, 1))) * 100.0

    # 5. Production 128K KV compression ratio
    kv_stats = estimate_kv_cache_mb(cfg.production_1_5b_128k(), 131072)

    return InferenceBenchmarkReport(
        prefill_ms=round(prefill_ms, 2),
        decode_tokens_per_sec=round(tok_per_sec, 1),
        tree_spec_avg_accepted_per_step=round(avg_acc, 2),
        early_exit_layers_saved_pct=round(layers_saved_pct, 1),
        kv_128k_compression_vs_gqa=kv_stats["compression_ratio_vs_gqa"],
    )
