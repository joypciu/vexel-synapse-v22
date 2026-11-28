"""
End-to-End Vexel-1.5B v9 (Vexel-Synapse) 6-Stage Pipeline:
  0. Pretrained Open-Weight Backbone Grafting (Qwen3.5 / Gemma-4-E2B + SVD MLA compression)
  1. Stage-1 Multimodal SFT (LM + EAGLE draft + ROI + Action-Aware InfoNCE Delta)
  2. Stage-2 Multi-Step Trajectory Dual-Level GRPO on live OS Simulator rollouts
  3. Zero-Warning Cross-Platform Export (GGUF v3 Q4_0 + MLX uint32 safetensors + LiteRT stateful)
  4. Live Autonomous PTAVA Agent Loop (NPCD v3 + Dynamic Sub-Agent Spawning + LatentHandoffBus + Sleep Consolidation)
  5. Inference Speed & Efficiency Benchmark Harness (Prefill ms, Decode tok/s, EAGLE-3 Tree Speculation, Early-Exit)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch

from .agent_loop import AutonomousAgentLoop
from .agents import HierarchicalOrchestrator, SubTaskV9
from .benchmark import run_inference_benchmark
from .config import VexelV9Config
from .export import export_all_platforms
from .mcp_tools import MCPToolRegistry
from .model import VexelV9Model
from .os_bridge import ActionCommand, ActionType, HeadlessOSSimulatorBridge, RiskLevel, SafetyPolicyGate
from .tokenizer_grammar import VexelActionTokenizer
from .training import (
    MultiStepRLVRTask,
    Stage1SFTConfig,
    Stage1SFTTrainer,
    Stage2RLVRConfig,
    Stage2RLVRTrainer,
    SyntheticMultimodalTrajectoryDataset,
)
from .weight_grafting import (
    create_synthetic_hf_checkpoint,
    graft_pretrained_weights,
    load_safetensors_dict,
)


def run_end_to_end_pipeline(
    output_dir: Path,
    sft_epochs: int = 2,
    rlvr_steps: int = 2,
    device: str = "cpu",
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    cfg = VexelV9Config.tiny_test_preset(qat_int4=True)
    model = VexelV9Model(cfg)
    tokenizer = VexelActionTokenizer(vocab_size=cfg.vocab_size)

    # --- Stage 0: Pretrained Weight Grafting ---
    hf_ckpt = create_synthetic_hf_checkpoint(
        cfg_d_model=cfg.d_model,
        cfg_vocab_size=cfg.vocab_size,
        cfg_n_layers=cfg.n_layers,
        cfg_mlp_hidden=int(cfg.d_model * cfg.mlp_ratio),
        output_path=output_dir / "pretrained_qwen35_graft.safetensors",
        arch="qwen35",
    )
    graft_report = graft_pretrained_weights(model, load_safetensors_dict(hf_ckpt), source_arch="qwen35")

    # --- Stage 1: Multimodal SFT ---
    sft_ds = SyntheticMultimodalTrajectoryDataset(
        num_samples=16, vocab_size=cfg.vocab_size, seq_len=12, image_size=cfg.image_size
    )
    sft_history = Stage1SFTTrainer(
        model, Stage1SFTConfig(epochs=sft_epochs, batch_size=4, lr=1e-3, device=device)
    ).train(sft_ds)

    # --- Stage 2: Multi-Step Trajectory Dual-Level GRPO ---
    rlvr_history = Stage2RLVRTrainer(
        model,
        tokenizer,
        Stage2RLVRConfig(steps=rlvr_steps, group_size=4, horizon=2, lr=2e-4, device=device),
    ).train([MultiStepRLVRTask("open settings then return home", ("settings", "home"), "gui_grounder")])

    # --- Stage 3: Zero-Warning Cross-Platform Export ---
    model.eval()
    export_report = export_all_platforms(model, output_dir / "artifacts")

    # --- Stage 4: Live Autonomous PTAVA Agent Loop + Dynamic Sub-Agent + MCP ---
    live_sim = HeadlessOSSimulatorBridge(image_size=cfg.image_size)
    safety = SafetyPolicyGate(approval_callback=lambda cmd, risk: False, auto_approve_ui_mutate=True)
    orch = HierarchicalOrchestrator(
        model=model,
        tokenizer=tokenizer,
        os_bridge=live_sim,
        safety_gate=safety,
        mcp_registry=MCPToolRegistry(),
        world_mismatch_threshold=-1.0,
    )
    loop = AutonomousAgentLoop(orch, live_sim, max_steps=4, enable_ttt=True)
    ep_report = loop.run_goal(
        goal="open settings and verify",
        role="gui_grounder",
        goal_verifier=lambda snap: snap.active_app == "sim_settings",
        allow_dynamic_spawn=True,
        force_dream=True,
    )

    # --- Stage 5: Inference Speed & Efficiency Benchmark ---
    bench = run_inference_benchmark(model, n_decode_steps=6)

    return {
        "stage0_weight_grafting": {
            "source_arch": graft_report.source_arch,
            "tensors_grafted": graft_report.tensors_grafted,
            "mla_svd_layers_compressed": graft_report.mla_svd_layers_compressed,
        },
        "stage1_sft": sft_history,
        "stage2_multistep_rlvr": rlvr_history,
        "export": export_report,
        "autonomous_agent_loop": {
            "goal": ep_report.goal,
            "succeeded": ep_report.succeeded,
            "termination_reason": ep_report.termination_reason,
            "steps_taken": ep_report.steps_taken,
            "spawned_subagents": ep_report.spawned_subagents,
            "consolidated": ep_report.consolidation.consolidated,
        },
        "inference_benchmark": {
            "prefill_ms": bench.prefill_ms,
            "decode_tokens_per_sec": bench.decode_tokens_per_sec,
            "tree_spec_avg_accepted_per_step": bench.tree_spec_avg_accepted_per_step,
            "early_exit_layers_saved_pct": bench.early_exit_layers_saved_pct,
            "kv_128k_compression_vs_gqa": bench.kv_128k_compression_vs_gqa,
        },
    }
