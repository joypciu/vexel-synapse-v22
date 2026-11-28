#!/usr/bin/env python3
"""
Turnkey CLI Runner for the Bundled Trained Vexel-Mini-v21-Synapse-Continuum LLM.
CPU-First by default (`--device cpu_first`), with automatic GPU acceleration
when available (`--device auto_gpu` for CUDA / Apple MPS).

Examples:
  python run_vexel_llm.py --demo --benchmark
  python run_vexel_llm.py --device auto_gpu --auto-plan "enable wifi and create a saved note"
  python run_vexel_llm.py --device cpu_first --int8-cpu --auto-plan "enable wifi and create a saved note"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import torch

from vexel import (
    AutonomousAgentLoop,
    CounterfactualDreamer,
    HeadlessOSSimulatorBridge,
    HierarchicalOrchestrator,
    MCPToolRegistry,
    SafetyPolicyGate,
    SharedBlackboard,
    VexelActionTokenizer,
    VexelConfig,
    VexelModel,
    create_os_bridge,
    prepare_model_for_runtime,
    run_inference_benchmark,
)


def load_trained_vexel_llm(
    ckpt_path: Path = Path("pretrained_llm/vexel_mini_v21.pt"),
    device_policy: str = "cpu_first",
    enable_cpu_int8: bool = False,
) -> Tuple[VexelModel, VexelActionTokenizer, dict, dict]:
    payload = torch.load(ckpt_path, map_location="cpu")
    cfg = VexelConfig(**payload["config"])
    model = VexelModel(cfg).eval()
    model.load_state_dict(payload["state_dict"])
    hw_profile = prepare_model_for_runtime(
        model, policy=device_policy, enable_cpu_int8=enable_cpu_int8
    )
    tok = VexelActionTokenizer(vocab_size=cfg.vocab_size)
    return model, tok, payload, hw_profile.__dict__


def run_demo(model: VexelModel, tok: VexelActionTokenizer) -> dict:
    sim = HeadlessOSSimulatorBridge(image_size=model.cfg.image_size)
    dreamer = CounterfactualDreamer(model, tok)
    all_targets = ["Open Settings", "Toggle Wi-Fi", "Back Home", "New Note", "Save Note"]

    steps = [
        ("open settings", "Open Settings"),
        ("toggle wifi", "Toggle Wi-Fi"),
        ("back home", "Back Home"),
        ("new note", "New Note"),
        ("save note", "Save Note"),
    ]
    results = []
    correct = 0
    bypassed = 0

    for goal_txt, expected_target in steps:
        snap = sim.capture_screen()
        p_ids = torch.tensor([tok.encode_action_prompt(goal_txt)], dtype=torch.long, device=model.device)
        cache = model.make_cache()
        with torch.no_grad():
            model(p_ids[:, :-1], frame=snap.frame, visual_token_budget=24, cache=cache, role="gui_grounder", force_think_steps=0)
            vis_emb = model.vision.encode_coarse(snap.frame.to(model.device))[0].mean(dim=1)
            branch, _ = dreamer.dream_and_select(
                prompt_ids=p_ids[:, -1:],
                parent_cache=cache,
                current_visual_emb=vis_emb,
                allowed_targets=all_targets,
                allowed_actions=["click"],
                role="gui_grounder",
                force_dream=False,
            )
        cmd = branch.action_command
        hit = (cmd.target_label == expected_target)
        correct += int(hit)
        bypassed += int(branch.bypassed_via_confidence_gate)
        outcome = sim.execute_raw_action(cmd, snap)
        results.append({
            "goal": goal_txt,
            "expected": expected_target,
            "predicted": cmd.target_label,
            "action_json": branch.action_json,
            "confidence_gate_bypass": branch.bypassed_via_confidence_gate,
            "match": hit,
            "os_outcome": outcome.message,
        })

    return {
        "accuracy": f"{correct}/{len(steps)} ({100.0 * correct / len(steps):.1f}%)",
        "confidence_gate_bypasses": f"{bypassed}/{len(steps)}",
        "steps": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the bundled trained Vexel-Mini-v21-Synapse-Continuum LLM.")
    parser.add_argument("--ckpt", type=str, default="pretrained_llm/vexel_mini_v21.pt")
    parser.add_argument("--device", type=str, default="cpu_first", choices=["cpu_first", "auto_gpu", "cuda", "mps", "cpu"])
    parser.add_argument("--int8-cpu", action="store_true", help="Enable PyTorch dynamic INT8 linear quantization on CPU.")
    parser.add_argument("--demo", action="store_true", help="Run 5-step verified GUI accuracy demo.")
    parser.add_argument("--auto-plan", type=str, default=None, help="Auto-decompose and execute a composite natural-language goal.")
    parser.add_argument("--bridge", type=str, default="sim", choices=["sim", "auto", "windows", "macos", "linux", "android"])
    parser.add_argument("--benchmark", action="store_true", help="Run inference speed benchmark.")
    args = parser.parse_args()

    model, tok, meta, hw = load_trained_vexel_llm(
        Path(args.ckpt), device_policy=args.device, enable_cpu_int8=args.int8_cpu
    )
    output: dict = {
        "loaded_model": meta.get("model_name", "Vexel-Mini-v21-Synapse-Continuum"),
        "params": sum(p.numel() for p in model.parameters()),
        "hardware_profile": hw,
    }

    if args.demo or (args.auto_plan is None and not args.benchmark):
        output["demo"] = run_demo(model, tok)

    if args.auto_plan is not None:
        bridge = create_os_bridge(args.bridge, image_size=model.cfg.image_size, dry_run=(args.bridge != "sim"))
        orch = HierarchicalOrchestrator(
            model=model,
            tokenizer=tok,
            os_bridge=bridge,
            safety_gate=SafetyPolicyGate(approval_callback=lambda c, r: False, auto_approve_ui_mutate=True),
            mcp_registry=MCPToolRegistry(),
            blackboard=SharedBlackboard(),
        )
        loop = AutonomousAgentLoop(orch, bridge, max_steps=8, enable_ttt=False, enforce_micro_safety=True, micro_safety_threshold=0.45)
        ep = loop.run_auto_goal(args.auto_plan, role="gui_grounder")
        output["auto_plan_episode"] = {
            "goal": ep.goal,
            "succeeded": ep.succeeded,
            "plan_steps": f"{ep.plan_steps_completed}/{ep.plan_steps_total}",
            "termination_reason": ep.termination_reason,
            "trace": [
                {"step": s.step, "plan_step": s.plan_step_name, "action": s.action_json, "safety": s.micro_safety_score, "outcome": s.outcome_message}
                for s in ep.trace
            ],
        }

    if args.benchmark:
        bench = run_inference_benchmark(model, n_decode_steps=8)
        output["benchmark"] = bench.__dict__

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
