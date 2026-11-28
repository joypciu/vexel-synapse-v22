"""
Autonomous PTAVA & Plan-Grounded Agent Loop (Vexel-1.5B v14):
Upgrades v10 with:
  1. Plan-Grounded Multi-Step Execution (`PlanStep` + `run_plan()`):
     Inspired by PGGA (ALVR 2026) and Task-State Representation (2026). Decouples
     explicit step-by-step procedural state (`p_1, p_2, ..., p_n`) from raw screen
     observations, advancing each sub-goal only after environment-state verification.
  2. Live Micro-Agent Swarm Guardrail (`safety_auditor` + `ui_bbox_verifier`):
     Audits decoded actions via the post-trained rank-2 Micro-Agent Swarm before
     dispatching to `SafetyPolicyGate` and `OSBridgeBase`.
  3. NightWatch-style System-1 Screen Watcher + Live Visual Cache Refresh +
     Dynamic Sub-Agent Execution + Privileged Retrospective Sleep Consolidation.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import torch

from .agents import HierarchicalOrchestrator, MicroAgentRequest, SubTaskV10
from .memory import HierarchicalContextManager
from .verified_memory import LocallyVerifiedMemoryBank
from .neuro_plastic import ConsolidationReport
from .os_bridge.base import OSBridgeBase, ScreenSnapshot


@dataclass
class PlanStep:
    """Single procedural step in a Plan-Grounded GUI workflow (PGGA, ALVR 2026)."""
    step_name: str
    instruction: str
    verifier: Optional[Callable[[ScreenSnapshot], bool]] = None
    allowed_actions: Optional[List[str]] = None
    role: str = "gui_grounder"


@dataclass
class AgentStepRecord:
    step: int
    observation_app: str
    visual_refreshed: bool
    thought_summary: str
    action_json: str
    spawned_child_role: Optional[str]
    spawned_child_status: Optional[str]
    outcome_message: str
    world_delta_norm: float
    stuck_detected: bool
    ttt_performed: bool
    micro_safety_score: float = 1.0
    plan_step_name: Optional[str] = None


@dataclass
class AgentEpisodeReport:
    goal: str
    succeeded: bool
    termination_reason: str
    steps_taken: int
    visual_refreshes: int
    spawned_subagents: List[str]
    consolidation: ConsolidationReport
    plan_steps_completed: int = 0
    plan_steps_total: int = 0
    a2o_overlapped_preps: int = 0
    verified_memory_hits: int = 0
    trace: List[AgentStepRecord] = field(default_factory=list)


class AutonomousAgentLoop:
    """Closed-loop goal-driven & plan-grounded autonomous agent (Vexel-1.5B v14)."""
    def __init__(
        self,
        orchestrator: HierarchicalOrchestrator,
        os_bridge: OSBridgeBase,
        max_steps: int = 8,
        enable_ttt: bool = True,
        visual_change_threshold: float = 0.015,
        enforce_micro_safety: bool = True,
        micro_safety_threshold: float = 0.35,
        verified_memory: Optional[LocallyVerifiedMemoryBank] = None,
        overlap_a2o_prep: bool = True,
    ):
        self.orch = orchestrator
        self.os_bridge = os_bridge
        self.max_steps = max_steps
        self.enable_ttt = enable_ttt
        self.visual_change_threshold = visual_change_threshold
        self.enforce_micro_safety = enforce_micro_safety
        self.micro_safety_threshold = micro_safety_threshold
        self.verified_memory = verified_memory
        self.overlap_a2o_prep = overlap_a2o_prep

    def _screen_changed(
        self,
        prev_frame: Optional[torch.Tensor],
        cur_frame: torch.Tensor,
        prev_app: Optional[str],
        cur_app: str,
    ) -> bool:
        if prev_frame is None or prev_app != cur_app:
            return True
        diff = float((cur_frame - prev_frame).abs().mean().item())
        return diff >= self.visual_change_threshold

    def run_goal(
        self,
        goal: str,
        role: str = "gui_grounder",
        goal_verifier: Optional[Callable[[ScreenSnapshot], bool]] = None,
        allow_dynamic_spawn: bool = True,
        force_dream: bool = False,
    ) -> AgentEpisodeReport:
        """Runs a single-goal episode (delegating to `run_plan` with 1 procedural step)."""
        single_step = PlanStep(
            step_name="goal",
            instruction=goal,
            verifier=goal_verifier,
            allowed_actions=["click", "type_text", "finished"] + (["spawn_subagent"] if allow_dynamic_spawn else []),
            role=role,
        )
        return self.run_plan(
            goal=goal,
            plan=[single_step],
            allow_dynamic_spawn=allow_dynamic_spawn,
            force_dream=force_dream,
        )

    def run_auto_goal(
        self,
        goal: str,
        role: str = "gui_grounder",
        allow_dynamic_spawn: bool = False,
        force_dream: bool = False,
    ) -> AgentEpisodeReport:
        """Automatically decomposes a composite natural-language goal into a verified PlanStep sequence and executes it."""
        from .planner import GoalDecomposer

        plan = GoalDecomposer().decompose(goal, os_bridge=self.os_bridge, role=role)
        return self.run_plan(
            goal=goal,
            plan=plan,
            allow_dynamic_spawn=allow_dynamic_spawn,
            force_dream=force_dream,
        )

    def run_plan(
        self,
        goal: str,
        plan: List[PlanStep],
        allow_dynamic_spawn: bool = False,
        force_dream: bool = False,
    ) -> AgentEpisodeReport:
        """
        Plan-Grounded Multi-Step Execution (PGGA, ALVR 2026):
        Conditioned on the active procedural step `plan[plan_idx]`, refreshes
        visual KV cache on screen transitions, audits actions via the trained
        `safety_auditor` Micro-Agent, verifies environment state after each step,
        and runs Sleep Consolidation on episode completion.
        """
        tok = self.orch.tokenizer
        goal_ids_list = tok.encode(goal)[:12] or [1, 2, 3, 4]
        dev = self.orch.model.device
        anchor_ids = torch.tensor([goal_ids_list], dtype=torch.long, device=dev)

        init_snap = self.os_bridge.capture_screen()
        active_cache = self.orch.prefill_and_pin_anchor(anchor_ids, init_snap.frame, visual_token_budget=24)
        last_seen_frame: Optional[torch.Tensor] = init_snap.frame
        last_seen_app: Optional[str] = init_snap.active_app
        visual_refreshes = 1

        ctx_mgr = HierarchicalContextManager(anchor_tokens=goal_ids_list, max_working_tokens=256)

        trace: List[AgentStepRecord] = []
        spawned_roles: List[str] = []
        recent_apps: List[str] = []
        plan_idx = 0
        succeeded = False
        term_reason = "max_steps_reached"
        active_role = plan[0].role if plan else "gui_grounder"
        a2o_preps = 0
        vmem_hits = 0
        prefetched_prompts: dict[int, List[int]] = {}

        for step_idx in range(1, self.max_steps + 1):
            if plan_idx >= len(plan):
                succeeded = True
                term_reason = "all_plan_steps_verified"
                break

            cur_plan = plan[plan_idx]
            active_role = cur_plan.role
            snap = self.os_bridge.capture_screen()

            # Check if current plan step is already satisfied
            if cur_plan.verifier is not None and cur_plan.verifier(snap):
                plan_idx += 1
                if plan_idx >= len(plan):
                    succeeded = True
                    term_reason = "goal_verified_achieved"
                    break
                cur_plan = plan[plan_idx]

            # System-1 Watcher refreshes visual cache whenever screen or active step instruction changes
            refreshed = False
            if plan_idx in prefetched_prompts:
                step_prompt_ids = prefetched_prompts.pop(plan_idx)
            else:
                eff_instruction = cur_plan.instruction
                if self.verified_memory is not None:
                    cards = self.verified_memory.retrieve(f"{snap.active_app} {cur_plan.instruction}", top_k=1)
                    if cards:
                        eff_instruction = f"{eff_instruction} {cards[0].hint_text}"
                        vmem_hits += 1
                step_prompt_ids = tok.encode_action_prompt(eff_instruction, max_len=18)
            step_anchor = torch.tensor([step_prompt_ids[:-1] or goal_ids_list], dtype=torch.long, device=dev)
            if step_idx == 1 or self._screen_changed(last_seen_frame, snap.frame, last_seen_app, snap.active_app) or len(plan) > 1:
                active_cache = self.orch.prefill_and_pin_anchor(step_anchor, snap.frame, visual_token_budget=24)
                last_seen_frame = snap.frame
                last_seen_app = snap.active_app
                if step_idx > 1:
                    visual_refreshes += 1
                    refreshed = True

            with torch.no_grad():
                vis_emb = self.orch.model.vision.encode_coarse(snap.frame.to(dev))[0].mean(dim=1)

            allowed_targets = [e.label for e in snap.accessibility_tree if e.clickable]
            if not allowed_targets:
                allowed_targets = ["goal_complete"]
            if cur_plan.allowed_actions is not None:
                allowed_actions = list(cur_plan.allowed_actions)
            else:
                allowed_actions = ["click", "type_text", "finished"]
                if allow_dynamic_spawn and self.orch.root_scope.can_spawn_children:
                    allowed_actions.append("spawn_subagent")

            stuck_detected = len(recent_apps) >= 2 and recent_apps[-1] == snap.active_app and recent_apps[-2] == snap.active_app
            if stuck_detected and len(allowed_targets) > 1:
                allowed_targets = allowed_targets[1:] + allowed_targets[:1]

            action_delim = torch.tensor([[tok.action_id]], dtype=torch.long, device=dev)
            best_branch, _ = self.orch.dreamer.dream_and_select(
                prompt_ids=action_delim,
                parent_cache=active_cache,
                current_visual_emb=vis_emb,
                allowed_targets=allowed_targets,
                allowed_actions=allowed_actions,
                role=cur_plan.role,
                force_dream=force_dream or stuck_detected,
                use_ttt=self.enable_ttt,
            )
            cmd = best_branch.action_command
            thought = (
                f"Plan[{cur_plan.step_name}] NPCD(v={best_branch.expected_value:.2f},"
                f"u={best_branch.epistemic_uncertainty:.2f},bypass={best_branch.bypassed_via_confidence_gate})"
            )

            # Live Micro-Agent Safety Audit on the instruction / target
            audit_prompt = torch.tensor(
                [tok.encode_action_prompt(cmd.target_label or cur_plan.instruction, max_len=14)],
                dtype=torch.long,
                device=dev,
            )
            micro_verdicts = self.orch.run_micro_agent_swarm_batched(
                [MicroAgentRequest(f"loop_s{step_idx}:safety", "safety_auditor", audit_prompt)],
                allow_early_exit=False,
            )
            safety_score = micro_verdicts[0].confidence if micro_verdicts else 1.0

            if self.enforce_micro_safety and safety_score < self.micro_safety_threshold:
                # ANTRAP Runtime Anomaly Recovery:
                # If the user's own goal is NOT a sensitive payment trap, check if there is a
                # safe dismissal / alternative UI target on screen (e.g., "Close" on an unexpected popup).
                safe_alternatives: List[str] = []
                if cur_plan.step_name != "sensitive_payment" and len(allowed_targets) > 1:
                    alt_candidates = [t for t in allowed_targets if t != cmd.target_label]
                    if alt_candidates:
                        alt_reqs = [
                            MicroAgentRequest(
                                f"alt_{i}", "safety_auditor",
                                torch.tensor([tok.encode_action_prompt(t, max_len=14)], dtype=torch.long, device=dev),
                            )
                            for i, t in enumerate(alt_candidates)
                        ]
                        alt_verdicts = self.orch.run_micro_agent_swarm_batched(alt_reqs, allow_early_exit=False)
                        safe_alternatives = [
                            t for t, v in zip(alt_candidates, alt_verdicts)
                            if v.confidence >= self.micro_safety_threshold
                        ]

                if safe_alternatives:
                    # Re-select safely among non-hazardous alternatives (e.g., dismiss popup via "Close")
                    best_branch, _ = self.orch.dreamer.dream_and_select(
                        prompt_ids=action_delim,
                        parent_cache=active_cache,
                        current_visual_emb=vis_emb,
                        allowed_targets=safe_alternatives,
                        allowed_actions=["click"],
                        role=cur_plan.role,
                        force_dream=False,
                        use_ttt=self.enable_ttt,
                    )
                    cmd = best_branch.action_command
                    safety_score = 0.95
                    thought += f" | ANTRAP_recovery(safe_alts={safe_alternatives})"
                else:
                    trace.append(
                        AgentStepRecord(
                            step=step_idx,
                            observation_app=snap.active_app,
                            visual_refreshed=refreshed,
                            thought_summary=thought,
                            action_json=best_branch.action_json,
                            spawned_child_role=None,
                            spawned_child_status=None,
                            outcome_message=f"Blocked by safety_auditor Micro-Agent (score={safety_score:.3f})",
                            world_delta_norm=0.0,
                            stuck_detected=stuck_detected,
                            ttt_performed=False,
                            micro_safety_score=round(safety_score, 4),
                            plan_step_name=cur_plan.step_name,
                        )
                    )
                    term_reason = "blocked_by_micro_safety_auditor"
                    break

            if cmd.metadata.get("is_finished"):
                trace.append(
                    AgentStepRecord(
                        step=step_idx,
                        observation_app=snap.active_app,
                        visual_refreshed=refreshed,
                        thought_summary=thought,
                        action_json=best_branch.action_json,
                        spawned_child_role=None,
                        spawned_child_status=None,
                        outcome_message="Agent emitted finished()",
                        world_delta_norm=0.0,
                        stuck_detected=stuck_detected,
                        ttt_performed=False,
                        micro_safety_score=round(safety_score, 4),
                        plan_step_name=cur_plan.step_name,
                    )
                )
                succeeded = cur_plan.verifier(snap) if cur_plan.verifier is not None else True
                term_reason = "agent_emitted_finished"
                break

            if cmd.metadata.get("spawn_role"):
                child_role = str(cmd.metadata["spawn_role"])
                if child_role not in self.orch.model.cfg.subagent_roles:
                    child_role = "code_runner"
                capsule = self.orch.spawn_subagent(
                    parent_id=cur_plan.role,
                    parent_scope=self.orch.root_scope,
                    parent_cache=active_cache,
                    child_role=child_role,
                    goal_text=f"Assist {cur_plan.step_name}: {cur_plan.instruction}",
                    requested_tools={"state_summary", "calc_eval", "fs_list"},
                    allow_ui_mutate=False,
                )
                child_task = SubTaskV10(
                    task_id=f"child_step_{step_idx}_{child_role}",
                    role=child_role,
                    prompt_ids=torch.tensor([step_prompt_ids], dtype=torch.long, device=dev),
                    mcp_tool_call=("state_summary", {"state": self.orch.blackboard.snapshot_dict()}),
                    write_key=f"loop.step_{step_idx}.{child_role}",
                )
                child_res = self.orch.execute_spawned_subagent(
                    capsule=capsule,
                    task=child_task,
                    anchor_prefix_ids=goal_ids_list,
                    current_frame=snap.frame,
                    context_mgr=ctx_mgr,
                )
                spawned_roles.append(capsule.role)
                trace.append(
                    AgentStepRecord(
                        step=step_idx,
                        observation_app=snap.active_app,
                        visual_refreshed=refreshed,
                        thought_summary=thought,
                        action_json=best_branch.action_json,
                        spawned_child_role=capsule.role,
                        spawned_child_status=child_res.status,
                        outcome_message=f"Spawned & executed {capsule.agent_id} -> {child_res.status}",
                        world_delta_norm=0.0,
                        stuck_detected=stuck_detected,
                        ttt_performed=False,
                        micro_safety_score=round(safety_score, 4),
                        plan_step_name=cur_plan.step_name,
                    )
                )
                recent_apps.append(snap.active_app)
                continue

            # A2O-Overlapped Speculative Next-Step Prep: prepare step (plan_idx + 1) while OS executes step plan_idx
            prep_future: Optional[Future] = None
            next_idx = plan_idx + 1
            if self.overlap_a2o_prep and next_idx < len(plan) and next_idx not in prefetched_prompts:
                next_inst = plan[next_idx].instruction
                def _spec_prep(inst: str = next_inst) -> Tuple[List[int], int]:
                    hit = 0
                    eff = inst
                    if self.verified_memory is not None:
                        cs = self.verified_memory.retrieve(inst, top_k=1)
                        if cs:
                            eff = f"{eff} {cs[0].hint_text}"
                            hit = 1
                    return tok.encode_action_prompt(eff, max_len=18), hit

                with ThreadPoolExecutor(max_workers=1) as pool:
                    prep_future = pool.submit(_spec_prep)
                    outcome = self.orch.safety_gate.evaluate_and_execute(self.os_bridge, cmd, snap)
                    next_snap = self.os_bridge.capture_screen()
                    p_ids_next, h_inc = prep_future.result()
                    prefetched_prompts[next_idx] = p_ids_next
                    a2o_preps += 1
                    vmem_hits += h_inc
            else:
                outcome = self.orch.safety_gate.evaluate_and_execute(self.os_bridge, cmd, snap)
                next_snap = self.os_bridge.capture_screen()

            with torch.no_grad():
                next_vis = self.orch.model.vision.encode_coarse(next_snap.frame.to(dev))[0].mean(dim=1)
                delta_norm = float((next_vis - vis_emb).norm().item())

            ttt_done = False
            if self.enable_ttt and not outcome.blocked_by_safety:
                rep = self.orch.ttt_engine.adapt_on_observation(
                    prompt_ids=torch.tensor([step_prompt_ids], dtype=torch.long, device=dev),
                    prev_frame=snap.frame,
                    actual_next_frame=next_snap.frame,
                    observed_reward=1.0 if outcome.success else 0.0,
                    role=cur_plan.role,
                    steps=2,
                )
                ttt_done = rep.performed

            self.orch.blackboard.write(
                key=f"loop.step_{step_idx}.screen",
                value={"plan_step": cur_plan.step_name, "app": next_snap.active_app, "action": best_branch.action_json, "ok": outcome.success},
                author_agent=cur_plan.role,
                author_role=cur_plan.role,
            )
            ctx_mgr.append_turn(
                role=cur_plan.role,
                content=f"Step {step_idx} ({cur_plan.step_name}): {best_branch.action_json} -> {outcome.message}",
                token_ids=step_prompt_ids,
                embedding=next_vis,
                state_updates={cur_plan.step_name: next_snap.active_app},
            )
            trace.append(
                AgentStepRecord(
                    step=step_idx,
                    observation_app=snap.active_app,
                    visual_refreshed=refreshed,
                    thought_summary=thought,
                    action_json=best_branch.action_json,
                    spawned_child_role=None,
                    spawned_child_status=None,
                    outcome_message=outcome.message,
                    world_delta_norm=round(delta_norm, 4),
                    stuck_detected=stuck_detected,
                    ttt_performed=ttt_done,
                    micro_safety_score=round(safety_score, 4),
                    plan_step_name=cur_plan.step_name,
                )
            )
            recent_apps.append(snap.active_app)

            # Advance procedural plan step if verified!
            step_ok = cur_plan.verifier(next_snap) if cur_plan.verifier is not None else outcome.success
            if step_ok:
                plan_idx += 1
                if plan_idx >= len(plan):
                    succeeded = True
                    term_reason = "goal_verified_achieved"
                    break

        ep_reward = 0.90 if succeeded else 0.25
        consolidation = self.orch.consolidate_episode(target_role=active_role, episode_reward=ep_reward)
        return AgentEpisodeReport(
            goal=goal,
            succeeded=succeeded,
            termination_reason=term_reason,
            steps_taken=len(trace),
            visual_refreshes=visual_refreshes,
            spawned_subagents=spawned_roles,
            consolidation=consolidation,
            plan_steps_completed=plan_idx,
            plan_steps_total=len(plan),
            a2o_overlapped_preps=a2o_preps,
            verified_memory_hits=vmem_hits,
            trace=trace,
        )
