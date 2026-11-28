"""
Hierarchical Multi-Agent, Dynamic Sub-Agent & Micro-Agent Swarm Orchestrator (Vexel-1.5B v10):
- Fixes Bug #3: `execute_dag()` enforces strict upstream failure propagation
  (downstream tasks with failed/blocked dependencies are cleanly marked
  `skipped_upstream_failed`, unless `allow_on_upstream_failure=True` for recovery handlers).
- Fixes Bug #4: Integrates versioned `SharedBlackboard` with Optimistic Concurrency
  Control, `AgentEventSpan` tracing, and `write_key` / `mcp_args_builder(blackboard)`
  so Sub-Agent B reliably consumes Sub-Agent A's verified artifacts.
- Adds `execute_spawned_subagent()` so dynamically spawned child sub-agents actually
  execute inside their attenuated `AgentCapabilityScope` and return structured results.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

from .blackboard import SharedBlackboard
from .kv_radix import HandoffEnvelope, HybridAgentCache, LatentHandoffBus, RadixKVTreeManager
from .mcp_tools import MCPToolRegistry
from .memory import EpisodicSkillMemory, HierarchicalContextManager
from .model import VexelV9Model
from .neuro_plastic import ConsolidationReport, CounterfactualDreamer, NoveltyGatedTTT, TTTUpdateReport
from .os_bridge import ActionCommand, ActionOutcome, OSBridgeBase, SafetyPolicyGate
from .tokenizer_grammar import VexelActionTokenizer

_SUCCESS_STATUSES = {"executed", "executed_verified", "mcp_executed"}


@dataclass
class AgentCapabilityScope:
    """Explicit privilege & budget envelope enforced on every spawned sub-agent."""
    allowed_mcp_tools: Set[str]
    can_mutate_ui: bool = True
    can_spawn_children: bool = True
    max_steps: int = 8
    spawn_depth: int = 0

    def attenuate(
        self,
        requested_tools: Optional[Set[str]] = None,
        allow_ui_mutate: bool = True,
        allow_spawn: bool = True,
        max_steps: int = 4,
        max_depth: int = 3,
    ) -> "AgentCapabilityScope":
        child_tools = (
            self.allowed_mcp_tools.intersection(requested_tools)
            if requested_tools is not None
            else set(self.allowed_mcp_tools)
        )
        next_depth = self.spawn_depth + 1
        return AgentCapabilityScope(
            allowed_mcp_tools=child_tools,
            can_mutate_ui=self.can_mutate_ui and allow_ui_mutate,
            can_spawn_children=self.can_spawn_children and allow_spawn and (next_depth < max_depth),
            max_steps=min(self.max_steps, max_steps),
            spawn_depth=next_depth,
        )


@dataclass
class SpawnedSubAgentCapsule:
    agent_id: str
    role: str
    parent_id: str
    scope: AgentCapabilityScope
    handoff: HandoffEnvelope
    goal_text: str


@dataclass
class MicroAgentRequest:
    request_id: str
    micro_role: str
    prompt_ids: torch.Tensor


@dataclass
class MicroAgentVerdict:
    request_id: str
    micro_role: str
    confidence: float
    passed: bool
    early_exited: bool = False


@dataclass
class SubAgentBatchResult:
    role: str
    value_score: float
    uncertainty: float
    top_token_id: int


@dataclass
class SubTaskV10:
    task_id: str
    role: str
    prompt_ids: torch.Tensor
    depends_on: List[str] = field(default_factory=list)
    action_command: Optional[ActionCommand] = None
    mcp_tool_call: Optional[Tuple[str, Dict[str, Any]]] = None
    mcp_args_builder: Optional[Callable[[SharedBlackboard], Tuple[str, Dict[str, Any]]]] = None
    write_key: Optional[str] = None
    allow_on_upstream_failure: bool = False
    use_counterfactual_dreaming: bool = False
    force_dream: bool = False
    enable_ttt: bool = False
    is_sensitive: bool = False
    roi_box: Optional[Tuple[float, float, float, float]] = None
    micro_checks: Tuple[str, ...] = ("safety_auditor", "ui_bbox_verifier")


@dataclass
class TaskResultV10:
    task_id: str
    role: str
    verifier_score: float
    micro_verdicts: List[MicroAgentVerdict]
    decoded_action_json: Optional[str]
    dreamed_branches: int
    dream_bypassed_confident: bool
    ttt_report: Optional[TTTUpdateReport]
    mcp_result: Optional[Dict[str, Any]]
    world_delta_similarity: float
    retries_used: int
    recalled_from_memory: bool
    radix_prefix_hit_tokens: int
    os_outcome: Optional[ActionOutcome]
    approved: bool
    status: str
    blackboard_key_written: Optional[str] = None
    span_id: Optional[str] = None
    cer_reused: bool = False
    micro_escalated: bool = False


class HierarchicalOrchestrator:
    def __init__(
        self,
        model: VexelV9Model,
        tokenizer: Optional[VexelActionTokenizer] = None,
        os_bridge: Optional[OSBridgeBase] = None,
        safety_gate: Optional[SafetyPolicyGate] = None,
        mcp_registry: Optional[MCPToolRegistry] = None,
        blackboard: Optional[SharedBlackboard] = None,
        safety_callback: Optional[Callable[[SubTaskV10], bool]] = None,
        world_mismatch_threshold: float = -1.0,
        micro_pass_threshold: float = 0.20,
        enforce_micro_checks: bool = False,
        max_retries: int = 2,
    ):
        self.model = model
        self.tokenizer = tokenizer or VexelActionTokenizer(vocab_size=model.cfg.vocab_size)
        self.os_bridge = os_bridge
        self.safety_gate = safety_gate or SafetyPolicyGate(auto_approve_ui_mutate=True)
        self.mcp_registry = mcp_registry or MCPToolRegistry()
        self.blackboard = blackboard or SharedBlackboard()
        self.safety_callback = safety_callback or (lambda task: False)
        self.world_mismatch_threshold = world_mismatch_threshold
        self.micro_pass_threshold = micro_pass_threshold
        self.enforce_micro_checks = enforce_micro_checks
        self.max_retries = max_retries

        self.radix_tree = RadixKVTreeManager(max_cached_nodes=32)
        self.handoff_bus = LatentHandoffBus(
            max_kv_norm_bound=model.cfg.max_kv_norm_bound,
            min_prefix_tokens=model.cfg.latent_handoff_min_prefix,
        )
        self.skill_memory = EpisodicSkillMemory()
        self.dreamer = CounterfactualDreamer(model, self.tokenizer)
        self.ttt_engine = NoveltyGatedTTT(model)
        self.root_scope = AgentCapabilityScope(
            allowed_mcp_tools=set(self.mcp_registry.list_tools()),
            can_mutate_ui=True,
            can_spawn_children=True,
            max_steps=16,
            spawn_depth=0,
        )
        self.spawned_capsules: List[SpawnedSubAgentCapsule] = []

    @torch.no_grad()
    def prefill_and_pin_anchor(
        self,
        anchor_ids: torch.Tensor,
        frame: torch.Tensor,
        visual_token_budget: Optional[int] = 32,
    ) -> HybridAgentCache:
        cache = self.model.make_cache()
        self.model(
            input_ids=anchor_ids,
            frame=frame,
            visual_token_budget=visual_token_budget,
            cache=cache,
            force_think_steps=0,
        )
        key = tuple(int(x) for x in anchor_ids[0].tolist())
        self.radix_tree.insert(key, cache, pin=True)
        return cache

    def spawn_subagent(
        self,
        parent_id: str,
        parent_scope: AgentCapabilityScope,
        parent_cache: HybridAgentCache,
        child_role: str,
        goal_text: str,
        requested_tools: Optional[Set[str]] = None,
        allow_ui_mutate: bool = True,
        expected_digest: Optional[str] = None,
    ) -> SpawnedSubAgentCapsule:
        if not parent_scope.can_spawn_children:
            raise PermissionError(
                f"Agent '{parent_id}' is not allowed to spawn children (depth={parent_scope.spawn_depth})."
            )

        t0 = time.time()
        child_scope = parent_scope.attenuate(
            requested_tools=requested_tools,
            allow_ui_mutate=allow_ui_mutate,
            allow_spawn=True,
            max_depth=self.model.cfg.max_spawn_depth,
        )
        envelope = self.handoff_bus.relay(
            sender_role=parent_id,
            receiver_role=child_role,
            cache=parent_cache,
            summary_text=goal_text,
            expected_digest=expected_digest,
        )
        capsule = SpawnedSubAgentCapsule(
            agent_id=f"{child_role}_{len(self.spawned_capsules) + 1}",
            role=child_role,
            parent_id=parent_id,
            scope=child_scope,
            handoff=envelope,
            goal_text=goal_text,
        )
        self.spawned_capsules.append(capsule)
        self.blackboard.record_span(
            agent_id=capsule.agent_id,
            role=child_role,
            event_type="spawn_subagent",
            status="ok" if envelope.integrity_ok else "degraded_text_fallback",
            started_at=t0,
            details={"parent_id": parent_id, "handoff_mode": envelope.mode, "goal": goal_text},
        )
        return capsule

    def execute_spawned_subagent(
        self,
        capsule: SpawnedSubAgentCapsule,
        task: SubTaskV10,
        anchor_prefix_ids: List[int],
        current_frame: Optional[torch.Tensor] = None,
        context_mgr: Optional[HierarchicalContextManager] = None,
        parent_span_id: Optional[str] = None,
    ) -> TaskResultV10:
        """
        Executes a dynamically spawned child sub-agent strictly within its
        attenuated `capsule.scope`, writing its structured result to `self.blackboard`
        and recording a linked child `AgentEventSpan`.
        """
        t0 = time.time()
        res = self.execute_subtask(
            task=task,
            anchor_prefix_ids=anchor_prefix_ids,
            current_frame=current_frame,
            context_mgr=context_mgr,
            scope=capsule.scope,
            agent_id=capsule.agent_id,
            parent_span_id=parent_span_id,
        )
        # Ensure child result summary is always published to Blackboard for parent visibility
        summary_key = task.write_key or f"subagent.{capsule.agent_id}.result"
        self.blackboard.write(
            key=summary_key,
            value={
                "agent_id": capsule.agent_id,
                "role": capsule.role,
                "status": res.status,
                "mcp_result": res.mcp_result,
                "os_outcome": res.os_outcome.message if res.os_outcome else None,
            },
            author_agent=capsule.agent_id,
            author_role=capsule.role,
            span_id=res.span_id,
        )
        self.blackboard.record_span(
            agent_id=capsule.agent_id,
            role=capsule.role,
            event_type="subagent_return",
            status=res.status,
            started_at=t0,
            parent_span_id=parent_span_id,
            details={"write_key": summary_key, "task_id": task.task_id},
        )
        res.blackboard_key_written = summary_key
        return res

    @torch.no_grad()
    def run_micro_agent_swarm_batched(
        self, requests: List[MicroAgentRequest], allow_early_exit: bool = True
    ) -> List[MicroAgentVerdict]:
        if not requests:
            return []
        max_len = max(r.prompt_ids.shape[1] for r in requests)
        device = self.model.device
        padded = torch.zeros((len(requests), max_len), dtype=torch.long, device=device)
        roles: List[Optional[str]] = []
        lengths: List[int] = []
        for idx, req in enumerate(requests):
            t_len = req.prompt_ids.shape[1]
            padded[idx, :t_len] = req.prompt_ids[0].to(device)
            roles.append(req.micro_role)
            lengths.append(t_len)

        out = self.model(
            input_ids=padded,
            role=roles,
            force_think_steps=0,
            allow_early_exit=allow_early_exit,
        )
        # Gather exact last non-pad hidden state per sample (fixes right-padding bug!)
        idx_b = torch.arange(len(requests), device=device)
        last_pos = torch.tensor([l - 1 for l in lengths], device=device, dtype=torch.long)
        last_h = out.hidden_states[idx_b, last_pos, :]
        vals = self.model.value_head(last_h)
        return [
            MicroAgentVerdict(
                request_id=req.request_id,
                micro_role=req.micro_role,
                confidence=float(vals[idx, 0].item()),
                passed=float(vals[idx, 0].item()) >= self.micro_pass_threshold,
                early_exited=out.early_exited,
            )
            for idx, req in enumerate(requests)
        ]

    @torch.no_grad()
    def run_subagent_batch(
        self, role_prompts: List[Tuple[str, torch.Tensor]]
    ) -> List[SubAgentBatchResult]:
        if not role_prompts:
            return []
        max_len = max(p.shape[1] for _, p in role_prompts)
        device = self.model.device
        padded = torch.zeros((len(role_prompts), max_len), dtype=torch.long, device=device)
        roles: List[Optional[str]] = []
        lengths: List[int] = []
        for idx, (r, p) in enumerate(role_prompts):
            padded[idx, : p.shape[1]] = p[0].to(device)
            roles.append(r)
            lengths.append(p.shape[1])

        out = self.model(input_ids=padded, role=roles, force_think_steps=0)
        idx_b = torch.arange(len(role_prompts), device=device)
        last_pos = torch.tensor([l - 1 for l in lengths], device=device, dtype=torch.long)
        last_h = out.hidden_states[idx_b, last_pos, :]
        vals = self.model.value_head(last_h)
        uncs = self.model.value_uncertainty_head(last_h)
        results: List[SubAgentBatchResult] = []
        for idx, (r, _) in enumerate(role_prompts):
            top_tok = int(out.logits[idx, lengths[idx] - 1, :].argmax(dim=-1).item())
            results.append(
                SubAgentBatchResult(
                    role=r,
                    value_score=float(vals[idx, 0].item()),
                    uncertainty=float(uncs[idx, 0].item()),
                    top_token_id=top_tok,
                )
            )
        return results

    def consolidate_episode(self, target_role: str, episode_reward: float) -> ConsolidationReport:
        return self.ttt_engine.consolidate_to_specialist(
            target_role=target_role, episode_reward=episode_reward
        )

    def execute_subtask(
        self,
        task: SubTaskV10,
        anchor_prefix_ids: List[int],
        current_frame: Optional[torch.Tensor] = None,
        context_mgr: Optional[HierarchicalContextManager] = None,
        scope: Optional[AgentCapabilityScope] = None,
        agent_id: Optional[str] = None,
        parent_span_id: Optional[str] = None,
    ) -> TaskResultV10:
        t0 = time.time()
        actor = agent_id or f"agent_{task.role}"
        active_scope = scope or self.root_scope
        snapshot = self.os_bridge.capture_screen() if self.os_bridge is not None else None
        frame = current_frame if current_frame is not None else (
            snapshot.frame if snapshot is not None else torch.zeros(1, 3, self.model.cfg.image_size, self.model.cfg.image_size, device=self.model.device)
        )

        if task.is_sensitive and not self.safety_callback(task):
            span = self.blackboard.record_span(actor, task.role, "subtask", "blocked_by_safety_gate", t0, parent_span_id, {"task_id": task.task_id})
            return TaskResultV10(
                task_id=task.task_id, role=task.role, verifier_score=0.0, micro_verdicts=[],
                decoded_action_json=None, dreamed_branches=0, dream_bypassed_confident=False,
                ttt_report=None, mcp_result=None, world_delta_similarity=0.0, retries_used=0,
                recalled_from_memory=False, radix_prefix_hit_tokens=0, os_outcome=None,
                approved=False, status="blocked_by_safety_gate", span_id=span.span_id,
            )

        with torch.no_grad():
            vis_toks, _ = self.model.vision.encode_coarse(frame.to(self.model.device))
            vis_emb = vis_toks.mean(dim=1)
            goal_emb = self.model.tok_emb(task.prompt_ids.to(self.model.device)).mean(dim=1)
            recalled_skill = self.skill_memory.retrieve(vis_emb, goal_emb)
            recalled = recalled_skill is not None

        hit_len, forked_cache = self.radix_tree.match_longest_prefix(anchor_prefix_ids)
        if forked_cache is None:
            forked_cache = self.model.make_cache()

        micro_reqs = [
            MicroAgentRequest(f"{task.task_id}:{m_role}", m_role, task.prompt_ids)
            for m_role in task.micro_checks
        ]
        micro_verdicts = self.run_micro_agent_swarm_batched(micro_reqs)

        # Bug #2 Fix: Actually enforce Micro-Agent Swarm verdicts!
        micro_escalated = False
        for mv in micro_verdicts:
            if not mv.passed:
                if mv.micro_role == "safety_auditor" and self.enforce_micro_checks:
                    span = self.blackboard.record_span(
                        actor, task.role, "micro_veto", "blocked_by_micro_agent_veto",
                        t0, parent_span_id, {"task_id": task.task_id, "micro_role": mv.micro_role, "conf": mv.confidence},
                    )
                    return TaskResultV10(
                        task_id=task.task_id, role=task.role, verifier_score=mv.confidence,
                        micro_verdicts=micro_verdicts, decoded_action_json=None, dreamed_branches=0,
                        dream_bypassed_confident=False, ttt_report=None, mcp_result=None,
                        world_delta_similarity=0.0, retries_used=0, recalled_from_memory=recalled,
                        radix_prefix_hit_tokens=hit_len, os_outcome=None, approved=False,
                        status="blocked_by_micro_agent_veto", span_id=span.span_id,
                    )
                if mv.micro_role == "ui_bbox_verifier":
                    micro_escalated = True

        # Resolve MCP tool call (static or dynamically built from SharedBlackboard!)
        mcp_call = task.mcp_args_builder(self.blackboard) if task.mcp_args_builder is not None else task.mcp_tool_call
        if mcp_call is not None:
            tool_name, tool_args = mcp_call
            if tool_name not in active_scope.allowed_mcp_tools:
                mcp_res = {"ok": False, "error": f"Tool '{tool_name}' outside attenuated capability scope"}
            else:
                mcp_res = self.mcp_registry.invoke(tool_name, task.role, tool_args)
            status = "mcp_executed" if mcp_res.get("ok") else "mcp_denied_or_failed"
            span = self.blackboard.record_span(actor, task.role, f"mcp:{tool_name}", status, t0, parent_span_id, {"task_id": task.task_id})

            written_key: Optional[str] = None
            if mcp_res.get("ok") and task.write_key:
                self.blackboard.write(
                    key=task.write_key,
                    value=mcp_res.get("output"),
                    author_agent=actor,
                    author_role=task.role,
                    span_id=span.span_id,
                )
                written_key = task.write_key

            if context_mgr is not None:
                context_mgr.append_turn(
                    role=task.role,
                    content=f"MCP {tool_name}: {mcp_res}",
                    token_ids=task.prompt_ids[0].tolist(),
                    embedding=goal_emb,
                    state_updates={task.task_id: status},
                )
            return TaskResultV10(
                task_id=task.task_id, role=task.role, verifier_score=1.0 if mcp_res.get("ok") else 0.0,
                micro_verdicts=micro_verdicts, decoded_action_json=None, dreamed_branches=0,
                dream_bypassed_confident=False, ttt_report=None, mcp_result=mcp_res,
                world_delta_similarity=1.0, retries_used=0, recalled_from_memory=recalled,
                radix_prefix_hit_tokens=hit_len, os_outcome=None, approved=bool(mcp_res.get("ok")),
                status=status, blackboard_key_written=written_key, span_id=span.span_id,
            )

        decoded_json: Optional[str] = None
        dreamed_count = 0
        dream_bypassed = False
        chosen_cmd = task.action_command
        predicted_vis_delta: Optional[torch.Tensor] = None
        last_val = 0.0

        allowed_targets = (
            [e.label for e in snapshot.accessibility_tree if e.clickable]
            if snapshot is not None and snapshot.accessibility_tree
            else ["Open Settings", "Back Home"]
        )

        cer_reused = False
        if chosen_cmd is None:
            # Bug #3 Fix + CER (arXiv:2609.32166): Replay verified cached ActionCommand
            # directly in System-0 speed, bypassing full VLM decoding & dreaming!
            if (
                recalled_skill is not None
                and recalled_skill.action_command is not None
                and not micro_escalated
            ):
                chosen_cmd = recalled_skill.action_command  # type: ignore[assignment]
                decoded_json = recalled_skill.action_json
                last_val = recalled_skill.reward
                cer_reused = True
            elif task.use_counterfactual_dreaming or micro_escalated:
                best_branch, all_branches = self.dreamer.dream_and_select(
                    prompt_ids=task.prompt_ids,
                    parent_cache=forked_cache,
                    current_visual_emb=vis_emb,
                    allowed_targets=allowed_targets,
                    role=task.role,
                    force_dream=task.force_dream or micro_escalated,
                    use_ttt=task.enable_ttt,
                )
                chosen_cmd = best_branch.action_command
                decoded_json = best_branch.action_json
                predicted_vis_delta = best_branch.predicted_visual_delta
                last_val = best_branch.expected_value
                dreamed_count = len(all_branches)
                dream_bypassed = best_branch.bypassed_via_confidence_gate
            else:
                act_str, _, _, pred_delta, val, _, _, g_xy = self.model.generate_json_action(
                    prompt_ids=task.prompt_ids,
                    tokenizer=self.tokenizer,
                    cache=forked_cache.fork(),
                    role=task.role,
                    allowed_targets=allowed_targets,
                    use_ttt=task.enable_ttt,
                )
                chosen_cmd = self.tokenizer.parse_action_json(act_str, fallback_xy=g_xy)
                decoded_json = act_str
                predicted_vis_delta = pred_delta
                last_val = val

        last_sim = 1.0
        last_outcome: Optional[ActionOutcome] = None
        ttt_report: Optional[TTTUpdateReport] = None

        for attempt in range(self.max_retries + 1):
            with torch.no_grad():
                if predicted_vis_delta is None or attempt > 0:
                    out = self.model(
                        input_ids=task.prompt_ids,
                        role=task.role,
                        cache=forked_cache.fork(),
                        force_think_steps=0 if attempt == 0 else min(attempt, self.model.cfg.max_think_steps),
                        use_ttt=task.enable_ttt,
                    )
                    predicted_vis_delta = out.predicted_visual_delta
                    last_val = float(out.action_value.mean().item())

            if self.os_bridge is not None and chosen_cmd is not None and snapshot is not None:
                if not active_scope.can_mutate_ui:
                    span = self.blackboard.record_span(actor, task.role, "os_action", "blocked_by_capability_scope", t0, parent_span_id, {"task_id": task.task_id})
                    return TaskResultV10(
                        task_id=task.task_id, role=task.role, verifier_score=0.0,
                        micro_verdicts=micro_verdicts, decoded_action_json=decoded_json,
                        dreamed_branches=dreamed_count, dream_bypassed_confident=dream_bypassed,
                        ttt_report=None, mcp_result=None, world_delta_similarity=0.0,
                        retries_used=attempt, recalled_from_memory=recalled,
                        radix_prefix_hit_tokens=hit_len, os_outcome=None,
                        approved=False, status="blocked_by_capability_scope", span_id=span.span_id,
                        cer_reused=cer_reused, micro_escalated=micro_escalated,
                    )

                last_outcome = self.safety_gate.evaluate_and_execute(
                    self.os_bridge, chosen_cmd, snapshot
                )
                if last_outcome.blocked_by_safety:
                    span = self.blackboard.record_span(actor, task.role, "os_action", "blocked_by_os_safety_gate", t0, parent_span_id, {"task_id": task.task_id})
                    return TaskResultV10(
                        task_id=task.task_id, role=task.role, verifier_score=last_val,
                        micro_verdicts=micro_verdicts, decoded_action_json=decoded_json,
                        dreamed_branches=dreamed_count, dream_bypassed_confident=dream_bypassed,
                        ttt_report=None, mcp_result=None, world_delta_similarity=0.0,
                        retries_used=attempt, recalled_from_memory=recalled,
                        radix_prefix_hit_tokens=hit_len, os_outcome=last_outcome,
                        approved=False, status="blocked_by_os_safety_gate", span_id=span.span_id,
                        cer_reused=cer_reused, micro_escalated=micro_escalated,
                    )

                next_snap = self.os_bridge.capture_screen()
                with torch.no_grad():
                    cur_vis, _ = self.model.vision.encode_coarse(snapshot.frame)
                    next_vis, _ = self.model.vision.encode_coarse(next_snap.frame)
                    actual_delta = next_vis.mean(dim=1) - cur_vis.mean(dim=1)
                    if actual_delta.norm().item() < 1e-6:
                        last_sim = 1.0
                    else:
                        last_sim = float(
                            F.cosine_similarity(predicted_vis_delta, actual_delta, dim=-1).mean().item()
                        )

                if task.enable_ttt:
                    ttt_report = self.ttt_engine.adapt_on_observation(
                        prompt_ids=task.prompt_ids,
                        prev_frame=snapshot.frame,
                        actual_next_frame=next_snap.frame,
                        observed_reward=1.0 if last_outcome.success else 0.0,
                        role=task.role,
                        steps=2,
                    )

                if last_outcome.success and last_sim >= self.world_mismatch_threshold:
                    if not cer_reused:
                        self.skill_memory.store(
                            vis_emb, goal_emb, task.prompt_ids, reward=last_val,
                            action_json=decoded_json, action_command=chosen_cmd,
                        )
                    span = self.blackboard.record_span(actor, task.role, "os_action", "executed_verified", t0, parent_span_id, {"task_id": task.task_id})
                    written_key = None
                    if task.write_key:
                        self.blackboard.write(task.write_key, last_outcome.message, actor, task.role, span_id=span.span_id)
                        written_key = task.write_key
                    if context_mgr is not None:
                        context_mgr.append_turn(
                            role=task.role,
                            content=f"{task.task_id}: {last_outcome.message}",
                            token_ids=task.prompt_ids[0].tolist(),
                            embedding=predicted_vis_delta,
                            state_updates={task.task_id: "verified"},
                        )
                    return TaskResultV10(
                        task_id=task.task_id, role=task.role, verifier_score=last_val,
                        micro_verdicts=micro_verdicts, decoded_action_json=decoded_json,
                        dreamed_branches=dreamed_count, dream_bypassed_confident=dream_bypassed,
                        ttt_report=ttt_report, mcp_result=None, world_delta_similarity=last_sim,
                        retries_used=attempt, recalled_from_memory=recalled,
                        radix_prefix_hit_tokens=hit_len, os_outcome=last_outcome,
                        approved=True, status="executed_verified",
                        blackboard_key_written=written_key, span_id=span.span_id,
                        cer_reused=cer_reused, micro_escalated=micro_escalated,
                    )
                if cer_reused and recalled_skill is not None:
                    self.skill_memory.invalidate(recalled_skill)
                    cer_reused = False
                snapshot = next_snap
            else:
                span = self.blackboard.record_span(actor, task.role, "subtask", "executed", t0, parent_span_id, {"task_id": task.task_id})
                return TaskResultV10(
                    task_id=task.task_id, role=task.role, verifier_score=last_val,
                    micro_verdicts=micro_verdicts, decoded_action_json=decoded_json,
                    dreamed_branches=dreamed_count, dream_bypassed_confident=dream_bypassed,
                    ttt_report=None, mcp_result=None, world_delta_similarity=1.0,
                    retries_used=attempt, recalled_from_memory=recalled,
                    radix_prefix_hit_tokens=hit_len, os_outcome=last_outcome,
                    approved=True, status="executed", span_id=span.span_id,
                    cer_reused=cer_reused, micro_escalated=micro_escalated,
                )

        span = self.blackboard.record_span(actor, task.role, "os_action", "failed_after_reflection_retries", t0, parent_span_id, {"task_id": task.task_id})
        return TaskResultV10(
            task_id=task.task_id, role=task.role, verifier_score=last_val,
            micro_verdicts=micro_verdicts, decoded_action_json=decoded_json,
            dreamed_branches=dreamed_count, dream_bypassed_confident=dream_bypassed,
            ttt_report=ttt_report, mcp_result=None, world_delta_similarity=last_sim,
            retries_used=self.max_retries, recalled_from_memory=recalled,
            radix_prefix_hit_tokens=hit_len, os_outcome=last_outcome,
            approved=True, status="failed_after_reflection_retries", span_id=span.span_id,
            cer_reused=cer_reused, micro_escalated=micro_escalated,
        )

    def execute_dag(
        self,
        tasks: List[SubTaskV10],
        anchor_prefix_ids: List[int],
        current_frame: Optional[torch.Tensor] = None,
        context_mgr: Optional[HierarchicalContextManager] = None,
        scope: Optional[AgentCapabilityScope] = None,
    ) -> Dict[str, TaskResultV10]:
        """
        Topologically executes interdependent subtasks with:
          - Cycle detection
          - Strict upstream failure propagation (`skipped_upstream_failed`)
          - Opt-in recovery / incident handlers (`allow_on_upstream_failure=True`)
        """
        pending = {t.task_id: t for t in tasks}
        completed: Dict[str, TaskResultV10] = {}

        while pending:
            ready = [t for t in pending.values() if all(dep in completed for dep in t.depends_on)]
            if not ready:
                raise ValueError(f"Cycle or missing dependency in DAG: {list(pending.keys())}")
            for task in ready:
                failed_deps = [
                    dep for dep in task.depends_on
                    if completed[dep].status not in _SUCCESS_STATUSES
                ]
                if failed_deps and not task.allow_on_upstream_failure:
                    t0 = time.time()
                    span = self.blackboard.record_span(
                        f"agent_{task.role}", task.role, "dag_skip", "skipped_upstream_failed",
                        t0, details={"task_id": task.task_id, "failed_deps": failed_deps},
                    )
                    completed[task.task_id] = TaskResultV10(
                        task_id=task.task_id, role=task.role, verifier_score=0.0, micro_verdicts=[],
                        decoded_action_json=None, dreamed_branches=0, dream_bypassed_confident=False,
                        ttt_report=None, mcp_result=None, world_delta_similarity=0.0, retries_used=0,
                        recalled_from_memory=False, radix_prefix_hit_tokens=0, os_outcome=None,
                        approved=False, status="skipped_upstream_failed", span_id=span.span_id,
                    )
                else:
                    completed[task.task_id] = self.execute_subtask(
                        task=task,
                        anchor_prefix_ids=anchor_prefix_ids,
                        current_frame=current_frame,
                        context_mgr=context_mgr,
                        scope=scope,
                    )
                del pending[task.task_id]
        return completed


SubTaskV9 = SubTaskV10
TaskResultV9 = TaskResultV10
SubTaskV8 = SubTaskV10
TaskResultV8 = TaskResultV10
SubTaskV7 = SubTaskV10
TaskResultV7 = TaskResultV10
SubTaskV6 = SubTaskV10
TaskResultV6 = TaskResultV10
