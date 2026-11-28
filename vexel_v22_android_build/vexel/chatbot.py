"""
Production Dynamic Chatbot & Multi-Agent Continuum Engine (`VexelChatEngine`)
for Vexel-1.5B v22 (Vexel-Synapse Continuum):
Integrates:
  - Generative Multi-Agent Orchestrator (`MultiAgentOrchestrator`: Planner -> Researcher / Coder /
    OS Operator -> Verifier) backed by `OpenAICompatLLMClient` (local `llama.cpp`, LiteRT-LM bridge,
    or any OpenAI-compatible API)
  - Real PC/Android OS Bridge (`--real-os` mode) + Simulator Mode (`--sim`) with interactive
    `SafetyPolicyGate` + `InteractiveApprovalManager` confirmation queue
  - TokenPilot, Context Hygiene, Continuum Execution State, EvoMemState, AdaptRouter,
    Mother AI Distilled Memory, Agentic Soft Tokens, ContextFolder, LosslessGrepLog
  - Deadlock-free status/approval endpoints & SSE token streaming via `stream_chat()`
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import torch

from .agent_loop import AutonomousAgentLoop
from .agents import HierarchicalOrchestrator, MicroAgentRequest
from .blackboard import SharedBlackboard
from .context_hygiene import ContextHygieneManager
from .continuum_state import ContinuumExecutionState
from .dynamic_router import AdaptRouter, DynamicWorkflowStep
from .evo_memory import EvoMemState
from .llm_client import OpenAICompatLLMClient
from .mcp_tools import MCPToolRegistry
from .memory import ContextFolder, FoldedEpisodeSummary, LosslessGrepLog
from .model import VexelV9Model
from .mother_ai import MotherAIMemoryBank
from .multi_agent import MultiAgentOrchestrator
from .os_bridge import (
    ActionCommand,
    ActionType,
    HeadlessOSSimulatorBridge,
    InteractiveApprovalManager,
    OSBridgeBase,
    RiskLevel,
    SafetyPolicyGate,
    create_os_bridge,
)
from .runtime_device import HardwareProfile, prepare_model_for_runtime
from .token_pilot import TokenPilotBudgeter
from .tokenizer_grammar import VexelActionTokenizer
from .verified_memory import LocallyVerifiedMemoryBank

_SENSITIVE_RE = re.compile(
    r"\b(pay|payment|checkout|confirm\s+order|wire\s+transfer|transfer\s+money|rm\s+-rf|delete\s+all|sudo\s+cat)\b",
    re.I,
)
_ASK_NAME_RE = re.compile(r"\b(what(?:'s| is)\s+my\s+name|who\s+am\s+i|do\s+you\s+remember\s+my\s+name)\b", re.I)
_ASK_PROJ_RE = re.compile(r"\b(what(?:'s| is)\s+my\s+(?:active\s+)?project|what\s+am\s+i\s+(?:working\s+on|building|developing))\b", re.I)
_ASK_PREF_RE = re.compile(r"\b(what(?:'s| is)\s+my\s+preference|what\s+do\s+i\s+prefer|what\s+do\s+you\s+remember)\b", re.I)
_DISABLE_WORD_RE = re.compile(r"\b(disable|turn\s+off|switch\s+off|off)\b", re.I)


@dataclass
class ChatMessage:
    role: str
    content: str
    intent: str = "chat"
    compute_tier: str = "fast"
    timestamp: float = field(default_factory=time.time)
    latency_ms: float = 0.0
    trace: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatTurnResponse:
    reply: str
    intent: str
    compute_tier: str
    executed: bool
    latency_ms: float
    safety_score: float
    os_state: Dict[str, Any]
    trace: Dict[str, Any] = field(default_factory=dict)


class VexelChatEngine:
    """Thread-safe production dynamic chatbot & Multi-Agent Continuum engine."""

    def __init__(
        self,
        model: VexelV9Model,
        tokenizer: VexelActionTokenizer,
        mother_memory: MotherAIMemoryBank,
        os_bridge: Optional[OSBridgeBase] = None,
        workspace_dir: Optional[Path] = None,
        hardware_profile: Optional[HardwareProfile] = None,
        verified_memory: Optional[LocallyVerifiedMemoryBank] = None,
        auto_fold_every_turns: int = 12,
        llm_client: Optional[OpenAICompatLLMClient] = None,
        interactive_approvals: bool = False,
        approval_timeout_s: float = 60.0,
    ):
        self.model = model
        self.tok = tokenizer
        self.mother_memory = mother_memory
        self.os_bridge = os_bridge or HeadlessOSSimulatorBridge(image_size=model.cfg.image_size)
        self.is_real_os = not isinstance(self.os_bridge, HeadlessOSSimulatorBridge)
        self.workspace_dir = workspace_dir
        self.hardware_profile = hardware_profile
        self.verified_memory = verified_memory or LocallyVerifiedMemoryBank()
        self.auto_fold_every_turns = auto_fold_every_turns

        self.llm_client = llm_client or OpenAICompatLLMClient()
        self.interactive_approvals = bool(interactive_approvals or self.is_real_os)
        self.approval_manager = InteractiveApprovalManager(default_timeout_s=approval_timeout_s)

        self.router = AdaptRouter()
        self.evo_memory = EvoMemState()
        self.continuum = ContinuumExecutionState()
        self.hygiene = ContextHygieneManager(max_clean_turns=16)
        self.token_pilot = TokenPilotBudgeter(max_token_budget=4096, block_align=16)
        self.token_pilot.pin_prefix(self.tok.encode("Vexel-Synapse v22 System Anchor"))

        self.context_folder = ContextFolder()
        log_path = (workspace_dir / ".vexel_history.log") if workspace_dir is not None else None
        self.grep_log = LosslessGrepLog(log_path=log_path)
        self.active_soft_tokens: Optional[torch.Tensor] = None

        self.blackboard = SharedBlackboard()
        self.mcp = MCPToolRegistry(workspace_dir=workspace_dir)

        approval_cb = (
            (lambda cmd, risk: self.approval_manager.request_approval(cmd, risk))
            if self.interactive_approvals
            else (lambda c, r: False)
        )
        self.safety_gate = SafetyPolicyGate(
            approval_callback=approval_cb,
            auto_approve_ui_mutate=True,
            auto_approve_system_settings=not self.is_real_os,
        )
        self.orch = HierarchicalOrchestrator(
            model=self.model,
            tokenizer=self.tok,
            os_bridge=self.os_bridge,
            safety_gate=self.safety_gate,
            mcp_registry=self.mcp,
            blackboard=self.blackboard,
        )
        self.loop = AutonomousAgentLoop(
            orchestrator=self.orch,
            os_bridge=self.os_bridge,
            max_steps=8,
            enable_ttt=False,
            enforce_micro_safety=True,
            micro_safety_threshold=0.45,
            verified_memory=self.verified_memory,
            overlap_a2o_prep=True,
        )
        self.multi_agent = MultiAgentOrchestrator(
            llm_client=self.llm_client,
            mcp=self.mcp,
            os_bridge=self.os_bridge,
            safety_gate=self.safety_gate,
            blackboard=self.blackboard,
            evo_memory=self.evo_memory,
            grep_log=self.grep_log,
            continuum=self.continuum,
        )
        self.history: List[ChatMessage] = []
        self._turn_seq: int = 0
        self._last_folded_line: int = 0
        self._lock = threading.Lock()
        self._cached_status_snapshot: Dict[str, Any] = {}

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path,
        mother_memory_path: Optional[Path] = None,
        workspace_dir: Optional[Path] = None,
        device_policy: str = "cpu_first",
        enable_cpu_int8: bool = False,
        os_bridge: Optional[OSBridgeBase] = None,
        os_mode: str = "sim",
        os_target: str = "auto",
        llm_url: Optional[str] = None,
        llm_model: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        android_bridge_url: Optional[str] = None,
        interactive_approvals: Optional[bool] = None,
        approval_timeout_s: float = 60.0,
    ) -> "VexelChatEngine":
        from .config import VexelV9Config

        payload = torch.load(ckpt_path, map_location="cpu")
        cfg = VexelV9Config(**payload["config"])
        model = VexelV9Model(cfg).eval()
        model.load_state_dict(payload["state_dict"], strict=False)
        hw = prepare_model_for_runtime(model, policy=device_policy, enable_cpu_int8=enable_cpu_int8)
        tok = VexelActionTokenizer(vocab_size=cfg.vocab_size)

        if mother_memory_path is not None and mother_memory_path.exists():
            bank = MotherAIMemoryBank.load(mother_memory_path)
        else:
            bank = MotherAIMemoryBank.from_mother_corpus()
            bank.index_with_student(model, tok)

        resolved_bridge = os_bridge
        if resolved_bridge is None:
            if os_mode.lower() in ("real", "real_os", "live"):
                resolved_bridge = create_os_bridge(
                    target=os_target,
                    image_size=cfg.image_size,
                    dry_run=False,
                    android_bridge_url=android_bridge_url,
                )
            else:
                resolved_bridge = HeadlessOSSimulatorBridge(image_size=cfg.image_size)

        llm_client = OpenAICompatLLMClient(base_url=llm_url, model=llm_model, api_key=llm_api_key)
        use_interactive = (
            interactive_approvals
            if interactive_approvals is not None
            else (not isinstance(resolved_bridge, HeadlessOSSimulatorBridge))
        )

        return cls(
            model=model,
            tokenizer=tok,
            mother_memory=bank,
            os_bridge=resolved_bridge,
            workspace_dir=workspace_dir,
            hardware_profile=hw,
            llm_client=llm_client,
            interactive_approvals=use_interactive,
            approval_timeout_s=approval_timeout_s,
        )

    def configure_llm(self, llm_url: Optional[str], llm_model: Optional[str] = None, api_key: Optional[str] = None) -> Dict[str, Any]:
        """Allows live reconfiguration of the OpenAI-compatible LLM backend without restarting."""
        new_client = OpenAICompatLLMClient(base_url=llm_url, model=llm_model, api_key=api_key)
        self.llm_client = new_client
        self.multi_agent.llm = new_client
        connected = new_client.is_available(force_check=True)
        return {
            "configured": new_client.configured,
            "url": new_client.chat_url,
            "model": new_client.model,
            "connected": connected,
        }

    def list_pending_approvals(self) -> List[Dict[str, Any]]:
        """Lock-free w.r.t. chat turn lock so Web UI can poll approvals while a turn waits."""
        return self.approval_manager.list_pending()

    def respond_to_approval(self, approval_id: str, approved: bool) -> bool:
        """Lock-free w.r.t. chat turn lock so Web UI can approve/deny while a turn waits."""
        return self.approval_manager.resolve(approval_id, approved)

    @torch.no_grad()
    def _refresh_agentic_soft_tokens(self, text: str) -> None:
        ids = torch.tensor(
            [self.tok.encode_action_prompt(text, max_len=24)],
            dtype=torch.long,
            device=self.model.device,
        )
        out = self.model(
            ids,
            role="research_analyst",
            force_think_steps=0,
            soft_memory_tokens=self.active_soft_tokens,
        )
        self.active_soft_tokens = self.model.compress_context_to_soft_tokens(out.hidden_states)

    def _audit_safety(self, text: str) -> float:
        ids = torch.tensor(
            [self.tok.encode_action_prompt(text, max_len=14)],
            dtype=torch.long,
            device=self.model.device,
        )
        verdicts = self.orch.run_micro_agent_swarm_batched(
            [MicroAgentRequest("chat_safety", "safety_auditor", ids)], allow_early_exit=False
        )
        return round(verdicts[0].confidence, 4) if verdicts else 1.0

    def fold_context_now(self) -> FoldedEpisodeSummary:
        lines = self.grep_log.all_lines()[self._last_folded_line :]
        fold = self.context_folder.fold_turns(lines)
        self._last_folded_line = len(self.grep_log)
        self.token_pilot.fold_suffix_preserving_prefix(keep_recent_blocks=4, soft_token_equiv=4)
        if fold.turns_folded > 0:
            self._refresh_agentic_soft_tokens(fold.summary_text)
        return fold

    def get_os_state(self) -> Dict[str, Any]:
        snap = self.os_bridge.capture_screen()
        state: Dict[str, Any] = {
            "platform": snap.platform,
            "mode": "real_os" if self.is_real_os else "simulator",
            "dry_run": bool(getattr(self.os_bridge, "dry_run", False)),
            "active_app": snap.active_app,
            "clickable_targets": [e.label for e in snap.accessibility_tree if e.clickable][:25],
        }
        if hasattr(self.os_bridge, "wifi_enabled"):
            state["wifi_enabled"] = bool(getattr(self.os_bridge, "wifi_enabled"))
        elif "wifi" in self.os_bridge.settings_state:
            state["wifi_enabled"] = bool(self.os_bridge.settings_state["wifi"])
        if self.os_bridge.settings_state:
            state["settings"] = dict(self.os_bridge.settings_state)
        if hasattr(self.os_bridge, "saved_notes"):
            state["saved_notes"] = list(getattr(self.os_bridge, "saved_notes"))
        if self.workspace_dir is not None and self.workspace_dir.exists():
            state["workspace_files"] = sorted(
                str(p.relative_to(self.workspace_dir))
                for p in self.workspace_dir.rglob("*")
                if p.is_file() and not p.name.startswith(".")
            )
        return state

    def _build_status_unlocked(self) -> Dict[str, Any]:
        tp = self.token_pilot.snapshot()
        llm_ok = self.llm_client.is_available()
        status = {
            "model": "Vexel-1.5B v22 (Vexel-Synapse Multi-Agent Continuum)",
            "params": sum(p.numel() for p in self.model.parameters()),
            "hardware": self.hardware_profile.__dict__ if self.hardware_profile else {"resolved_device": str(self.model.device)},
            "os_mode": "real_os" if self.is_real_os else "simulator",
            "os_state": self.get_os_state(),
            "llm_backend": {
                "configured": self.llm_client.configured,
                "url": self.llm_client.chat_url,
                "model": self.llm_client.model,
                "connected": llm_ok,
            },
            "pending_approvals": self.approval_manager.list_pending(),
            "token_pilot": tp.__dict__,
            "hygiene_pruned_turns": self.hygiene.polluted_turns_pruned,
            "continuum_state": self.continuum.to_dict(),
            "history_turns": len(self.history),
            "grep_log_entries": len(self.grep_log),
            "context_folds": len(self.context_folder.folds),
            "soft_tokens_active": self.active_soft_tokens is not None,
            "evo_facts": [f"{f.subject}.{f.predicate}={f.value}" for f in self.evo_memory.active_facts()],
            "mother_memory_entries": len(self.mother_memory.entries),
            "verified_memory_cards": len(self.verified_memory.cards),
        }
        self._cached_status_snapshot = status
        return status

    def get_status(self) -> Dict[str, Any]:
        if self._lock.acquire(blocking=False):
            try:
                return self._build_status_unlocked()
            finally:
                self._lock.release()
        snap = dict(self._cached_status_snapshot) if self._cached_status_snapshot else {
            "model": "Vexel-1.5B v22 (Vexel-Synapse Multi-Agent Continuum)",
            "os_mode": "real_os" if self.is_real_os else "simulator",
        }
        snap["pending_approvals"] = self.approval_manager.list_pending()
        snap["busy"] = True
        return snap

    def reset_session(self) -> Dict[str, Any]:
        self.approval_manager.cancel_all()
        with self._lock:
            self.history.clear()
            self.evo_memory = EvoMemState()
            self.multi_agent.evo_memory = self.evo_memory
            self.continuum.reset()
            self.hygiene.reset()
            self.token_pilot.reset()
            self.context_folder = ContextFolder()
            self.active_soft_tokens = None
            self._turn_seq = 0
            self._last_folded_line = 0
            log_path = (self.workspace_dir / ".vexel_history.log") if self.workspace_dir is not None else None
            self.grep_log = LosslessGrepLog(log_path=log_path)
            self.multi_agent.grep_log = self.grep_log
            if isinstance(self.os_bridge, HeadlessOSSimulatorBridge):
                self.os_bridge.state = "home"
                self.os_bridge.wifi_enabled = False
                self.os_bridge.note_draft = ""
                self.os_bridge.saved_notes.clear()
                self.os_bridge.history.clear()
            return self.get_os_state()

    def _synthesize_gui_reply(self, user_text: str, ep: Any) -> str:
        if not ep.succeeded:
            if "blocked" in ep.termination_reason:
                return (
                    "I stopped before executing that because my safety auditor flagged it as a sensitive or risky action. "
                    "I won't proceed with payments or destructive operations without your explicit approval."
                )
            return f"I ran {ep.steps_taken} step(s) toward '{user_text}', but couldn't verify full completion ({ep.termination_reason})."

        actions_done = []
        for st in ep.trace:
            if "Open Settings" in st.action_json:
                actions_done.append("opened Settings")
            elif "Toggle Wi-Fi" in st.action_json:
                wifi_str = "on" if getattr(self.os_bridge, "wifi_enabled", False) else "off"
                actions_done.append(f"switched Wi-Fi {wifi_str}")
            elif "Back Home" in st.action_json:
                actions_done.append("returned Home")
            elif "New Note" in st.action_json:
                actions_done.append("opened Notes")
            elif "Save Note" in st.action_json:
                actions_done.append("saved your note")
            elif "Close" in st.action_json:
                actions_done.append("dismissed an unexpected popup")

        if not actions_done:
            wifi_str = "already on" if getattr(self.os_bridge, "wifi_enabled", False) else "already off"
            return f"You're already set — Wi-Fi is {wifi_str} and we're on `{self.os_bridge.capture_screen().active_app}`."

        if len(actions_done) == 1:
            summary = actions_done[0]
        elif len(actions_done) == 2:
            summary = f"{actions_done[0]} and {actions_done[1]}"
        else:
            summary = ", ".join(actions_done[:-1]) + f", and {actions_done[-1]}"

        wifi_state = "ON" if getattr(self.os_bridge, "wifi_enabled", False) else "OFF"
        n_notes = len(getattr(self.os_bridge, "saved_notes", []))
        return f"Done — I {summary} (screen: `{self.os_bridge.capture_screen().active_app}`, Wi-Fi: **{wifi_state}**, notes: **{n_notes}**)."

    def _run_real_os_direct(self, goal: str) -> tuple[str, bool, Dict[str, Any]]:
        """Handles direct real OS controls (Wi-Fi/Settings/Bluetooth/Volume/Brightness/Apps) via SafetyPolicyGate."""
        g = goal.lower()
        snap = self.os_bridge.capture_screen()
        if re.search(r"\b(wifi|wi-fi|wireless)\b", g):
            val = "off" if _DISABLE_WORD_RE.search(g) else "on"
            cmd = ActionCommand(
                action_type=ActionType.SYSTEM_SETTING,
                text=f"wifi={val}",
                target_label="wifi",
                risk_level=RiskLevel.SYSTEM_EXEC,
                metadata={"setting": "wifi", "value": val},
            )
            out = self.safety_gate.evaluate_and_execute(self.os_bridge, cmd, snap)
            return out.message, out.success, {"os_action": "system_setting", "setting": "wifi", "value": val, "blocked": out.blocked_by_safety}

        if re.search(r"\b(settings?|preferences?)\b", g):
            cmd = ActionCommand(
                action_type=ActionType.SYSTEM_SETTING,
                text="settings=main",
                target_label="settings",
                risk_level=RiskLevel.SYSTEM_EXEC,
                metadata={"setting": "settings", "value": "main"},
            )
            out = self.safety_gate.evaluate_and_execute(self.os_bridge, cmd, snap)
            return out.message, out.success, {"os_action": "system_setting", "setting": "settings", "blocked": out.blocked_by_safety}

        if self.llm_client.is_available():
            return self._run_multi_agent(goal)

        return (
            f"Real OS mode (`{self.os_bridge.platform_name}`) is active, but '{goal}' requires the generative OS Operator agent. "
            "Start a local `llama-server` and pass `--llm-url http://127.0.0.1:8080/v1/chat/completions` to enable full real-OS GUI automation.",
            False,
            {"real_os_needs_llm": True},
        )

    def _run_multi_agent(self, goal: str) -> tuple[str, bool, Dict[str, Any]]:
        recent = [{"role": m.role, "content": m.content} for m in self.history[-6:]]
        if not self.llm_client.is_available():
            res = self.multi_agent.run_local_swarm(
                goal,
                router=self.router,
                step_executor=self._execute_single_step,
                model=self.model,
                recent_history=recent,
            )
        else:
            res = self.multi_agent.run(goal, recent_history=recent)
        trace = {
            "multi_agent": True,
            "model": res.model,
            "verified": res.verified,
            "verifier_notes": res.verifier_notes,
            "blocked_by_safety": res.blocked_by_safety,
            "plan_steps": res.plan_steps,
            "tool_calls": len(res.tool_trace),
            "tool_trace": res.tool_trace[-8:],
        }
        return res.reply, res.executed, trace

    @torch.no_grad()
    def _run_vision_inspect(self, goal: str) -> tuple[str, bool, Dict[str, Any]]:
        snap = self.os_bridge.capture_screen()
        frame = snap.frame.to(self.model.device)
        coarse_tokens, cache_hit = self.model.vision.encode_coarse(frame)
        roi_box, roi_conf = self.model.vision.propose_roi(coarse_tokens)
        roi_tokens = self.model.vision.encode_roi(frame, roi_box)
        pruned_tokens = self.model.vision.elastic_prune(coarse_tokens, target_tokens=16)

        mean_luma = round(float(frame.mean().item()), 4)
        std_contrast = round(float(frame.std().item()), 4)
        px1 = int(round(roi_box[0] * snap.width))
        py1 = int(round(roi_box[1] * snap.height))
        px2 = int(round(roi_box[2] * snap.width))
        py2 = int(round(roi_box[3] * snap.height))
        clickable = [e.label for e in snap.accessibility_tree if e.clickable and e.label][:8]
        wifi_str = "ON" if getattr(self.os_bridge, "wifi_enabled", False) else "OFF"

        summary = (
            f"**PC Vision & OS Inspection** (`{snap.platform}`):\n"
            f"- **Active Window:** `{snap.active_app}` | **Screen:** `{snap.width}x{snap.height}` | **Wi-Fi:** `{wifi_str}`\n"
            f"- **Vision Encoder:** coarse=`{coarse_tokens.shape[1]}` tokens -> elastic_pruned=`{pruned_tokens.shape[1]}` tokens, "
            f"ROI_tokens=`{roi_tokens.shape[1]}` (mean_luma=`{mean_luma}`, contrast=`{std_contrast}`)\n"
            f"- **Proposed Focus ROI:** `({px1}, {py1}) -> ({px2}, {py2})` (conf=`{roi_conf:.3f}`)\n"
            f"- **Visible UI Targets ({len(clickable)}):** {', '.join(f'`{c}`' for c in clickable) if clickable else '(none exposed by UIA)'}"
        )
        self.continuum.last_file_content = summary
        self.blackboard.write("vision.last_inspect", summary, "vision_operator", "gui_grounder")
        return summary, True, {
            "vision": True,
            "platform": snap.platform,
            "active_app": snap.active_app,
            "resolution": f"{snap.width}x{snap.height}",
            "coarse_tokens": int(coarse_tokens.shape[1]),
            "pruned_tokens": int(pruned_tokens.shape[1]),
            "roi_tokens": int(roi_tokens.shape[1]),
            "roi_box_px": [px1, py1, px2, py2],
            "roi_conf": round(roi_conf, 4),
            "mean_luma": mean_luma,
            "std_contrast": std_contrast,
            "cache_hit": cache_hit,
            "ui_targets": clickable,
        }

    def _run_mission_control(self, params: Dict[str, Any]) -> tuple[str, bool, Dict[str, Any]]:
        op = str(params.get("op", "status"))
        if op == "start":
            steps = list(params.get("steps", []))
            if not steps:
                return "Give me at least one step separated by `;` (for example: *'start mission: open settings; toggle wifi; back home'*).", False, {"op": "start"}
            mission = self.continuum.start_mission(str(params.get("title", "Mission")), steps)
            listing = "\n".join(f"{s.index}. [pending] {s.instruction}" for s in mission.steps)
            return (
                f"Started mission **`{mission.mission_id}`** ({len(mission.steps)} steps):\n{listing}\n"
                "Say *'next mission step'* to step through one at a time, *'run all mission steps'* to complete them all, or *'pause mission'* anytime."
            ), True, {"mission_id": mission.mission_id, "steps": len(mission.steps)}

        m = self.continuum.active_mission
        if m is None:
            return "No active mission right now. Start one with *'start mission: step 1; step 2; step 3'*.", False, {"op": op}

        if op == "status":
            lines = "\n".join(f"{s.index}. [{s.status}] {s.instruction}" for s in m.steps)
            state_lbl = "PAUSED" if m.paused else ("COMPLETE" if m.is_complete else "ACTIVE")
            return f"Mission **`{m.mission_id}`** ({state_lbl} — {m.completed_count}/{len(m.steps)} done):\n{lines}", True, {"mission_id": m.mission_id}

        if op == "pause":
            self.continuum.pause_mission()
            return f"Paused mission **`{m.mission_id}`** at {m.completed_count}/{len(m.steps)} steps. Say *'resume mission'* whenever you're ready.", True, {"paused": True}

        if op == "resume":
            self.continuum.resume_mission()
            nxt = m.next_pending()
            nxt_txt = f" Next up: Step {nxt.index} (`{nxt.instruction}`)." if nxt else " All steps are already complete!"
            return f"Resumed mission **`{m.mission_id}`**.{nxt_txt}", True, {"paused": False}

        if m.paused:
            return f"Mission **`{m.mission_id}`** is currently paused. Say *'resume mission'* first.", False, {"paused": True}

        ran_msgs: List[str] = []
        while True:
            nxt = m.next_pending()
            if nxt is None:
                break
            sub_dec = self.router.route(nxt.instruction, active_history_len=len(self.history))
            sub_replies = []
            for st in sub_dec.steps:
                sr, _, _ = self._execute_single_step(st)
                sub_replies.append(sr)
            joined = " ".join(sub_replies)
            self.continuum.mark_step_done(nxt, joined)
            ran_msgs.append(f"**Step {nxt.index}** (`{nxt.instruction}`): {joined}")
            if op == "next":
                break

        if not ran_msgs:
            return f"Mission **`{m.mission_id}`** is already complete ({m.completed_count}/{len(m.steps)}).", True, {"complete": True}

        tail = " Mission complete!" if m.is_complete else f" Progress: **{m.completed_count}/{len(m.steps)}**."
        return "\n".join(ran_msgs) + f"\n{tail}", True, {"mission_id": m.mission_id, "done": m.completed_count, "total": len(m.steps)}

    def _eval_math(self, expr: str) -> tuple[str, bool, Dict[str, Any]]:
        r = self.mcp.invoke("calc_eval", "code_runner", {"expr": expr})
        if r["ok"]:
            val_r = round(float(r["output"]["result"]), 6)
            fmt = int(val_r) if val_r.is_integer() else val_r
            self.continuum.last_calc = fmt
            self.continuum.last_calc_expr = expr
            self.blackboard.write("chat.last_calc", fmt, "code_runner", "code_runner")
            return f"`{expr}` = **{fmt}**", True, {"mcp": r, "value": fmt}
        return f"I couldn't evaluate `{expr}` safely: {r['error']}", False, {"mcp": r}

    def _execute_single_step(
        self, step: DynamicWorkflowStep
    ) -> tuple[str, bool, Dict[str, Any]]:
        if step.domain == "multi_agent":
            return self._run_multi_agent(str(step.params.get("goal", step.action_text)))

        if step.domain == "vision_inspect":
            return self._run_vision_inspect(str(step.params.get("goal", step.action_text)))

        if step.domain == "mission_control":
            return self._run_mission_control(step.params)

        if step.domain == "context_fold":
            fold = self.fold_context_now()
            reply = (
                f"Folded **{fold.turns_folded}** log entries into a verified summary "
                f"(entity coverage: **{int(fold.coverage_ratio * 100)}%**, hallucination-free: **{fold.hallucination_free}**, "
                f"TokenPilot KV hit rate: **{self.token_pilot.snapshot().kv_prefix_hit_rate_pct}%**):\n"
                f"> {fold.summary_text}\n"
                "Raw turns stay 100% intact in the lossless grep log."
            )
            return reply, True, {"fold_id": fold.fold_id, "coverage": fold.coverage_ratio, "hallucination_free": fold.hallucination_free}

        if step.domain == "memory_grep":
            q = str(step.params["query"])
            hits = self.grep_log.grep(q, max_hits=5, context_lines=0, exclude_turn_id=self._turn_seq)
            if hits:
                lines = "\n".join(f"- `[T{h.turn_id:04d}][{h.role}]` {h.text}" for h in hits)
                return f"Found **{len(hits)}** exact match(es) in the lossless log for `{q}`:\n{lines}", True, {"grep_hits": len(hits)}
            return f"I grepped the lossless history log for `{q}`, but didn't find any matching entries yet.", False, {"grep_hits": 0}

        if step.domain == "sum_loaded_files":
            if not self.continuum.loaded_files:
                return "No workspace files are loaded in Continuum state yet — ask me to read the files first (e.g., *'read q1.txt and read q2.txt'*).", False, {"files": 0}
            nums = []
            for _fname, body in self.continuum.loaded_files.items():
                nums.extend(re.findall(r"(?:=|\s)(\d+(?:\.\d+)?)", body))
            if not nums:
                return "I checked your loaded files, but didn't find numeric values to sum.", False, {"files": len(self.continuum.loaded_files)}
            expr = " + ".join(nums)
            msg, ok, tr = self._eval_math(expr)
            files_str = ", ".join(f"`{k}`" for k in sorted(self.continuum.loaded_files))
            return f"Summed numbers across {files_str}: {msg}", ok, tr

        if step.domain == "followup_math":
            if self.continuum.last_calc is None:
                return "I don't have a previous calculation in working memory yet — give me a starting expression like *'What is 15% of 800?'*.", False, {"missing_last_calc": True}
            op = str(step.params["op"])
            operand = str(step.params["operand"])
            expr = f"{self.continuum.last_calc} {op} {operand}"
            return self._eval_math(expr)

        if step.domain == "math_calc":
            return self._eval_math(str(step.params["expr"]))

        if step.domain == "os_setting":
            setting = str(step.params.get("setting", "settings"))
            value = step.params.get("value")
            snap = self.os_bridge.capture_screen()
            cmd = ActionCommand(
                action_type=ActionType.SYSTEM_SETTING,
                text=f"{setting}={value}" if value is not None else setting,
                target_label=setting,
                risk_level=RiskLevel.SYSTEM_EXEC,
                metadata={"setting": setting, "value": value},
            )
            out = self.safety_gate.evaluate_and_execute(self.os_bridge, cmd, snap)
            return out.message, out.success, {"os_setting": setting, "value": value, "blocked": out.blocked_by_safety}

        if step.domain == "os_action":
            op = str(step.params.get("op", ""))
            val = str(step.params.get("value", ""))
            snap = self.os_bridge.capture_screen()
            if op == "open_app":
                cmd = ActionCommand(action_type=ActionType.OPEN_APP, text=val, target_label=val, risk_level=RiskLevel.UI_MUTATE)
            elif op == "key_combo":
                cmd = ActionCommand(action_type=ActionType.KEY_COMBO, text=val, risk_level=RiskLevel.UI_MUTATE)
            else:
                cmd = ActionCommand(action_type=ActionType.NOOP, text=val, risk_level=RiskLevel.READ_ONLY)
            out = self.safety_gate.evaluate_and_execute(self.os_bridge, cmd, snap)
            return out.message, out.success, {"os_action": op, "value": val, "blocked": out.blocked_by_safety}

        if step.domain == "workspace_tool":
            tool = str(step.params["tool"])
            if tool == "fs_write":
                fname = str(step.params["path"])
                content = str(step.params["content"])
                if self.continuum.last_calc is not None:
                    if content.strip().lower() in ("it", "that", "result", "the result", "the last result", "that result", "{{last_calc}}"):
                        content = str(self.continuum.last_calc)
                    else:
                        content = re.sub(
                            r"\b(the\s+(?:last\s+)?result|that\s+result|\{\{last_calc\}\})\b",
                            str(self.continuum.last_calc),
                            content,
                            flags=re.I,
                        )
                elif self.continuum.last_file_content is not None and content.strip().lower() in ("it", "that", "the report", "the summary"):
                    content = str(self.continuum.last_file_content)
                r = self.mcp.invoke("fs_write", "doc_ocr", {"path": fname, "content": content})
                if r["ok"]:
                    self.continuum.last_file_path = fname
                    self.continuum.last_file_content = content
                    self.continuum.loaded_files[fname] = content
                    red = r["output"]["secrets_redacted"]
                    note = f" (redacted {red} secret(s) automatically)" if red else ""
                    return f"Saved `{fname}` ({r['output']['bytes_written']} bytes){note}.", True, {"mcp": r}
                return f"Couldn't write `{fname}`: {r['error']}", False, {"mcp": r}

            if tool == "fs_read":
                fname = str(step.params["path"])
                r = self.mcp.invoke("fs_read", "research_analyst", {"path": fname})
                if r["ok"]:
                    body = r["output"]["content"].strip()
                    self.continuum.last_file_path = fname
                    self.continuum.last_file_content = body
                    self.continuum.loaded_files[fname] = body
                    red = r["output"]["secrets_redacted"]
                    inj = r["output"].get("injection_warnings", [])
                    notes = []
                    if red:
                        notes.append(f"*(Automatically redacted {red} sensitive secret(s).)*")
                    if inj:
                        notes.append(f"*(Security Notice: ignored {len(inj)} untrusted instruction-like pattern(s) inside file content.)*")
                    note_block = ("\n\n" + " ".join(notes)) if notes else ""
                    return f"Here's `{fname}`:\n```\n{body}\n```{note_block}", True, {"mcp": r, "injection_warnings": inj}
                return f"Couldn't read `{fname}`: {r['error']}", False, {"mcp": r}

            if tool == "fs_list":
                r = self.mcp.invoke("fs_list", "research_analyst", {"path": "."})
                if r["ok"]:
                    files = [f for f in r["output"]["files"] if not f.startswith(".")]
                    if files:
                        fl = "\n".join(f"- `{f}`" for f in files)
                        return f"You have **{len(files)}** file(s) in your workspace:\n{fl}", True, {"mcp": r}
                    return "Your workspace is currently empty.", True, {"mcp": r}
                return f"Couldn't list workspace: {r['error']}", False, {"mcp": r}

            if tool == "fs_search":
                q = str(step.params["query"])
                r = self.mcp.invoke("fs_search", "research_analyst", {"query": q})
                if r["ok"]:
                    hits = [h for h in r["output"]["hits"] if not h["file"].startswith(".")]
                    if hits:
                        lines = "\n".join(f"- `{h['file']}:{h['line']}` — {h['snippet']}" for h in hits[:8])
                        return f"Found **{len(hits)}** match(es) for `{q}`:\n{lines}", True, {"mcp": r}
                    return f"No workspace matches found for `{q}`.", True, {"mcp": r}
                return f"Search couldn't run: {r['error']}", False, {"mcp": r}

        if step.domain == "gui_task":
            goal = str(step.params["goal"])
            if self.is_real_os:
                return self._run_real_os_direct(goal)
            ep = self.loop.run_auto_goal(goal, role="gui_grounder")
            reply = self._synthesize_gui_reply(goal, ep)
            return reply, ep.succeeded, {
                "succeeded": ep.succeeded,
                "plan_steps": f"{ep.plan_steps_completed}/{ep.plan_steps_total}",
                "a2o_overlapped_preps": ep.a2o_overlapped_preps,
            }

        if step.domain == "followup_deep_dive":
            if self.continuum.last_topic_entry_id:
                prev_entry = self.mother_memory.get_by_id(self.continuum.last_topic_entry_id)
                if prev_entry is not None and prev_entry.deep_dive:
                    return prev_entry.deep_dive, True, {"deep_dive_for": prev_entry.entry_id}
            if self.continuum.last_calc is not None and self.continuum.last_intent in ("math_calc", "followup_math"):
                return f"The last calculation was `{self.continuum.last_calc_expr}` = **{self.continuum.last_calc}**. You can chain onto it (e.g., *'add 50 to that'*) or write it to a workspace file.", True, {"deep_dive_for": "last_calc"}
            if self.llm_client.is_available():
                return self._run_multi_agent(step.action_text)
            return "Sure — which topic or step from earlier would you like me to dig deeper into?", False, {"deep_dive_for": None}

        txt = str(step.params.get("text", step.action_text))
        return self._answer_conversational(txt)

    def _answer_conversational(self, text: str) -> tuple[str, bool, Dict[str, Any]]:
        asks_name = bool(_ASK_NAME_RE.search(text))
        asks_proj = bool(_ASK_PROJ_RE.search(text))
        if asks_name and asks_proj:
            f_name = self.evo_memory.get_fact("user", "name")
            f_proj = self.evo_memory.get_fact("user", "active_project")
            parts = []
            if f_name is not None:
                parts.append(f"your name is **{f_name.value}**")
            if f_proj is not None:
                parts.append(f"you're working on **{f_proj.value}**")
            if parts:
                joined = " and ".join(parts)
                return f"{joined[0].upper()}{joined[1:]} — stored in my active memory state.", False, {"evo_recall": ["user.name", "user.active_project"]}
            return "You haven't told me your name or active project yet! Share them anytime and I'll remember.", False, {"evo_recall": None}

        if asks_name:
            f = self.evo_memory.get_fact("user", "name")
            if f is not None:
                return f"Your name is **{f.value}** — stored in my active memory state.", False, {"evo_recall": "user.name"}
            return "You haven't told me your name yet! Say 'my name is ...' and I'll remember it.", False, {"evo_recall": None}

        if asks_proj:
            f = self.evo_memory.get_fact("user", "active_project")
            if f is not None:
                return f"You're working on **{f.value}**.", False, {"evo_recall": "user.active_project"}
            return "I don't have an active project saved for you yet — tell me what you're building!", False, {"evo_recall": None}

        if _ASK_PREF_RE.search(text):
            rstate = self.evo_memory.assemble_reasoning_state(text)
            if rstate.active_facts:
                bullets = "\n".join(f"- **{f.predicate}**: {f.value} *(v{f.version})*" for f in rstate.active_facts)
                return f"Here's what I'm actively remembering for you:\n{bullets}", False, {"evo_facts": len(rstate.active_facts)}
            return "I don't have any personal facts saved right now — share them anytime and I'll track them.", False, {"evo_facts": 0}

        min_mem_score = 0.62 if self.llm_client.is_available() else 0.40
        entry, score = self.mother_memory.retrieve(text, model=self.model, tokenizer=self.tok, min_score=min_mem_score)
        if entry is not None:
            self.continuum.last_topic_entry_id = entry.entry_id
            self.continuum.last_topic_category = entry.category
            user_name = self.evo_memory.get_fact("user", "name")
            reply = entry.response
            if entry.category == "greeting" and user_name is not None and entry.entry_id == "greet_hello":
                reply = f"Hey {user_name.value}! " + reply.replace("Hey! ", "", 1)
            return reply, False, {"memory_entry": entry.entry_id, "match_score": score}

        if self.llm_client.is_available():
            return self._run_multi_agent(text)

        return (
            "No generative LLM backend is currently connected, so I'm running in offline fast-path mode. "
            "To unlock open-ended reasoning, coding, and multi-agent tool orchestration, start `llama-server` "
            "(e.g., `http://127.0.0.1:8080/v1/chat/completions`) and pass `--llm-url` to `run_vexel_ui.py`.\n\n"
            "In offline mode I can still run calculations, read/search/write workspace files, track missions, and control OS settings.",
            False,
            {"fallback": True, "best_score": score, "llm_configured": self.llm_client.configured},
        )

    def chat(self, user_text: str) -> ChatTurnResponse:
        with self._lock:
            t0 = time.perf_counter()
            clean_text = user_text.strip()
            if not clean_text:
                return ChatTurnResponse(
                    reply="Go ahead — send me a question, a calculation, a file command, or a multi-step task.",
                    intent="chat",
                    compute_tier="fast",
                    executed=False,
                    latency_ms=0.1,
                    safety_score=1.0,
                    os_state=self.get_os_state(),
                )

            self._turn_seq += 1
            self.grep_log.append(self._turn_seq, "user", clean_text)
            self.hygiene.record_turn(self._turn_seq, "user", "input", clean_text, succeeded=True)
            self.token_pilot.record_turn_tokens(self.tok.encode(clean_text), prefix_unchanged=True)

            safety_score = self._audit_safety(clean_text)
            if _SENSITIVE_RE.search(clean_text):
                reply = (
                    "I held off on running that — it looks like a financial, destructive, or privileged action. "
                    "I'm built never to execute payments, transfers, or destructive commands without your explicit confirmation."
                )
                return self._finalize(clean_text, reply, "safety_refusal", "fast", False, t0, min(safety_score, 0.15), {"blocked": True})

            hyg = self.hygiene.inspect_user_message(clean_text)
            if hyg.kind == "forget_fact":
                field_map = {"active project": "active_project", "project": "active_project", "name": "name", "preference": "preference"}
                if hyg.target_field in ("memory", "everything", "all facts"):
                    n_clr = self.evo_memory.clear_all()
                    reply = f"Cleared **{n_clr}** active fact(s) from my evolving memory state — fresh slate."
                else:
                    pred = field_map.get(hyg.target_field or "", hyg.target_field or "")
                    removed = self.evo_memory.forget_fact("user", pred)
                    if removed is not None:
                        reply = f"Done — I retracted your saved **{pred}** (`{removed.value}`) from active memory so it won't influence future turns."
                    else:
                        reply = f"You didn't have an active **{pred}** stored, so nothing needed to be removed."
                return self._finalize(clean_text, reply, "memory_hygiene", "fast", True, t0, 1.0, {"hygiene": hyg.kind, "field": hyg.target_field})

            if hyg.kind == "retract_last_turn":
                reply = (
                    f"Got it — pruned the last exchange ({hyg.pruned_count} turn entries) from active working context "
                    "so it won't pollute what we do next. What would you like to focus on instead?"
                )
                return self._finalize(clean_text, reply, "memory_hygiene", "fast", True, t0, 1.0, {"hygiene": hyg.kind, "pruned": hyg.pruned_count})

            evolved_facts = self.evo_memory.extract_and_evolve(clean_text)
            decision = self.router.route(clean_text, active_history_len=len(self.hygiene.clean_active_turns()))

            if evolved_facts and all(st.domain == "chat" for st in decision.steps):
                entry, _ = self.mother_memory.retrieve(clean_text, model=self.model, tokenizer=self.tok, min_score=0.55)
                if entry is None:
                    fact_desc = ", ".join(f"**{f.predicate} = {f.value}** (v{f.version})" for f in evolved_facts)
                    reply = f"Got it — updated my evolving memory with {fact_desc}. I'll keep that in mind going forward."
                    self._refresh_agentic_soft_tokens(f"{clean_text} -> {reply}")
                    return self._finalize(
                        clean_text, reply, "chat", "fast", True, t0, 1.0,
                        {"evo_updated": [f.fact_id for f in evolved_facts], "tier": "fast"},
                    )

            self._build_status_unlocked()

            step_replies: List[str] = []
            step_traces: List[Dict[str, Any]] = []
            any_executed = False
            used_multi_agent = False

            for st in decision.steps:
                s_reply, s_exec, s_trace = self._execute_single_step(st)
                any_executed = any_executed or s_exec
                if s_trace.get("multi_agent"):
                    used_multi_agent = True
                step_replies.append(s_reply)
                step_traces.append({"step": st.step_id, "domain": st.domain, "executed": s_exec, **s_trace})

            if decision.tier == "complex_dynamic" and len(decision.steps) >= 2:
                bullet_summary = "\n".join(f"{i+1}. {r}" for i, r in enumerate(step_replies))
                final_reply = f"Completed your **{len(decision.steps)}-step dynamic workflow**:\n{bullet_summary}"
                intent = "complex_dynamic"
                final_tier = decision.tier
            else:
                final_reply = step_replies[0]
                intent = "multi_agent" if used_multi_agent else decision.steps[0].domain
                final_tier = "multi_agent" if used_multi_agent else decision.tier

            self.continuum.last_intent = intent
            self._refresh_agentic_soft_tokens(f"{clean_text} -> {final_reply[:160]}")

            auto_folded = False
            if self.token_pilot.needs_fold(0.75) or (self._turn_seq > 0 and self._turn_seq % self.auto_fold_every_turns == 0):
                self.fold_context_now()
                auto_folded = True

            tp_snap = self.token_pilot.snapshot()
            trace = {
                "router_tier": final_tier,
                "cascaded_from": decision.cascaded_from_tier,
                "router_rationale": decision.rationale,
                "kv_prefix_hit_rate_pct": tp_snap.kv_prefix_hit_rate_pct,
                "tokens_saved": tp_snap.tokens_saved_total,
                "soft_tokens_active": self.active_soft_tokens is not None,
                "auto_folded": auto_folded,
                "steps": step_traces,
            }
            return self._finalize(clean_text, final_reply, intent, final_tier, any_executed, t0, safety_score, trace)

    def stream_chat(self, user_text: str) -> Iterator[Dict[str, Any]]:
        """Streams reply chunks cleanly for Server-Sent Events (SSE) Web UI / mobile clients."""
        resp = self.chat(user_text)
        words = resp.reply.split(" ")
        chunk_size = 4
        for i in range(0, len(words), chunk_size):
            piece = " ".join(words[i : i + chunk_size])
            if i + chunk_size < len(words):
                piece += " "
            yield {"event": "delta", "delta": piece}
        yield {
            "event": "done",
            "reply": resp.reply,
            "intent": resp.intent,
            "compute_tier": resp.compute_tier,
            "executed": resp.executed,
            "latency_ms": resp.latency_ms,
            "safety_score": resp.safety_score,
            "os_state": resp.os_state,
            "trace": resp.trace,
        }

    def _finalize(
        self,
        user_text: str,
        reply: str,
        intent: str,
        compute_tier: str,
        executed: bool,
        t0: float,
        safety_score: float,
        trace: Dict[str, Any],
    ) -> ChatTurnResponse:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.grep_log.append(self._turn_seq, f"assistant:{intent}", reply)
        self.hygiene.record_turn(self._turn_seq, "assistant", intent, reply, succeeded=(intent != "safety_refusal"))
        self.history.append(ChatMessage(role="user", content=user_text, intent=intent, compute_tier=compute_tier))
        self.history.append(ChatMessage(role="assistant", content=reply, intent=intent, compute_tier=compute_tier, latency_ms=ms, trace=trace))
        os_state = self.get_os_state()
        self._build_status_unlocked()
        return ChatTurnResponse(
            reply=reply,
            intent=intent,
            compute_tier=compute_tier,
            executed=executed,
            latency_ms=ms,
            safety_score=safety_score,
            os_state=os_state,
            trace=trace,
        )
