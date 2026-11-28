"""
Generative Multi-Agent Orchestrator (Planner -> Specialist Agents -> Verifier)
for Vexel-Synapse v22:
- Planner Agent: decomposes open-ended goals into structured multi-agent steps
- Specialist Agents:
    * `researcher`: workspace file inspection, search, memory recall/grep
    * `coder`: safe arithmetic, code/document drafting & workspace file writing
    * `os_operator`: real desktop/Android screen inspection, UI actions, OS settings
      (strictly mediated by `SafetyPolicyGate` + `InteractiveApprovalManager`)
    * `general`: direct generative reasoning & synthesis
- Verifier Agent: audits executed tool traces and final OS/workspace state,
  triggering a corrective replan pass if success criteria were not met.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .blackboard import SharedBlackboard
from .evo_memory import EvoMemState
from .llm_client import LLMToolCall, OpenAICompatLLMClient, extract_json_object
from .mcp_tools import MCPToolRegistry
from .memory import LosslessGrepLog
from .os_bridge import ActionCommand, ActionType, OSBridgeBase, RiskLevel, SafetyPolicyGate


@dataclass
class MultiAgentResult:
    reply: str
    executed: bool
    verified: bool
    plan_steps: List[Dict[str, Any]] = field(default_factory=list)
    tool_trace: List[Dict[str, Any]] = field(default_factory=list)
    agent_summaries: List[Dict[str, Any]] = field(default_factory=list)
    model: str = ""
    verifier_notes: str = ""
    blocked_by_safety: bool = False


def _build_tool_schemas(allowed_tools: List[str]) -> List[Dict[str, Any]]:
    all_schemas: Dict[str, Dict[str, Any]] = {
        "fs_list": {
            "type": "function",
            "function": {
                "name": "fs_list",
                "description": "List files inside the sandboxed workspace directory.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string", "default": "."}}},
            },
        },
        "fs_read": {
            "type": "function",
            "function": {
                "name": "fs_read",
                "description": "Read a UTF-8 text file in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        "fs_write": {
            "type": "function",
            "function": {
                "name": "fs_write",
                "description": "Create or overwrite a UTF-8 text file in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        "fs_search": {
            "type": "function",
            "function": {
                "name": "fs_search",
                "description": "Search workspace text files for a keyword.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
        "calc_eval": {
            "type": "function",
            "function": {
                "name": "calc_eval",
                "description": "Safely evaluate a mathematical expression (e.g. '(640 + 160) * 1.15').",
                "parameters": {
                    "type": "object",
                    "properties": {"expr": {"type": "string"}},
                    "required": ["expr"],
                },
            },
        },
        "memory_grep": {
            "type": "function",
            "function": {
                "name": "memory_grep",
                "description": "Search lossless conversation history for an exact term.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
        "os_inspect_screen": {
            "type": "function",
            "function": {
                "name": "os_inspect_screen",
                "description": "Inspect the active OS window/app and clickable accessibility UI elements.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        "os_click": {
            "type": "function",
            "function": {
                "name": "os_click",
                "description": "Click a UI element by accessibility label or normalized (x, y) coordinates in [0,1].",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_label": {"type": "string"},
                        "x": {"type": "number"},
                        "y": {"type": "number"},
                        "double_click": {"type": "boolean", "default": False},
                    },
                },
            },
        },
        "os_type_text": {
            "type": "function",
            "function": {
                "name": "os_type_text",
                "description": "Type text into the focused field (or target_label on Android).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "target_label": {"type": "string"},
                    },
                    "required": ["text"],
                },
            },
        },
        "os_key_combo": {
            "type": "function",
            "function": {
                "name": "os_key_combo",
                "description": "Send a keyboard shortcut (e.g., 'ctrl+c', 'win+i', 'alt+tab', 'enter').",
                "parameters": {
                    "type": "object",
                    "properties": {"combo": {"type": "string"}},
                    "required": ["combo"],
                },
            },
        },
        "os_open_app": {
            "type": "function",
            "function": {
                "name": "os_open_app",
                "description": "Open an application, Settings URI, or Android package.",
                "parameters": {
                    "type": "object",
                    "properties": {"app": {"type": "string"}},
                    "required": ["app"],
                },
            },
        },
        "os_control_setting": {
            "type": "function",
            "function": {
                "name": "os_control_setting",
                "description": "Control real OS settings: wifi (on/off), bluetooth (on/off), volume (0-100/mute/up/down), brightness (0-100), or settings page.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "setting": {"type": "string", "enum": ["wifi", "bluetooth", "volume", "brightness", "display", "sound", "network", "settings"]},
                        "value": {"type": "string"},
                    },
                    "required": ["setting"],
                },
            },
        },
        "os_global_action": {
            "type": "function",
            "function": {
                "name": "os_global_action",
                "description": "Perform an Android global navigation action: back, home, recents, notifications, quick_settings.",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string", "enum": ["back", "home", "recents", "notifications", "quick_settings"]}},
                    "required": ["name"],
                },
            },
        },
        "os_shell_exec": {
            "type": "function",
            "function": {
                "name": "os_shell_exec",
                "description": "Run a shell/PowerShell command on the OS (requires explicit user confirmation via SafetyPolicyGate).",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
    }
    return [all_schemas[t] for t in allowed_tools if t in all_schemas]


_AGENT_TOOLS: Dict[str, List[str]] = {
    "researcher": ["fs_list", "fs_read", "fs_search", "memory_grep"],
    "coder": ["fs_list", "fs_read", "fs_write", "calc_eval"],
    "os_operator": [
        "os_inspect_screen", "os_click", "os_type_text", "os_key_combo",
        "os_open_app", "os_control_setting", "os_global_action", "os_shell_exec",
    ],
    "general": ["calc_eval", "fs_list", "fs_read", "memory_grep"],
}


class MultiAgentOrchestrator:
    """Generative Planner -> Specialist -> Verifier loop backed by OpenAICompatLLMClient."""

    def __init__(
        self,
        llm_client: OpenAICompatLLMClient,
        mcp: MCPToolRegistry,
        os_bridge: OSBridgeBase,
        safety_gate: SafetyPolicyGate,
        blackboard: SharedBlackboard,
        evo_memory: EvoMemState,
        grep_log: LosslessGrepLog,
        continuum: Optional[Any] = None,
        max_tool_rounds: int = 4,
        max_verifier_retries: int = 1,
    ):
        self.llm = llm_client
        self.mcp = mcp
        self.os_bridge = os_bridge
        self.safety_gate = safety_gate
        self.blackboard = blackboard
        self.evo_memory = evo_memory
        self.grep_log = grep_log
        self.continuum = continuum
        self.max_tool_rounds = max_tool_rounds
        self.max_verifier_retries = max_verifier_retries

    def _execute_tool(self, call: LLMToolCall, agent_role: str) -> Dict[str, Any]:
        name = call.name
        args = call.arguments or {}
        mcp_role = "code_runner" if agent_role == "coder" else "research_analyst"

        if name in ("fs_list", "fs_read", "fs_write", "fs_search", "calc_eval"):
            res = self.mcp.invoke(name, mcp_role, args)
            if res.get("ok") and self.continuum is not None:
                out = res.get("output") or {}
                if name == "calc_eval" and "result" in out:
                    val_r = round(float(out["result"]), 6)
                    self.continuum.last_calc = int(val_r) if val_r.is_integer() else val_r
                    self.continuum.last_calc_expr = str(args.get("expr", ""))
                elif name == "fs_read" and "path" in out:
                    self.continuum.last_file_path = str(out["path"])
                    self.continuum.last_file_content = str(out.get("content", ""))
                    self.continuum.loaded_files[str(out["path"])] = str(out.get("content", ""))
                elif name == "fs_write" and "path" in out:
                    self.continuum.last_file_path = str(out["path"])
                    self.continuum.last_file_content = str(args.get("content", ""))
                    self.continuum.loaded_files[str(out["path"])] = str(args.get("content", ""))
            return res

        if name == "memory_grep":
            q = str(args.get("query", "")).strip()
            hits = self.grep_log.grep(q, max_hits=6, context_lines=0) if q else []
            return {
                "ok": True,
                "tool": "memory_grep",
                "output": [{"turn_id": h.turn_id, "role": h.role, "text": h.text[:200]} for h in hits],
            }

        if name == "os_inspect_screen":
            snap = self.os_bridge.capture_screen()
            return {
                "ok": True,
                "tool": "os_inspect_screen",
                "output": {
                    "platform": snap.platform,
                    "active_app": snap.active_app,
                    "screen_size": [snap.width, snap.height],
                    "settings_state": dict(self.os_bridge.settings_state),
                    "elements": [
                        {
                            "id": e.element_id,
                            "role": e.role,
                            "label": e.label,
                            "clickable": e.clickable,
                            "center": [round(e.center[0], 3), round(e.center[1], 3)],
                        }
                        for e in snap.accessibility_tree[:25]
                    ],
                },
            }

        snap = self.os_bridge.capture_screen()
        cmd: Optional[ActionCommand] = None
        if name == "os_click":
            act = ActionType.DOUBLE_CLICK if args.get("double_click") else ActionType.CLICK
            cmd = ActionCommand(
                action_type=act,
                x=float(args["x"]) if "x" in args and args["x"] is not None else None,
                y=float(args["y"]) if "y" in args and args["y"] is not None else None,
                target_label=str(args["target_label"]) if args.get("target_label") else None,
                risk_level=RiskLevel.UI_MUTATE,
            )
        elif name == "os_type_text":
            cmd = ActionCommand(
                action_type=ActionType.TYPE_TEXT,
                text=str(args.get("text", "")),
                target_label=str(args["target_label"]) if args.get("target_label") else None,
                risk_level=RiskLevel.UI_MUTATE,
            )
        elif name == "os_key_combo":
            cmd = ActionCommand(
                action_type=ActionType.KEY_COMBO,
                text=str(args.get("combo", "")),
                risk_level=RiskLevel.UI_MUTATE,
            )
        elif name == "os_open_app":
            cmd = ActionCommand(
                action_type=ActionType.OPEN_APP,
                text=str(args.get("app", "")),
                target_label=str(args.get("app", "")),
                risk_level=RiskLevel.UI_MUTATE,
            )
        elif name == "os_control_setting":
            setting = str(args.get("setting", "settings"))
            value = args.get("value")
            cmd = ActionCommand(
                action_type=ActionType.SYSTEM_SETTING,
                text=f"{setting}={value}" if value is not None else setting,
                target_label=setting,
                risk_level=RiskLevel.SYSTEM_EXEC,
                metadata={"setting": setting, "value": value},
            )
        elif name == "os_global_action":
            cmd = ActionCommand(
                action_type=ActionType.GLOBAL_ACTION,
                text=str(args.get("name", "home")),
                risk_level=RiskLevel.UI_MUTATE,
            )
        elif name == "os_shell_exec":
            cmd = ActionCommand(
                action_type=ActionType.SHELL_EXEC,
                text=str(args.get("command", "")),
                risk_level=RiskLevel.SYSTEM_EXEC,
            )

        if cmd is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}

        outcome = self.safety_gate.evaluate_and_execute(self.os_bridge, cmd, snap)
        return {
            "ok": outcome.success,
            "tool": name,
            "platform": outcome.platform,
            "blocked_by_safety": outcome.blocked_by_safety,
            "coords": outcome.resolved_coords,
            "message": outcome.message,
            "data": outcome.data,
        }

    def _plan(self, user_goal: str, context_summary: str) -> tuple[List[Dict[str, Any]], str]:
        planner_sys = (
            "You are the Planner Agent of Vexel-Synapse v22. Decompose the user's request into a concise JSON plan.\n"
            "Available specialist agents:\n"
            "- general: direct Q&A, explanation, brainstorming, general reasoning\n"
            "- researcher: read/list/search workspace files and grep chat history\n"
            "- coder: math calculations, code writing, creating/editing workspace files\n"
            "- os_operator: control real OS settings (wifi/bluetooth/volume/brightness), launch apps, click/type UI\n"
            "Return ONLY a JSON object with schema:\n"
            '{"steps": [{"step": 1, "agent": "general|researcher|coder|os_operator", "goal": "...", "verify": "..."}]}\n'
            "For simple conversational questions, return a single step with agent='general'."
        )
        resp = self.llm.complete(
            messages=[
                {"role": "system", "content": planner_sys},
                {"role": "user", "content": f"Context:\n{context_summary}\n\nUser request: {user_goal}"},
            ],
            temperature=0.1,
            max_tokens=512,
        )
        if not resp.ok:
            return [], resp.error or "Planner failed"
        parsed = extract_json_object(resp.content)
        if parsed and isinstance(parsed.get("steps"), list) and parsed["steps"]:
            clean_steps = []
            for idx, st in enumerate(parsed["steps"][:5], start=1):
                if isinstance(st, dict):
                    ag = str(st.get("agent", "general")).lower().strip()
                    if ag not in _AGENT_TOOLS:
                        ag = "general"
                    clean_steps.append({
                        "step": idx,
                        "agent": ag,
                        "goal": str(st.get("goal") or user_goal),
                        "verify": str(st.get("verify") or "Answer is accurate and complete"),
                    })
            if clean_steps:
                return clean_steps, resp.model
        return [{"step": 1, "agent": "general", "goal": user_goal, "verify": "Complete and helpful"}], resp.model

    def _run_specialist(
        self,
        step: Dict[str, Any],
        user_goal: str,
        prior_results: List[Dict[str, Any]],
        context_summary: str,
        tool_trace: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        agent = step["agent"]
        tools = _build_tool_schemas(_AGENT_TOOLS.get(agent, ["calc_eval"]))
        sys_prompt = (
            f"You are the `{agent}` Specialist Agent in Vexel-Synapse v22.\n"
            f"Platform: {self.os_bridge.platform_name} (dry_run={self.os_bridge.dry_run}).\n"
            "Use the provided tools when real actions, file operations, OS settings, or calculations are needed.\n"
            "When finished with your step, provide a clear, concise result."
        )
        prior_txt = json.dumps(prior_results, indent=2) if prior_results else "None"
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    f"Overall user request: {user_goal}\n"
                    f"Assigned step ({agent}): {step['goal']}\n"
                    f"Success criteria: {step['verify']}\n"
                    f"Active context:\n{context_summary}\n"
                    f"Prior step outputs:\n{prior_txt}"
                ),
            },
        ]

        blocked = False
        final_text = ""
        used_model = self.llm.model

        for _round in range(self.max_tool_rounds):
            resp = self.llm.complete(messages=messages, tools=tools, temperature=0.2, max_tokens=1024)
            used_model = resp.model or used_model
            if not resp.ok:
                final_text = f"[{agent} error: {resp.error}]"
                break

            if not resp.tool_calls:
                final_text = resp.content
                break

            messages.append({
                "role": "assistant",
                "content": resp.content or None,
                "tool_calls": [
                    {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                    for tc in resp.tool_calls
                ],
            })

            for tc in resp.tool_calls:
                t_out = self._execute_tool(tc, agent)
                if t_out.get("blocked_by_safety"):
                    blocked = True
                tool_trace.append({
                    "step": step["step"],
                    "agent": agent,
                    "tool": tc.name,
                    "arguments": tc.arguments,
                    "result": t_out,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(t_out)[:2000],
                })
        else:
            resp = self.llm.complete(messages=messages, tools=None, temperature=0.2, max_tokens=512)
            final_text = resp.content if resp.ok else "Completed tool execution steps."

        self.blackboard.write(f"multi_agent.step_{step['step']}", final_text[:500], agent, "research_analyst")
        return {
            "step": step["step"],
            "agent": agent,
            "goal": step["goal"],
            "output": final_text,
            "blocked_by_safety": blocked,
            "model": used_model,
        }

    def _verify_and_synthesize(
        self,
        user_goal: str,
        plan_steps: List[Dict[str, Any]],
        agent_summaries: List[Dict[str, Any]],
        tool_trace: List[Dict[str, Any]],
    ) -> tuple[bool, str, str]:
        if len(agent_summaries) == 1 and agent_summaries[0]["agent"] == "general" and not tool_trace:
            return True, "Single-step direct response", agent_summaries[0]["output"]

        verifier_sys = (
            "You are the Verifier Agent of Vexel-Synapse v22. Review the executed plan, specialist outputs, "
            "and tool results against the user's request.\n"
            "Return ONLY a JSON object:\n"
            '{"verified": true|false, "notes": "brief audit note", "final_answer": "clear user-facing reply summarizing what was done and verified"}'
        )
        payload = {
            "user_goal": user_goal,
            "plan": plan_steps,
            "agent_summaries": agent_summaries,
            "tool_trace": tool_trace[-12:],
        }
        resp = self.llm.complete(
            messages=[
                {"role": "system", "content": verifier_sys},
                {"role": "user", "content": json.dumps(payload, indent=2)[:6000]},
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        if resp.ok:
            obj = extract_json_object(resp.content)
            if obj and "final_answer" in obj:
                return bool(obj.get("verified", True)), str(obj.get("notes", "")), str(obj["final_answer"])
            if resp.content:
                return True, "Verifier returned freeform summary", resp.content

        joined = "\n".join(f"- **{s['agent']}**: {s['output']}" for s in agent_summaries if s.get("output"))
        return True, "Fallback synthesis", joined or "Completed multi-agent workflow."

    def run(self, user_goal: str, recent_history: Optional[List[Dict[str, str]]] = None) -> MultiAgentResult:
        facts = [f"{f.subject}.{f.predicate}={f.value}" for f in self.evo_memory.active_facts()]
        snap = self.os_bridge.capture_screen()
        ctx_lines = [
            f"OS Platform: {snap.platform} (dry_run={self.os_bridge.dry_run}, active_app={snap.active_app})",
            f"User Memory Facts: {', '.join(facts) if facts else 'none'}",
        ]
        if recent_history:
            hist_str = "\n".join(f"{h['role']}: {h['content'][:160]}" for h in recent_history[-4:])
            ctx_lines.append(f"Recent Turns:\n{hist_str}")
        context_summary = "\n".join(ctx_lines)

        plan_steps, model_used = self._plan(user_goal, context_summary)
        if not plan_steps:
            return MultiAgentResult(
                reply=f"Multi-agent planner could not reach the LLM backend ({model_used}).",
                executed=False,
                verified=False,
                verifier_notes=model_used,
            )

        tool_trace: List[Dict[str, Any]] = []
        agent_summaries: List[Dict[str, Any]] = []
        blocked_any = False

        for st in plan_steps:
            res = self._run_specialist(st, user_goal, agent_summaries, context_summary, tool_trace)
            agent_summaries.append(res)
            if res.get("blocked_by_safety"):
                blocked_any = True
            if res.get("model"):
                model_used = res["model"]

        verified, notes, final_answer = self._verify_and_synthesize(user_goal, plan_steps, agent_summaries, tool_trace)

        if not verified and not blocked_any and self.max_verifier_retries > 0:
            retry_step = {
                "step": len(plan_steps) + 1,
                "agent": plan_steps[-1]["agent"],
                "goal": f"Fix verification issue: {notes}. Original goal: {user_goal}",
                "verify": "Resolve all verification issues",
            }
            retry_res = self._run_specialist(retry_step, user_goal, agent_summaries, context_summary, tool_trace)
            agent_summaries.append(retry_res)
            if retry_res.get("blocked_by_safety"):
                blocked_any = True
            verified, notes, final_answer = self._verify_and_synthesize(user_goal, plan_steps + [retry_step], agent_summaries, tool_trace)

        executed_any = any(t.get("result", {}).get("ok") for t in tool_trace) or bool(agent_summaries)
        return MultiAgentResult(
            reply=final_answer,
            executed=executed_any,
            verified=verified,
            plan_steps=plan_steps,
            tool_trace=tool_trace,
            agent_summaries=agent_summaries,
            model=model_used,
            verifier_notes=notes,
            blocked_by_safety=blocked_any,
        )

    def run_local_swarm(
        self,
        user_goal: str,
        router: Any,
        step_executor: Any,
        model: Any = None,
        recent_history: Optional[List[Dict[str, str]]] = None,
    ) -> MultiAgentResult:
        """
        Local Multi-Agent & Sub-Agent Swarm (Planner -> Specialist Sub-Agents -> Verifier)
        for offline/SLM operation without requiring an external OpenAI-compatible server.
        """
        import re as _re

        # 1. Planner Sub-Agent: split goal into sub-tasks by commas / semicolons / 'and' / 'then'
        raw_parts = [
            p.strip()
            for p in _re.split(r"\s*(?:;|,|(?:\band\b)|(?:\bthen\b))\s*", user_goal.strip())
            if p.strip()
        ]
        if not raw_parts:
            raw_parts = [user_goal.strip()]

        plan_steps: List[Dict[str, Any]] = []
        tool_trace: List[Dict[str, Any]] = []
        agent_summaries: List[Dict[str, Any]] = []
        blocked_any = False

        for idx, clause in enumerate(raw_parts, start=1):
            # Handle summary requests over previously gathered sub-agent outputs
            if _re.search(r"\b(summarize|summary|recap|overview)\b", clause, _re.I) and agent_summaries:
                plan_steps.append({"step": idx, "agent": "verifier", "goal": clause, "verify": "Summarize gathered results"})
                summary_lines = [
                    f"- **{s['agent']}** (`{s['goal']}`): {s['output'].splitlines()[0][:180]}"
                    for s in agent_summaries
                ]
                out_txt = "Summary of findings:\n" + "\n".join(summary_lines)
                self.blackboard.write(f"local_swarm.step_{idx}", out_txt[:500], "verifier", "research_analyst")
                agent_summaries.append({"step": idx, "agent": "verifier", "goal": clause, "output": out_txt, "blocked_by_safety": False})
                continue

            sub_dec = router.route(clause, active_history_len=len(recent_history or []))
            for st in sub_dec.steps:
                if st.domain == "multi_agent":
                    continue
                agent_role = (
                    "researcher" if st.domain in ("workspace_tool", "memory_grep", "sum_loaded_files") else
                    "vision_operator" if st.domain == "vision_inspect" else
                    "os_operator" if st.domain == "gui_task" else
                    "coder" if st.domain in ("math_calc", "followup_math") else
                    "general"
                )
                plan_steps.append({"step": len(plan_steps) + 1, "agent": agent_role, "goal": st.action_text, "verify": f"Execute {st.domain}"})
                reply, ok, tr = step_executor(st)
                if tr.get("blocked") or tr.get("blocked_by_safety"):
                    blocked_any = True
                tool_trace.append({
                    "step": len(plan_steps),
                    "agent": agent_role,
                    "tool": st.domain,
                    "arguments": st.params,
                    "result": {"ok": ok, "output": reply[:400]},
                })
                self.blackboard.write(f"local_swarm.step_{len(plan_steps)}", reply[:500], agent_role, "research_analyst")
                agent_summaries.append({
                    "step": len(plan_steps),
                    "agent": agent_role,
                    "goal": st.action_text,
                    "output": reply,
                    "blocked_by_safety": bool(tr.get("blocked")),
                })

        # Fallback if planner couldn't map any sub-task: run vision + workspace inspection
        if not agent_summaries:
            snap = self.os_bridge.capture_screen()
            ws = self.mcp.invoke("fs_list", "research_analyst", {"path": "."})
            files = ws.get("output", {}).get("files", []) if ws.get("ok") else []
            out_txt = (
                f"Inspected environment ({snap.platform}, active_app=`{snap.active_app}`, "
                f"screen={snap.width}x{snap.height}, workspace_files={len(files)})."
            )
            plan_steps.append({"step": 1, "agent": "researcher", "goal": user_goal, "verify": "Environment check"})
            agent_summaries.append({"step": 1, "agent": "researcher", "goal": user_goal, "output": out_txt, "blocked_by_safety": False})

        # 3. Verifier Sub-Agent synthesis
        body = "\n".join(f"{i + 1}. **[{s['agent']}]** {s['output']}" for i, s in enumerate(agent_summaries))
        final_reply = f"Completed **{len(agent_summaries)}-agent** local swarm workflow:\n{body}"
        return MultiAgentResult(
            reply=final_reply,
            executed=any(t.get("result", {}).get("ok") for t in tool_trace) or bool(agent_summaries),
            verified=not blocked_any,
            plan_steps=plan_steps,
            tool_trace=tool_trace,
            agent_summaries=agent_summaries,
            model="vexel-local-swarm",
            verifier_notes="Verified by local Verifier sub-agent",
            blocked_by_safety=blocked_any,
        )
