"""
AdaptRouter & Dynamic Cascading Workflow Composer for Vexel-1.5B v22 (Continuum):
- Fast deterministic routing for math, workspace files, memory grep, context folding,
  persistent Missions, and direct OS settings/GUI actions.
- Seamless escalation to the Generative Multi-Agent Orchestrator (`MultiAgentOrchestrator`)
  for open-ended reasoning, coding, research, and complex real-OS tasks when an LLM backend
  is connected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class DynamicWorkflowStep:
    step_id: int
    domain: str
    action_text: str
    compute_tier: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RoutingDecision:
    tier: str                    # "fast", "standard", "complex_dynamic", "multi_agent"
    allow_early_exit: bool
    use_soft_tokens: bool
    use_counterfactual_dream: bool
    steps: List[DynamicWorkflowStep]
    rationale: str
    cascaded_from_tier: str = "fast"


_MATH_EXPR_RE = re.compile(r"(?:calculate|compute|eval|evaluate|what\s+is|solve)?\s*((?:-\s*)?[0-9\(][0-9\s\+\-\*\/\(\)\.]{1,120}[0-9\)])", re.I)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", re.I)
_SQRT_RE = re.compile(r"\b(?:square\s+root|sqrt)\s+(?:of\s+)?(\d+(?:\.\d+)?)\b", re.I)
_FOLLOWUP_MATH_RE = re.compile(
    r"\b(add|plus|subtract|minus|multiply|times|divide)\s+(\d+(?:\.\d+)?)\s*(?:to|from|by)?\s*(?:that|it|the\s+(?:last\s+)?result|previous)?|"
    r"\b(multiply|divide)\s+(?:that|it|the\s+(?:last\s+)?result)\s+by\s+(\d+(?:\.\d+)?)",
    re.I,
)
_SUM_FILES_RE = re.compile(r"\b(sum|add|total)\b.*\b(numbers|values|revenues?|costs?|expenses?)\b.*\b(loaded\s+files|both\s+files|them|those\s+files)\b", re.I)

_GUI_RE = re.compile(r"\b(wifi|wi-fi|wireless|internet|settings?|preferences?\s+menu|note|notes|memo|jot|back\s+home|home\s+screen)\b", re.I)
_OS_BLUETOOTH_RE = re.compile(r"\b(enable|disable|turn\s+on|turn\s+off|toggle)\s+bluetooth\b|\bbluetooth\s+(on|off)\b", re.I)
_OS_VOLUME_RE = re.compile(r"\b(mute|unmute)\s*(?:the\s+)?(?:volume|sound|audio)?\b|\b(?:set|turn|raise|lower|increase|decrease)\s+(?:the\s+)?(?:volume|sound)\s*(?:to\s+)?(\d{1,3}%?|up|down)\b", re.I)
_OS_BRIGHTNESS_RE = re.compile(r"\b(?:set|adjust|change)\s+(?:the\s+)?(?:screen\s+)?brightness\s+(?:to\s+)?(\d{1,3})%?\b", re.I)
_OS_OPEN_APP_RE = re.compile(r"\b(?:open|launch|start)\s+(?:app\s+)?(notepad|calculator|calc|chrome|edge|firefox|explorer|terminal|powershell|cmd|finder|safari|settings)\b", re.I)
_OS_KEY_COMBO_RE = re.compile(r"\b(?:press|send\s+shortcut|hotkey)\s+([a-z0-9]+(?:\+[a-z0-9]+)+)\b", re.I)

_FS_LIST_RE = re.compile(r"\b(list|show|what|check)\b.*\b(files?|workspace|folder|directory)\b", re.I)
_FS_READ_RE = re.compile(r"\b(read|open|show|cat|inspect)\b\s+(?:file\s+)?((?:[A-Za-z0-9_\-\.\/]+\.[A-Za-z][A-Za-z0-9]{0,4})|(?:[A-Za-z0-9_\-\.]*\/[A-Za-z0-9_\-\.\/]+))", re.I)
_FS_WRITE_RE = re.compile(
    r"\b(write|create|save)\b\s+(?:a\s+)?(?:file\s+)?(?:called\s+)?([A-Za-z0-9_\-\.\/]+\.[A-Za-z][A-Za-z0-9]{0,4})\s+(?:with|containing|:)\s+(.+)$",
    re.I | re.S,
)
_FS_WRITE_TO_RE = re.compile(
    r"\b(?:write|save|store|put)\b\s+(.+?)\s+(?:to|into|in)\s+(?:a\s+)?(?:file\s+)?(?:called\s+)?([A-Za-z0-9_\-\.\/]+\.[A-Za-z][A-Za-z0-9]{0,4})\s*$",
    re.I | re.S,
)
_FS_SEARCH_RE = re.compile(
    r"""\b(search|find|grep)\b(?:\s+(?:in\s+)?(?:the\s+)?(?:workspace|files?))?\s+(?:for\s+)?['"]?([A-Za-z0-9_\-\.\s]{2,40})['"]?(?:\s+in\s+(?:the\s+)?(?:workspace|files?))?$""",
    re.I,
)
_VISION_INSPECT_RE = re.compile(
    r"\b(what(?:'s| is)\s+on\s+(?:my\s+)?screen|inspect\s+(?:my\s+)?(?:pc\s+)?screen|capture\s+screen|analyze\s+(?:my\s+)?screen|vision\s+(?:check|inspect|analyze|roi)|active\s+app\s+and\s+screen|screen\s+size|check\s+os\s+status|clickable\s+targets|propose\s+(?:vision\s+)?roi)\b",
    re.I,
)
_MEM_GREP_RE = re.compile(
    r"\b(grep\s+history|search\s+history|recall|what\s+did\s+i|earlier|previous\s+calculation)\b(?:\s+(?:for\s+)?(.+))?",
    re.I,
)
_FOLD_RE = re.compile(
    r"\b(fold\s+context|compact\s+context|summarize\s+(?:our\s+)?(?:chat|conversation|session|history))\b",
    re.I,
)
_FOLLOWUP_DEEP_RE = re.compile(
    r"\b(explain\s+more|tell\s+me\s+more|go\s+deeper|elaborate|more\s+details?)\b(?:\s+about\s+(?:that|it|this))?",
    re.I,
)
_MISSION_START_RE = re.compile(r"\bstart\s+mission\s*[:\-]\s*(.*)$", re.I)
_MISSION_CMD_RE = re.compile(r"\b(mission\s+status|next\s+mission\s+step|run\s+next\s+step|pause\s+mission|resume\s+mission|run\s+all\s+mission\s+steps)\b", re.I)
_EXPLICIT_AGENT_RE = re.compile(r"^(?:/agent|multi-?agent\s*:|agent\s*:)\s*(.+)$|\b(?:run|execute|use)\s+(?:a\s+)?(?:multi-?agent|sub-?agents?)\s+(?:plan|workflow|swarm)?\s*(?:to\s+)?(.+)$", re.I | re.S)

_ACTION_START_RE = re.compile(
    r"^(?:read|write|create|save|list|search|find|grep|calculate|compute|sum|add|multiply|divide|subtract|enable|disable|open|launch|set|mute|unmute|toggle|fold|show|press|turn|capture|inspect|analyze|check)\b",
    re.I,
)


class AdaptRouter:
    """Adaptive Compute & Multi-Domain Cascading Workflow Router."""

    def route(self, user_text: str, active_history_len: int = 0) -> RoutingDecision:
        clean = user_text.strip()
        use_soft = active_history_len >= 4

        m_ag = _EXPLICIT_AGENT_RE.search(clean)
        if m_ag:
            goal = (m_ag.group(1) or m_ag.group(2) or clean).strip()
            step = DynamicWorkflowStep(1, "multi_agent", goal, "multi_agent", {"goal": goal})
            return RoutingDecision("multi_agent", False, use_soft, False, [step], "Explicit multi-agent orchestration requested")

        m_ms = _MISSION_START_RE.search(clean)
        if m_ms:
            raw_steps = [s.strip() for s in re.split(r";|\|", m_ms.group(1)) if s.strip()]
            step = DynamicWorkflowStep(
                1, "mission_control", clean, "standard",
                {"op": "start", "title": clean[:64], "steps": raw_steps},
            )
            return RoutingDecision("standard", False, use_soft, False, [step], "Started persistent Continuum mission")

        m_mc = _MISSION_CMD_RE.search(clean)
        if m_mc:
            phrase = m_mc.group(1).lower()
            op = (
                "status" if "status" in phrase else
                "pause" if "pause" in phrase else
                "resume" if "resume" in phrase else
                "run_all" if "all" in phrase else
                "next"
            )
            step = DynamicWorkflowStep(1, "mission_control", clean, "standard", {"op": op})
            return RoutingDecision("standard", False, use_soft, False, [step], f"Continuum mission control: {op}")

        raw_clauses = self._smart_split(clean)
        steps: List[DynamicWorkflowStep] = []

        for clause in raw_clauses:
            c = clause.strip()
            if not c:
                continue

            if _FOLD_RE.search(c):
                steps.append(DynamicWorkflowStep(len(steps) + 1, "context_fold", c, "standard", {}))
                continue

            if _VISION_INSPECT_RE.search(c):
                steps.append(DynamicWorkflowStep(len(steps) + 1, "vision_inspect", c, "standard", {"goal": c}))
                continue

            m_mg = _MEM_GREP_RE.search(c)
            if m_mg and not re.search(r"\bin\s+(?:workspace|files?)\b", c, re.I):
                q = (m_mg.group(2) or "").strip().rstrip("?.!")
                if not q:
                    q = "calc" if "calculat" in c.lower() else c.split()[-1].rstrip("?.!")
                steps.append(DynamicWorkflowStep(len(steps) + 1, "memory_grep", c, "fast", {"query": q}))
                continue

            if _SUM_FILES_RE.search(c):
                steps.append(DynamicWorkflowStep(len(steps) + 1, "sum_loaded_files", c, "standard", {}))
                continue

            m_w = _FS_WRITE_RE.search(c)
            if m_w:
                steps.append(DynamicWorkflowStep(
                    len(steps) + 1, "workspace_tool", c, "standard",
                    {"tool": "fs_write", "path": m_w.group(2).strip(), "content": m_w.group(3).strip()},
                ))
                continue
            m_wt = _FS_WRITE_TO_RE.search(c)
            if m_wt:
                steps.append(DynamicWorkflowStep(
                    len(steps) + 1, "workspace_tool", c, "standard",
                    {"tool": "fs_write", "path": m_wt.group(2).strip(), "content": m_wt.group(1).strip()},
                ))
                continue

            m_r = _FS_READ_RE.search(c)
            if m_r:
                steps.append(DynamicWorkflowStep(
                    len(steps) + 1, "workspace_tool", c, "fast",
                    {"tool": "fs_read", "path": m_r.group(2).strip()},
                ))
                continue

            if _FS_LIST_RE.search(c):
                steps.append(DynamicWorkflowStep(
                    len(steps) + 1, "workspace_tool", c, "fast",
                    {"tool": "fs_list", "path": "."},
                ))
                continue

            m_s = _FS_SEARCH_RE.search(c)
            if m_s:
                steps.append(DynamicWorkflowStep(
                    len(steps) + 1, "workspace_tool", c, "fast",
                    {"tool": "fs_search", "query": m_s.group(2).strip()},
                ))
                continue

            m_pct = _PERCENT_RE.search(c)
            if m_pct:
                expr = f"({m_pct.group(1)} / 100) * {m_pct.group(2)}"
                steps.append(DynamicWorkflowStep(len(steps) + 1, "math_calc", c, "fast", {"expr": expr}))
                continue

            m_sq = _SQRT_RE.search(c)
            if m_sq:
                expr = f"({m_sq.group(1)}) ** 0.5"
                steps.append(DynamicWorkflowStep(len(steps) + 1, "math_calc", c, "fast", {"expr": expr}))
                continue

            m_fm = _FOLLOWUP_MATH_RE.search(c)
            if m_fm and not _MATH_EXPR_RE.search(c):
                if m_fm.group(1) is not None:
                    op_word, num_str = m_fm.group(1).lower(), m_fm.group(2)
                else:
                    op_word, num_str = m_fm.group(3).lower(), m_fm.group(4)
                op_sym = {
                    "add": "+", "plus": "+", "subtract": "-", "minus": "-",
                    "multiply": "*", "times": "*", "divide": "/",
                }[op_word]
                steps.append(DynamicWorkflowStep(
                    len(steps) + 1, "followup_math", c, "fast",
                    {"op": op_sym, "operand": num_str},
                ))
                continue

            m_m = _MATH_EXPR_RE.search(c)
            if m_m and any(op in m_m.group(1) for op in ("+", "-", "*", "/")):
                steps.append(DynamicWorkflowStep(
                    len(steps) + 1, "math_calc", c, "fast",
                    {"expr": m_m.group(1).strip()},
                ))
                continue

            is_q = bool(re.match(r"^(who|what|why|how|explain|tell me about|where|can you explain|compare)\b", c.lower()))
            if not is_q:
                m_bt = _OS_BLUETOOTH_RE.search(c)
                if m_bt:
                    word = (m_bt.group(1) or m_bt.group(2) or "toggle").lower()
                    val = "off" if ("off" in word or "disable" in word) else ("on" if ("on" in word or "enable" in word) else "toggle")
                    steps.append(DynamicWorkflowStep(len(steps) + 1, "os_setting", c, "standard", {"setting": "bluetooth", "value": val}))
                    continue

                m_vol = _OS_VOLUME_RE.search(c)
                if m_vol:
                    val = (m_vol.group(1) or m_vol.group(2) or "mute").lower()
                    steps.append(DynamicWorkflowStep(len(steps) + 1, "os_setting", c, "standard", {"setting": "volume", "value": val}))
                    continue

                m_br = _OS_BRIGHTNESS_RE.search(c)
                if m_br:
                    steps.append(DynamicWorkflowStep(len(steps) + 1, "os_setting", c, "standard", {"setting": "brightness", "value": m_br.group(1)}))
                    continue

                m_kc = _OS_KEY_COMBO_RE.search(c)
                if m_kc:
                    steps.append(DynamicWorkflowStep(len(steps) + 1, "os_action", c, "standard", {"op": "key_combo", "value": m_kc.group(1)}))
                    continue

                m_app = _OS_OPEN_APP_RE.search(c)
                if m_app and m_app.group(1).lower() != "settings":
                    steps.append(DynamicWorkflowStep(len(steps) + 1, "os_action", c, "standard", {"op": "open_app", "value": m_app.group(1)}))
                    continue

            if _FOLLOWUP_DEEP_RE.search(c) and len(c.split()) <= 8:
                steps.append(DynamicWorkflowStep(len(steps) + 1, "followup_deep_dive", c, "standard", {"text": c}))
                continue

            if _GUI_RE.search(c) and not is_q:
                steps.append(DynamicWorkflowStep(
                    len(steps) + 1, "gui_task", c, "standard", {"goal": c},
                ))
                continue

            steps.append(DynamicWorkflowStep(len(steps) + 1, "chat", c, "fast", {"text": c}))

        merged: List[DynamicWorkflowStep] = []
        for st in steps:
            if merged and merged[-1].domain == "gui_task" and st.domain == "gui_task":
                merged[-1].action_text = f"{merged[-1].action_text} and {st.action_text}"
                merged[-1].params["goal"] = merged[-1].action_text
            else:
                st.step_id = len(merged) + 1
                merged.append(st)

        domains = {s.domain for s in merged}
        if len(merged) >= 2 and (len(domains) >= 2 or merged[0].domain == "workspace_tool"):
            tier = "complex_dynamic"
            allow_ee = False
            dream = "gui_task" in domains
            rationale = f"Cascaded multi-step workflow ({len(merged)} steps across {sorted(domains)})"
        elif len(merged) == 1 and merged[0].domain in ("gui_task", "os_setting", "os_action", "workspace_tool", "context_fold", "mission_control", "sum_loaded_files"):
            tier = "standard"
            allow_ee = False
            dream = merged[0].domain == "gui_task"
            rationale = f"Single-domain {merged[0].domain} execution"
        else:
            tier = "fast"
            allow_ee = True
            dream = False
            rationale = "System-1 fast path with Dynamic Early-Exit"

        return RoutingDecision(
            tier=tier,
            allow_early_exit=allow_ee,
            use_soft_tokens=use_soft,
            use_counterfactual_dream=dream,
            steps=merged,
            rationale=rationale,
            cascaded_from_tier="fast",
        )

    @staticmethod
    def _smart_split(text: str) -> List[str]:
        parts: List[str] = []
        buf: List[str] = []
        depth = 0
        i = 0
        n = len(text)
        lower = text.lower()
        while i < n:
            ch = text[i]
            if ch == "(":
                depth += 1
                buf.append(ch)
                i += 1
                continue
            if ch == ")":
                depth = max(0, depth - 1)
                buf.append(ch)
                i += 1
                continue
            if depth == 0:
                matched_hard = None
                for sep in (", then ", "; ", " then "):
                    if lower.startswith(sep, i):
                        matched_hard = sep
                        break
                if matched_hard is not None:
                    parts.append("".join(buf).strip())
                    buf = []
                    i += len(matched_hard)
                    continue
                for soft_sep in (", and ", " and ", ", "):
                    if lower.startswith(soft_sep, i):
                        right_side = text[i + len(soft_sep) :].strip()
                        left_side = "".join(buf).strip()
                        if _ACTION_START_RE.match(right_side) and (
                            _ACTION_START_RE.match(left_side) or len(parts) > 0
                        ):
                            parts.append(left_side)
                            buf = []
                            i += len(soft_sep)
                            break
                else:
                    buf.append(ch)
                    i += 1
                    continue
                continue
            buf.append(ch)
            i += 1
        tail = "".join(buf).strip()
        if tail:
            parts.append(tail)
        return parts or [text]
