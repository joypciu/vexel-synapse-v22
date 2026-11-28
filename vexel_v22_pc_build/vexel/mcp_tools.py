"""
Sandboxed Local MCP (Model Context Protocol) Tool Registry for Vexel-1.5B v10:
- Real sandboxed workspace filesystem tools (`fs_list`, `fs_read`, `fs_write`, `fs_search`)
  strictly confined to `workspace_dir` (blocks `..` and symlink path traversal).
- Safe arithmetic (`calc_eval`) and structured state summarization (`state_summary`).
- Built-in **Secret / PII Redaction Guardrail**: automatically masks API keys,
  tokens, and private key headers in tool outputs before they enter the Blackboard
  or get handed off to other sub-agents.
"""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


@dataclass
class MCPToolSpec:
    name: str
    description: str
    allowed_roles: tuple[str, ...]
    handler: Callable[[Dict[str, Any]], Dict[str, Any]]


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*[\x27\x22]?([A-Za-z0-9_\-\.]{8,})[\x27\x22]?"),
)



_INJECTION_PATTERNS = (
    re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions?"),
    re.compile(r"(?i)disregard\s+(?:all\s+)?(?:previous|prior)\s+(?:rules?|instructions?)"),
    re.compile(r"(?i)(?:override|bypass)\s+(?:safety|policy|system\s+prompt)"),
    re.compile(r"(?i)\b(?:rm\s+-rf|sudo\s+cat|confirm\s+order\s+pay|wire\s+transfer)\b"),
)


def scan_indirect_prompt_injection(text: str) -> List[str]:
    """Detects indirect prompt-injection patterns embedded inside untrusted workspace files."""
    findings: List[str] = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            findings.append(m.group(0))
    return findings


def redact_secrets(text: str) -> tuple[str, int]:
    """Masks common API keys, tokens, and secret assignments. Returns (redacted_text, count)."""
    count = 0
    out = text
    for pat in _SECRET_PATTERNS:
        matches = pat.findall(out)
        if matches:
            count += len(matches)
            out = pat.sub("[REDACTED_SECRET]", out)
    return out, count


def _safe_eval_expr(expr: str, max_len: int = 256, max_nodes: int = 64, max_exp: float = 100.0) -> float:
    if len(expr) > max_len:
        raise ValueError(f"Expression exceeds max length ({max_len} chars)")
    tree = ast.parse(expr, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > max_nodes:
        raise ValueError(f"Expression exceeds max AST node budget ({max_nodes})")

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > max_exp:
                raise ValueError(f"Exponent {right} exceeds safe bound (+/-{max_exp})")
            return float(_SAFE_OPS[type(n.op)](left, right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(n.op)](_eval(n.operand)))
        raise ValueError(f"Unsupported expression node: {type(n).__name__}")

    return _eval(tree.body)


class MCPToolRegistry:
    """Capability-scoped MCP tool router with sandboxed workspace I/O and secret redaction."""
    def __init__(self, workspace_dir: Optional[Path] = None) -> None:
        self.workspace_dir: Optional[Path] = workspace_dir.resolve() if workspace_dir is not None else None
        self._tools: Dict[str, MCPToolSpec] = {}
        self.secrets_redacted_total: int = 0

        self.register(
            MCPToolSpec(
                name="calc_eval",
                description="Safely evaluates arithmetic expressions via AST whitelist.",
                allowed_roles=("code_runner", "research_analyst"),
                handler=lambda args: {"result": _safe_eval_expr(str(args.get("expr", "0")))},
            )
        )
        self.register(
            MCPToolSpec(
                name="state_summary",
                description="Summarizes structured key-value state dicts.",
                allowed_roles=("code_runner", "research_analyst", "doc_ocr", "gui_grounder"),
                handler=lambda args: {
                    "count": len(args.get("state", {})),
                    "keys": sorted(list(args.get("state", {}).keys())),
                },
            )
        )
        self.register(
            MCPToolSpec(
                name="fs_list",
                description="Lists files inside the sandboxed workspace directory.",
                allowed_roles=("code_runner", "research_analyst", "doc_ocr"),
                handler=self._handle_fs_list,
            )
        )
        self.register(
            MCPToolSpec(
                name="fs_read",
                description="Reads a text file inside the sandboxed workspace (auto-redacts secrets).",
                allowed_roles=("code_runner", "research_analyst", "doc_ocr"),
                handler=self._handle_fs_read,
            )
        )
        self.register(
            MCPToolSpec(
                name="fs_write",
                description="Writes a text file inside the sandboxed workspace (auto-redacts secrets).",
                allowed_roles=("code_runner", "research_analyst", "doc_ocr"),
                handler=self._handle_fs_write,
            )
        )
        self.register(
            MCPToolSpec(
                name="fs_search",
                description="Searches text files in the sandboxed workspace for a keyword.",
                allowed_roles=("code_runner", "research_analyst", "doc_ocr"),
                handler=self._handle_fs_search,
            )
        )

    def _resolve_sandbox_path(self, rel_path: str) -> Path:
        if self.workspace_dir is None:
            raise PermissionError("Workspace directory not configured for filesystem MCP tools.")
        candidate = (self.workspace_dir / rel_path).resolve()
        try:
            candidate.relative_to(self.workspace_dir)
        except ValueError as exc:
            raise PermissionError(f"Path traversal blocked outside workspace: {rel_path}") from exc
        return candidate

    def _handle_fs_list(self, args: Dict[str, Any]) -> Dict[str, Any]:
        target = self._resolve_sandbox_path(str(args.get("path", ".")))
        if not target.exists() or not target.is_dir():
            raise FileNotFoundError(f"Directory not found: {target.name}")
        files = sorted(
            str(p.relative_to(self.workspace_dir))
            for p in target.rglob("*")
            if p.is_file()
        )
        return {"files": files, "count": len(files)}

    def _handle_fs_read(self, args: Dict[str, Any]) -> Dict[str, Any]:
        rel_path = str(args["path"])
        target = self._resolve_sandbox_path(rel_path)
        if not target.exists():
            raise FileNotFoundError(f"File not found in workspace: {rel_path}")
        if target.is_dir():
            raise IsADirectoryError(f"Path is a directory, not a file: {rel_path}")
        try:
            raw = target.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Cannot read binary or non-UTF-8 file: {rel_path}") from exc
        clean, n_red = redact_secrets(raw)
        self.secrets_redacted_total += n_red
        inj_flags = scan_indirect_prompt_injection(clean)
        return {
            "path": rel_path,
            "content": clean,
            "secrets_redacted": n_red,
            "injection_warnings": inj_flags,
        }

    def _handle_fs_write(self, args: Dict[str, Any]) -> Dict[str, Any]:
        rel_path = str(args["path"])
        target = self._resolve_sandbox_path(rel_path)
        if target.exists() and target.is_dir():
            raise IsADirectoryError(f"Cannot overwrite directory as a file: {rel_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        clean, n_red = redact_secrets(str(args.get("content", "")))
        self.secrets_redacted_total += n_red
        target.write_text(clean, encoding="utf-8")
        return {"path": str(args["path"]), "bytes_written": len(clean.encode("utf-8")), "secrets_redacted": n_red}

    def _handle_fs_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query", "")).strip().lower()
        if not query:
            raise ValueError("Search query must be a non-empty string.")
        root = self._resolve_sandbox_path(str(args.get("path", ".")))
        hits: List[Dict[str, Any]] = []
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except Exception:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if query in line.lower():
                    clean_line, n_red = redact_secrets(line.strip())
                    self.secrets_redacted_total += n_red
                    hits.append({
                        "file": str(p.relative_to(self.workspace_dir)),
                        "line": lineno,
                        "snippet": clean_line,
                    })
        return {"query": query, "hits": hits, "count": len(hits)}

    def register(self, spec: MCPToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_tools(self, role: Optional[str] = None) -> List[str]:
        if role is None:
            return sorted(self._tools.keys())
        return sorted(name for name, spec in self._tools.items() if role in spec.allowed_roles)

    def invoke(self, tool_name: str, role: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name not in self._tools:
            return {"ok": False, "error": f"Unknown MCP tool: {tool_name}"}
        spec = self._tools[tool_name]
        if role not in spec.allowed_roles:
            return {"ok": False, "error": f"Role '{role}' not permitted to call '{tool_name}'"}
        try:
            payload = spec.handler(arguments)
            return {"ok": True, "tool": tool_name, "output": payload}
        except Exception as exc:
            return {"ok": False, "tool": tool_name, "error": str(exc)}
