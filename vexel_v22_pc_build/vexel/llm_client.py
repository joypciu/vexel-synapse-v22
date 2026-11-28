"""
OpenAI-Compatible Generative LLM Client for Vexel-Synapse v22:
Connects to local `llama.cpp` server (`http://127.0.0.1:8080/v1/chat/completions`),
Android Termux `llama-server` (`http://127.0.0.1:9931/v1/chat/completions`),
on-device LiteRT-LM HTTP bridge, Ollama, LM Studio, or any OpenAI-compatible API.
Zero external dependencies (uses Python stdlib urllib).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LLMToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class LLMResponse:
    ok: bool
    content: str
    tool_calls: List[LLMToolCall] = field(default_factory=list)
    model: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)


_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extracts the first valid JSON object from raw model output (handles markdown fences)."""
    if not text:
        return None
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    m = _JSON_BLOCK_RE.search(stripped)
    if m:
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    start = stripped.find("{")
    if start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(stripped)):
            ch = stripped[i]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            parsed = json.loads(stripped[start : i + 1])
                            if isinstance(parsed, dict):
                                return parsed
                        except Exception:
                            break
    return None


def _flatten_tool_messages_for_strict_jinja(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Fallback sanitizer for strict local llama.cpp Jinja templates (Gemma, Mistral, Llama-3)
    that reject `role: tool`, `tool_calls`, or consecutive messages with the same role.
    Converts tool exchanges into clean alternating assistant/user turns.
    """
    raw: List[Dict[str, str]] = []
    for m in messages:
        role = str(m.get("role", "user"))
        if role == "tool":
            tname = m.get("name", "tool")
            raw.append({"role": "user", "content": f"[Tool result from {tname}]: {m.get('content', '')}"})
        elif role == "assistant" and m.get("tool_calls"):
            calls_txt = json.dumps(m["tool_calls"])
            body = (m.get("content") or "").strip()
            combined = f"{body}\n[Requested tools]: {calls_txt}".strip()
            raw.append({"role": "assistant", "content": combined})
        else:
            raw.append({"role": role, "content": str(m.get("content") or "")})

    # Merge consecutive same-role messages to satisfy strict alternating role Jinja templates
    merged: List[Dict[str, Any]] = []
    for item in raw:
        if merged and merged[-1]["role"] == item["role"]:
            merged[-1]["content"] = (merged[-1]["content"] + "\n" + item["content"]).strip()
        else:
            merged.append(dict(item))
    return merged


class OpenAICompatLLMClient:
    """Thread-safe OpenAI-compatible chat completions client with tool-calling support."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: float = 45.0,
        health_cache_s: float = 5.0,
    ):
        raw_url = (base_url or os.environ.get("VEXEL_LLM_URL") or "").strip()
        self.chat_url = self._normalize_chat_url(raw_url) if raw_url else ""
        self.model = (model or os.environ.get("VEXEL_LLM_MODEL") or "local-model").strip()
        self.api_key = (api_key or os.environ.get("VEXEL_LLM_API_KEY") or "").strip()
        self.timeout_s = timeout_s
        self.health_cache_s = health_cache_s
        self._last_health_check: float = 0.0
        self._last_health_ok: bool = False

    @staticmethod
    def _normalize_chat_url(url: str) -> str:
        u = url.rstrip("/")
        if u.endswith("/chat/completions"):
            return u
        if u.endswith("/v1"):
            return f"{u}/chat/completions"
        return f"{u}/v1/chat/completions"

    @property
    def configured(self) -> bool:
        return bool(self.chat_url)

    def _root_base(self) -> str:
        if "/v1/chat/completions" in self.chat_url:
            return self.chat_url.split("/v1/chat/completions")[0]
        return self.chat_url.rsplit("/", 1)[0]

    def _headers(self) -> Dict[str, str]:
        hdrs = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def is_available(self, force_check: bool = False) -> bool:
        if not self.chat_url:
            return False
        now = time.time()
        if not force_check and (now - self._last_health_check) < self.health_cache_s:
            return self._last_health_ok
        self._last_health_check = now
        root = self._root_base()
        for probe in (f"{root}/health", f"{root}/v1/models"):
            try:
                req = urllib.request.Request(probe, headers=self._headers(), method="GET")
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    if 200 <= resp.status < 300:
                        self._last_health_ok = True
                        return True
            except urllib.error.HTTPError as he:
                if he.code in (401, 403, 405):
                    self._last_health_ok = True
                    return True
            except Exception:
                continue
        self._last_health_ok = False
        return False

    def complete(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        if not self.chat_url:
            return LLMResponse(ok=False, content="", error="No LLM endpoint configured (pass --llm-url or set VEXEL_LLM_URL).")

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        raw_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.chat_url, data=raw_bytes, headers=self._headers(), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as he:
            body_err = ""
            try:
                body_err = he.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            # Retry once with sanitized messages and without `tools` for strict local Jinja templates
            if he.code in (400, 422, 500):
                fallback_payload = {
                    "model": self.model,
                    "messages": _flatten_tool_messages_for_strict_jinja(messages),
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": False,
                }
                try:
                    req2 = urllib.request.Request(
                        self.chat_url,
                        data=json.dumps(fallback_payload).encode("utf-8"),
                        headers=self._headers(),
                        method="POST",
                    )
                    with urllib.request.urlopen(req2, timeout=self.timeout_s) as resp2:
                        data = json.loads(resp2.read().decode("utf-8"))
                except Exception as exc2:
                    return LLMResponse(ok=False, content="", error=f"LLM HTTP {he.code}: {body_err or exc2}")
            else:
                return LLMResponse(ok=False, content="", error=f"LLM HTTP {he.code}: {body_err}")
        except Exception as exc:
            self._last_health_ok = False
            return LLMResponse(ok=False, content="", error=f"LLM connection error: {exc}")

        self._last_health_ok = True
        self._last_health_check = time.time()

        choices = data.get("choices") or []
        if not choices:
            return LLMResponse(ok=False, content="", error="LLM returned empty choices", raw=data)

        msg = choices[0].get("message") or {}
        content = (msg.get("content") or "").strip()
        parsed_calls: List[LLMToolCall] = []

        # 1. Native OpenAI tool_calls
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args_dict = json.loads(raw_args) if raw_args.strip() else {}
                except Exception:
                    args_dict = {"raw": raw_args}
            elif isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                args_dict = {}
            if name:
                parsed_calls.append(LLMToolCall(id=str(tc.get("id") or f"call_{idx}"), name=name, arguments=args_dict))

        # 2. Fallback JSON tool-call parsing for local GGUF servers without native tool_calls
        if not parsed_calls and tools and content:
            obj = extract_json_object(content)
            if obj and ("tool_call" in obj or ("tool" in obj and "arguments" in obj) or ("name" in obj and "arguments" in obj)):
                tc_obj = obj.get("tool_call") if isinstance(obj.get("tool_call"), dict) else obj
                tname = str(tc_obj.get("name") or tc_obj.get("tool") or "").strip()
                targs = tc_obj.get("arguments") if isinstance(tc_obj.get("arguments"), dict) else {}
                if tname:
                    parsed_calls.append(LLMToolCall(id="call_json_0", name=tname, arguments=targs))

        return LLMResponse(
            ok=True,
            content=content,
            tool_calls=parsed_calls,
            model=str(data.get("model") or self.model),
            usage=data.get("usage") or {},
            raw=data,
        )
