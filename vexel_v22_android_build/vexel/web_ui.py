"""
Zero-Dependency Production Mobile-Responsive Web Chat UI & OpenAI-Compatible API
for Vexel-1.5B v21 (Vexel-Synapse Continuum — PC & Android Mobile):
- Real Server-Sent Events (SSE) streaming at `POST /api/chat/stream`
- Live TokenPilot KV Prefix Hit %, Hygiene Pruned Turns, Active Mission progress,
  EvoMemState facts, and OS State in a responsive desktop/mobile drawer.
- OpenAI-compatible `GET /v1/models` and `POST /v1/chat/completions`.
"""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

from .chatbot import VexelChatEngine

_UI_HTML = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1" />
<title>Vexel-Synapse v22 Continuum — Edge AI</title>
<style>
  :root {
    --bg: #090b10;
    --bg-elev: rgba(18, 22, 31, 0.85);
    --panel: #11151f;
    --panel-2: #161b28;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.16);
    --text: #eef2f8;
    --muted: #8b95a7;
    --accent: #60a5fa;
    --accent-2: #a78bfa;
    --user-bg: linear-gradient(135deg, #2563eb, #4f46e5);
    --ok: #34d399;
    --warn: #fbbf24;
    --err: #f87171;
    --code-bg: #0b0e14;
    --shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
  }
  [data-theme="light"] {
    --bg: #f4f6fb;
    --bg-elev: rgba(255, 255, 255, 0.88);
    --panel: #ffffff;
    --panel-2: #f0f3f9;
    --border: rgba(15, 23, 42, 0.09);
    --border-strong: rgba(15, 23, 42, 0.18);
    --text: #0f172a;
    --muted: #64748b;
    --accent: #2563eb;
    --accent-2: #7c3aed;
    --user-bg: linear-gradient(135deg, #2563eb, #4f46e5);
    --ok: #059669;
    --warn: #d97706;
    --err: #dc2626;
    --code-bg: #f8fafc;
    --shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(1200px 600px at 80% -10%, rgba(96, 165, 250, 0.10), transparent 60%),
                radial-gradient(900px 500px at 10% 110%, rgba(167, 139, 250, 0.08), transparent 60%),
                var(--bg);
    color: var(--text);
    height: 100dvh;
    display: flex;
    overflow: hidden;
  }

  /* Sidebar */
  .sidebar {
    width: 330px;
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    overflow-y: auto;
    flex-shrink: 0;
    z-index: 30;
  }
  .brand {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border);
  }
  .brand-title {
    display: flex;
    align-items: center;
    gap: 8px;
    font-weight: 700;
    font-size: 15.5px;
    letter-spacing: -0.01em;
  }
  .logo-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--ok);
    box-shadow: 0 0 10px var(--ok);
    flex-shrink: 0;
  }
  .logo-dot.streaming {
    background: var(--accent);
    box-shadow: 0 0 12px var(--accent);
    animation: pulse 1s infinite ease-in-out;
  }
  .logo-dot.offline {
    background: var(--err);
    box-shadow: 0 0 10px var(--err);
  }
  @keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.45; transform: scale(0.85); } }

  .badge {
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--panel-2);
    color: var(--accent);
    border: 1px solid var(--border);
    white-space: nowrap;
  }
  .badge.ok { color: var(--ok); }
  .badge.warn { color: var(--warn); }

  .card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 12px;
    font-size: 12.5px;
  }
  .card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 7px;
  }
  .card h4 {
    margin: 0;
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .kv { display: flex; justify-content: space-between; align-items: center; margin: 4px 0; gap: 8px; }
  .kv span { color: var(--muted); }
  .kv strong { font-weight: 600; }

  .progress-wrap {
    height: 5px;
    background: var(--border);
    border-radius: 999px;
    overflow: hidden;
    margin: 6px 0 8px 0;
  }
  .progress-bar {
    height: 100%;
    width: 100%;
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
    transition: width 0.25s ease;
  }

  .pill-list { display: flex; flex-wrap: wrap; gap: 5px; }
  .pill {
    font-size: 11.5px;
    padding: 3px 8px;
    border-radius: 8px;
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--text);
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .pill.clickable { cursor: pointer; }
  .pill.clickable:hover { border-color: var(--accent); color: var(--accent); }

  .mission-steps { display: flex; flex-direction: column; gap: 4px; margin-top: 6px; }
  .m-step {
    font-size: 11.5px;
    padding: 4px 7px;
    border-radius: 7px;
    background: var(--panel);
    border: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    gap: 6px;
  }
  .m-step.done { opacity: 0.65; text-decoration: line-through; }
  .mission-actions { display: flex; gap: 5px; margin-top: 8px; flex-wrap: wrap; }

  .grep-row { display: flex; gap: 6px; }
  .grep-row input {
    flex: 1;
    min-width: 0;
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 8px;
    padding: 6px 8px;
    font-size: 12px;
    outline: none;
  }
  .grep-row input:focus { border-color: var(--accent); }
  .grep-results {
    margin-top: 6px;
    max-height: 110px;
    overflow-y: auto;
    font-size: 11.5px;
    color: var(--muted);
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .grep-hit {
    padding: 4px 6px;
    border-radius: 6px;
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--text);
    word-break: break-word;
  }

  .sidebar-footer { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: auto; padding-top: 4px; }
  .btn-sm {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 9px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s, color 0.15s;
  }
  .btn-sm:hover { border-color: var(--accent); color: var(--accent); }
  .btn-sm.danger:hover { border-color: var(--err); color: var(--err); }

  /* Main Chat Area */
  .main { flex: 1; display: flex; flex-direction: column; height: 100dvh; min-width: 0; position: relative; }
  .topbar {
    padding: 10px 18px;
    background: var(--bg-elev);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    z-index: 10;
  }
  .topbar-left { display: flex; align-items: center; gap: 10px; }
  .menu-btn { display: none; }
  .topbar-title { font-weight: 650; font-size: 14px; }
  .topbar-right { display: flex; align-items: center; gap: 8px; }

  .messages {
    flex: 1;
    padding: 20px clamp(14px, 4vw, 48px);
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 14px;
    scroll-behavior: smooth;
  }
  .msg-row {
    display: flex;
    flex-direction: column;
    max-width: min(820px, 88%);
    animation: fadeIn 0.16s ease-out;
  }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }
  .msg-row.user { align-self: flex-end; align-items: flex-end; }
  .msg-row.assistant { align-self: flex-start; align-items: flex-start; }

  .msg {
    padding: 12px 16px;
    border-radius: 16px;
    line-height: 1.55;
    font-size: 14.5px;
    word-wrap: break-word;
    box-shadow: var(--shadow);
  }
  .msg.user {
    background: var(--user-bg);
    color: #fff;
    border-bottom-right-radius: 4px;
    white-space: pre-wrap;
  }
  .msg.assistant {
    background: var(--panel);
    border: 1px solid var(--border);
    border-bottom-left-radius: 4px;
    width: 100%;
  }
  .msg.error {
    border-color: var(--err);
    color: var(--err);
  }

  /* Markdown formatting inside assistant messages */
  .md p { margin: 0 0 8px 0; }
  .md p:last-child { margin-bottom: 0; }
  .md ul, .md ol { margin: 6px 0 8px 0; padding-left: 20px; }
  .md li { margin: 3px 0; }
  .md blockquote {
    margin: 8px 0;
    padding: 6px 12px;
    border-left: 3px solid var(--accent);
    background: var(--panel-2);
    border-radius: 0 8px 8px 0;
    color: var(--muted);
  }
  .md code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12.8px;
    background: var(--code-bg);
    border: 1px solid var(--border);
    padding: 1px 5px;
    border-radius: 5px;
  }
  .code-wrap {
    position: relative;
    margin: 8px 0;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid var(--border);
    background: var(--code-bg);
  }
  .code-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 4px 10px;
    font-size: 11px;
    color: var(--muted);
    background: var(--panel-2);
    border-bottom: 1px solid var(--border);
  }
  .code-wrap pre {
    margin: 0;
    padding: 10px 12px;
    overflow-x: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12.8px;
    line-height: 1.45;
  }
  .code-wrap pre code { border: none; padding: 0; background: transparent; }

  .msg-footer {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 5px;
    padding: 0 4px;
    font-size: 11.5px;
    color: var(--muted);
  }
  .msg-act {
    background: transparent;
    border: none;
    color: var(--muted);
    font-size: 11.5px;
    cursor: pointer;
    padding: 2px 5px;
    border-radius: 5px;
  }
  .msg-act:hover { color: var(--accent); background: var(--panel-2); }
  .trace-box {
    margin-top: 6px;
    padding: 8px 10px;
    border-radius: 10px;
    background: var(--code-bg);
    border: 1px solid var(--border);
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11.5px;
    color: var(--muted);
    white-space: pre-wrap;
    max-width: 100%;
    overflow-x: auto;
    display: none;
  }
  .trace-box.open { display: block; }

  .typing-dots { display: inline-flex; gap: 4px; align-items: center; height: 18px; }
  .typing-dots span {
    width: 6px; height: 6px; border-radius: 50%; background: var(--accent);
    animation: bounce 1.1s infinite ease-in-out;
  }
  .typing-dots span:nth-child(2) { animation-delay: 0.15s; }
  .typing-dots span:nth-child(3) { animation-delay: 0.3s; }
  @keyframes bounce { 0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; } 40% { transform: scale(1); opacity: 1; } }

  /* Chips & Composer */
  .bottom-dock {
    background: var(--bg-elev);
    backdrop-filter: blur(12px);
    border-top: 1px solid var(--border);
    padding: 10px clamp(14px, 4vw, 48px) 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip {
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--text);
    font-size: 12px;
    padding: 5px 11px;
    border-radius: 999px;
    cursor: pointer;
    transition: border-color 0.15s, color 0.15s, transform 0.1s;
  }
  .chip:hover { border-color: var(--accent); color: var(--accent); transform: translateY(-1px); }

  .composer {
    display: flex;
    align-items: flex-end;
    gap: 8px;
    background: var(--panel);
    border: 1px solid var(--border-strong);
    border-radius: 14px;
    padding: 8px 10px;
    transition: border-color 0.15s, box-shadow 0.15s;
  }
  .composer:focus-within {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(96, 165, 250, 0.15);
  }
  textarea#input {
    flex: 1;
    background: transparent;
    border: none;
    color: var(--text);
    font-family: inherit;
    font-size: 14.5px;
    line-height: 1.45;
    resize: none;
    outline: none;
    min-height: 24px;
    max-height: 160px;
    padding: 3px 4px;
  }
  button#send-btn {
    background: var(--accent);
    color: #08101c;
    border: none;
    border-radius: 10px;
    padding: 8px 16px;
    font-weight: 650;
    font-size: 13.5px;
    cursor: pointer;
    flex-shrink: 0;
    transition: opacity 0.15s, transform 0.1s;
  }
  button#send-btn:hover { opacity: 0.92; }
  button#send-btn:active { transform: scale(0.97); }
  button#send-btn.stop { background: var(--err); color: #fff; }
  .composer-hint {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--muted);
    padding: 0 4px;
  }

  .backdrop {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.5);
    z-index: 25;
  }
  .backdrop.open { display: block; }

  @media (min-width: 861px) {
    .backdrop.open { display: none; }
  }

  @media (max-width: 860px) {
    .sidebar {
      position: fixed;
      inset: 0 auto 0 0;
      transform: translateX(-105%);
      transition: transform 0.2s ease;
      width: 295px;
    }
    .sidebar.open { transform: translateX(0); }
    .menu-btn { display: inline-flex; }
    .msg-row { max-width: 95%; }
  }

  .badge.warn { background: rgba(245,158,11,0.16); color: #f59e0b; border-color: rgba(245,158,11,0.35); }
  .badge.real { background: rgba(16,185,129,0.16); color: #10b981; border-color: rgba(16,185,129,0.35); }
  .approval-banner {
    display: none;
    margin: 8px 16px 0 16px;
    padding: 12px 14px;
    border-radius: 12px;
    border: 1px solid rgba(245,158,11,0.45);
    background: rgba(245,158,11,0.12);
    color: var(--text);
    gap: 10px;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    font-size: 13px;
  }
  .approval-banner.show { display: flex; }
  .approval-actions { display: flex; gap: 8px; }
  .btn-approve { background: #10b981; color: #fff; border: none; padding: 6px 12px; border-radius: 8px; cursor: pointer; font-weight: 600; }
  .btn-deny { background: #ef4444; color: #fff; border: none; padding: 6px 12px; border-radius: 8px; cursor: pointer; font-weight: 600; }
</style>
</head>
<body>
  <div id="backdrop" class="backdrop"></div>

  <aside id="sidebar" class="sidebar">
    <div class="brand">
      <div class="brand-title">
        <span id="conn-dot" class="logo-dot"></span>
        <span>Vexel-Synapse</span>
      </div>
      <span class="badge">v22 Continuum</span>
    </div>

    <div class="card">
      <div class="card-head">
        <h4>TokenPilot &amp; Hygiene</h4>
        <span id="hw-dev" class="badge">cpu</span>
      </div>
      <div class="kv"><span>KV Prefix Hit</span><strong id="tp-hit">100%</strong></div>
      <div class="progress-wrap"><div id="tp-bar" class="progress-bar"></div></div>
      <div class="kv"><span>Tokens Saved</span><strong id="tp-saved">0</strong></div>
      <div class="kv"><span>Hygiene Pruned</span><strong id="hyg-pruned">0</strong></div>
      <div class="kv"><span>Context Folds</span><strong id="ctx-folds">0</strong></div>
      <div class="kv"><span>Lossless Log</span><strong id="mem-grep">0 lines</strong></div>
    </div>

    <div class="card">
      <div class="card-head">
        <h4>Continuum Mission</h4>
        <span id="mission-badge" class="badge">Idle</span>
      </div>
      <div id="mission-box" style="color:var(--muted);font-size:12px;">(no active mission)</div>
      <div id="mission-steps" class="mission-steps"></div>
      <div id="mission-actions" class="mission-actions" style="display:none;">
        <button class="btn-sm" data-mission="next mission step">Next</button>
        <button class="btn-sm" data-mission="run all mission steps">Run All</button>
        <button class="btn-sm" id="mission-toggle-btn" data-mission="pause mission">Pause</button>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h4>EvoMemState Facts</h4>
        <span id="evo-count" class="badge">0</span>
      </div>
      <div id="evo-facts" class="pill-list"><span style="color:var(--muted);font-size:12px;">(none yet)</span></div>
    </div>

    <div class="card">
      <div class="card-head"><h4>Grep Memory Log</h4></div>
      <div class="grep-row">
        <input id="grep-input" type="text" placeholder="Search history..." />
        <button id="grep-btn" class="btn-sm" type="button">Grep</button>
      </div>
      <div id="grep-results" class="grep-results"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <h4>Live OS &amp; Workspace</h4>
        <span id="os-wifi-badge" class="badge">Wi-Fi: OFF</span>
      </div>
      <div class="kv"><span>Active App</span><strong id="os-app">sim_home</strong></div>
      <div class="kv"><span>Saved Notes</span><strong id="os-notes">0</strong></div>
      <div id="ws-files" class="pill-list" style="margin-top:6px;"></div>
    </div>

    <div class="sidebar-footer">
      <button id="fold-btn" class="btn-sm" type="button">Fold Context</button>
      <button id="export-btn" class="btn-sm" type="button">Export .md</button>
      <button id="theme-btn" class="btn-sm" type="button">Toggle Theme</button>
      <button id="reset-btn" class="btn-sm danger" type="button">Reset Session</button>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="topbar-left">
        <button id="menu-btn" class="btn-sm menu-btn" type="button">Menu</button>
        <span class="topbar-title">Vexel-1.5B v22 Continuum</span>
        <span id="conn-label" class="badge ok">Ready</span>
      </div>
      <div class="topbar-right">
        <button id="android-a11y-btn" class="btn-sm" type="button" style="display:none">Enable Android A11y</button>
        <span id="top-os-mode" class="badge">OS: SIM</span>
        <span id="top-llm" class="badge warn">LLM: Fast-Path</span>
        <span id="top-turns" class="badge">0 turns</span>
        <span id="top-wifi" class="badge">Wi-Fi: OFF</span>
      </div>
    </header>

    <div id="approval-banner" class="approval-banner"><div id="approval-text"><strong>Action confirmation required</strong></div><div class="approval-actions"><button id="btn-approve" class="btn-approve" type="button">Approve</button><button id="btn-deny" class="btn-deny" type="button">Deny</button></div></div>
    <div id="messages" class="messages"></div>

    <div class="bottom-dock">
      <div class="chips" id="chips">
        <button class="chip" type="button" data-prompt="What is 15% of 800?">15% of 800</button>
        <button class="chip" type="button" data-prompt="Add 80 to that">Add 80 to that</button>
        <button class="chip" type="button" data-prompt="My name is Joy and my active project is Vexel Edge">Remember Name &amp; Project</button>
        <button class="chip" type="button" data-prompt="Start mission: open settings; toggle wifi; back home">Start 3-Step Mission</button>
        <button class="chip" type="button" data-prompt="Compare GGUF, MLX, and LiteRT-LM for PC and Android">Compare Edge Runtimes</button>
        <button class="chip" type="button" data-prompt="Can you explain more about that?">Explain More</button>
      </div>

      <form id="chat-form" class="composer">
        <textarea id="input" rows="1" placeholder="Message Vexel... (Enter to send, Shift+Enter for new line)" autocomplete="off"></textarea>
        <button id="send-btn" type="submit">Send</button>
      </form>
      <div class="composer-hint">
        <span>Tip: Use <code>↑</code> on empty input to recall last prompt · supports math, missions, files &amp; memory</span>
        <span id="char-count">0 chars</span>
      </div>
    </div>
  </main>

<script>
(() => {
  'use strict';

  const els = {
    sidebar: document.getElementById('sidebar'),
    backdrop: document.getElementById('backdrop'),
    menuBtn: document.getElementById('menu-btn'),
    messages: document.getElementById('messages'),
    form: document.getElementById('chat-form'),
    input: document.getElementById('input'),
    sendBtn: document.getElementById('send-btn'),
    charCount: document.getElementById('char-count'),
    connDot: document.getElementById('conn-dot'),
    connLabel: document.getElementById('conn-label'),
    hwDev: document.getElementById('hw-dev'),
    tpHit: document.getElementById('tp-hit'),
    tpBar: document.getElementById('tp-bar'),
    tpSaved: document.getElementById('tp-saved'),
    hygPruned: document.getElementById('hyg-pruned'),
    ctxFolds: document.getElementById('ctx-folds'),
    memGrep: document.getElementById('mem-grep'),
    missionBadge: document.getElementById('mission-badge'),
    missionBox: document.getElementById('mission-box'),
    missionSteps: document.getElementById('mission-steps'),
    missionActions: document.getElementById('mission-actions'),
    missionToggleBtn: document.getElementById('mission-toggle-btn'),
    evoCount: document.getElementById('evo-count'),
    evoFacts: document.getElementById('evo-facts'),
    grepInput: document.getElementById('grep-input'),
    grepBtn: document.getElementById('grep-btn'),
    grepResults: document.getElementById('grep-results'),
    osWifiBadge: document.getElementById('os-wifi-badge'),
    osApp: document.getElementById('os-app'),
    osNotes: document.getElementById('os-notes'),
    wsFiles: document.getElementById('ws-files'),
    topTurns: document.getElementById('top-turns'),
    topWifi: document.getElementById('top-wifi'),
    foldBtn: document.getElementById('fold-btn'),
    exportBtn: document.getElementById('export-btn'),
    themeBtn: document.getElementById('theme-btn'),
    resetBtn: document.getElementById('reset-btn'),
  };

  let activeAbort = null;
  let lastUserPrompt = '';
  const transcript = [];

  // Theme initialization
  const savedTheme = localStorage.getItem('vexel_theme') || 'dark';
  document.documentElement.setAttribute('data-theme', savedTheme);

  function setConnState(state, label) {
    els.connDot.className = 'logo-dot' + (state === 'streaming' ? ' streaming' : state === 'offline' ? ' offline' : '');
    els.connLabel.textContent = label;
    els.connLabel.className = 'badge ' + (state === 'offline' ? 'warn' : 'ok');
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function renderInline(text) {
    let s = escapeHtml(text);
    s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
    return s;
  }

  function renderMarkdown(raw) {
    const text = String(raw || '');
    const parts = text.split(/```/);
    let html = '';
    for (let i = 0; i < parts.length; i++) {
      if (i % 2 === 1) {
        const lines = parts[i].split('\n');
        const lang = (lines[0] || '').trim();
        const code = (lang && lines.length > 1 ? lines.slice(1) : lines).join('\n');
        const id = 'code-' + Math.random().toString(36).slice(2, 9);
        html += `<div class="code-wrap"><div class="code-head"><span>${escapeHtml(lang || 'text')}</span><button class="msg-act" type="button" data-copy-id="${id}">Copy</button></div><pre><code id="${id}">${escapeHtml(code)}</code></pre></div>`;
        continue;
      }
      const lines = parts[i].split('\n');
      let inUl = false;
      let inOl = false;
      for (const line of lines) {
        const t = line.trim();
        if (!t) {
          if (inUl) { html += '</ul>'; inUl = false; }
          if (inOl) { html += '</ol>'; inOl = false; }
          continue;
        }
        if (/^[-*]\s+/.test(t)) {
          if (inOl) { html += '</ol>'; inOl = false; }
          if (!inUl) { html += '<ul>'; inUl = true; }
          html += `<li>${renderInline(t.replace(/^[-*]\s+/, ''))}</li>`;
        } else if (/^\d+\.\s+/.test(t)) {
          if (inUl) { html += '</ul>'; inUl = false; }
          if (!inOl) { html += '<ol>'; inOl = true; }
          html += `<li>${renderInline(t.replace(/^\d+\.\s+/, ''))}</li>`;
        } else if (t.startsWith('> ')) {
          if (inUl) { html += '</ul>'; inUl = false; }
          if (inOl) { html += '</ol>'; inOl = false; }
          html += `<blockquote>${renderInline(t.slice(2))}</blockquote>`;
        } else {
          if (inUl) { html += '</ul>'; inUl = false; }
          if (inOl) { html += '</ol>'; inOl = false; }
          html += `<p>${renderInline(line)}</p>`;
        }
      }
      if (inUl) html += '</ul>';
      if (inOl) html += '</ol>';
    }
    return html || '<p></p>';
  }

  function autoResize() {
    els.input.style.height = 'auto';
    els.input.style.height = Math.min(els.input.scrollHeight, 160) + 'px';
    els.charCount.textContent = els.input.value.length + ' chars';
  }

  function appendMsg(role, text, metaText, promptForRegen) {
    const row = document.createElement('div');
    row.className = 'msg-row ' + role;

    const bubble = document.createElement('div');
    bubble.className = 'msg ' + role + (role === 'assistant' ? ' md' : '');
    if (role === 'user') {
      bubble.textContent = text;
    } else if (text) {
      bubble.innerHTML = renderMarkdown(text);
    } else {
      bubble.innerHTML = '<div class="typing-dots"><span></span><span></span><span></span></div>';
    }
    row.appendChild(bubble);

    const footer = document.createElement('div');
    footer.className = 'msg-footer';

    const meta = document.createElement('span');
    meta.textContent = metaText || '';
    footer.appendChild(meta);

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'msg-act';
    copyBtn.textContent = 'Copy';
    copyBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(row.dataset.rawText || text || '');
        copyBtn.textContent = 'Copied!';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
      } catch (_) {}
    });
    footer.appendChild(copyBtn);

    let traceBtn = null;
    let traceBox = null;
    if (role === 'assistant') {
      if (promptForRegen) {
        const regenBtn = document.createElement('button');
        regenBtn.type = 'button';
        regenBtn.className = 'msg-act';
        regenBtn.textContent = 'Regenerate';
        regenBtn.addEventListener('click', () => sendMessage(promptForRegen));
        footer.appendChild(regenBtn);
      }
      traceBtn = document.createElement('button');
      traceBtn.type = 'button';
      traceBtn.className = 'msg-act';
      traceBtn.textContent = 'Trace';
      traceBtn.style.display = 'none';
      traceBox = document.createElement('div');
      traceBox.className = 'trace-box';
      traceBtn.addEventListener('click', () => {
        traceBox.classList.toggle('open');
        if (traceBox.classList.contains('open')) {
          traceBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      });
      footer.appendChild(traceBtn);
    }

    row.dataset.rawText = text || '';
    row.appendChild(footer);
    if (traceBox) row.appendChild(traceBox);

    els.messages.appendChild(row);
    els.messages.scrollTop = els.messages.scrollHeight;
    return { row, bubble, meta, traceBtn, traceBox };
  }

  async function refreshStatus() {
    try {
      const res = await fetch('/api/status');
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const d = await res.json();
      setConnState(activeAbort ? 'streaming' : 'ready', activeAbort ? 'Streaming' : 'Ready');

      els.hwDev.textContent = (d.hardware && d.hardware.resolved_device) || 'cpu';
      if (d.token_pilot) {
        const hit = d.token_pilot.kv_prefix_hit_rate_pct ?? 100;
        els.tpHit.textContent = hit + '%';
        els.tpBar.style.width = Math.max(0, Math.min(100, hit)) + '%';
        els.tpSaved.textContent = d.token_pilot.tokens_saved_total ?? 0;
      }
      els.hygPruned.textContent = d.hygiene_pruned_turns || 0;
      els.ctxFolds.textContent = d.context_folds || 0;
      els.memGrep.textContent = (d.grep_log_entries || 0) + ' lines';
      els.topTurns.textContent = Math.floor((d.history_turns || 0) / 2) + ' turns';
      const osBadge = document.getElementById('top-os-mode');
      if (osBadge) {
        const isReal = d.os_mode === 'real_os';
        const plat = (d.os_state && d.os_state.platform) || 'sim';
        osBadge.textContent = isReal ? ('OS: REAL (' + plat + ')') : 'OS: SIM';
        osBadge.className = 'badge ' + (isReal ? 'real' : '');
      }
      const llmBadge = document.getElementById('top-llm');
      if (llmBadge && d.llm_backend) {
        if (d.llm_backend.connected) {
          llmBadge.textContent = 'LLM: ' + (d.llm_backend.model || 'Online');
          llmBadge.className = 'badge ok';
        } else if (d.llm_backend.configured) {
          llmBadge.textContent = 'LLM: Unreachable';
          llmBadge.className = 'badge warn';
        } else {
          llmBadge.textContent = 'LLM: Fast-Path';
          llmBadge.className = 'badge';
        }
      }
      if (Array.isArray(d.pending_approvals)) {
        renderApprovals(d.pending_approvals);
      }

      // Mission
      const m = d.continuum_state && d.continuum_state.active_mission;
      els.missionSteps.innerHTML = '';
      if (m) {
        const isComplete = m.is_complete ?? ((m.steps || []).length > 0 && m.steps.every(s => s.status === 'done' || s.status === 'skipped'));
        els.missionBadge.textContent = m.paused ? 'Paused' : (isComplete ? 'Done' : 'Active');
        els.missionBox.textContent = `${m.mission_id} (${m.progress})`;
        els.missionActions.style.display = isComplete ? 'none' : 'flex';
        els.missionToggleBtn.textContent = m.paused ? 'Resume' : 'Pause';
        els.missionToggleBtn.dataset.mission = m.paused ? 'resume mission' : 'pause mission';
        for (const st of (m.steps || [])) {
          const item = document.createElement('div');
          item.className = 'm-step' + (st.status === 'done' ? ' done' : '');
          item.innerHTML = `<span>${st.index}. ${escapeHtml(st.instruction)}</span><span>${escapeHtml(st.status)}</span>`;
          els.missionSteps.appendChild(item);
        }
      } else {
        els.missionBadge.textContent = 'Idle';
        els.missionBox.textContent = '(no active mission)';
        els.missionActions.style.display = 'none';
      }

      // EvoMemState
      const facts = d.evo_facts || [];
      els.evoCount.textContent = String(facts.length);
      els.evoFacts.innerHTML = '';
      if (facts.length) {
        for (const f of facts) {
          const p = document.createElement('span');
          p.className = 'pill';
          p.textContent = f;
          p.title = f;
          els.evoFacts.appendChild(p);
        }
      } else {
        els.evoFacts.innerHTML = '<span style="color:var(--muted);font-size:12px;">(none yet)</span>';
      }

      // OS & Workspace
      const os = d.os_state || {};
      els.osApp.textContent = os.active_app || '-';
      const wifiTxt = 'Wi-Fi: ' + (os.wifi_enabled ? 'ON' : 'OFF');
      els.osWifiBadge.textContent = wifiTxt;
      els.topWifi.textContent = wifiTxt;
      els.osNotes.textContent = (os.saved_notes || []).length;

      const files = os.workspace_files || [];
      els.wsFiles.innerHTML = '';
      for (const f of files) {
        const p = document.createElement('span');
        p.className = 'pill clickable';
        p.textContent = f;
        p.title = 'Click to read ' + f;
        p.addEventListener('click', () => sendMessage('read ' + f));
        els.wsFiles.appendChild(p);
      }
    } catch (err) {
      setConnState('offline', 'Offline');
    }
  }

  async function sendMessage(overrideText) {
    if (activeAbort && !overrideText) {
      activeAbort.abort();
      return;
    }
    const text = (overrideText !== undefined ? String(overrideText) : els.input.value).trim();
    if (!text) return;

    if (overrideText === undefined) {
      els.input.value = '';
      autoResize();
    }
    lastUserPrompt = text;
    transcript.push({ role: 'user', text });
    appendMsg('user', text, '');

    const aMsg = appendMsg('assistant', '', 'streaming...', text);
    activeAbort = new AbortController();
    els.sendBtn.textContent = 'Stop';
    els.sendBtn.classList.add('stop');
    setConnState('streaming', 'Streaming');

    let accumulated = '';
    try {
      const res = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text }),
        signal: activeAbort.signal,
      });
      if (!res.ok) {
        throw new Error('Server returned HTTP ' + res.status);
      }
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const ln of lines) {
          if (!ln.startsWith('data: ')) continue;
          const ev = JSON.parse(ln.slice(6));
          if (ev.event === 'delta') {
            accumulated += ev.delta;
            aMsg.row.dataset.rawText = accumulated;
            aMsg.bubble.innerHTML = renderMarkdown(accumulated);
            els.messages.scrollTop = els.messages.scrollHeight;
          } else if (ev.event === 'done') {
            const finalTxt = ev.reply || accumulated;
            aMsg.row.dataset.rawText = finalTxt;
            aMsg.bubble.innerHTML = renderMarkdown(finalTxt);
            aMsg.meta.textContent = `${ev.compute_tier} · ${ev.intent} · ${ev.latency_ms} ms`;
            if (aMsg.traceBtn && aMsg.traceBox && ev.trace) {
              aMsg.traceBtn.style.display = 'inline-block';
              aMsg.traceBox.textContent = JSON.stringify({
                intent: ev.intent,
                compute_tier: ev.compute_tier,
                executed: ev.executed,
                safety_score: ev.safety_score,
                ...ev.trace,
              }, null, 2);
            }
            transcript.push({ role: 'assistant', text: finalTxt });
          } else if (ev.event === 'error') {
            throw new Error(ev.error || 'Unknown stream error');
          }
        }
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        aMsg.meta.textContent = 'stopped';
        if (!accumulated) aMsg.bubble.innerHTML = '<p><em>Generation stopped.</em></p>';
      } else {
        aMsg.bubble.classList.add('error');
        aMsg.bubble.innerHTML = `<p>Error: ${escapeHtml(err.message || String(err))}</p>`;
        aMsg.meta.textContent = 'error';
      }
    } finally {
      activeAbort = null;
      els.sendBtn.textContent = 'Send';
      els.sendBtn.classList.remove('stop');
      await refreshStatus();
      els.input.focus();
    }
  }

  async function runGrep() {
    const q = els.grepInput.value.trim();
    if (!q) return;
    els.grepResults.innerHTML = '<span>Searching...</span>';
    try {
      const res = await fetch('/api/grep', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q }),
      });
      const d = await res.json();
      els.grepResults.innerHTML = '';
      if (!d.hits || !d.hits.length) {
        els.grepResults.innerHTML = '<span>No matches found.</span>';
        return;
      }
      for (const h of d.hits) {
        const div = document.createElement('div');
        div.className = 'grep-hit';
        div.textContent = `[T${String(h.turn_id).padStart(4, '0')}][${h.role}] ${h.text}`;
        els.grepResults.appendChild(div);
      }
    } catch (err) {
      els.grepResults.innerHTML = `<span>Error: ${escapeHtml(err.message)}</span>`;
    }
  }

  async function resetSession() {
    await fetch('/api/reset', { method: 'POST' });
    els.messages.innerHTML = '';
    transcript.length = 0;
    els.grepResults.innerHTML = '';
    appendMsg('assistant', 'Session, Continuum state, and OS reset. Ready for your next prompt!', 'ready');
    await refreshStatus();
  }

  function exportMarkdown() {
    const md = transcript.map(t => `### ${t.role === 'user' ? 'User' : 'Vexel'}\n\n${t.text}\n`).join('\n---\n\n');
    const blob = new Blob([md || '# Vexel-Synapse Transcript\n\n(empty)\n'], { type: 'text/markdown' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `vexel-chat-${Date.now()}.md`;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  // Event listeners
  els.form.addEventListener('submit', (e) => {
    e.preventDefault();
    sendMessage();
  });

  els.input.addEventListener('input', autoResize);
  els.input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendMessage();
    } else if (e.key === 'ArrowUp' && !els.input.value && lastUserPrompt) {
      e.preventDefault();
      els.input.value = lastUserPrompt;
      autoResize();
    }
  });

  document.getElementById('chips').addEventListener('click', (e) => {
    const btn = e.target.closest('.chip');
    if (btn && btn.dataset.prompt) sendMessage(btn.dataset.prompt);
  });

  els.missionActions.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-mission]');
    if (btn) sendMessage(btn.dataset.mission);
  });

  els.messages.addEventListener('click', async (e) => {
    const btn = e.target.closest('button[data-copy-id]');
    if (!btn) return;
    const codeEl = document.getElementById(btn.dataset.copyId);
    if (!codeEl) return;
    try {
      await navigator.clipboard.writeText(codeEl.textContent);
      btn.textContent = 'Copied!';
      setTimeout(() => { btn.textContent = 'Copy'; }, 1200);
    } catch (_) {}
  });

  els.grepBtn.addEventListener('click', runGrep);
  els.grepInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); runGrep(); }
  });

  els.foldBtn.addEventListener('click', () => sendMessage('Fold context'));
  els.exportBtn.addEventListener('click', exportMarkdown);
  els.resetBtn.addEventListener('click', resetSession);
  els.themeBtn.addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('vexel_theme', next);
  });

  const toggleDrawer = () => {
    els.sidebar.classList.toggle('open');
    els.backdrop.classList.toggle('open');
  };
  els.menuBtn.addEventListener('click', toggleDrawer);
  els.backdrop.addEventListener('click', toggleDrawer);
  window.addEventListener('resize', () => {
    if (window.innerWidth > 860) {
      els.sidebar.classList.remove('open');
      els.backdrop.classList.remove('open');
    }
  });

  // Initial greeting & status
  appendMsg(
    'assistant',
    "Hey! I'm **Vexel (v22 Continuum)** — your local edge AI collaborator for PC and Android.\n\nYou can chat naturally, chain follow-up math, run multi-step missions, search your lossless memory log, or manage workspace files.",
    'ready'
  );
  let currentApprovalId = null;
  function renderApprovals(list) {
    const banner = document.getElementById('approval-banner');
    const txt = document.getElementById('approval-text');
    if (!banner || !txt) return;
    if (!list || !list.length) {
      currentApprovalId = null;
      banner.classList.remove('show');
      return;
    }
    const item = list[0];
    currentApprovalId = item.approval_id;
    txt.innerHTML = '<strong>Confirm OS Action (' + escapeHtml(item.risk_level) + '):</strong> ' + escapeHtml(item.command_preview);
    banner.classList.add('show');
  }
  async function pollApprovals() {
    try {
      const r = await fetch('/api/approvals');
      if (r.ok) {
        const j = await r.json();
        renderApprovals(j.pending || []);
      }
    } catch (_) {}
  }
  async function sendApproval(approved) {
    if (!currentApprovalId) return;
    const aid = currentApprovalId;
    currentApprovalId = null;
    const banner = document.getElementById('approval-banner');
    if (banner) banner.classList.remove('show');
    try {
      await fetch('/api/approvals/respond', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ approval_id: aid, approved: !!approved })
      });
    } catch (_) {}
  }
  const btnAp = document.getElementById('btn-approve');
  const btnDn = document.getElementById('btn-deny');
  if (btnAp) btnAp.addEventListener('click', () => sendApproval(true));
  if (btnDn) btnDn.addEventListener('click', () => sendApproval(false));
  setInterval(pollApprovals, 1000);
  const a11yBtn = document.getElementById('android-a11y-btn');
  if (a11yBtn && window.VexelAndroid) {
    a11yBtn.style.display = 'inline-flex';
    const syncA11y = () => {
      try {
        const on = window.VexelAndroid.isAccessibilityEnabled();
        a11yBtn.textContent = on ? 'Android A11y: ON' : 'Enable Android A11y';
      } catch (_) {}
    };
    a11yBtn.addEventListener('click', () => { try { window.VexelAndroid.openAccessibilitySettings(); } catch (_) {} });
    syncA11y(); setInterval(syncA11y, 3000);
  }

  refreshStatus();
})();
</script>
</body>
</html>
"""


class VexelWebServer:
    def __init__(self, engine: VexelChatEngine, host: str = "127.0.0.1", port: int = 7860):
        self.engine = engine
        self.host = host
        self.port = port
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _build_handler(self):
        engine = self.engine

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_cors_headers(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

            def do_OPTIONS(self) -> None:
                self.send_response(HTTPStatus.NO_CONTENT)
                self._send_cors_headers()
                self.end_headers()

            def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self._send_cors_headers()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> Dict[str, Any]:
                raw_len = self.headers.get("Content-Length", "0")
                length = int(raw_len)
                if length > 1_048_576:
                    raise ValueError("Request body exceeds 1 MB limit")
                if length <= 0:
                    return {}
                parsed = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError("JSON request body must be a JSON object")
                return parsed

            def do_GET(self) -> None:
                if self.path == "/" or self.path.startswith("/?"):
                    body = _UI_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/health":
                    self._send_json(HTTPStatus.OK, {"status": "ok", "model": "Vexel-Mini-v21-Continuum"})
                elif self.path == "/v1/models":
                    self._send_json(HTTPStatus.OK, {
                        "object": "list",
                        "data": [{"id": "vexel-v21-continuum", "object": "model", "owned_by": "vexel-edge"}],
                    })
                elif self.path == "/api/status":
                    self._send_json(HTTPStatus.OK, engine.get_status())
                elif self.path == "/api/approvals":
                    self._send_json(HTTPStatus.OK, {"pending": engine.list_pending_approvals()})
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

            def do_POST(self) -> None:
                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                    return

                if self.path == "/api/chat":
                    resp = engine.chat(str(body.get("message", "")))
                    self._send_json(HTTPStatus.OK, {
                        "reply": resp.reply,
                        "intent": resp.intent,
                        "compute_tier": resp.compute_tier,
                        "executed": resp.executed,
                        "latency_ms": resp.latency_ms,
                        "safety_score": resp.safety_score,
                        "os_state": resp.os_state,
                        "trace": resp.trace,
                    })
                elif self.path == "/api/chat/stream":
                    msg = str(body.get("message", ""))
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    try:
                        for ev in engine.stream_chat(msg):
                            chunk = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    except Exception as exc:
                        try:
                            err_chunk = f"data: {json.dumps({'event': 'error', 'error': str(exc)})}\n\n".encode("utf-8")
                            self.wfile.write(err_chunk)
                            self.wfile.flush()
                        except Exception:
                            return
                elif self.path == "/api/fold":
                    fold = engine.fold_context_now()
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "fold_id": fold.fold_id,
                        "turns_folded": fold.turns_folded,
                        "coverage_ratio": fold.coverage_ratio,
                        "hallucination_free": fold.hallucination_free,
                        "summary": fold.summary_text,
                    })
                elif self.path == "/api/grep":
                    q = str(body.get("query", ""))
                    hits = engine.grep_log.grep(q, max_hits=10, context_lines=0)
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "query": q,
                        "count": len(hits),
                        "hits": [{"turn_id": h.turn_id, "role": h.role, "text": h.text} for h in hits],
                    })
                elif self.path == "/api/approvals/respond":
                    aid = str(body.get("approval_id", "")).strip()
                    approved = bool(body.get("approved", False))
                    resolved = engine.respond_to_approval(aid, approved)
                    self._send_json(HTTPStatus.OK, {"ok": resolved, "approval_id": aid, "approved": approved})
                elif self.path == "/api/llm/config":
                    cfg_res = engine.configure_llm(
                        llm_url=body.get("url"),
                        llm_model=body.get("model"),
                        api_key=body.get("api_key"),
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, "llm_backend": cfg_res})
                elif self.path == "/api/reset":
                    os_state = engine.reset_session()
                    self._send_json(HTTPStatus.OK, {"ok": True, "os_state": os_state})
                elif self.path == "/v1/chat/completions":
                    messages = body.get("messages", [])
                    if not isinstance(messages, list):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'messages' must be a list"})
                        return
                    user_msg = ""
                    for m in reversed(messages):
                        if isinstance(m, dict) and m.get("role") == "user":
                            user_msg = str(m.get("content", ""))
                            break
                    if bool(body.get("stream", False)):
                        self.send_response(HTTPStatus.OK)
                        self._send_cors_headers()
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        cid = f"chatcmpl-vexel-{int(time.time() * 1000)}"
                        created = int(time.time())
                        try:
                            for ev in engine.stream_chat(user_msg):
                                if ev.get("event") == "delta":
                                    pkt = {
                                        "id": cid, "object": "chat.completion.chunk", "created": created,
                                        "model": "vexel-v22-continuum",
                                        "choices": [{"index": 0, "delta": {"content": ev["delta"]}, "finish_reason": None}],
                                    }
                                    self.wfile.write(f"data: {json.dumps(pkt)}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                                elif ev.get("event") == "done":
                                    pkt = {
                                        "id": cid, "object": "chat.completion.chunk", "created": created,
                                        "model": "vexel-v22-continuum",
                                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                    }
                                    self.wfile.write(f"data: {json.dumps(pkt)}\n\n".encode("utf-8"))
                                    self.wfile.write(b"data: [DONE]\n\n")
                                    self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            return
                        return
                    resp = engine.chat(user_msg)
                    self._send_json(HTTPStatus.OK, {
                        "id": f"chatcmpl-vexel-{int(time.time() * 1000)}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": "vexel-v21-continuum",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": resp.reply},
                            "finish_reason": "stop",
                        }],
                        "vexel_telemetry": {
                            "intent": resp.intent,
                            "compute_tier": resp.compute_tier,
                            "executed": resp.executed,
                            "latency_ms": resp.latency_ms,
                            "os_state": resp.os_state,
                        },
                    })
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        return _Handler

    def start_background(self) -> Tuple[str, int]:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._build_handler())
        bound_host, bound_port = self._httpd.server_address[:2]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return str(bound_host), int(bound_port)

    def serve_forever(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._build_handler())
        try:
            self._httpd.serve_forever()
        finally:
            self._httpd.server_close()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
