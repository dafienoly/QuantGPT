"""MCP server that exposes DeepSeek API (V4) as a tool for Claude Code.

Usage:
    DEEPSEEK_API_KEY=sk-xxx python scripts/mcp_deepseekV2.py

Updated for DeepSeek API V4 (June 2026):
- Default models: deepseek-v4-pro (thinking) / deepseek-v4-flash (fast)
- Thinking mode enabled via "thinking" parameter, not by model name
- Automatic migration: old model names (deepseek-chat, deepseek-reasoner)
  are mapped to V4 equivalents
- Retry with exponential backoff for transient errors (429/500/503)

Reads DEEPSEEK_API_KEY from environment or .env file. Never hardcode.
"""

import json
import os
import sys
import time
from typing import Any

import httpx

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_env_path = os.path.join(_project_root, ".env")
if os.path.exists(_env_path):
    with open(_env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
# Base URL: no /v1 suffix — DeepSeek V4 uses /chat/completions directly
_raw_base = os.environ.get(
    "DEEPSEEK_API_BASE",
    os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
)
DEEPSEEK_BASE_URL = _raw_base.rstrip("/")

# ---------------------------------------------------------------------------
# Model aliases — map deprecated names to current V4 models
# ---------------------------------------------------------------------------
MODEL_ALIASES: dict[str, str] = {
    "deepseek-reasoner": "deepseek-v4-pro",
    "deepseek-chat": "deepseek-v4-flash",
}

# When the user requests a deprecated model that was historically a reasoner,
# we auto-enable thinking unless explicitly disabled.
_REASONER_ALIASES = {"deepseek-reasoner"}

# HTTP statuses worth retrying
_RETRYABLE_STATUSES = frozenset({429, 500, 503})
_MAX_RETRIES = 3
_RETRY_BACKOFF_BASE = 2.0  # seconds: 2, 4, 8


def _resolve_model(raw: str) -> str:
    """Resolve a (possibly deprecated) model name to a current V4 model."""
    return MODEL_ALIASES.get(raw, raw)


def _should_auto_think(raw_model: str) -> bool:
    """Return True if *raw_model* is a legacy reasoner alias implying thinking."""
    return raw_model in _REASONER_ALIASES


# ---------------------------------------------------------------------------
# DeepSeek API call
# ---------------------------------------------------------------------------
def _call_deepseek(
    prompt: str,
    model: str = "deepseek-v4-pro",
    system: str = "",
    temperature: float = 0.7,
    max_tokens: int = 8192,
    thinking: bool = True,
    reasoning_effort: str = "high",
    stream: bool = False,
) -> dict[str, Any]:
    """Call the DeepSeek V4 chat-completions endpoint.

    Parameters
    ----------
    thinking : bool
        Enable the DeepSeek thinking (chain-of-thought) mode.  When True the
        ``thinking`` and ``reasoning_effort`` fields are included in the
        request body.
    reasoning_effort : str
        One of ``"high"``, ``"medium"``, ``"low"``.  Only sent when
        ``thinking=True``.
    stream : bool
        Streaming is supported by the API but this MCP tool returns the full
        response at once; keep ``False`` unless you have a specific reason.
    """
    if not DEEPSEEK_API_KEY:
        return {"error": "DEEPSEEK_API_KEY not set in environment"}

    resolved_model = _resolve_model(model)

    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    body: dict[str, Any] = {
        "model": resolved_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }

    if thinking:
        body["thinking"] = {"type": "enabled"}
        body["reasoning_effort"] = reasoning_effort
    else:
        body["thinking"] = {"type": "disabled"}

    last_error: dict[str, Any] | None = None

    for attempt in range(_MAX_RETRIES + 1):
        try:
            resp = httpx.post(
                f"{DEEPSEEK_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=120,
            )

            if resp.status_code in _RETRYABLE_STATUSES and attempt < _MAX_RETRIES:
                wait = _RETRY_BACKOFF_BASE ** (attempt + 1)
                last_error = {
                    "error": (
                        f"HTTP {resp.status_code}: {resp.text[:300]} "
                        f"(retry {attempt + 1}/{_MAX_RETRIES}, waiting {wait:.0f}s)"
                    )
                }
                time.sleep(wait)
                continue

            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]

            result: dict[str, Any] = {
                "content": choice["message"]["content"],
                "model": data.get("model", resolved_model),
                "usage": data.get("usage", {}),
            }
            reasoning = choice["message"].get("reasoning_content")
            if reasoning:
                result["reasoning"] = reasoning
            return result

        except httpx.HTTPStatusError as exc:
            return {
                "error": f"HTTP {exc.response.status_code}: {exc.response.text[:500]}"
            }
        except Exception as exc:
            return {"error": str(exc)}

    # Exhausted retries
    return last_error or {"error": "Unknown error after retries"}


# ---------------------------------------------------------------------------
# MCP tool definition
# ---------------------------------------------------------------------------
TOOLS: list[dict[str, Any]] = [
    {
        "name": "ask_deepseek",
        "description": (
            "Send a prompt to DeepSeek V4 LLM. "
            "Use for: Chinese financial reasoning, factor expression generation, "
            "alternative perspectives, or tasks benefiting from DeepSeek's "
            "chain-of-thought reasoning. "
            "Default model is deepseek-v4-pro with thinking enabled — you get "
            "both the final answer and the reasoning trace. "
            "Set thinking=false for fast, non-reasoning responses."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The user prompt to send to DeepSeek",
                },
                "model": {
                    "type": "string",
                    "description": (
                        "Model name. Current models: "
                        "'deepseek-v4-pro' (default, best reasoning), "
                        "'deepseek-v4-flash' (fast/lightweight). "
                        "Deprecated aliases are auto-mapped: "
                        "'deepseek-reasoner' -> v4-pro, "
                        "'deepseek-chat' -> v4-flash."
                    ),
                    "default": "deepseek-v4-pro",
                },
                "system": {
                    "type": "string",
                    "description": "Optional system prompt",
                    "default": "",
                },
                "thinking": {
                    "type": "boolean",
                    "description": (
                        "Enable DeepSeek thinking (chain-of-thought) mode. "
                        "When true, the response includes a reasoning trace. "
                        "Default: true."
                    ),
                    "default": True,
                },
                "reasoning_effort": {
                    "type": "string",
                    "enum": ["high", "medium", "low"],
                    "description": (
                        "How much effort the model spends on reasoning. "
                        "Only applies when thinking=true. Default: 'high'."
                    ),
                    "default": "high",
                },
                "temperature": {
                    "type": "number",
                    "description": "Sampling temperature (0-2)",
                    "default": 0.7,
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Max output tokens",
                    "default": 8192,
                },
            },
            "required": ["prompt"],
        },
    }
]

# ---------------------------------------------------------------------------
# JSON-RPC 2.0 request handling
# ---------------------------------------------------------------------------
def _handle_request(req: dict) -> dict | None:
    method = req.get("method", "")
    rid = req.get("id")

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "deepseek-mcp-v2", "version": "2.0.0"},
            },
        }

    if method == "notifications/initialized":
        return None

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}

    if method == "tools/call":
        params = req.get("params", {})
        tool_name = params.get("name", "")
        args: dict = params.get("arguments", {})

        if tool_name == "ask_deepseek":
            raw_model: str = args.get("model", "deepseek-v4-pro")
            thinking: bool = args.get("thinking", True)
            # If the user specifies a legacy reasoner model, auto-enable thinking
            # unless they explicitly set thinking=false
            if _should_auto_think(raw_model) and "thinking" not in args:
                thinking = True

            result = _call_deepseek(
                prompt=args.get("prompt", ""),
                model=raw_model,
                system=args.get("system", ""),
                temperature=args.get("temperature", 0.7),
                max_tokens=args.get("max_tokens", 8192),
                thinking=thinking,
                reasoning_effort=args.get("reasoning_effort", "high"),
            )
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps(result, ensure_ascii=False)}
                    ],
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": rid,
            "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": rid, "result": {}}

    return {
        "jsonrpc": "2.0",
        "id": rid,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


# ---------------------------------------------------------------------------
# STDIO event loop
# ---------------------------------------------------------------------------
def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = _handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
