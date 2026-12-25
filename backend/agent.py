"""Multi-turn tool-calling agent orchestrator for HoloDeck."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import shlex
import shutil
import time
import uuid
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlparse

import httpx

from .config import AppConfig, ConfigStore
from .memory import SessionMemory
from .tools import ToolRegistry

EmitCallback = Callable[[dict[str, Any]], Awaitable[None]]

_MAX_TOOL_RESULT_CHARS = 8000
_LLM_TIMEOUT_SECONDS = 45.0
_TEST_TIMEOUT_SECONDS = 8.0
_HERMES_CLI_TIMEOUT_SECONDS = 60.0


class ProviderError(RuntimeError):
    """Raised when the configured LLM provider is unreachable or returns an error."""

    def __init__(self, message: str, code: str = "llm_unreachable") -> None:
        super().__init__(message)
        self.code = code


def _is_local_endpoint(url: str) -> bool:
    """Return True for loopback/local/private-LAN endpoints that do not require an API key."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host in {"127.0.0.1", "localhost", "localhost.localdomain", "::1", "0.0.0.0"}:
        return True
    if host.endswith(".local"):
        return True
    try:
        addr = ipaddress.ip_address(host)
        return bool(addr.is_loopback or addr.is_private or addr.is_link_local)
    except ValueError:
        return False


def _validate_http_base_url(url: str) -> tuple[bool, str]:
    cleaned = (url or "").strip()
    if not cleaned:
        return False, "Base URL is empty. Configure a valid provider URL in Settings."
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False, f"Invalid base URL '{cleaned}'. Expected an http:// or https:// URL."
    return True, cleaned


def _openai_chat_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    return f"{trimmed}/chat/completions"


def _openai_models_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/chat/completions"):
        trimmed = trimmed[: -len("/chat/completions")]
    if trimmed.endswith("/models"):
        return trimmed
    return f"{trimmed}/models"


def _parse_json_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _extract_json_directive(text: str) -> Optional[dict[str, Any]]:
    """Extract a structured tool or final_answer JSON object from LLM text output."""
    if not text or not isinstance(text, str):
        return None
    stripped = text.strip()
    candidates: list[str] = [stripped]

    for match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.S | re.I):
        candidates.append(match.group(1).strip())

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if _is_directive_obj(obj):
                return obj
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(stripped[idx:])
            if _is_directive_obj(obj):
                return obj
        except json.JSONDecodeError:
            continue

    return None


def _is_directive_obj(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    if isinstance(obj.get("tool"), str) and obj["tool"].strip():
        return True
    if isinstance(obj.get("final_answer"), str):
        return True
    if isinstance(obj.get("tool_calls"), list) and obj["tool_calls"]:
        return True
    return False


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    """Normalize OpenAI, Agent Zero, or Hermes tool call structures into a canonical list."""
    if not isinstance(raw_calls, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        call_id = str(item.get("id") or f"call_{uuid.uuid4().hex[:10]}")
        if isinstance(item.get("function"), dict):
            fn = item["function"]
            name = str(fn.get("name") or "").strip()
            args = _parse_json_arguments(fn.get("arguments"))
        else:
            name = str(item.get("name") or item.get("tool") or "").strip()
            args = _parse_json_arguments(item.get("arguments", item.get("args")))
        if not name:
            continue
        normalized.append({"id": call_id, "name": name, "arguments": args})
    return normalized


def _to_openai_tool_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": c["id"],
            "type": "function",
            "function": {
                "name": c["name"],
                "arguments": json.dumps(c.get("arguments") or {}, ensure_ascii=False),
            },
        }
        for c in calls
    ]


def _serialize_tool_result_for_llm(result: dict[str, Any]) -> str:
    payload = {
        "ok": bool(result.get("ok")),
        "summary": str(result.get("summary") or ""),
        "data": result.get("data") or {},
    }
    text = json.dumps(payload, ensure_ascii=False)
    if len(text) > _MAX_TOOL_RESULT_CHARS:
        compact = {
            "ok": payload["ok"],
            "summary": payload["summary"],
            "data_truncated": text[: _MAX_TOOL_RESULT_CHARS - 120] + "…",
        }
        return json.dumps(compact, ensure_ascii=False)
    return text


async def _safe_emit(emit: Optional[EmitCallback], session_id: str, event: dict[str, Any]) -> None:
    if emit is None:
        return
    enriched = dict(event)
    enriched.setdefault("session_id", session_id)
    enriched.setdefault("ts", time.time())
    res = emit(enriched)
    if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
        await res


class AgentOrchestrator:
    """Real multi-turn tool-calling agent orchestrator with explicit Demo Mode."""

    def __init__(
        self,
        config_store: ConfigStore,
        memory: SessionMemory,
        tools: ToolRegistry,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.config_store = config_store
        self.memory = memory
        self.tools = tools
        self._transport = transport

    def _make_client(self, timeout: float) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {
            "timeout": timeout,
            "follow_redirects": True,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    async def run_turn(
        self,
        session_id: str,
        user_message: str,
        emit: Optional[EmitCallback] = None,
    ) -> dict[str, Any]:
        """Execute a full multi-turn agent loop for one user prompt."""
        sid = str(session_id or "default").strip() or "default"
        prompt = str(user_message or "").strip()
        if not prompt:
            err = "Message must be non-empty."
            await _safe_emit(emit, sid, {"type": "error", "code": "invalid_request", "message": err})
            await _safe_emit(emit, sid, {"type": "state", "state": "idle"})
            return {
                "ok": False,
                "session_id": sid,
                "reply": "",
                "error": err,
                "code": "invalid_request",
                "steps": 0,
                "tool_events": [],
                "panels": [],
                "demo_mode": False,
            }

        self.memory.ensure_session(sid)
        self.memory.append_message(sid, "user", prompt)

        config = self.config_store.load()
        if config.demo_mode:
            return await self._run_demo_turn(sid, prompt, config, emit)

        return await self._run_live_turn(sid, prompt, config, emit)

    handle_message = run_turn

    # ------------------------------------------------------------------
    # Live Multi-Turn Loop (Fail-Loudly when unreachable)
    # ------------------------------------------------------------------
    async def _run_live_turn(
        self,
        session_id: str,
        user_message: str,
        config: AppConfig,
        emit: Optional[EmitCallback],
    ) -> dict[str, Any]:
        tool_events: list[dict[str, Any]] = []
        panels: list[dict[str, Any]] = []
        force_json_fallback = False
        steps_taken = 0

        # Pre-flight validation so remote endpoints without API keys fail immediately & loudly
        preflight_err = self._validate_provider_config(config)
        if preflight_err is not None:
            await _safe_emit(
                emit,
                session_id,
                {"type": "error", "code": "llm_unreachable", "message": preflight_err},
            )
            await _safe_emit(emit, session_id, {"type": "state", "state": "idle"})
            return {
                "ok": False,
                "session_id": session_id,
                "reply": "",
                "error": preflight_err,
                "code": "llm_unreachable",
                "steps": 0,
                "tool_events": [],
                "panels": [],
                "demo_mode": False,
            }

        for step in range(1, config.max_steps + 1):
            steps_taken = step
            await _safe_emit(emit, session_id, {"type": "state", "state": "thinking"})

            try:
                response = await self._invoke_provider(
                    session_id=session_id,
                    user_message=user_message,
                    config=config,
                    force_json_fallback=force_json_fallback,
                )
            except ProviderError as exc:
                await _safe_emit(
                    emit,
                    session_id,
                    {"type": "error", "code": exc.code, "message": str(exc)},
                )
                await _safe_emit(emit, session_id, {"type": "state", "state": "idle"})
                return {
                    "ok": False,
                    "session_id": session_id,
                    "reply": "",
                    "error": str(exc),
                    "code": exc.code,
                    "steps": steps_taken,
                    "tool_events": tool_events,
                    "panels": panels,
                    "demo_mode": False,
                }
            except Exception as exc:
                msg = f"Unexpected provider error ({config.mode}): {exc}"
                await _safe_emit(
                    emit,
                    session_id,
                    {"type": "error", "code": "llm_unreachable", "message": msg},
                )
                await _safe_emit(emit, session_id, {"type": "state", "state": "idle"})
                return {
                    "ok": False,
                    "session_id": session_id,
                    "reply": "",
                    "error": msg,
                    "code": "llm_unreachable",
                    "steps": steps_taken,
                    "tool_events": tool_events,
                    "panels": panels,
                    "demo_mode": False,
                }

            if response.get("used_json_fallback"):
                force_json_fallback = True

            tool_calls = response.get("tool_calls") or []
            reply_text = str(response.get("content") or "").strip()

            if tool_calls:
                self.memory.append_message(
                    session_id,
                    "assistant",
                    reply_text,
                    tool_calls=_to_openai_tool_calls(tool_calls),
                )

                for call in tool_calls:
                    t_event, t_panel = await self._execute_single_tool(
                        session_id=session_id,
                        call=call,
                        config=config,
                        emit=emit,
                    )
                    tool_events.append(t_event)
                    if t_panel is not None:
                        panels.append(t_panel)

                # Continue loop so the LLM can inspect tool outputs and reply
                continue

            # Final reply ready
            final_reply = reply_text or "Completed."
            self.memory.append_message(session_id, "assistant", final_reply)
            await _safe_emit(emit, session_id, {"type": "state", "state": "talking"})
            await _safe_emit(
                emit,
                session_id,
                {"type": "assistant_reply", "text": final_reply, "reply": final_reply},
            )
            await _safe_emit(emit, session_id, {"type": "state", "state": "idle"})
            return {
                "ok": True,
                "session_id": session_id,
                "reply": final_reply,
                "error": None,
                "code": None,
                "steps": steps_taken,
                "tool_events": tool_events,
                "panels": panels,
                "demo_mode": False,
            }

        # Max steps reached after tool executions — synthesize clean wrap-up from last tool summary
        if tool_events:
            last_summary = tool_events[-1].get("summary") or "Executed requested tools."
            final_reply = f"Reached maximum step limit ({config.max_steps}). Latest result: {last_summary}"
        else:
            final_reply = f"Reached maximum step limit ({config.max_steps}) without a final response."

        self.memory.append_message(session_id, "assistant", final_reply)
        await _safe_emit(emit, session_id, {"type": "state", "state": "talking"})
        await _safe_emit(
            emit,
            session_id,
            {"type": "assistant_reply", "text": final_reply, "reply": final_reply},
        )
        await _safe_emit(emit, session_id, {"type": "state", "state": "idle"})
        return {
            "ok": True,
            "session_id": session_id,
            "reply": final_reply,
            "error": None,
            "code": None,
            "steps": steps_taken,
            "tool_events": tool_events,
            "panels": panels,
            "demo_mode": False,
        }

    async def _execute_single_tool(
        self,
        session_id: str,
        call: dict[str, Any],
        config: AppConfig,
        emit: Optional[EmitCallback],
    ) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
        call_id = str(call.get("id") or f"call_{uuid.uuid4().hex[:10]}")
        name = str(call.get("name") or "").strip()
        args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}

        await _safe_emit(emit, session_id, {"type": "state", "state": "tool_call", "tool": name})
        await _safe_emit(
            emit,
            session_id,
            {"type": "tool_start", "call_id": call_id, "name": name, "args": args},
        )
        await _safe_emit(emit, session_id, {"type": "state", "state": "walking_to_desk"})
        await _safe_emit(emit, session_id, {"type": "state", "state": "typing"})

        async def _forward_tool_event(ev: dict[str, Any]) -> None:
            await _safe_emit(emit, session_id, ev)

        result = await self.tools.execute(name, args, config, emit_cb=_forward_tool_event)
        panel = result.get("panel")

        if isinstance(panel, dict):
            if str(panel.get("action") or "").lower() == "open":
                await _safe_emit(emit, session_id, {"type": "state", "state": "dragging_panel"})
            await _safe_emit(emit, session_id, {"type": "panel", "panel": panel})

        summary = str(result.get("summary") or "")
        ok = bool(result.get("ok"))
        await _safe_emit(
            emit,
            session_id,
            {
                "type": "tool_result",
                "call_id": call_id,
                "name": name,
                "ok": ok,
                "summary": summary,
            },
        )

        self.memory.append_message(
            session_id,
            "tool",
            _serialize_tool_result_for_llm(result),
            tool_call_id=call_id,
            name=name,
        )

        event_record = {
            "call_id": call_id,
            "name": name,
            "arguments": args,
            "ok": ok,
            "summary": summary,
            "has_panel": isinstance(panel, dict),
        }
        return event_record, panel if isinstance(panel, dict) else None

    # ------------------------------------------------------------------
    # Explicit Demo Mode (ONLY runs when config.demo_mode is True)
    # ------------------------------------------------------------------
    async def _run_demo_turn(
        self,
        session_id: str,
        user_message: str,
        config: AppConfig,
        emit: Optional[EmitCallback],
    ) -> dict[str, Any]:
        await _safe_emit(emit, session_id, {"type": "state", "state": "thinking"})

        tool_name, tool_args = self._select_demo_tool(user_message)
        call = {
            "id": f"demo_{uuid.uuid4().hex[:8]}",
            "name": tool_name,
            "arguments": tool_args,
        }

        self.memory.append_message(
            session_id,
            "assistant",
            "",
            tool_calls=_to_openai_tool_calls([call]),
        )

        tool_event, panel = await self._execute_single_tool(
            session_id=session_id,
            call=call,
            config=config,
            emit=emit,
        )

        summary = tool_event.get("summary") or "Completed local demo tool."
        if tool_name == "dismiss_panels":
            reply = f"[Demo Mode] {summary}"
        elif tool_name == "run_system_status":
            reply = f"[Demo Mode] Live system telemetry ready: {summary}"
        elif tool_name == "run_whitelisted_cmd":
            reply = f"[Demo Mode] Ran allowlisted command '{tool_args.get('cmd_id')}': {summary}"
        elif tool_name == "open_youtube":
            reply = f"[Demo Mode] {summary}"
        elif tool_name == "open_web":
            reply = f"[Demo Mode] {summary}"
        else:
            reply = f"[Demo Mode] {summary}"

        self.memory.append_message(session_id, "assistant", reply)
        await _safe_emit(emit, session_id, {"type": "state", "state": "talking"})
        await _safe_emit(
            emit,
            session_id,
            {"type": "assistant_reply", "text": reply, "reply": reply, "demo_mode": True},
        )
        await _safe_emit(emit, session_id, {"type": "state", "state": "idle"})

        return {
            "ok": True,
            "session_id": session_id,
            "reply": reply,
            "error": None,
            "code": None,
            "steps": 1,
            "tool_events": [tool_event],
            "panels": [panel] if panel is not None else [],
            "demo_mode": True,
        }

    def _select_demo_tool(self, user_message: str) -> tuple[str, dict[str, Any]]:
        low = user_message.lower().strip()

        # 1. Dismiss panels
        if any(kw in low for kw in ("dismiss", "close panel", "clear panel", "hide panel", "close all")):
            return "dismiss_panels", {}

        # 2. Exact allowlist cmd_id mention
        allowlist_ids = [item["id"] for item in self.tools.list_allowlist()]
        for cmd_id in allowlist_ids:
            if cmd_id.lower() in low:
                return "run_whitelisted_cmd", {"cmd_id": cmd_id}

        # 3. Allowlist keyword shortcuts
        if "disk" in low and "disk_usage" in allowlist_ids:
            return "run_whitelisted_cmd", {"cmd_id": "disk_usage"}
        if any(kw in low for kw in ("network", "ip addr", "interfaces")) and "network_info" in allowlist_ids:
            return "run_whitelisted_cmd", {"cmd_id": "network_info"}
        if "uptime" in low and "sys_uptime" in allowlist_ids:
            return "run_whitelisted_cmd", {"cmd_id": "sys_uptime"}
        if "log" in low and "tail_holodeck_log" in allowlist_ids:
            return "run_whitelisted_cmd", {"cmd_id": "tail_holodeck_log"}
        if "agent zero" in low and "agent_zero_status" in allowlist_ids:
            return "run_whitelisted_cmd", {"cmd_id": "agent_zero_status"}

        # 4. YouTube search/player
        if any(kw in low for kw in ("youtube", "video", "watch ", "play ")):
            cleaned = re.sub(r"\b(open|search|find|play|watch|on|youtube|video|videos|for|me)\b", "", user_message, flags=re.I)
            query = re.sub(r"\s+", " ", cleaned).strip(" :,-") or "hologram sci fi hud"
            return "open_youtube", {"query": query}

        # 5. Direct URL or web view
        url_match = re.search(r"https?://[^\s<>\"']+", user_message)
        if url_match:
            return "open_web", {"url": url_match.group(0).rstrip(".,;!)"), "summarize": True}
        if any(kw in low for kw in ("open web", "website", "webpage", "browse")):
            return "open_web", {"url": "https://example.com", "summarize": True}

        # 6. Default: real local system telemetry so demo showcases full animation & terminal panel
        return "run_system_status", {}

    # ------------------------------------------------------------------
    # Provider Dispatch & Validation
    # ------------------------------------------------------------------
    def _validate_provider_config(self, config: AppConfig) -> Optional[str]:
        if config.mode == "openai_compatible":
            valid, msg_or_url = _validate_http_base_url(config.base_url)
            if not valid:
                return msg_or_url
            if not _is_local_endpoint(msg_or_url) and not config.api_key:
                return (
                    f"API key required for remote OpenAI-compatible endpoint '{msg_or_url}'. "
                    "Set HOLODECK_API_KEY in .env, enter your key in Settings, switch to a "
                    "local endpoint (e.g. http://127.0.0.1:11434/v1), or enable Demo Mode."
                )
            return None

        if config.mode == "agent_zero":
            valid, msg_or_url = _validate_http_base_url(config.base_url)
            if not valid:
                return f"Invalid Agent Zero URL: {msg_or_url}"
            return None

        if config.mode == "hermes":
            base = (config.base_url or "").strip()
            if base.startswith("cli:"):
                cmd_str = base[4:].strip()
                if not cmd_str:
                    return "Hermes CLI mode requires a command after 'cli:' (e.g. 'cli:hermes')."
                try:
                    argv = shlex.split(cmd_str)
                except ValueError as exc:
                    return f"Invalid Hermes CLI command syntax: {exc}"
                if not argv:
                    return "Hermes CLI command is empty."
                return None
            valid, msg_or_url = _validate_http_base_url(base)
            if not valid:
                return (
                    f"Invalid Hermes endpoint '{base}'. Use an http:// or https:// gateway URL, "
                    "or 'cli:<command>' for local Hermes CLI."
                )
            return None

        return f"Unsupported provider mode '{config.mode}'."

    async def _invoke_provider(
        self,
        session_id: str,
        user_message: str,
        config: AppConfig,
        force_json_fallback: bool = False,
    ) -> dict[str, Any]:
        if config.mode == "openai_compatible":
            return await self._call_openai_compatible(session_id, config, force_json_fallback)
        if config.mode == "agent_zero":
            return await self._call_agent_zero(session_id, user_message, config)
        if config.mode == "hermes":
            return await self._call_hermes(session_id, user_message, config)
        raise ProviderError(f"Unsupported LLM mode: {config.mode}")

    # ------------------------------------------------------------------
    # Provider 1: OpenAI-Compatible (Native Tool Calling + JSON Fallback)
    # ------------------------------------------------------------------
    def _build_openai_messages(
        self,
        session_id: str,
        config: AppConfig,
        json_fallback: bool = False,
    ) -> list[dict[str, Any]]:
        history = self.memory.get_messages(session_id, limit=40)
        system_content = config.system_prompt
        if json_fallback:
            system_content = (
                f"{config.system_prompt}\n\n"
                "TOOL CALLING PROTOCOL (STRICT JSON ONLY):\n"
                f"{self.tools.tool_descriptions_text()}\n"
                'When calling a tool, respond ONLY with JSON: {"tool": "<name>", "arguments": {...}}\n'
                'When giving your final response, respond ONLY with JSON: {"final_answer": "<concise answer>"}'
            )

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_content}]
        for msg in history:
            role = msg.get("role", "user")
            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls")

            if json_fallback:
                if role == "assistant" and tool_calls:
                    calls_preview = json.dumps(tool_calls, ensure_ascii=False)
                    messages.append({"role": "assistant", "content": content or f"Calling tool: {calls_preview}"})
                elif role == "tool":
                    tname = msg.get("name") or "tool"
                    messages.append(
                        {
                            "role": "user",
                            "content": f"[Tool Result: {tname}]\n{content}\nNow respond with JSON.",
                        }
                    )
                else:
                    messages.append({"role": role if role in ("user", "assistant", "system") else "user", "content": content})
            else:
                if role == "assistant" and tool_calls:
                    entry: dict[str, Any] = {
                        "role": "assistant",
                        "content": content if content else None,
                        "tool_calls": tool_calls,
                    }
                    messages.append(entry)
                elif role == "tool":
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": msg.get("tool_call_id") or "call_unknown",
                            "name": msg.get("name") or "tool",
                            "content": content,
                        }
                    )
                else:
                    messages.append({"role": role, "content": content})

        return messages

    async def _call_openai_compatible(
        self,
        session_id: str,
        config: AppConfig,
        force_json_fallback: bool = False,
    ) -> dict[str, Any]:
        url = _openai_chat_url(config.base_url)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"

        async with self._make_client(timeout=_LLM_TIMEOUT_SECONDS) as client:
            if not force_json_fallback:
                payload = {
                    "model": config.model_name,
                    "messages": self._build_openai_messages(session_id, config, json_fallback=False),
                    "tools": self.tools.openai_tool_schemas(),
                    "tool_choice": "auto",
                }
                resp = await self._post_json_safe(client, url, payload, headers, "openai_compatible")
                if resp.status_code in (400, 422):
                    # Provider likely does not support native OpenAI tools — retry with strict JSON schema fallback
                    return await self._call_openai_json_fallback(client, url, headers, session_id, config)
                if resp.status_code in (401, 403):
                    raise ProviderError(
                        f"Authentication failed at '{url}' (HTTP {resp.status_code}). Check your API key in Settings."
                    )
                if resp.status_code >= 400:
                    detail = resp.text[:300].strip()
                    raise ProviderError(
                        f"OpenAI-compatible provider at '{url}' returned HTTP {resp.status_code}: {detail or 'request error'}."
                    )
                return self._parse_openai_response(resp, used_json_fallback=False)

            return await self._call_openai_json_fallback(client, url, headers, session_id, config)

    async def _call_openai_json_fallback(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        session_id: str,
        config: AppConfig,
    ) -> dict[str, Any]:
        payload = {
            "model": config.model_name,
            "messages": self._build_openai_messages(session_id, config, json_fallback=True),
        }
        resp = await self._post_json_safe(client, url, payload, headers, "openai_compatible")
        if resp.status_code in (401, 403):
            raise ProviderError(
                f"Authentication failed at '{url}' (HTTP {resp.status_code}). Check your API key in Settings."
            )
        if resp.status_code >= 400:
            detail = resp.text[:300].strip()
            raise ProviderError(
                f"OpenAI-compatible provider at '{url}' returned HTTP {resp.status_code} during JSON fallback: {detail or 'request error'}."
            )
        return self._parse_openai_response(resp, used_json_fallback=True)

    def _parse_openai_response(self, resp: httpx.Response, used_json_fallback: bool) -> dict[str, Any]:
        try:
            data = resp.json()
        except Exception as exc:
            raise ProviderError(f"Invalid JSON response from OpenAI-compatible provider: {exc}") from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError("OpenAI-compatible provider returned no choices in response.")

        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        if isinstance(content, list):
            # Support multimodal content blocks
            content = "\n".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            ).strip()
        content_str = str(content)

        # Native tool_calls first
        native_calls = _normalize_tool_calls(message.get("tool_calls"))
        if native_calls:
            return {
                "content": content_str,
                "tool_calls": native_calls,
                "used_json_fallback": used_json_fallback,
            }

        # Check for JSON-schema fallback directive inside message text
        directive = _extract_json_directive(content_str)
        if directive is not None:
            if isinstance(directive.get("tool"), str) and directive["tool"].strip():
                call = {
                    "id": f"call_json_{uuid.uuid4().hex[:8]}",
                    "name": directive["tool"].strip(),
                    "arguments": _parse_json_arguments(directive.get("arguments", directive.get("args"))),
                }
                return {
                    "content": "",
                    "tool_calls": [call],
                    "used_json_fallback": True,
                }
            if isinstance(directive.get("tool_calls"), list):
                calls = _normalize_tool_calls(directive["tool_calls"])
                if calls:
                    return {
                        "content": "",
                        "tool_calls": calls,
                        "used_json_fallback": True,
                    }
            if isinstance(directive.get("final_answer"), str):
                return {
                    "content": directive["final_answer"].strip(),
                    "tool_calls": [],
                    "used_json_fallback": used_json_fallback,
                }

        return {
            "content": content_str,
            "tool_calls": [],
            "used_json_fallback": used_json_fallback,
        }

    # ------------------------------------------------------------------
    # Provider 2: Agent Zero REST/Webhook Proxy
    # ------------------------------------------------------------------
    async def _call_agent_zero(
        self,
        session_id: str,
        user_message: str,
        config: AppConfig,
    ) -> dict[str, Any]:
        url = config.base_url.strip()
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
            headers["X-API-Key"] = config.api_key

        history = self.memory.get_messages(session_id, limit=30)
        latest_msg = self._latest_prompt_for_proxy(history, user_message)
        payload = {
            "message": latest_msg,
            "session_id": session_id,
            "model": config.model_name,
            "system_prompt": config.system_prompt,
            "history": [
                {
                    "role": m["role"],
                    "content": m["content"],
                    **({"name": m["name"]} if m.get("name") else {}),
                }
                for m in history
            ],
            "tools": self.tools.openai_tool_schemas(),
        }

        async with self._make_client(timeout=_LLM_TIMEOUT_SECONDS) as client:
            resp = await self._post_json_safe(client, url, payload, headers, "agent_zero")
            if resp.status_code in (401, 403):
                raise ProviderError(
                    f"Agent Zero rejected authentication at '{url}' (HTTP {resp.status_code}). Check your API key."
                )
            if resp.status_code >= 400:
                detail = resp.text[:300].strip()
                raise ProviderError(
                    f"Agent Zero endpoint '{url}' returned HTTP {resp.status_code}: {detail or 'request error'}."
                )
            return self._parse_proxy_response(resp, provider_label="Agent Zero")

    # ------------------------------------------------------------------
    # Provider 3: Hermes (HTTP Gateway or Safe Local CLI Bridge)
    # ------------------------------------------------------------------
    async def _call_hermes(
        self,
        session_id: str,
        user_message: str,
        config: AppConfig,
    ) -> dict[str, Any]:
        base = config.base_url.strip()
        history = self.memory.get_messages(session_id, limit=30)
        latest_msg = self._latest_prompt_for_proxy(history, user_message)

        if base.startswith("cli:"):
            return await self._call_hermes_cli(base[4:].strip(), session_id, latest_msg, history, config)

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"

        payload = {
            "message": latest_msg,
            "session_id": session_id,
            "model": config.model_name,
            "system_prompt": config.system_prompt,
            "history": [
                {"role": m["role"], "content": m["content"]}
                for m in history
            ],
            "tools": self.tools.openai_tool_schemas(),
        }

        async with self._make_client(timeout=_LLM_TIMEOUT_SECONDS) as client:
            resp = await self._post_json_safe(client, base, payload, headers, "hermes")
            if resp.status_code in (401, 403):
                raise ProviderError(
                    f"Hermes gateway rejected authentication at '{base}' (HTTP {resp.status_code})."
                )
            if resp.status_code >= 400:
                detail = resp.text[:300].strip()
                raise ProviderError(
                    f"Hermes gateway '{base}' returned HTTP {resp.status_code}: {detail or 'request error'}."
                )
            return self._parse_proxy_response(resp, provider_label="Hermes")

    async def _call_hermes_cli(
        self,
        cmd_str: str,
        session_id: str,
        latest_msg: str,
        history: list[dict[str, Any]],
        config: AppConfig,
    ) -> dict[str, Any]:
        try:
            argv = shlex.split(cmd_str)
        except ValueError as exc:
            raise ProviderError(f"Invalid Hermes CLI command '{cmd_str}': {exc}") from exc
        if not argv:
            raise ProviderError("Hermes CLI command is empty.")

        resolved = shutil.which(argv[0])
        if not resolved:
            raise ProviderError(
                f"Hermes CLI executable '{argv[0]}' not found on PATH. Install it or configure an HTTP gateway URL."
            )

        stdin_payload = json.dumps(
            {
                "session_id": session_id,
                "model": config.model_name,
                "system_prompt": config.system_prompt,
                "message": latest_msg,
                "history": [{"role": m["role"], "content": m["content"]} for m in history],
                "tools": self.tools.openai_tool_schemas(),
            },
            ensure_ascii=False,
        ).encode("utf-8")

        try:
            proc = await asyncio.create_subprocess_exec(
                resolved,
                *argv[1:],
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(input=stdin_payload),
                timeout=_HERMES_CLI_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as exc:
            raise ProviderError(
                f"Hermes CLI '{argv[0]}' timed out after {int(_HERMES_CLI_TIMEOUT_SECONDS)}s."
            ) from exc
        except OSError as exc:
            raise ProviderError(f"Failed to execute Hermes CLI '{argv[0]}': {exc}") from exc

        stdout_text = stdout_b.decode("utf-8", errors="replace").strip()
        stderr_text = stderr_b.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            detail = stderr_text[:300] or stdout_text[:300] or f"exit code {proc.returncode}"
            raise ProviderError(f"Hermes CLI '{argv[0]}' failed (exit {proc.returncode}): {detail}")

        if not stdout_text:
            raise ProviderError(f"Hermes CLI '{argv[0]}' returned empty output.")

        return self._parse_text_or_json_proxy_output(stdout_text)

    def _latest_prompt_for_proxy(self, history: list[dict[str, Any]], user_message: str) -> str:
        if history and history[-1].get("role") == "tool":
            recent_tools: list[str] = []
            for msg in reversed(history):
                if msg.get("role") != "tool":
                    break
                recent_tools.append(f"[{msg.get('name') or 'tool'}] {msg.get('content') or ''}")
            recent_tools.reverse()
            return "Tool execution results:\n" + "\n".join(recent_tools)
        return user_message

    def _parse_proxy_response(self, resp: httpx.Response, provider_label: str) -> dict[str, Any]:
        content_type = (resp.headers.get("content-type") or "").lower()
        if "json" in content_type or resp.text.lstrip().startswith("{"):
            try:
                data = resp.json()
            except Exception as exc:
                raise ProviderError(f"Invalid JSON response from {provider_label}: {exc}") from exc
            return self._parse_proxy_dict(data)

        text = resp.text.strip()
        if not text:
            raise ProviderError(f"{provider_label} returned an empty response.")
        return self._parse_text_or_json_proxy_output(text)

    def _parse_text_or_json_proxy_output(self, text: str) -> dict[str, Any]:
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return self._parse_proxy_dict(data)
        except json.JSONDecodeError:
            pass

        directive = _extract_json_directive(text)
        if directive is not None:
            return self._parse_proxy_dict(directive)
        return {"content": text, "tool_calls": [], "used_json_fallback": False}

    def _parse_proxy_dict(self, data: dict[str, Any]) -> dict[str, Any]:
        # Handle OpenAI-like gateway envelope if returned
        if isinstance(data.get("choices"), list) and data["choices"]:
            msg = (data["choices"][0] or {}).get("message") or {}
            calls = _normalize_tool_calls(msg.get("tool_calls"))
            if calls:
                return {"content": str(msg.get("content") or ""), "tool_calls": calls, "used_json_fallback": False}
            return {"content": str(msg.get("content") or "").strip(), "tool_calls": [], "used_json_fallback": False}

        calls = _normalize_tool_calls(data.get("tool_calls"))
        if calls:
            return {"content": "", "tool_calls": calls, "used_json_fallback": False}

        if isinstance(data.get("tool"), str) and data["tool"].strip():
            call = {
                "id": f"call_proxy_{uuid.uuid4().hex[:8]}",
                "name": data["tool"].strip(),
                "arguments": _parse_json_arguments(data.get("arguments", data.get("args"))),
            }
            return {"content": "", "tool_calls": [call], "used_json_fallback": True}

        for key in ("final_answer", "reply", "response", "text", "content", "output", "message"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                directive = _extract_json_directive(val)
                if directive is not None and directive is not data:
                    if isinstance(directive.get("tool"), str):
                        call = {
                            "id": f"call_proxy_{uuid.uuid4().hex[:8]}",
                            "name": directive["tool"].strip(),
                            "arguments": _parse_json_arguments(directive.get("arguments", directive.get("args"))),
                        }
                        return {"content": "", "tool_calls": [call], "used_json_fallback": True}
                    if isinstance(directive.get("final_answer"), str):
                        return {"content": directive["final_answer"].strip(), "tool_calls": [], "used_json_fallback": False}
                return {"content": val.strip(), "tool_calls": [], "used_json_fallback": False}

        return {"content": json.dumps(data, ensure_ascii=False), "tool_calls": [], "used_json_fallback": False}

    async def _post_json_safe(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        mode: str,
    ) -> httpx.Response:
        try:
            return await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Timed out waiting for {mode} provider at '{url}'. Check that your LLM server is running or enable Demo Mode."
            ) from exc
        except httpx.ConnectError as exc:
            raise ProviderError(
                f"Cannot connect to {mode} provider at '{url}' ({exc}). Start your LLM server, update Base URL in Settings, or enable Demo Mode."
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                f"Network error contacting {mode} provider at '{url}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Active Connection Testing
    # ------------------------------------------------------------------
    async def test_connection(self) -> dict[str, Any]:
        """Actively probe reachability of the configured LLM provider."""
        config = self.config_store.load()
        preflight_err = self._validate_provider_config(config)
        if preflight_err is not None:
            return {
                "ok": False,
                "mode": config.mode,
                "detail": "",
                "error": preflight_err,
            }

        if config.mode == "openai_compatible":
            return await self._test_openai_compatible(config)
        if config.mode == "agent_zero":
            return await self._test_http_endpoint(config, "Agent Zero")
        if config.mode == "hermes":
            if config.base_url.startswith("cli:"):
                return self._test_hermes_cli(config)
            return await self._test_http_endpoint(config, "Hermes")

        return {
            "ok": False,
            "mode": config.mode,
            "detail": "",
            "error": f"Unsupported provider mode '{config.mode}'.",
        }

    async def _test_openai_compatible(self, config: AppConfig) -> dict[str, Any]:
        models_url = _openai_models_url(config.base_url)
        headers: dict[str, str] = {}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"

        try:
            async with self._make_client(timeout=_TEST_TIMEOUT_SECONDS) as client:
                resp = await client.get(models_url, headers=headers)
                if resp.status_code == 200:
                    count_note = ""
                    try:
                        body = resp.json()
                        models = body.get("data") if isinstance(body, dict) else None
                        if isinstance(models, list):
                            count_note = f" ({len(models)} models listed)"
                    except Exception:
                        pass
                    return {
                        "ok": True,
                        "mode": config.mode,
                        "detail": f"Connected to {config.base_url}{count_note}.",
                        "error": None,
                    }

                if resp.status_code in (401, 403):
                    return {
                        "ok": False,
                        "mode": config.mode,
                        "detail": "",
                        "error": f"Authentication failed at {models_url} (HTTP {resp.status_code}). Verify your API key.",
                    }

                if resp.status_code in (404, 405):
                    # Some OpenAI-compatible gateways do not implement GET /models; try minimal chat check
                    chat_url = _openai_chat_url(config.base_url)
                    probe_resp = await client.post(
                        chat_url,
                        headers={**headers, "Content-Type": "application/json"},
                        json={
                            "model": config.model_name,
                            "messages": [{"role": "user", "content": "ping"}],
                            "max_tokens": 1,
                        },
                    )
                    if probe_resp.status_code == 200:
                        return {
                            "ok": True,
                            "mode": config.mode,
                            "detail": f"Connected to {chat_url} (chat completions verified).",
                            "error": None,
                        }
                    if probe_resp.status_code in (401, 403):
                        return {
                            "ok": False,
                            "mode": config.mode,
                            "detail": "",
                            "error": f"Authentication failed at {chat_url} (HTTP {probe_resp.status_code}).",
                        }
                    return {
                        "ok": False,
                        "mode": config.mode,
                        "detail": "",
                        "error": f"Endpoint {chat_url} returned HTTP {probe_resp.status_code}.",
                    }

                return {
                    "ok": False,
                    "mode": config.mode,
                    "detail": "",
                    "error": f"Provider at {models_url} returned HTTP {resp.status_code}.",
                }
        except httpx.TimeoutException:
            return {
                "ok": False,
                "mode": config.mode,
                "detail": "",
                "error": f"Timed out reaching {models_url}. Ensure the LLM server is running.",
            }
        except httpx.RequestError as exc:
            return {
                "ok": False,
                "mode": config.mode,
                "detail": "",
                "error": f"Cannot reach {models_url}: {exc}",
            }

    async def _test_http_endpoint(self, config: AppConfig, label: str) -> dict[str, Any]:
        url = config.base_url.strip()
        headers: dict[str, str] = {}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
            headers["X-API-Key"] = config.api_key

        parsed = urlparse(url)
        health_url = f"{parsed.scheme}://{parsed.netloc}/health"

        try:
            async with self._make_client(timeout=_TEST_TIMEOUT_SECONDS) as client:
                for target in (health_url, url):
                    resp = await client.get(target, headers=headers)
                    if resp.status_code in (200, 204):
                        return {
                            "ok": True,
                            "mode": config.mode,
                            "detail": f"{label} reachable at {target} (HTTP {resp.status_code}).",
                            "error": None,
                        }
                    if resp.status_code == 405 and target == url:
                        # POST-only webhook endpoint responded cleanly
                        return {
                            "ok": True,
                            "mode": config.mode,
                            "detail": f"{label} POST endpoint reachable at {url}.",
                            "error": None,
                        }
                    if resp.status_code in (401, 403):
                        return {
                            "ok": False,
                            "mode": config.mode,
                            "detail": "",
                            "error": f"{label} authentication failed at {target} (HTTP {resp.status_code}).",
                        }
                return {
                    "ok": False,
                    "mode": config.mode,
                    "detail": "",
                    "error": f"{label} endpoint at {url} returned HTTP {resp.status_code}.",
                }
        except httpx.TimeoutException:
            return {
                "ok": False,
                "mode": config.mode,
                "detail": "",
                "error": f"Timed out connecting to {label} at {url}.",
            }
        except httpx.RequestError as exc:
            return {
                "ok": False,
                "mode": config.mode,
                "detail": "",
                "error": f"Cannot reach {label} at {url}: {exc}",
            }

    def _test_hermes_cli(self, config: AppConfig) -> dict[str, Any]:
        cmd_str = config.base_url[4:].strip()
        argv = shlex.split(cmd_str)
        resolved = shutil.which(argv[0])
        if not resolved:
            return {
                "ok": False,
                "mode": config.mode,
                "detail": "",
                "error": f"Hermes CLI executable '{argv[0]}' not found on PATH.",
            }
        return {
            "ok": True,
            "mode": config.mode,
            "detail": f"Hermes CLI ready ({resolved}).",
            "error": None,
        }
