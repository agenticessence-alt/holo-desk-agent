"""Comprehensive automated unit, integration, REST, and WebSocket tests for HoloDeck."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.agent import AgentOrchestrator
from backend.config import AppConfig, ConfigStore
from backend.memory import SessionMemory
from backend.server import create_app
from backend.tools import ToolRegistry


def _make_clean_env() -> dict[str, str]:
    """Return environment copy stripped of HoloDeck/OpenAI/YouTube secret vars."""
    strip_keys = {
        "HOLODECK_MODE",
        "HOLODECK_BASE_URL",
        "HOLODECK_API_KEY",
        "OPENAI_API_KEY",
        "HOLODECK_MODEL_NAME",
        "HOLODECK_SYSTEM_PROMPT",
        "HOLODECK_MAX_STEPS",
        "HOLODECK_DEMO_MODE",
        "HOLODECK_TTS_AUDIO_URL",
        "YOUTUBE_API_KEY",
    }
    return {k: v for k, v in os.environ.items() if k not in strip_keys}


class TestConfigStore(unittest.TestCase):
    """ConfigStore persistence, 0600 permissions, env fallbacks, and strict key masking."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.config_path = self.root / "config.json"
        self.env_path = self.root / ".env"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_defaults_and_persistence_and_permissions(self) -> None:
        with patch.dict(os.environ, _make_clean_env(), clear=True):
            store = ConfigStore(self.config_path, env_path=self.env_path)
            cfg = store.load()
            self.assertEqual(cfg.mode, "openai_compatible")
            self.assertEqual(cfg.base_url, "http://127.0.0.1:11434/v1")
            self.assertFalse(cfg.demo_mode)
            self.assertEqual(cfg.max_steps, 5)
            self.assertEqual(cfg.api_key, "")
            self.assertEqual(cfg.youtube_api_key, "")

            updated = store.update(
                {
                    "mode": "agent_zero",
                    "base_url": "http://127.0.0.1:50001/api/message",
                    "model_name": "custom-model",
                    "max_steps": 99,  # should clamp to 15
                    "demo_mode": True,
                    "api_key": "holodeck-test-token-alpha-9876",
                    "youtube_api_key": "holodeck-yt-test-token-4321",
                }
            )
            self.assertEqual(updated.mode, "agent_zero")
            self.assertEqual(updated.max_steps, 15)
            self.assertTrue(updated.demo_mode)
            self.assertEqual(updated.api_key, "holodeck-test-token-alpha-9876")
            self.assertEqual(updated.youtube_api_key, "holodeck-yt-test-token-4321")

            # Check file permissions are 0600
            file_mode = stat.S_IMODE(self.config_path.stat().st_mode)
            self.assertEqual(file_mode, 0o600)

            # Re-instantiate from disk and confirm persistence
            store2 = ConfigStore(self.config_path, env_path=self.env_path)
            reloaded = store2.load()
            self.assertEqual(reloaded.mode, "agent_zero")
            self.assertEqual(reloaded.api_key, "holodeck-test-token-alpha-9876")
            self.assertEqual(reloaded.youtube_api_key, "holodeck-yt-test-token-4321")

    def test_public_dict_never_leaks_raw_secrets_and_preserves_or_clears(self) -> None:
        raw_api = "holodeck-test-secret-value-5544"
        raw_yt = "holodeck-yt-secret-value-8877"
        with patch.dict(os.environ, _make_clean_env(), clear=True):
            store = ConfigStore(self.config_path, env_path=self.env_path)
            store.update({"api_key": raw_api, "youtube_api_key": raw_yt})

            pub = store.public_dict()
            serialized = json.dumps(pub)
            self.assertNotIn("api_key", pub)
            self.assertNotIn("youtube_api_key", pub)
            self.assertNotIn(raw_api, serialized)
            self.assertNotIn(raw_yt, serialized)
            self.assertTrue(pub["api_key_set"])
            self.assertEqual(pub["api_key_masked"], "••••5544")
            self.assertTrue(pub["youtube_api_key_set"])
            self.assertEqual(pub["youtube_api_key_masked"], "••••8877")

            # Updating non-secret field with empty api_key MUST preserve stored secrets
            store.update({"model_name": "llama3.3", "api_key": "", "youtube_api_key": ""})
            cfg = store.load()
            self.assertEqual(cfg.model_name, "llama3.3")
            self.assertEqual(cfg.api_key, raw_api)
            self.assertEqual(cfg.youtube_api_key, raw_yt)

            # Explicit clear flags clear stored secrets
            store.update({"clear_api_key": True, "clear_youtube_api_key": True})
            pub_cleared = store.public_dict()
            self.assertFalse(pub_cleared["api_key_set"])
            self.assertEqual(pub_cleared["api_key_masked"], "")
            self.assertFalse(pub_cleared["youtube_api_key_set"])
            self.assertEqual(pub_cleared["youtube_api_key_masked"], "")

    def test_env_fallback_and_max_steps_lower_clamp(self) -> None:
        env = _make_clean_env()
        env["HOLODECK_API_KEY"] = "env-fallback-token-1122"
        env["YOUTUBE_API_KEY"] = "env-yt-token-3344"
        with patch.dict(os.environ, env, clear=True):
            store = ConfigStore(self.config_path, env_path=self.env_path)
            cfg = store.load()
            self.assertEqual(cfg.api_key, "env-fallback-token-1122")
            self.assertEqual(cfg.youtube_api_key, "env-yt-token-3344")
            updated = store.update({"max_steps": -5})
            self.assertEqual(updated.max_steps, 1)


class TestSessionMemory(unittest.TestCase):
    """SessionMemory SQLite multi-turn persistence, listing, and clearing."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "holodeck.db"
        self.memory = SessionMemory(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_multi_turn_append_retrieve_list_and_clear(self) -> None:
        self.memory.ensure_session("sess-a")
        self.memory.append_message("sess-a", "user", "Check system status")
        tc = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "run_system_status", "arguments": "{}"},
            }
        ]
        self.memory.append_message("sess-a", "assistant", "", tool_calls=tc)
        self.memory.append_message(
            "sess-a",
            "tool",
            '{"ok": true}',
            tool_call_id="call_1",
            name="run_system_status",
        )
        self.memory.append_message("sess-a", "assistant", "System is nominal.")

        self.memory.append_message("sess-b", "user", "Second session prompt")

        # Retrieve full chronological history
        msgs = self.memory.get_messages("sess-a", limit=20)
        self.assertEqual(len(msgs), 4)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(msgs[1]["tool_calls"], tc)
        self.assertEqual(msgs[2]["tool_call_id"], "call_1")
        self.assertEqual(msgs[2]["name"], "run_system_status")
        self.assertEqual(msgs[3]["content"], "System is nominal.")

        # Retrieve limited tail while keeping chronological order
        tail = self.memory.get_messages("sess-a", limit=2)
        self.assertEqual(len(tail), 2)
        self.assertEqual(tail[0]["role"], "tool")
        self.assertEqual(tail[1]["content"], "System is nominal.")

        # List sessions with counts & auto-titles
        sessions = self.memory.list_sessions(limit=10)
        by_id = {s["id"]: s for s in sessions}
        self.assertIn("sess-a", by_id)
        self.assertIn("sess-b", by_id)
        self.assertEqual(by_id["sess-a"]["message_count"], 4)
        self.assertEqual(by_id["sess-a"]["title"], "Check system status")
        self.assertEqual(by_id["sess-b"]["message_count"], 1)

        # Clear sess-a and verify sess-b remains intact
        self.memory.clear_session("sess-a")
        self.assertEqual(self.memory.get_messages("sess-a"), [])
        remaining_ids = [s["id"] for s in self.memory.list_sessions()]
        self.assertNotIn("sess-a", remaining_ids)
        self.assertIn("sess-b", remaining_ids)


class TestSafeTools(unittest.IsolatedAsyncioTestCase):
    """Safe tool execution, allowlist enforcement, URL validation, and schemas."""

    def setUp(self) -> None:
        self.allowlist_path = PROJECT_ROOT / "allowlist.json"
        self.tools = ToolRegistry(self.allowlist_path)
        self.config = AppConfig()

    def test_tool_schema_generation_and_allowlist_redaction(self) -> None:
        schemas = self.tools.openai_tool_schemas()
        names = [s["function"]["name"] for s in schemas]
        expected = [
            "open_youtube",
            "open_web",
            "fetch_page",
            "web_search",
            "run_system_status",
            "run_whitelisted_cmd",
            "dismiss_panels",
        ]
        self.assertEqual(names, expected)

        # run_whitelisted_cmd enum includes real allowlist IDs
        cmd_schema = next(s for s in schemas if s["function"]["name"] == "run_whitelisted_cmd")
        enum_ids = cmd_schema["function"]["parameters"]["properties"]["cmd_id"]["enum"]
        self.assertIn("sys_uptime", enum_ids)
        self.assertIn("disk_usage", enum_ids)

        # Compact fallback description text includes all 7 tool names
        desc_text = self.tools.tool_descriptions_text()
        for tool_name in expected:
            self.assertIn(tool_name, desc_text)

        # list_allowlist exposes only id/label/description — NEVER raw argv
        items = self.tools.list_allowlist()
        self.assertGreaterEqual(len(items), 5)
        for item in items:
            self.assertEqual(set(item.keys()), {"id", "label", "description"})
            self.assertNotIn("argv", item)

    async def test_run_system_status_streams_lines_and_returns_panel(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def _emit(ev: dict[str, Any]) -> None:
            emitted.append(ev)

        res = await self.tools.execute("run_system_status", {}, self.config, emit_cb=_emit)
        self.assertTrue(res["ok"])
        self.assertIn("uptime_seconds", res["data"])
        self.assertIn("cpu_percent", res["data"])
        self.assertIn("ram_used_mb", res["data"])
        self.assertIn("ram_total_mb", res["data"])
        self.assertIn("disk_percent", res["data"])
        self.assertIsInstance(res["panel"], dict)
        self.assertEqual(res["panel"]["action"], "open")
        self.assertEqual(res["panel"]["panel_type"], "terminal")
        self.assertTrue(any(e["type"] == "terminal_line" for e in emitted))

    async def test_run_whitelisted_cmd_valid_streams_and_invalid_rejected(self) -> None:
        emitted: list[dict[str, Any]] = []

        async def _emit(ev: dict[str, Any]) -> None:
            emitted.append(ev)

        # Valid allowlist command executes safely and streams stdout
        res = await self.tools.execute(
            "run_whitelisted_cmd",
            {"cmd_id": "sys_uptime"},
            self.config,
            emit_cb=_emit,
        )
        self.assertTrue(res["ok"], f"sys_uptime failed: {res}")
        self.assertEqual(res["data"]["exit_code"], 0)
        self.assertGreaterEqual(len(res["data"]["lines"]), 1)
        self.assertEqual(res["panel"]["action"], "open")
        self.assertEqual(res["panel"]["panel_type"], "terminal")
        stdout_events = [e for e in emitted if e.get("type") == "terminal_line" and e.get("stream") == "stdout"]
        self.assertGreaterEqual(len(stdout_events), 1)
        self.assertIn("load average", stdout_events[0]["line"])

        # Unknown / injected command IDs are strictly rejected without execution
        for bad_id in (
            "nonexistent_cmd",
            "sys_uptime; echo pwned",
            "sys_uptime && id",
            "$(whoami)",
            "",
            None,
        ):
            bad_res = await self.tools.execute(
                "run_whitelisted_cmd",
                {"cmd_id": bad_id},
                self.config,
            )
            self.assertFalse(bad_res["ok"], f"Expected rejection for {bad_id!r}")
            self.assertIsNone(bad_res["panel"])
            self.assertIn("Rejected", bad_res["summary"])

    async def test_dismiss_panels(self) -> None:
        res = await self.tools.execute("dismiss_panels", {}, self.config)
        self.assertTrue(res["ok"])
        self.assertEqual(
            res["panel"],
            {"action": "dismiss", "panel_type": "all", "title": "", "payload": {}},
        )

    async def test_open_web_and_fetch_page_url_validation(self) -> None:
        for bad_url in (
            "",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "ftp://example.com/file",
            "not-a-url",
            "http://",
        ):
            res = await self.tools.execute("open_web", {"url": bad_url}, self.config)
            self.assertFalse(res["ok"], f"open_web should reject {bad_url!r}")
            self.assertIsNone(res["panel"])

            fetch_res = await self.tools.execute("fetch_page", {"url": bad_url}, self.config)
            self.assertFalse(fetch_res["ok"], f"fetch_page should reject {bad_url!r}")

        # Valid http URL pointing to loopback: open_web returns safe card without SSRF fetch; fetch_page blocks SSRF
        local_open = await self.tools.execute(
            "open_web",
            {"url": "http://127.0.0.1:8080/health", "summarize": True},
            self.config,
        )
        self.assertTrue(local_open["ok"])
        self.assertEqual(local_open["panel"]["action"], "open")
        self.assertEqual(local_open["panel"]["panel_type"], "web")
        self.assertEqual(local_open["panel"]["payload"]["url"], "http://127.0.0.1:8080/health")

        local_fetch = await self.tools.execute(
            "fetch_page",
            {"url": "http://127.0.0.1:8080/health"},
            self.config,
        )
        self.assertFalse(local_fetch["ok"])
        self.assertIn("blocked", local_fetch["summary"].lower())


class TestAgentOrchestrator(unittest.IsolatedAsyncioTestCase):
    """Agent loop: fail-loud behavior, Demo Mode lifecycle, native & JSON-fallback tool calling."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self._env_patch = patch.dict(os.environ, _make_clean_env(), clear=True)
        self._env_patch.start()
        self.store = ConfigStore(self.root / "config.json", env_path=self.root / ".env")
        self.memory = SessionMemory(self.root / "holodeck.db")
        self.tools = ToolRegistry(PROJECT_ROOT / "allowlist.json")

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmpdir.cleanup()

    async def test_fail_loud_when_llm_unreachable_and_demo_mode_false(self) -> None:
        self.store.update({"demo_mode": False, "base_url": "http://127.0.0.1:11434/v1"})

        def _unreachable_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused", request=request)

        agent = AgentOrchestrator(
            self.store,
            self.memory,
            self.tools,
            transport=httpx.MockTransport(_unreachable_handler),
        )
        events: list[dict[str, Any]] = []

        async def _emit(ev: dict[str, Any]) -> None:
            events.append(ev)

        res = await agent.run_turn("fail-sess", "Check system status", emit=_emit)
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], "llm_unreachable")
        self.assertEqual(res["reply"], "")
        self.assertFalse(res["demo_mode"])
        self.assertTrue(res["error"])

        error_events = [e for e in events if e.get("type") == "error"]
        self.assertEqual(len(error_events), 1)
        self.assertEqual(error_events[0]["code"], "llm_unreachable")
        # Must NOT emit any fabricated assistant_reply
        self.assertFalse(any(e.get("type") == "assistant_reply" for e in events))
        # Must return to idle
        state_events = [e["state"] for e in events if e.get("type") == "state"]
        self.assertEqual(state_events[-1], "idle")

    async def test_fail_loud_remote_endpoint_without_api_key(self) -> None:
        self.store.update(
            {
                "demo_mode": False,
                "mode": "openai_compatible",
                "base_url": "https://api.openai.com/v1",
                "clear_api_key": True,
            }
        )
        agent = AgentOrchestrator(self.store, self.memory, self.tools)
        events: list[dict[str, Any]] = []

        async def _emit(ev: dict[str, Any]) -> None:
            events.append(ev)

        res = await agent.run_turn("remote-nokey", "Hello", emit=_emit)
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], "llm_unreachable")
        self.assertIn("API key required", res["error"])
        self.assertTrue(any(e.get("type") == "error" and e.get("code") == "llm_unreachable" for e in events))

    async def test_explicit_demo_mode_full_lifecycle_and_real_tools(self) -> None:
        self.store.update({"demo_mode": True})
        agent = AgentOrchestrator(self.store, self.memory, self.tools)
        events: list[dict[str, Any]] = []

        async def _emit(ev: dict[str, Any]) -> None:
            events.append(ev)

        res = await agent.run_turn("demo-sess", "Check system status", emit=_emit)
        self.assertTrue(res["ok"])
        self.assertTrue(res["demo_mode"])
        self.assertIn("[Demo Mode]", res["reply"])
        self.assertEqual(len(res["tool_events"]), 1)
        self.assertEqual(res["tool_events"][0]["name"], "run_system_status")
        self.assertEqual(len(res["panels"]), 1)

        states = [e["state"] for e in events if e.get("type") == "state"]
        for expected_state in (
            "thinking",
            "tool_call",
            "walking_to_desk",
            "typing",
            "dragging_panel",
            "talking",
            "idle",
        ):
            self.assertIn(expected_state, states)

        # Verify ordering of lifecycle states
        idx_order = [states.index(s) for s in ("thinking", "tool_call", "walking_to_desk", "typing", "dragging_panel", "talking", "idle")]
        self.assertEqual(idx_order, sorted(idx_order))
        self.assertTrue(any(e.get("type") == "terminal_line" for e in events))
        self.assertTrue(any(e.get("type") == "panel" for e in events))
        self.assertTrue(any(e.get("type") == "assistant_reply" for e in events))

        # Verify SQLite persistence of demo turn
        msgs = self.memory.get_messages("demo-sess")
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool", "assistant"])

        # Also test dismiss_panels in Demo Mode
        dismiss_res = await agent.run_turn("demo-sess", "Dismiss all panels")
        self.assertTrue(dismiss_res["ok"])
        self.assertEqual(dismiss_res["tool_events"][0]["name"], "dismiss_panels")
        self.assertEqual(dismiss_res["panels"][0]["action"], "dismiss")

    async def test_openai_compatible_native_tool_calling_loop(self) -> None:
        self.store.update(
            {
                "demo_mode": False,
                "mode": "openai_compatible",
                "base_url": "http://127.0.0.1:11434/v1",
                "model_name": "llama3.2",
            }
        )
        seen_requests: list[dict[str, Any]] = []

        def _native_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_requests.append(body)
            if len(seen_requests) == 1:
                self.assertIn("tools", body)
                self.assertEqual(body.get("tool_choice"), "auto")
                return httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl-1",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_sys_01",
                                            "type": "function",
                                            "function": {
                                                "name": "run_whitelisted_cmd",
                                                "arguments": json.dumps({"cmd_id": "sys_uptime"}),
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                    },
                )
            # Second step must include the tool result message
            tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
            self.assertEqual(len(tool_msgs), 1)
            self.assertEqual(tool_msgs[0]["tool_call_id"], "call_sys_01")
            self.assertEqual(tool_msgs[0]["name"], "run_whitelisted_cmd")
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-2",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Host uptime retrieved and displayed on your terminal panel.",
                            }
                        }
                    ],
                },
            )

        agent = AgentOrchestrator(
            self.store,
            self.memory,
            self.tools,
            transport=httpx.MockTransport(_native_handler),
        )
        events: list[dict[str, Any]] = []

        async def _emit(ev: dict[str, Any]) -> None:
            events.append(ev)

        res = await agent.run_turn("native-sess", "Show host uptime", emit=_emit)
        self.assertTrue(res["ok"])
        self.assertFalse(res["demo_mode"])
        self.assertEqual(res["steps"], 2)
        self.assertEqual(len(seen_requests), 2)
        self.assertEqual(res["reply"], "Host uptime retrieved and displayed on your terminal panel.")
        self.assertEqual(res["tool_events"][0]["name"], "run_whitelisted_cmd")
        self.assertTrue(res["tool_events"][0]["ok"])
        self.assertEqual(res["panels"][0]["panel_type"], "terminal")

        states = [e["state"] for e in events if e.get("type") == "state"]
        for st in ("thinking", "tool_call", "walking_to_desk", "typing", "dragging_panel", "talking", "idle"):
            self.assertIn(st, states)

    async def test_openai_compatible_json_schema_fallback_loop(self) -> None:
        self.store.update(
            {
                "demo_mode": False,
                "mode": "openai_compatible",
                "base_url": "http://127.0.0.1:11434/v1",
                "model_name": "mistral-no-tools",
            }
        )
        call_count = 0

        def _fallback_handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            body = json.loads(request.content.decode("utf-8"))

            # First attempt includes native `tools`; provider rejects with HTTP 400
            if "tools" in body:
                return httpx.Response(400, json={"error": {"message": "tools parameter is not supported"}})

            # Retry #1 (JSON fallback) returns a structured JSON tool call
            if call_count == 2:
                self.assertIn("TOOL CALLING PROTOCOL", body["messages"][0]["content"])
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": '{"tool": "run_whitelisted_cmd", "arguments": {"cmd_id": "disk_usage"}}',
                                }
                            }
                        ]
                    },
                )

            # Step 2 (stays in JSON fallback mode) receives tool result and emits final_answer JSON
            self.assertTrue(any("[Tool Result: run_whitelisted_cmd]" in str(m.get("content")) for m in body["messages"]))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '{"final_answer": "Disk usage check complete via JSON fallback."}',
                            }
                        }
                    ]
                },
            )

        agent = AgentOrchestrator(
            self.store,
            self.memory,
            self.tools,
            transport=httpx.MockTransport(_fallback_handler),
        )
        res = await agent.run_turn("fallback-sess", "Check disk usage")
        self.assertTrue(res["ok"])
        self.assertEqual(call_count, 3)  # 400 native -> 200 fallback tool -> 200 fallback final_answer
        self.assertEqual(res["reply"], "Disk usage check complete via JSON fallback.")
        self.assertEqual(res["tool_events"][0]["name"], "run_whitelisted_cmd")
        self.assertTrue(res["tool_events"][0]["ok"])

    async def test_test_connection_openai_compatible(self) -> None:
        self.store.update({"mode": "openai_compatible", "base_url": "http://127.0.0.1:11434/v1"})

        def _ok_models(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "llama3.2"}]})
            return httpx.Response(404)

        agent_ok = AgentOrchestrator(
            self.store,
            self.memory,
            self.tools,
            transport=httpx.MockTransport(_ok_models),
        )
        res_ok = await agent_ok.test_connection()
        self.assertTrue(res_ok["ok"])
        self.assertIn("1 models listed", res_ok["detail"])

        def _fail_models(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        agent_fail = AgentOrchestrator(
            self.store,
            self.memory,
            self.tools,
            transport=httpx.MockTransport(_fail_models),
        )
        res_fail = await agent_fail.test_connection()
        self.assertFalse(res_fail["ok"])
        self.assertTrue(res_fail["error"])

    async def test_agent_zero_and_hermes_provider_modes(self) -> None:
        # 1) Agent Zero webhook/REST proxy with tool call -> final reply
        self.store.update(
            {
                "demo_mode": False,
                "mode": "agent_zero",
                "base_url": "http://127.0.0.1:50001/api/message",
                "model_name": "agent-zero",
            }
        )
        az_calls = 0

        def _az_handler(request: httpx.Request) -> httpx.Response:
            nonlocal az_calls
            az_calls += 1
            if az_calls == 1:
                return httpx.Response(
                    200,
                    json={"tool_calls": [{"name": "dismiss_panels", "arguments": {}}]},
                )
            return httpx.Response(200, json={"reply": "Agent Zero cleared all panels."})

        az_agent = AgentOrchestrator(
            self.store,
            self.memory,
            self.tools,
            transport=httpx.MockTransport(_az_handler),
        )
        az_res = await az_agent.run_turn("az-sess", "Dismiss panels")
        self.assertTrue(az_res["ok"])
        self.assertEqual(az_calls, 2)
        self.assertEqual(az_res["reply"], "Agent Zero cleared all panels.")
        self.assertEqual(az_res["panels"][0]["action"], "dismiss")

        # 2) Hermes local HTTP gateway mode
        self.store.update(
            {
                "demo_mode": False,
                "mode": "hermes",
                "base_url": "http://127.0.0.1:7777/chat",
                "model_name": "hermes",
            }
        )

        def _hermes_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"response": "Hermes gateway online."})

        h_agent = AgentOrchestrator(
            self.store,
            self.memory,
            self.tools,
            transport=httpx.MockTransport(_hermes_handler),
        )
        h_res = await h_agent.run_turn("hermes-http", "Ping")
        self.assertTrue(h_res["ok"])
        self.assertEqual(h_res["reply"], "Hermes gateway online.")

        # 3) Hermes CLI bridge mode (safe shlex.split subprocess exec without shell=True)
        self.store.update(
            {
                "demo_mode": False,
                "mode": "hermes",
                "base_url": f"cli:{sys.executable} -c \"import json,sys; d=json.load(sys.stdin); print(json.dumps({{'reply': 'CLI:' + d['message']}}))\"",
            }
        )
        cli_agent = AgentOrchestrator(self.store, self.memory, self.tools)
        cli_test = await cli_agent.test_connection()
        self.assertTrue(cli_test["ok"])
        cli_res = await cli_agent.run_turn("hermes-cli", "hello-bridge")
        self.assertTrue(cli_res["ok"])
        self.assertEqual(cli_res["reply"], "CLI:hello-bridge")


class TestFastAPIRESTAndWebSocket(unittest.TestCase):
    """End-to-end FastAPI REST endpoints and live WebSocket /ws chat streaming."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self._env_patch = patch.dict(os.environ, _make_clean_env(), clear=True)
        self._env_patch.start()

        self.store = ConfigStore(self.root / "config.json", env_path=self.root / ".env")
        self.memory = SessionMemory(self.root / "holodeck.db")
        self.tools = ToolRegistry(PROJECT_ROOT / "allowlist.json")

        def _default_refused(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("LLM offline in test", request=request)

        self.orchestrator = AgentOrchestrator(
            self.store,
            self.memory,
            self.tools,
            transport=httpx.MockTransport(_default_refused),
        )
        self.app = create_app(
            config_store=self.store,
            memory=self.memory,
            tools=self.tools,
            orchestrator=self.orchestrator,
            static_dir=PROJECT_ROOT / "static",
            data_dir=self.root / "data",
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.client.close()
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def test_root_static_and_health(self) -> None:
        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertIn("HOLODECK", r_root.text)

        r_js = self.client.get("/static/js/app.js")
        self.assertEqual(r_js.status_code, 200)
        self.assertIn("HoloDeckApp", r_js.text)

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        body = r_health.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["status"], "healthy")
        self.assertFalse(body["demo_mode"])

    def test_config_endpoints_strictly_mask_api_keys(self) -> None:
        secret_llm = "holodeck-api-secret-value-7788"
        secret_yt = "holodeck-youtube-secret-value-2233"

        r_post = self.client.post(
            "/api/config",
            json={
                "mode": "openai_compatible",
                "base_url": "http://127.0.0.1:11434/v1",
                "api_key": secret_llm,
                "youtube_api_key": secret_yt,
                "model_name": "llama3.2",
                "demo_mode": False,
            },
        )
        self.assertEqual(r_post.status_code, 200)
        self.assertNotIn(secret_llm, r_post.text)
        self.assertNotIn(secret_yt, r_post.text)

        r_get = self.client.get("/api/config")
        self.assertEqual(r_get.status_code, 200)
        cfg = r_get.json()
        self.assertNotIn("api_key", cfg)
        self.assertNotIn("youtube_api_key", cfg)
        self.assertNotIn(secret_llm, r_get.text)
        self.assertNotIn(secret_yt, r_get.text)
        self.assertTrue(cfg["api_key_set"])
        self.assertEqual(cfg["api_key_masked"], "••••7788")
        self.assertTrue(cfg["youtube_api_key_set"])
        self.assertEqual(cfg["youtube_api_key_masked"], "••••2233")

        # Invalid mode returns 422
        r_bad = self.client.post("/api/config", json={"mode": "invalid_provider"})
        self.assertEqual(r_bad.status_code, 422)

        # POST /api/config/test reports unreachable when transport refuses connection
        r_test = self.client.post("/api/config/test")
        self.assertEqual(r_test.status_code, 200)
        self.assertFalse(r_test.json()["ok"])
        self.assertTrue(r_test.json()["error"])

    def test_allowlist_and_sessions_and_chat_rest_endpoints(self) -> None:
        r_allow = self.client.get("/api/allowlist")
        self.assertEqual(r_allow.status_code, 200)
        cmds = r_allow.json()["commands"]
        self.assertGreaterEqual(len(cmds), 5)
        self.assertTrue(all("argv" not in c for c in cmds))
        self.assertIn("sys_uptime", [c["id"] for c in cmds])

        # With demo_mode=False and unreachable LLM, /api/chat fails loudly
        r_fail = self.client.post(
            "/api/chat",
            json={"session_id": "rest-fail", "message": "Check status"},
        )
        self.assertEqual(r_fail.status_code, 200)
        fail_body = r_fail.json()
        self.assertFalse(fail_body["ok"])
        self.assertEqual(fail_body["code"], "llm_unreachable")

        # Enable demo_mode=True and run /api/chat
        self.client.post("/api/config", json={"demo_mode": True})
        r_demo = self.client.post(
            "/api/chat",
            json={"session_id": "rest-demo", "message": "Run sys_uptime"},
        )
        self.assertEqual(r_demo.status_code, 200)
        demo_body = r_demo.json()
        self.assertTrue(demo_body["ok"])
        self.assertTrue(demo_body["demo_mode"])
        self.assertEqual(demo_body["tool_events"][0]["name"], "run_whitelisted_cmd")

        # Sessions list + messages + delete
        r_sessions = self.client.get("/api/sessions")
        self.assertEqual(r_sessions.status_code, 200)
        sess_ids = [s["id"] for s in r_sessions.json()["sessions"]]
        self.assertIn("rest-demo", sess_ids)

        r_msgs = self.client.get("/api/sessions/rest-demo/messages")
        self.assertEqual(r_msgs.status_code, 200)
        self.assertGreaterEqual(len(r_msgs.json()["messages"]), 3)

        r_del = self.client.delete("/api/sessions/rest-demo")
        self.assertEqual(r_del.status_code, 200)
        self.assertTrue(r_del.json()["cleared"])

        r_msgs_after = self.client.get("/api/sessions/rest-demo/messages")
        self.assertEqual(r_msgs_after.json()["messages"], [])

        # Dismiss panels endpoint
        r_dismiss = self.client.post("/api/panels/dismiss", json={"session_id": "rest-demo"})
        self.assertEqual(r_dismiss.status_code, 200)
        self.assertTrue(r_dismiss.json()["dismissed"])

    def test_websocket_live_chat_streaming_demo_and_fail_loud(self) -> None:
        # 1) Demo mode live event stream over /ws
        self.client.post("/api/config", json={"demo_mode": True})
        received_demo: list[dict[str, Any]] = []

        with self.client.websocket_connect("/ws?session_id=ws-demo") as ws:
            hello = ws.receive_json()
            self.assertEqual(hello["type"], "connected")
            self.assertEqual(hello["session_id"], "ws-demo")

            ws.send_json({"type": "ping"})
            pong = ws.receive_json()
            self.assertEqual(pong["type"], "pong")

            ws.send_json({"type": "chat", "session_id": "ws-demo", "message": "Check system status"})
            for _ in range(80):
                ev = ws.receive_json()
                received_demo.append(ev)
                if ev.get("type") == "state" and ev.get("state") == "idle":
                    break

        types_seen = [e.get("type") for e in received_demo]
        states_seen = [e.get("state") for e in received_demo if e.get("type") == "state"]
        self.assertIn("tool_start", types_seen)
        self.assertIn("terminal_line", types_seen)
        self.assertIn("panel", types_seen)
        self.assertIn("tool_result", types_seen)
        self.assertIn("assistant_reply", types_seen)
        for st in ("thinking", "tool_call", "walking_to_desk", "typing", "dragging_panel", "talking", "idle"):
            self.assertIn(st, states_seen)

        # 2) demo_mode=False with unreachable LLM streams error(llm_unreachable) + idle over /ws
        self.client.post("/api/config", json={"demo_mode": False})
        received_fail: list[dict[str, Any]] = []

        with self.client.websocket_connect("/ws?session_id=ws-fail") as ws:
            hello = ws.receive_json()
            self.assertEqual(hello["type"], "connected")

            ws.send_json({"type": "chat", "session_id": "ws-fail", "message": "Hello"})
            for _ in range(20):
                ev = ws.receive_json()
                received_fail.append(ev)
                if ev.get("type") == "state" and ev.get("state") == "idle":
                    break

        self.assertTrue(
            any(e.get("type") == "error" and e.get("code") == "llm_unreachable" for e in received_fail),
            f"Expected llm_unreachable error event, got: {received_fail}",
        )
        self.assertFalse(any(e.get("type") == "assistant_reply" for e in received_fail))


if __name__ == "__main__":
    unittest.main()
