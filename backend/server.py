"""FastAPI server, WebSocket/SSE event hub, and REST API for HoloDeck."""

from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import AgentOrchestrator
from .config import ConfigStore
from .memory import SessionMemory
from .tools import ToolRegistry

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_STATIC_DIR = BASE_DIR / "static"
DEFAULT_DATA_DIR = BASE_DIR / "data"
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"
DEFAULT_ENV_PATH = BASE_DIR / ".env"
DEFAULT_ALLOWLIST_PATH = BASE_DIR / "allowlist.json"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "holodeck.db"

_VALID_MODES = {"openai_compatible", "agent_zero", "hermes"}


class ChatRequest(BaseModel):
    session_id: str = Field(default="default")
    message: str = Field(..., min_length=1)


class DismissPanelsRequest(BaseModel):
    session_id: str = Field(default="default")


class SessionEventHub:
    """Per-session realtime pub/sub hub supporting WebSocket and SSE simultaneously."""

    def __init__(self, max_queue_size: int = 256) -> None:
        self._ws_subs: dict[str, set[WebSocket]] = defaultdict(set)
        self._sse_subs: dict[str, set[asyncio.Queue[dict[str, Any]]]] = defaultdict(set)
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._max_queue_size = max_queue_size

    def get_session_lock(self, session_id: str) -> asyncio.Lock:
        sid = session_id or "default"
        lock = self._session_locks.get(sid)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[sid] = lock
        return lock

    def register_ws(self, session_id: str, websocket: WebSocket) -> None:
        self._ws_subs[session_id].add(websocket)

    def unregister_ws(self, session_id: str, websocket: WebSocket) -> None:
        subs = self._ws_subs.get(session_id)
        if subs:
            subs.discard(websocket)
            if not subs:
                self._ws_subs.pop(session_id, None)

    def unregister_ws_all(self, websocket: WebSocket) -> None:
        empty_keys: list[str] = []
        for sid, subs in self._ws_subs.items():
            subs.discard(websocket)
            if not subs:
                empty_keys.append(sid)
        for sid in empty_keys:
            self._ws_subs.pop(sid, None)

    def register_sse(self, session_id: str) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._max_queue_size)
        self._sse_subs[session_id].add(queue)
        return queue

    def unregister_sse(self, session_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._sse_subs.get(session_id)
        if subs:
            subs.discard(queue)
            if not subs:
                self._sse_subs.pop(session_id, None)

    def stats(self) -> dict[str, int]:
        return {
            "ws_connections": sum(len(s) for s in self._ws_subs.values()),
            "sse_connections": sum(len(s) for s in self._sse_subs.values()),
            "active_sessions": len(set(self._ws_subs.keys()) | set(self._sse_subs.keys())),
        }

    async def publish(self, session_id: str, event: dict[str, Any]) -> None:
        sid = str(session_id or "default").strip() or "default"
        payload = dict(event)
        payload.setdefault("session_id", sid)
        payload.setdefault("ts", time.time())

        # Deliver to all WebSocket subscribers for this session
        ws_list = list(self._ws_subs.get(sid, ()))
        dead_ws: list[WebSocket] = []
        for ws in ws_list:
            try:
                await ws.send_json(payload)
            except Exception:
                dead_ws.append(ws)
        for ws in dead_ws:
            self.unregister_ws(sid, ws)

        # Deliver to all SSE subscribers for this session
        sse_list = list(self._sse_subs.get(sid, ()))
        for queue in sse_list:
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                pass


def create_app(
    *,
    config_store: Optional[ConfigStore] = None,
    memory: Optional[SessionMemory] = None,
    tools: Optional[ToolRegistry] = None,
    orchestrator: Optional[AgentOrchestrator] = None,
    static_dir: Optional[Path] = None,
    data_dir: Optional[Path] = None,
) -> FastAPI:
    """Create and configure a HoloDeck FastAPI application instance."""
    resolved_static = Path(static_dir) if static_dir is not None else DEFAULT_STATIC_DIR
    resolved_data = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR

    store = config_store or ConfigStore(DEFAULT_CONFIG_PATH, env_path=DEFAULT_ENV_PATH)
    mem = memory or SessionMemory(resolved_data / "holodeck.db")
    registry = tools or ToolRegistry(DEFAULT_ALLOWLIST_PATH)
    agent = orchestrator or AgentOrchestrator(store, mem, registry)
    event_hub = SessionEventHub()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        resolved_data.mkdir(parents=True, exist_ok=True)
        # Ensure configuration & database initialize cleanly at startup
        store.load()
        yield

    application = FastAPI(title="HoloDeck", lifespan=lifespan)
    application.state.config_store = store
    application.state.memory = mem
    application.state.tools = registry
    application.state.orchestrator = agent
    application.state.hub = event_hub

    # Strict localhost/127.0.0.1 CORS policy
    application.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    if resolved_static.is_dir():
        application.mount("/static", StaticFiles(directory=str(resolved_static)), name="static")

    # ------------------------------------------------------------------
    # Frontend SPA Root
    # ------------------------------------------------------------------
    @application.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_file = resolved_static / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="HoloDeck static/index.html not found.")
        return FileResponse(str(index_file), media_type="text/html")

    # ------------------------------------------------------------------
    # REST API
    # ------------------------------------------------------------------
    @application.get("/api/health")
    async def api_health() -> dict[str, Any]:
        cfg = store.load()
        hub_stats = event_hub.stats()
        return {
            "ok": True,
            "status": "healthy",
            "service": "HoloDeck",
            "mode": cfg.mode,
            "demo_mode": cfg.demo_mode,
            "realtime": hub_stats,
        }

    @application.get("/api/config")
    async def api_get_config() -> dict[str, Any]:
        # Strictly return secret-safe public_dict() — NEVER raw api_key or youtube_api_key
        return store.public_dict()

    @application.post("/api/config")
    async def api_update_config(patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise HTTPException(status_code=400, detail="Configuration payload must be a JSON object.")
        if "mode" in patch and patch["mode"] is not None and patch["mode"] not in _VALID_MODES:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid mode '{patch['mode']}'. Expected one of: {', '.join(sorted(_VALID_MODES))}.",
            )
        try:
            store.update(patch)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to update configuration: {exc}") from exc
        return store.public_dict()

    @application.post("/api/config/test")
    async def api_test_config() -> dict[str, Any]:
        return await agent.test_connection()

    @application.get("/api/allowlist")
    async def api_get_allowlist() -> dict[str, Any]:
        return {"commands": registry.list_allowlist()}

    @application.get("/api/sessions")
    async def api_list_sessions(limit: int = Query(default=20, ge=1, le=200)) -> dict[str, Any]:
        return {"sessions": mem.list_sessions(limit=limit)}

    @application.get("/api/sessions/{session_id}/messages")
    async def api_get_session_messages(
        session_id: str,
        limit: int = Query(default=40, ge=1, le=500),
    ) -> dict[str, Any]:
        sid = session_id.strip()
        if not sid:
            raise HTTPException(status_code=400, detail="session_id must be non-empty.")
        return {"session_id": sid, "messages": mem.get_messages(sid, limit=limit)}

    @application.delete("/api/sessions/{session_id}")
    async def api_delete_session(session_id: str) -> dict[str, Any]:
        sid = session_id.strip()
        if not sid:
            raise HTTPException(status_code=400, detail="session_id must be non-empty.")
        mem.clear_session(sid)
        return {"ok": True, "session_id": sid, "cleared": True}

    @application.post("/api/chat")
    async def api_chat(req: ChatRequest) -> JSONResponse:
        sid = (req.session_id or "default").strip() or "default"
        msg = req.message.strip()
        if not msg:
            raise HTTPException(status_code=400, detail="message must be non-empty.")

        async def _emit(ev: dict[str, Any]) -> None:
            await event_hub.publish(sid, ev)

        async with event_hub.get_session_lock(sid):
            result = await agent.run_turn(sid, msg, emit=_emit)

        return JSONResponse(content=result, status_code=200)

    @application.post("/api/panels/dismiss")
    async def api_dismiss_panels(req: DismissPanelsRequest) -> dict[str, Any]:
        sid = (req.session_id or "default").strip() or "default"
        dismiss_panel = {
            "action": "dismiss",
            "panel_type": "all",
            "title": "",
            "payload": {},
        }
        await event_hub.publish(sid, {"type": "panel", "panel": dismiss_panel})
        return {"ok": True, "session_id": sid, "dismissed": True}

    # ------------------------------------------------------------------
    # Server-Sent Events Stream (SSE)
    # ------------------------------------------------------------------
    @application.get("/api/events")
    async def api_events(
        request: Request,
        session_id: str = Query(default="default"),
    ) -> StreamingResponse:
        sid = (session_id or "default").strip() or "default"
        queue = event_hub.register_sse(sid)

        async def _event_stream():
            try:
                connect_ev = {"type": "connected", "session_id": sid, "ts": time.time()}
                yield f"data: {json.dumps(connect_ev, ensure_ascii=False)}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        hb = {"type": "heartbeat", "session_id": sid, "ts": time.time()}
                        yield f"data: {json.dumps(hb, ensure_ascii=False)}\n\n"
            finally:
                event_hub.unregister_sse(sid, queue)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------------
    # Realtime WebSocket Endpoint
    # ------------------------------------------------------------------
    @application.websocket("/ws")
    async def websocket_endpoint(
        websocket: WebSocket,
        session_id: str = Query(default="default"),
    ) -> None:
        sid = (session_id or "default").strip() or "default"
        await websocket.accept()
        event_hub.register_ws(sid, websocket)
        subscribed_sessions: set[str] = {sid}
        active_tasks: set[asyncio.Task[Any]] = set()

        try:
            await websocket.send_json({"type": "connected", "session_id": sid, "ts": time.time()})

            while True:
                raw_text = await websocket.receive_text()
                try:
                    data = json.loads(raw_text)
                except json.JSONDecodeError:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": "invalid_json",
                            "message": "WebSocket frame must be valid JSON.",
                            "session_id": sid,
                            "ts": time.time(),
                        }
                    )
                    continue

                if not isinstance(data, dict):
                    continue

                msg_type = str(data.get("type") or "").strip().lower()

                if msg_type == "ping":
                    await websocket.send_json({"type": "pong", "session_id": sid, "ts": time.time()})
                    continue

                if msg_type == "client_state":
                    target_sid = str(data.get("session_id") or sid).strip() or sid
                    client_state = str(data.get("state") or "idle").strip().lower()
                    if target_sid not in subscribed_sessions:
                        event_hub.register_ws(target_sid, websocket)
                        subscribed_sessions.add(target_sid)
                    await event_hub.publish(
                        target_sid,
                        {
                            "type": "state",
                            "state": client_state,
                            "source": "client",
                        },
                    )
                    continue

                if msg_type == "dismiss_panels":
                    target_sid = str(data.get("session_id") or sid).strip() or sid
                    await event_hub.publish(
                        target_sid,
                        {
                            "type": "panel",
                            "panel": {
                                "action": "dismiss",
                                "panel_type": "all",
                                "title": "",
                                "payload": {},
                            },
                        },
                    )
                    continue

                if msg_type == "chat":
                    target_sid = str(data.get("session_id") or sid).strip() or sid
                    message = str(data.get("message") or "").strip()
                    if target_sid not in subscribed_sessions:
                        event_hub.register_ws(target_sid, websocket)
                        subscribed_sessions.add(target_sid)

                    if not message:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "code": "invalid_request",
                                "message": "Chat message must be non-empty.",
                                "session_id": target_sid,
                                "ts": time.time(),
                            }
                        )
                        continue

                    async def _run_ws_chat(chat_sid: str, chat_msg: str) -> None:
                        async def _emit(ev: dict[str, Any]) -> None:
                            await event_hub.publish(chat_sid, ev)

                        try:
                            async with event_hub.get_session_lock(chat_sid):
                                await agent.run_turn(chat_sid, chat_msg, emit=_emit)
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            await event_hub.publish(
                                chat_sid,
                                {
                                    "type": "error",
                                    "code": "internal_error",
                                    "message": f"Agent execution error: {exc}",
                                },
                            )
                            await event_hub.publish(chat_sid, {"type": "state", "state": "idle"})

                    task = asyncio.create_task(_run_ws_chat(target_sid, message))
                    active_tasks.add(task)
                    task.add_done_callback(active_tasks.discard)
                    continue

                await websocket.send_json(
                    {
                        "type": "error",
                        "code": "unknown_message_type",
                        "message": f"Unsupported WebSocket message type '{msg_type}'.",
                        "session_id": sid,
                        "ts": time.time(),
                    }
                )
        except WebSocketDisconnect:
            pass
        finally:
            event_hub.unregister_ws_all(websocket)
            for task in list(active_tasks):
                task.cancel()

    return application


app = create_app()
config_store: ConfigStore = app.state.config_store
memory: SessionMemory = app.state.memory
tools: ToolRegistry = app.state.tools
orchestrator: AgentOrchestrator = app.state.orchestrator
hub: SessionEventHub = app.state.hub
