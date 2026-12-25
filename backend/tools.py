"""Safe tool registry and implementations for HoloDeck."""

from __future__ import annotations

import asyncio
import html
import ipaddress
import json
import os
import platform
import re
import shutil
import socket
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

import httpx
import psutil

from .config import AppConfig

EmitCallback = Callable[[dict[str, Any]], Awaitable[None]]

_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
_MAX_FETCH_CHARS = 6000
_MAX_SUMMARY_CHARS = 600
_MAX_TERMINAL_LINES = 200
_MAX_CMD_TIMEOUT = 15.0


class _ReadableHTMLParser(HTMLParser):
    """Lightweight stdlib HTML-to-readable-text extractor."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "template"}
    _BLOCK_TAGS = {
        "p", "div", "br", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6",
        "article", "section", "header", "footer", "main", "blockquote", "pre",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._skip_depth == 0 and data:
            self._chunks.append(data)

    @property
    def title(self) -> str:
        raw = " ".join(self.title_parts)
        return re.sub(r"\s+", " ", raw).strip()

    def get_text(self, max_chars: int = _MAX_FETCH_CHARS) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
        cleaned = "\n".join(line for line in lines if line)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        if len(cleaned) > max_chars:
            return cleaned[: max_chars - 1].rstrip() + "…"
        return cleaned


class _DDGHTMLParser(HTMLParser):
    """Parse DuckDuckGo HTML search results without third-party HTML libraries."""

    def __init__(self, max_results: int = 5) -> None:
        super().__init__(convert_charrefs=True)
        self.max_results = max_results
        self.results: list[dict[str, str]] = []
        self._current: Optional[dict[str, str]] = None
        self._capture: Optional[str] = None
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if len(self.results) >= self.max_results and self._current is None:
            return
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").split()
        if tag == "a" and "result__a" in cls:
            href = _unwrap_ddg_url(attr_map.get("href") or "")
            if self._current and self._current.get("url"):
                self.results.append(self._current)
            if len(self.results) >= self.max_results:
                self._current = None
                return
            self._current = {"title": "", "url": href, "snippet": ""}
            self._capture = "title"
            self._buf = []
        elif self._current is not None and "result__snippet" in cls:
            self._capture = "snippet"
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._capture is not None:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._capture == "title" and tag == "a" and self._current is not None:
            self._current["title"] = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            self._capture = None
            self._buf = []
        elif self._capture == "snippet" and tag in ("a", "div", "span", "td") and self._current is not None:
            self._current["snippet"] = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            self._capture = None
            self._buf = []

    def finalize(self) -> list[dict[str, str]]:
        if self._current and self._current.get("url") and len(self.results) < self.max_results:
            self.results.append(self._current)
            self._current = None
        return [r for r in self.results if r.get("url") and r.get("title")][: self.max_results]


def _unwrap_ddg_url(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in (parsed.netloc or "") and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg:
            return unquote(uddg[0])
    return href


def _validate_http_url(url: str) -> tuple[bool, str, str]:
    """Validate that `url` is a syntactically valid http:// or https:// URL."""
    if not isinstance(url, str) or not url.strip():
        return False, "", "URL must be a non-empty string."
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        return False, "", f"Unsupported URL scheme '{parsed.scheme or 'none'}'. Only http:// and https:// are allowed."
    if not parsed.netloc or not parsed.hostname:
        return False, "", "URL must include a valid hostname."
    return True, cleaned, ""


def _is_disallowed_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


async def _check_ssrf_safe(url: str) -> tuple[bool, str]:
    """Ensure a URL does not target localhost, private RFC1918 networks, or metadata IPs."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Missing hostname."
    if host in {"localhost", "localhost.localdomain", "0.0.0.0"} or host.endswith(".local"):
        return False, f"Blocked private/local host '{host}'."

    # Check literal IP first
    try:
        if _is_disallowed_ip(host):
            return False, f"Blocked non-public IP address '{host}'."
        return True, ""
    except ValueError:
        pass

    # Resolve DNS off the event loop
    def _resolve() -> list[str]:
        infos = socket.getaddrinfo(host, None)
        return list({info[4][0] for info in infos if info and info[4]})

    try:
        ips = await asyncio.to_thread(_resolve)
    except OSError:
        # DNS resolution failure will be surfaced cleanly by httpx
        return True, ""

    for ip_str in ips:
        if _is_disallowed_ip(ip_str):
            return False, f"Blocked host '{host}' resolving to non-public IP '{ip_str}'."
    return True, ""


def _check_embeddable(headers: httpx.Headers) -> bool:
    """Inspect X-Frame-Options and CSP frame-ancestors to estimate iframe embeddability."""
    xfo = (headers.get("x-frame-options") or "").strip().lower()
    if xfo and any(tok in xfo for tok in ("deny", "sameorigin")):
        return False

    csp = headers.get("content-security-policy") or ""
    if csp:
        for directive in csp.split(";"):
            parts = directive.strip().split()
            if parts and parts[0].lower() == "frame-ancestors":
                sources = [p.lower() for p in parts[1:]]
                if not sources or "*" not in sources:
                    return False
    return True


def _extract_yt_videos_from_html(page_html: str, limit: int = 5) -> list[dict[str, str]]:
    """Extract video IDs, titles, and channels from YouTube search HTML."""
    videos: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add_video(vid: str, title: str, channel: str = "") -> None:
        if not vid or len(vid) != 11 or vid in seen or len(videos) >= limit:
            return
        seen.add(vid)
        clean_title = html.unescape(title).strip() or f"YouTube Video ({vid})"
        videos.append(
            {
                "video_id": vid,
                "title": clean_title,
                "channel": html.unescape(channel).strip(),
                "embed_url": f"https://www.youtube-nocookie.com/embed/{vid}?autoplay=1&rel=0",
                "watch_url": f"https://www.youtube.com/watch?v={vid}",
                "thumbnail": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
            }
        )

    # Attempt structured JSON parse from ytInitialData
    match = re.search(r"(?:var\s+ytInitialData|window\[\"ytInitialData\"\])\s*=\s*(\{.*?\});\s*</script>", page_html, re.S)
    if match:
        try:
            data = json.loads(match.group(1))
            stack: list[Any] = [data]
            while stack and len(videos) < limit:
                node = stack.pop()
                if isinstance(node, dict):
                    vr = node.get("videoRenderer")
                    if isinstance(vr, dict):
                        vid = vr.get("videoId", "")
                        title_obj = vr.get("title") or {}
                        runs = title_obj.get("runs") or []
                        title = runs[0].get("text", "") if runs and isinstance(runs[0], dict) else title_obj.get("simpleText", "")
                        owner_obj = vr.get("ownerText") or {}
                        owner_runs = owner_obj.get("runs") or []
                        channel = owner_runs[0].get("text", "") if owner_runs and isinstance(owner_runs[0], dict) else ""
                        _add_video(vid, title, channel)
                    for val in node.values():
                        if isinstance(val, (dict, list)):
                            stack.append(val)
                elif isinstance(node, list):
                    for item in reversed(node):
                        if isinstance(item, (dict, list)):
                            stack.append(item)
        except json.JSONDecodeError:
            pass

    # Regex fallback if ytInitialData parsing found nothing
    if not videos:
        pattern = re.compile(
            r'"videoRenderer":\{"videoId":"([A-Za-z0-9_-]{11})".{0,1200}?"title":\{"runs":\[\{"text":"([^"\\]+)"\}\]',
            re.S,
        )
        for m in pattern.finditer(page_html):
            _add_video(m.group(1), m.group(2))
            if len(videos) >= limit:
                break

    return videos


def _format_uptime(seconds: float) -> str:
    total = max(0, int(seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours or days:
        parts.append(f"{hours}h")
    parts.append(f"{minutes}m")
    if not days and not hours:
        parts.append(f"{secs}s")
    return " ".join(parts)


async def _emit(emit_cb: Optional[EmitCallback], event: dict[str, Any]) -> None:
    if emit_cb is None:
        return
    result = emit_cb(event)
    if asyncio.iscoroutine(result) or isinstance(result, Awaitable):
        await result


class ToolRegistry:
    """Registry and safe executor for HoloDeck's 7 built-in tools."""

    def __init__(self, allowlist_path: Path) -> None:
        self.allowlist_path = Path(allowlist_path)

    def _load_allowlist_map(self) -> dict[str, dict[str, Any]]:
        if not self.allowlist_path.is_file():
            return {}
        try:
            raw = json.loads(self.allowlist_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

        entries = raw.get("commands", []) if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            return {}

        mapping: dict[str, dict[str, Any]] = {}
        for item in entries:
            if not isinstance(item, dict):
                continue
            cmd_id = str(item.get("id") or "").strip()
            argv = item.get("argv")
            if not cmd_id or not isinstance(argv, list) or not argv:
                continue
            if not all(isinstance(part, str) and part != "" for part in argv):
                continue
            raw_timeout = item.get("timeout", _MAX_CMD_TIMEOUT)
            try:
                timeout = max(1.0, min(_MAX_CMD_TIMEOUT, float(raw_timeout)))
            except (TypeError, ValueError):
                timeout = _MAX_CMD_TIMEOUT
            mapping[cmd_id] = {
                "id": cmd_id,
                "label": str(item.get("label") or cmd_id).strip(),
                "description": str(item.get("description") or "").strip(),
                "argv": list(argv),
                "timeout": timeout,
            }
        return mapping

    def list_allowlist(self) -> list[dict[str, str]]:
        """Return safe allowlist metadata (id, label, description) without raw argv."""
        entries = self._load_allowlist_map()
        return [
            {
                "id": entry["id"],
                "label": entry["label"],
                "description": entry["description"],
            }
            for entry in entries.values()
        ]

    def openai_tool_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI function-calling tool schemas for all 7 HoloDeck tools."""
        allowlist_ids = list(self._load_allowlist_map().keys())
        cmd_id_schema: dict[str, Any] = {
            "type": "string",
            "description": "Exact allowlisted command ID from allowlist.json.",
        }
        if allowlist_ids:
            cmd_id_schema["enum"] = allowlist_ids

        return [
            {
                "type": "function",
                "function": {
                    "name": "open_youtube",
                    "description": "Search YouTube and open a holographic video player panel for the top results.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query for YouTube videos.",
                            }
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "open_web",
                    "description": "Open an http/https webpage in a holographic panel with an optional server-side readable summary.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "Full http:// or https:// URL to open.",
                            },
                            "summarize": {
                                "type": "boolean",
                                "description": "Whether to extract a concise server-side text summary (default true).",
                                "default": True,
                            },
                        },
                        "required": ["url"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_page",
                    "description": "Fetch and extract readable plain text (up to ~6000 chars) from a public http/https URL so you can read live information.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "Public http:// or https:// URL to read.",
                            }
                        },
                        "required": ["url"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Run a live web search via DuckDuckGo and return structured titles, URLs, and snippets.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query string.",
                            },
                            "max_results": {
                                "type": "integer",
                                "description": "Maximum number of results to return (1-10, default 5).",
                                "default": 5,
                            },
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_system_status",
                    "description": "Inspect live host/device uptime, CPU usage, RAM, disk usage, and battery/temperature stats.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_whitelisted_cmd",
                    "description": "Execute a safe pre-approved read-only diagnostic command by its exact allowlist cmd_id and stream output into a holographic terminal panel.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "cmd_id": cmd_id_schema,
                        },
                        "required": ["cmd_id"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "dismiss_panels",
                    "description": "Close and dismiss all currently open floating holographic panels on the HUD.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            },
        ]

    def tool_descriptions_text(self) -> str:
        """Return compact tool schema text for JSON-fallback prompting."""
        allowlist_items = self.list_allowlist()
        allowlist_desc = ", ".join(
            f"{item['id']} ({item['label']})" for item in allowlist_items
        ) or "none"
        lines = [
            "Available tools (respond ONLY with valid JSON: "
            '{"tool": "<name>", "arguments": {...}} OR {"final_answer": "<response>"}):',
            '- open_youtube(query: string): Search YouTube and open a video player panel.',
            '- open_web(url: string, summarize?: boolean): Open an http/https webpage panel with optional summary.',
            '- fetch_page(url: string): Fetch readable plain text (~6000 chars) from a public http/https URL.',
            '- web_search(query: string, max_results?: integer): Live DuckDuckGo web search.',
            '- run_system_status(): Get live host uptime, CPU, RAM, disk, and battery stats.',
            f'- run_whitelisted_cmd(cmd_id: string): Run a safe allowlisted command. Allowed cmd_id values: {allowlist_desc}.',
            '- dismiss_panels(): Dismiss all open holographic HUD panels.',
        ]
        return "\n".join(lines)

    async def execute(
        self,
        name: str,
        args: dict[str, Any],
        config: AppConfig,
        emit_cb: Optional[EmitCallback] = None,
    ) -> dict[str, Any]:
        """Dispatch and execute a named tool safely."""
        tool_name = str(name or "").strip()
        safe_args = args if isinstance(args, dict) else {}

        dispatch = {
            "open_youtube": self._tool_open_youtube,
            "open_web": self._tool_open_web,
            "fetch_page": self._tool_fetch_page,
            "web_search": self._tool_web_search,
            "run_system_status": self._tool_run_system_status,
            "run_whitelisted_cmd": self._tool_run_whitelisted_cmd,
            "dismiss_panels": self._tool_dismiss_panels,
        }
        handler = dispatch.get(tool_name)
        if handler is None:
            return {
                "ok": False,
                "summary": f"Unknown tool '{tool_name}'.",
                "data": {"tool": tool_name, "available_tools": list(dispatch.keys())},
                "panel": None,
            }

        try:
            return await handler(safe_args, config, emit_cb)
        except Exception as exc:
            return {
                "ok": False,
                "summary": f"Tool '{tool_name}' failed: {exc}",
                "data": {"tool": tool_name, "error": str(exc)},
                "panel": None,
            }

    async def _tool_open_youtube(
        self,
        args: dict[str, Any],
        config: AppConfig,
        emit_cb: Optional[EmitCallback],
    ) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return {
                "ok": False,
                "summary": "open_youtube requires a non-empty 'query'.",
                "data": {},
                "panel": None,
            }

        search_url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
        videos: list[dict[str, str]] = []
        source = "html_search"
        error_note = ""

        try:
            async with httpx.AsyncClient(
                timeout=10.0,
                follow_redirects=True,
                headers={"User-Agent": _USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
            ) as client:
                if config.youtube_api_key:
                    source = "youtube_api_v3"
                    resp = await client.get(
                        "https://www.googleapis.com/youtube/v3/search",
                        params={
                            "part": "snippet",
                            "q": query,
                            "type": "video",
                            "maxResults": 5,
                            "key": config.youtube_api_key,
                        },
                    )
                    resp.raise_for_status()
                    payload = resp.json()
                    for item in payload.get("items", []):
                        vid = (item.get("id") or {}).get("videoId")
                        snippet = item.get("snippet") or {}
                        if not vid:
                            continue
                        thumb = (
                            ((snippet.get("thumbnails") or {}).get("high") or {}).get("url")
                            or f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
                        )
                        videos.append(
                            {
                                "video_id": vid,
                                "title": html.unescape(snippet.get("title") or f"YouTube Video ({vid})"),
                                "channel": html.unescape(snippet.get("channelTitle") or ""),
                                "embed_url": f"https://www.youtube-nocookie.com/embed/{vid}?autoplay=1&rel=0",
                                "watch_url": f"https://www.youtube.com/watch?v={vid}",
                                "thumbnail": thumb,
                            }
                        )
                else:
                    resp = await client.get(search_url)
                    resp.raise_for_status()
                    videos = _extract_yt_videos_from_html(resp.text, limit=5)
        except Exception as exc:
            error_note = str(exc)

        panel = {
            "action": "open",
            "panel_type": "youtube",
            "title": f"YouTube: {query}",
            "payload": {
                "query": query,
                "videos": videos,
                "search_url": search_url,
                "error": error_note,
            },
        }

        if videos:
            top = videos[0]["title"]
            summary = f"Found {len(videos)} YouTube videos for '{query}'. Top result: {top}."
            return {
                "ok": True,
                "summary": summary,
                "data": {"query": query, "source": source, "videos": videos, "search_url": search_url},
                "panel": panel,
            }

        summary = (
            f"Opened YouTube search card for '{query}' (live video lookup unavailable: {error_note})."
            if error_note
            else f"Opened YouTube search card for '{query}' (no embeddable videos parsed)."
        )
        return {
            "ok": True,
            "summary": summary,
            "data": {
                "query": query,
                "source": source,
                "videos": [],
                "search_url": search_url,
                "fallback": True,
                "error": error_note,
            },
            "panel": panel,
        }

    async def _tool_open_web(
        self,
        args: dict[str, Any],
        config: AppConfig,
        emit_cb: Optional[EmitCallback],
    ) -> dict[str, Any]:
        raw_url = str(args.get("url") or "").strip()
        summarize = bool(args.get("summarize", True))

        valid, url, err = _validate_http_url(raw_url)
        if not valid:
            return {"ok": False, "summary": err, "data": {"url": raw_url}, "panel": None}

        parsed = urlparse(url)
        title = parsed.netloc
        summary_text = ""
        embeddable_hint = True
        fetch_note = ""

        ssrf_ok, ssrf_err = await _check_ssrf_safe(url)
        if not ssrf_ok:
            summary_text = f"Opened URL card directly ({ssrf_err})."
        else:
            try:
                async with httpx.AsyncClient(
                    timeout=10.0,
                    follow_redirects=True,
                    max_redirects=5,
                    headers={"User-Agent": _USER_AGENT, "Accept": "text/html,text/plain;q=0.9,*/*;q=0.5"},
                ) as client:
                    resp = await client.get(url)
                    embeddable_hint = _check_embeddable(resp.headers)
                    final_url = str(resp.url)
                    final_ok, _ = await _check_ssrf_safe(final_url)
                    if final_ok:
                        content_type = (resp.headers.get("content-type") or "").lower()
                        if "html" in content_type or not content_type:
                            parser = _ReadableHTMLParser()
                            parser.feed(resp.text[:150_000])
                            if parser.title:
                                title = parser.title[:120]
                            if summarize:
                                summary_text = parser.get_text(max_chars=_MAX_SUMMARY_CHARS)
                        elif "text/" in content_type or "json" in content_type:
                            if summarize:
                                summary_text = resp.text[:_MAX_SUMMARY_CHARS].strip()
            except Exception as exc:
                fetch_note = str(exc)
                summary_text = f"Live preview unavailable ({exc}). Use 'Open in Browser' to view directly."

        panel = {
            "action": "open",
            "panel_type": "web",
            "title": title,
            "payload": {
                "url": url,
                "title": title,
                "summary": summary_text,
                "embeddable_hint": embeddable_hint,
            },
        }
        return {
            "ok": True,
            "summary": f"Opened web panel for {title} ({url}).",
            "data": {
                "url": url,
                "title": title,
                "summary": summary_text,
                "embeddable_hint": embeddable_hint,
                "fetch_note": fetch_note,
            },
            "panel": panel,
        }

    async def _tool_fetch_page(
        self,
        args: dict[str, Any],
        config: AppConfig,
        emit_cb: Optional[EmitCallback],
    ) -> dict[str, Any]:
        raw_url = str(args.get("url") or "").strip()
        valid, url, err = _validate_http_url(raw_url)
        if not valid:
            return {"ok": False, "summary": err, "data": {"url": raw_url}, "panel": None}

        ssrf_ok, ssrf_err = await _check_ssrf_safe(url)
        if not ssrf_ok:
            return {"ok": False, "summary": f"fetch_page blocked: {ssrf_err}", "data": {"url": url}, "panel": None}

        try:
            async with httpx.AsyncClient(
                timeout=12.0,
                follow_redirects=True,
                max_redirects=5,
                headers={"User-Agent": _USER_AGENT, "Accept": "text/html,text/plain;q=0.9,*/*;q=0.5"},
            ) as client:
                resp = await client.get(url)
                final_url = str(resp.url)
                final_ok, final_err = await _check_ssrf_safe(final_url)
                if not final_ok:
                    return {
                        "ok": False,
                        "summary": f"fetch_page blocked after redirect: {final_err}",
                        "data": {"url": final_url},
                        "panel": None,
                    }
                resp.raise_for_status()
                content_type = (resp.headers.get("content-type") or "").lower()
                title = urlparse(final_url).netloc
                if "html" in content_type or "<html" in resp.text[:500].lower():
                    parser = _ReadableHTMLParser()
                    parser.feed(resp.text[:250_000])
                    if parser.title:
                        title = parser.title[:140]
                    text = parser.get_text(max_chars=_MAX_FETCH_CHARS)
                else:
                    text = resp.text[:_MAX_FETCH_CHARS].strip()

                return {
                    "ok": True,
                    "summary": f"Fetched {len(text)} chars from {title} ({final_url}).",
                    "data": {
                        "url": final_url,
                        "title": title,
                        "status_code": resp.status_code,
                        "chars": len(text),
                        "text": text,
                    },
                    "panel": None,
                }
        except Exception as exc:
            return {
                "ok": False,
                "summary": f"Failed to fetch {url}: {exc}",
                "data": {"url": url, "error": str(exc)},
                "panel": None,
            }

    async def _tool_web_search(
        self,
        args: dict[str, Any],
        config: AppConfig,
        emit_cb: Optional[EmitCallback],
    ) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return {"ok": False, "summary": "web_search requires a non-empty 'query'.", "data": {}, "panel": None}

        try:
            max_results = max(1, min(10, int(args.get("max_results", 5))))
        except (TypeError, ValueError):
            max_results = 5

        try:
            async with httpx.AsyncClient(
                timeout=10.0,
                follow_redirects=True,
                headers={"User-Agent": _USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
            ) as client:
                resp = await client.post(
                    "https://html.duckduckgo.com/html/",
                    data={"q": query},
                )
                resp.raise_for_status()
                parser = _DDGHTMLParser(max_results=max_results)
                parser.feed(resp.text)
                results = parser.finalize()

            summary = (
                f"Found {len(results)} web search results for '{query}'."
                if results
                else f"No web search results returned for '{query}'."
            )
            return {
                "ok": True,
                "summary": summary,
                "data": {"query": query, "results": results},
                "panel": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "summary": f"Web search failed for '{query}': {exc}",
                "data": {"query": query, "results": [], "error": str(exc)},
                "panel": None,
            }

    async def _tool_run_system_status(
        self,
        args: dict[str, Any],
        config: AppConfig,
        emit_cb: Optional[EmitCallback],
    ) -> dict[str, Any]:
        # Uptime: /proc/uptime -> CLOCK_BOOTTIME (works on Android/Termux!) -> psutil.boot_time()
        uptime_seconds: float = 0.0
        proc_uptime = Path("/proc/uptime")
        try:
            uptime_seconds = float(proc_uptime.read_text(encoding="utf-8").split()[0])
        except Exception:
            try:
                if hasattr(time, "CLOCK_BOOTTIME"):
                    uptime_seconds = float(time.clock_gettime(time.CLOCK_BOOTTIME))
                else:
                    uptime_seconds = max(0.0, time.time() - psutil.boot_time())
            except Exception:
                try:
                    uptime_seconds = max(0.0, time.time() - psutil.boot_time())
                except Exception:
                    uptime_seconds = 0.0

        cpu_count = psutil.cpu_count(logical=True) or 1
        load_avg: Optional[list[float]] = None
        try:
            l1, l5, l15 = os.getloadavg()
            load_avg = [round(l1, 2), round(l5, 2), round(l15, 2)]
        except Exception:
            load_avg = None

        cpu_percent_source = "psutil"
        try:
            cpu_percent = float(await asyncio.to_thread(psutil.cpu_percent, 0.1))
        except Exception:
            cpu_percent_source = "loadavg_estimate"
            if load_avg is not None:
                cpu_percent = min(100.0, max(0.0, (load_avg[0] / float(cpu_count)) * 100.0))
            else:
                cpu_percent = 0.0

        mem = psutil.virtual_memory()
        disk = psutil.disk_usage(str(self.allowlist_path.parent if self.allowlist_path.parent.exists() else Path.cwd()))

        battery_info: Optional[dict[str, Any]] = None
        termux_battery_bin = shutil.which("termux-battery-status")
        if termux_battery_bin:
            try:
                proc = await asyncio.create_subprocess_exec(
                    termux_battery_bin,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=3.0)
                if proc.returncode == 0 and stdout_b:
                    parsed_bat = json.loads(stdout_b.decode("utf-8", errors="replace"))
                    if isinstance(parsed_bat, dict):
                        battery_info = {
                            "percentage": parsed_bat.get("percentage"),
                            "status": parsed_bat.get("status"),
                            "temperature": parsed_bat.get("temperature"),
                            "plugged": parsed_bat.get("plugged"),
                            "source": "termux-battery-status",
                        }
            except Exception:
                battery_info = None

        if battery_info is None and hasattr(psutil, "sensors_battery"):
            try:
                bat = psutil.sensors_battery()
                if bat is not None:
                    battery_info = {
                        "percentage": round(bat.percent, 1),
                        "status": "charging" if bat.power_plugged else "discharging",
                        "plugged": bat.power_plugged,
                        "source": "psutil",
                    }
            except Exception:
                battery_info = None

        temp_c: Optional[float] = None
        if battery_info and isinstance(battery_info.get("temperature"), (int, float)):
            temp_c = float(battery_info["temperature"])
        elif hasattr(psutil, "sensors_temperatures"):
            try:
                temps = psutil.sensors_temperatures() or {}
                for entries in temps.values():
                    if entries and entries[0].current is not None:
                        temp_c = round(float(entries[0].current), 1)
                        break
            except Exception:
                temp_c = None

        ram_used_mb = round(mem.used / (1024 * 1024), 1)
        ram_total_mb = round(mem.total / (1024 * 1024), 1)
        disk_used_gb = round(disk.used / (1024 ** 3), 2)
        disk_total_gb = round(disk.total / (1024 ** 3), 2)
        uptime_human = _format_uptime(uptime_seconds)

        stats: dict[str, Any] = {
            "hostname": socket.gethostname(),
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "uptime_seconds": round(uptime_seconds, 1),
            "uptime_human": uptime_human,
            "cpu_percent": round(float(cpu_percent), 1),
            "cpu_percent_source": cpu_percent_source,
            "cpu_count": cpu_count,
            "load_avg": load_avg,
            "ram_used_mb": ram_used_mb,
            "ram_total_mb": ram_total_mb,
            "ram_percent": round(float(mem.percent), 1),
            "disk_used_gb": disk_used_gb,
            "disk_total_gb": disk_total_gb,
            "disk_percent": round(float(disk.percent), 1),
            "battery": battery_info,
            "temperature_c": temp_c,
        }

        cpu_line = f"CPU       : {stats['cpu_percent']}% ({cpu_count} cores)"
        if load_avg is not None:
            cpu_line += f" | load {load_avg[0]}, {load_avg[1]}, {load_avg[2]}"
        lines = [
            f"HOST      : {stats['hostname']} ({stats['platform']})",
            f"UPTIME    : {uptime_human}",
            cpu_line,
            f"MEMORY    : {ram_used_mb} / {ram_total_mb} MB ({stats['ram_percent']}%)",
            f"DISK      : {disk_used_gb} / {disk_total_gb} GB ({stats['disk_percent']}%)",
        ]
        if battery_info is not None:
            bat_str = f"{battery_info.get('percentage')}% ({battery_info.get('status')})"
            if battery_info.get("temperature") is not None:
                bat_str += f", {battery_info['temperature']}°C"
            lines.append(f"BATTERY   : {bat_str}")
        elif temp_c is not None:
            lines.append(f"TEMP      : {temp_c}°C")

        for line in lines:
            await _emit(
                emit_cb,
                {
                    "type": "terminal_line",
                    "cmd_id": "run_system_status",
                    "stream": "stdout",
                    "line": line,
                },
            )

        summary = (
            f"System uptime {uptime_human}; CPU {stats['cpu_percent']}%; "
            f"RAM {stats['ram_percent']}% ({ram_used_mb}/{ram_total_mb} MB); "
            f"Disk {stats['disk_percent']}%."
        )
        return {
            "ok": True,
            "summary": summary,
            "data": stats,
            "panel": {
                "action": "open",
                "panel_type": "terminal",
                "title": "System Telemetry",
                "payload": {
                    "cmd_id": "run_system_status",
                    "label": "System Telemetry",
                    "lines": lines,
                    "exit_code": 0,
                },
            },
        }

    async def _tool_run_whitelisted_cmd(
        self,
        args: dict[str, Any],
        config: AppConfig,
        emit_cb: Optional[EmitCallback],
    ) -> dict[str, Any]:
        cmd_id = args.get("cmd_id")
        allowlist = self._load_allowlist_map()
        if not isinstance(cmd_id, str) or cmd_id not in allowlist:
            return {
                "ok": False,
                "summary": f"Rejected unknown or non-allowlisted cmd_id: {cmd_id!r}.",
                "data": {
                    "cmd_id": cmd_id,
                    "allowed_ids": list(allowlist.keys()),
                },
                "panel": None,
            }

        entry = allowlist[cmd_id]
        label = entry["label"]
        argv = entry["argv"]
        timeout = entry["timeout"]
        workdir = str(self.allowlist_path.parent) if self.allowlist_path.parent.exists() else os.getcwd()

        lines: list[str] = []
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workdir,
            )
        except FileNotFoundError:
            msg = f"Command executable '{argv[0]}' not found on this host."
            lines.append(msg)
            await _emit(
                emit_cb,
                {"type": "terminal_line", "cmd_id": cmd_id, "stream": "stderr", "line": msg},
            )
            return {
                "ok": False,
                "summary": msg,
                "data": {"cmd_id": cmd_id, "label": label, "exit_code": 127, "lines": lines},
                "panel": {
                    "action": "open",
                    "panel_type": "terminal",
                    "title": label,
                    "payload": {
                        "cmd_id": cmd_id,
                        "label": label,
                        "lines": lines,
                        "exit_code": 127,
                    },
                },
            }

        async def _pump(stream: Optional[asyncio.StreamReader], stream_name: str) -> None:
            if stream is None:
                return
            while True:
                raw_line = await stream.readline()
                if not raw_line:
                    break
                text_line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if len(lines) < _MAX_TERMINAL_LINES:
                    lines.append(text_line)
                await _emit(
                    emit_cb,
                    {
                        "type": "terminal_line",
                        "cmd_id": cmd_id,
                        "stream": stream_name,
                        "line": text_line,
                    },
                )

        timed_out = False
        try:
            await asyncio.wait_for(
                asyncio.gather(_pump(proc.stdout, "stdout"), _pump(proc.stderr, "stderr")),
                timeout=timeout,
            )
            rc = await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            timed_out = True
            proc.kill()
            try:
                await proc.wait()
            except Exception:
                pass
            rc = -1
            timeout_line = f"[timed out after {timeout:.0f}s]"
            lines.append(timeout_line)
            await _emit(
                emit_cb,
                {"type": "terminal_line", "cmd_id": cmd_id, "stream": "stderr", "line": timeout_line},
            )

        ok = (rc == 0) and not timed_out
        summary = (
            f"{label} timed out after {timeout:.0f}s."
            if timed_out
            else f"{label} exited with code {rc} ({len(lines)} lines)."
        )
        return {
            "ok": ok,
            "summary": summary,
            "data": {"cmd_id": cmd_id, "label": label, "exit_code": rc, "lines": lines},
            "panel": {
                "action": "open",
                "panel_type": "terminal",
                "title": label,
                "payload": {
                    "cmd_id": cmd_id,
                    "label": label,
                    "lines": lines,
                    "exit_code": rc,
                },
            },
        }

    async def _tool_dismiss_panels(
        self,
        args: dict[str, Any],
        config: AppConfig,
        emit_cb: Optional[EmitCallback],
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "summary": "Dismissed all active holographic panels.",
            "data": {"dismissed": True},
            "panel": {
                "action": "dismiss",
                "panel_type": "all",
                "title": "",
                "payload": {},
            },
        }
