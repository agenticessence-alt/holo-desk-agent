# HoloDeck — Holographic AI Assistant HUD

**HoloDeck** is a lightweight, landscape-first, voice-driven 3D holographic AI assistant built for **Termux on Android** (mirrored to car head units via **ScreenOnAuto / Android Auto**) and **Linux desktops**.

It pairs a FastAPI + WebSocket/SSE backend, SQLite multi-turn memory, safe allowlisted tools, and BYOK LLM routing (`openai_compatible`, `agent_zero`, `hermes`) with an offline-capable Three.js holographic HUD featuring an animated articulated avatar, floating interactive panels, push-to-talk voice recognition, and lip-synced TTS.

---

## Features

- **Landscape-First Car HUD:** Touch-friendly 52–64px controls designed for 16:9 / 21:9 car displays and dark-cabin glare control.
- **3D Holographic Avatar & State Machine:** Smooth transitions between `IDLE`, `LISTENING`, `THINKING`, `WALK_TO_DESK`, `TYPING`, `DRAG_PANEL`, and `TALKING` with live jaw/mouth lip-sync.
- **Real Tool Execution (7 Built-In Tools):**
  - `open_youtube` — YouTube video search & embedded player panel (Data API v3 or keyless HTML lookup)
  - `open_web` — Floating webpage panel with `X-Frame-Options` / CSP detection, "Open in Browser" fallback, and server-side readable summary
  - `fetch_page` — SSRF-guarded readable plain-text extractor for live web reading
  - `web_search` — Live DuckDuckGo web search
  - `run_system_status` — Live CPU, RAM, disk, uptime, and optional `termux-battery-status` telemetry
  - `run_whitelisted_cmd` — Strict `allowlist.json` command execution (`exec` argv only, zero shell injection) with live streaming terminal output
  - `dismiss_panels` — Voice or button dismissal of all floating panels
- **BYOK & Fail-Loud Safety:**
  - Zero hardcoded keys; secrets live exclusively in `.env` or `config.json` (`0600` permissions) and are never returned raw to the browser.
  - When `demo_mode` is `false` (the default), unreachable LLM endpoints fail loudly with a clear red/amber HUD banner instead of silently fabricating mock replies.
  - Toggle **Demo Mode** explicitly in Settings to preview animations, voice, and real local safe tools offline.

---

## Quick Start (Linux)

```bash
cd /root/projects/holo-desk-agent
cp .env.example .env
# Edit .env with your provider URL / API key (or configure later in the Settings UI)
chmod +x start.sh
./start.sh
```

Open **http://127.0.0.1:8080** in Chromium/Chrome/Firefox.

---

## Termux + Android Auto (ScreenOnAuto) Setup

1. **Install Termux prerequisites:**
   ```bash
   pkg update && pkg upgrade -y
   pkg install -y python git openssl libffi clang curl iproute2
   # Optional for live Android battery & temperature telemetry:
   pkg install -y termux-api
   ```
   *(If using `termux-api`, also install the matching **Termux:API** companion app from F-Droid.)*

2. **Launch HoloDeck in Termux:**
   ```bash
   cd ~/holo-desk-agent
   cp .env.example .env
   chmod +x start.sh
   ./start.sh
   ```
   HoloDeck binds locally to `http://127.0.0.1:8080`.

3. **Mirror to Android Auto via ScreenOnAuto:**
   - Open Chrome (or Kiwi / Bromite) on your phone and navigate to `http://127.0.0.1:8080`.
   - Tap the menu → **Add to Home screen** for a borderless full-screen PWA-style launch in landscape orientation.
   - Launch **ScreenOnAuto** on your Android Auto head unit and open the HoloDeck shortcut.
   - **Thermal tip:** Open the Settings gear icon in HoloDeck and keep the **FPS Cap** at `30 FPS` or `45 FPS` during long drives to prevent phone overheating while mirroring.

---

## BYOK Configuration (`.env` or Settings Drawer)

### Option A: `.env` file
Copy `.env.example` to `.env` and fill in your provider:

```env
# Local Ollama (no API key required on 127.0.0.1)
HOLODECK_MODE=openai_compatible
HOLODECK_BASE_URL=http://127.0.0.1:11434/v1
HOLODECK_MODEL_NAME=llama3.2

# Or OpenAI / OpenRouter / vLLM / Groq / etc.
# HOLODECK_BASE_URL=https://api.openai.com/v1
# HOLODECK_API_KEY=sk-...
# HOLODECK_MODEL_NAME=gpt-4o-mini

# Optional YouTube Data API v3 key (server-side only)
# YOUTUBE_API_KEY=
```

### Option B: Settings UI Drawer
Click the **Settings (gear)** icon in the top-right HUD bar to configure:
- **Mode:** `openai_compatible`, `agent_zero`, or `hermes` (`http://...` gateway or `cli:hermes`)
- **Base URL**, **Model Name**, **System Prompt**, **Max Steps (1–15)**
- **API Key:** Write-only password field; the server stores it in `config.json` with `0600` permissions and only displays a masked indicator (`••••xxxx`) to the browser. Use **Clear Key** to remove a persisted key.
- **Test Connection:** Verifies live reachability before chatting.
- **Demo Mode:** Off by default; enable explicitly to run scripted offline demos with real local safe tools.
- **Voice & TTS:** Pick any browser `SpeechSynthesis` voice or supply an optional `tts_audio_url` endpoint for real-time audio-driven lip-sync.

---

## Customizing `allowlist.json`

`run_whitelisted_cmd` **never** runs arbitrary shell strings or uses `shell=True`. It executes only exact `cmd_id` entries defined in `allowlist.json` using `argv` arrays:

```json
{
  "commands": [
    {
      "id": "sys_uptime",
      "label": "System Uptime & Load",
      "description": "Show host uptime and load averages.",
      "argv": ["uptime"],
      "timeout": 5
    }
  ]
}
```

- Add or remove read-only commands by editing `allowlist.json` (changes take effect immediately—no restart needed).
- Avoid invoking `/bin/sh -c` or passing untrusted arguments.
- `GET /api/allowlist` returns only `id`, `label`, and `description` to the frontend.

---

## Swapping the 3D Avatar (`.glb` / `.vrm`)

HoloDeck ships with a built-in articulated wireframe holographic humanoid avatar that works 100% offline with zero external assets.

To load your own character model:
1. Open the **Settings** drawer (gear icon).
2. Under **Avatar Model**, click **Load `.glb` / `.vrm`** and select a local binary glTF (`.glb`) or `.vrm` avatar file from your device.
3. HoloDeck loads the model directly in-browser (nothing is uploaded to any server), auto-scales it onto the hologram emitter pad, and applies holographic lighting and animation hooks.
4. Click **Reset to Wireframe Hologram** at any time to restore the built-in avatar.

---

## Project Structure

```text
holo-desk-agent/
├── allowlist.json          # Safe read-only diagnostic commands (argv arrays only)
├── .env.example            # Template for BYOK environment configuration
├── .gitignore              # Ignores .env, config.json, data/, .venv/
├── requirements.txt        # Python dependencies
├── start.sh                # Termux & Linux launcher (binds 127.0.0.1:8080)
├── backend/
│   ├── config.py           # AppConfig + ConfigStore (0600 persistence, secret masking)
│   ├── memory.py           # SQLite SessionMemory
│   ├── tools.py            # ToolRegistry + 7 safe callable tools
│   ├── agent.py            # Multi-turn AgentOrchestrator (3 modes + Demo Mode)
│   └── server.py           # FastAPI REST + WebSocket + SSE server
├── static/
│   ├── index.html          # Landscape HUD SPA
│   ├── styles.css          # Dark cyan/amber holo-desk theme
│   ├── vendor/             # Offline vendored Three.js
│   └── js/                 # scene.js, voice.js, app.js
└── tests/
    └── test_holodeck.py    # Automated unit & integration test suite
```
