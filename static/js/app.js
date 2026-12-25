/* ==========================================================================
   HoloDeck Real-Time App Controller
   - WebSocket (/ws?session_id=...) with auto-reconnect & heartbeat
   - Automatic SSE fallback (EventSource /api/events?session_id=...)
   - Live event mapping:
       state, tool_start, tool_result, terminal_line, panel, assistant_reply, error
   - Floating draggable & resizable holographic content panels:
       YouTube embed, Web iframe (with Open in Browser fallback + Summary tab),
       and live Holographic Terminal with allowlist quick-run chips
   - Settings drawer synced with GET/POST /api/config, POST /api/config/test,
     GET /api/allowlist, voice picker, .glb/.vrm avatar swap, and FPS cap
   ========================================================================== */
(function (global) {
  "use strict";

  const STATE_MAP = {
    idle: "IDLE",
    listening: "LISTENING",
    thinking: "THINKING",
    tool_call: "THINKING",
    walking_to_desk: "WALK_TO_DESK",
    walk_to_desk: "WALK_TO_DESK",
    typing: "TYPING",
    dragging_panel: "DRAG_PANEL",
    drag_panel: "DRAG_PANEL",
    talking: "TALKING",
  };

  function normalizeState(raw) {
    const key = String(raw || "idle").trim().toLowerCase();
    return STATE_MAP[key] || "IDLE";
  }

  function getOrCreateSessionId() {
    try {
      let sid = localStorage.getItem("holodeck_session_id");
      if (!sid) {
        sid =
          (global.crypto && typeof global.crypto.randomUUID === "function"
            ? global.crypto.randomUUID()
            : "holo-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8));
        localStorage.setItem("holodeck_session_id", sid);
      }
      return sid;
    } catch (_) {
      return "holo-session-default";
    }
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function isSafeHttpUrl(url) {
    try {
      const u = new URL(url);
      return u.protocol === "http:" || u.protocol === "https:";
    } catch (_) {
      return false;
    }
  }

  class HoloDeckApp {
    constructor() {
      this.sessionId = getOrCreateSessionId();
      this.currentState = "IDLE";
      this.config = null;
      this.allowlist = [];

      // Transport state
      this.ws = null;
      this.wsReconnectMs = 1000;
      this.wsHeartbeatTimer = null;
      this.wsReconnectTimer = null;
      this.sse = null;
      this.lastEventFingerprint = "";
      this.lastEventTime = 0;

      // Floating panels registry
      this.panels = new Map();
      this.panelZCounter = 20;
      this.terminalPanelId = null;

      // Spacebar hold state
      this.spaceHeld = false;

      this._cacheDom();
      this._initScene();
      this._initVoice();
      this._bindUiEvents();
      this._connectRealtime();
      this._bootstrapData();
    }

    _cacheDom() {
      const $ = (id) => document.getElementById(id);
      this.dom = {
        canvas: $("holo-canvas"),
        statePill: $("state-pill"),
        stateLabel: $("state-label"),
        llmStatusPill: $("llm-status-pill"),
        llmStatusText: $("llm-status-text"),
        demoBadge: $("demo-badge"),
        transportDot: $("transport-dot"),
        transportLabel: $("transport-label"),

        alertBanner: $("alert-banner"),
        alertTitle: $("alert-title"),
        alertMessage: $("alert-message"),
        btnAlertRetry: $("btn-alert-retry"),
        btnAlertSettings: $("btn-alert-settings"),
        btnAlertClose: $("btn-alert-close"),

        btnSystemStatus: $("btn-system-status"),
        btnOpenTerminal: $("btn-open-terminal"),
        btnDismissPanels: $("btn-dismiss-panels"),
        btnSettings: $("btn-settings"),

        panelStage: $("panel-stage"),

        subtitleSpeaker: $("subtitle-speaker"),
        subtitleText: $("subtitle-text"),
        pttWrap: document.querySelector(".ptt-wrap"),
        btnPtt: $("btn-ptt"),
        pttLabel: $("ptt-label"),
        chatForm: $("chat-form"),
        chatInput: $("chat-input"),
        btnStopSpeech: $("btn-stop-speech"),
        btnSend: $("btn-send"),

        settingsBackdrop: $("settings-backdrop"),
        settingsDrawer: $("settings-drawer"),
        btnCloseSettings: $("btn-close-settings"),
        cfgMode: $("cfg-mode"),
        cfgBaseUrl: $("cfg-base-url"),
        cfgApiKey: $("cfg-api-key"),
        cfgApiKeyStatus: $("cfg-api-key-status"),
        btnClearApiKey: $("btn-clear-api-key"),
        cfgModelName: $("cfg-model-name"),
        cfgMaxSteps: $("cfg-max-steps"),
        cfgSystemPrompt: $("cfg-system-prompt"),
        cfgDemoMode: $("cfg-demo-mode"),
        btnTestConn: $("btn-test-conn"),
        btnSaveConfig: $("btn-save-config"),
        cfgTestResult: $("cfg-test-result"),

        cfgVoiceSelect: $("cfg-voice-select"),
        btnTestVoice: $("btn-test-voice"),
        cfgTtsUrl: $("cfg-tts-url"),

        cfgAvatarFile: $("cfg-avatar-file"),
        btnResetAvatar: $("btn-reset-avatar"),
        avatarStatusText: $("avatar-status-text"),

        fpsButtons: Array.from(document.querySelectorAll(".fps-btn")),
        presetChips: Array.from(document.querySelectorAll(".preset-chip")),
        toastStack: $("toast-stack"),
      };
    }

    _initScene() {
      this.scene = new global.HoloScene(this.dom.canvas);
      const savedFps = Number(localStorage.getItem("holodeck_fps_cap")) || 45;
      this.applyFpsCap(savedFps, false);
    }

    _initVoice() {
      this.voice = new global.HoloVoice({
        onListeningChange: (listening) => {
          this.dom.pttWrap.classList.toggle("listening", listening);
          this.dom.pttLabel.textContent = listening ? "LISTEN" : "TALK";
          if (listening) {
            this.setAvatarState("LISTENING");
            this.sendClientState("listening");
            this.setSubtitle("MIC", "Listening... speak your command.", "user");
          } else if (this.currentState === "LISTENING") {
            this.setAvatarState("IDLE");
            this.sendClientState("idle");
          }
        },
        onInterimTranscript: (text) => {
          this.setSubtitle("YOU", text, "user");
        },
        onFinalTranscript: (text) => {
          this.setSubtitle("YOU", text, "user");
          this.sendChatMessage(text);
        },
        onSpeakingChange: (speaking) => {
          this.dom.btnStopSpeech.classList.toggle("hidden", !speaking);
          if (speaking) {
            this.setAvatarState("TALKING");
          } else if (this.currentState === "TALKING") {
            this.setAvatarState("IDLE");
          }
        },
        onAmplitude: (amp) => {
          if (this.scene) this.scene.setMouthAmplitude(amp);
        },
        onError: (msg) => {
          this.toast(msg, "amber");
        },
        onVoicesChanged: (voices) => {
          this._populateVoiceSelect(voices);
        },
      });
      this._populateVoiceSelect(this.voice.getVoices());
    }

    _populateVoiceSelect(voices) {
      const sel = this.dom.cfgVoiceSelect;
      if (!sel) return;
      const saved = this.voice.selectedVoiceUri;
      sel.innerHTML = '<option value="">Default System Voice</option>';
      for (const v of voices || []) {
        const opt = document.createElement("option");
        opt.value = v.voiceURI;
        opt.textContent = v.name + (v.lang ? " (" + v.lang + ")" : "");
        if (v.voiceURI === saved) opt.selected = true;
        sel.appendChild(opt);
      }
    }

    _bindUiEvents() {
      const d = this.dom;

      // Top HUD quick actions
      d.btnSystemStatus.addEventListener("click", () => {
        this.sendChatMessage("Check system status");
      });

      d.btnOpenTerminal.addEventListener("click", () => {
        this.openTerminalPanel({
          title: "Holographic Terminal",
          lines: ["$ HoloDeck terminal ready. Tap any allowlisted chip above to run."],
        });
      });

      d.btnDismissPanels.addEventListener("click", () => {
        this.dismissAllPanels(true);
      });

      d.btnSettings.addEventListener("click", () => this.openSettings());
      d.llmStatusPill.addEventListener("click", () => this.openSettings());
      d.btnCloseSettings.addEventListener("click", () => this.closeSettings());
      d.settingsBackdrop.addEventListener("click", () => this.closeSettings());

      // Alert banner buttons
      d.btnAlertSettings.addEventListener("click", () => this.openSettings());
      d.btnAlertRetry.addEventListener("click", () => this.testConnection(true));
      d.btnAlertClose.addEventListener("click", () => this.hideAlertBanner());

      // Push-To-Talk button (tap to toggle)
      d.btnPtt.addEventListener("click", () => {
        this.voice.toggleListening();
      });

      // Spacebar hold-to-talk when not focused in a text field
      window.addEventListener("keydown", (ev) => {
        if (ev.code !== "Space" || ev.repeat) return;
        const tag = (ev.target && ev.target.tagName) || "";
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (ev.target && ev.target.isContentEditable)) {
          return;
        }
        ev.preventDefault();
        if (!this.spaceHeld) {
          this.spaceHeld = true;
          this.voice.startListening();
        }
      });

      window.addEventListener("keyup", (ev) => {
        if (ev.code !== "Space") return;
        if (this.spaceHeld) {
          this.spaceHeld = false;
          this.voice.stopListening();
        }
      });

      // Text command submit
      d.chatForm.addEventListener("submit", (ev) => {
        ev.preventDefault();
        const msg = d.chatInput.value.trim();
        if (!msg) return;
        d.chatInput.value = "";
        this.sendChatMessage(msg);
      });

      d.btnStopSpeech.addEventListener("click", () => {
        this.voice.stopSpeaking();
      });

      // Settings preset chips
      for (const chip of d.presetChips) {
        chip.addEventListener("click", () => {
          d.cfgMode.value = chip.dataset.presetMode || "openai_compatible";
          d.cfgBaseUrl.value = chip.dataset.presetUrl || "";
          if (chip.dataset.presetModel) d.cfgModelName.value = chip.dataset.presetModel;
          this.toast("Preset filled — click Save Settings to apply.", "cyan");
        });
      }

      // Clear stored API key
      d.btnClearApiKey.addEventListener("click", async () => {
        await this.saveConfig({ clear_api_key: true });
      });

      // Save & Test buttons
      d.btnSaveConfig.addEventListener("click", () => this.saveConfig());
      d.btnTestConn.addEventListener("click", () => this.testConnection(false));

      // Voice picker & Test Voice
      d.cfgVoiceSelect.addEventListener("change", () => {
        this.voice.setVoiceUri(d.cfgVoiceSelect.value);
      });

      d.btnTestVoice.addEventListener("click", () => {
        this.voice.setTtsAudioUrl(d.cfgTtsUrl.value);
        this.voice.speak("HoloDeck holographic audio and lip sync online.");
      });

      // Avatar swap (.glb / .vrm) & Reset
      d.cfgAvatarFile.addEventListener("change", async (ev) => {
        const file = ev.target.files && ev.target.files[0];
        if (!file) return;
        try {
          d.avatarStatusText.textContent = "Loading " + file.name + "...";
          const res = await this.scene.loadAvatarFile(file);
          d.avatarStatusText.textContent =
            "Active: " + res.fileName + (res.hasMorphLipSync ? " (Morph Lip-Sync)" : " (Loaded)");
          this.toast("Avatar swapped to " + res.fileName, "cyan");
        } catch (err) {
          d.avatarStatusText.textContent = "Error: " + (err.message || err);
          this.toast("Avatar load failed: " + (err.message || err), "red");
        } finally {
          ev.target.value = "";
        }
      });

      d.btnResetAvatar.addEventListener("click", () => {
        this.scene.resetAvatar();
        d.avatarStatusText.textContent = "Active: Built-in HoloDeck Wireframe Humanoid";
        this.toast("Restored built-in wireframe hologram.", "cyan");
      });

      // FPS Cap selector
      for (const btn of d.fpsButtons) {
        btn.addEventListener("click", () => {
          const fps = Number(btn.dataset.fps) || 45;
          this.applyFpsCap(fps, true);
        });
      }
    }

    applyFpsCap(fps, notify) {
      const valid = [30, 45, 60].includes(fps) ? fps : 45;
      if (this.scene) this.scene.setFpsCap(valid);
      try {
        localStorage.setItem("holodeck_fps_cap", String(valid));
      } catch (_) {}
      for (const btn of this.dom.fpsButtons) {
        btn.classList.toggle("active", Number(btn.dataset.fps) === valid);
      }
      if (notify) {
        this.toast("3D frame rate cap set to " + valid + " FPS.", "cyan");
      }
    }

    /* ----------------------------------------------------------------------
       Realtime Transport: WebSocket + Automatic SSE Fallback
       ---------------------------------------------------------------------- */
    _connectRealtime() {
      this._connectWebSocket();
    }

    _setTransportStatus(mode, label) {
      this.dom.transportDot.className = "transport-dot " + mode;
      this.dom.transportLabel.textContent = label;
    }

    _connectWebSocket() {
      if (this.wsReconnectTimer) {
        clearTimeout(this.wsReconnectTimer);
        this.wsReconnectTimer = null;
      }

      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = proto + "//" + location.host + "/ws?session_id=" + encodeURIComponent(this.sessionId);

      try {
        const ws = new WebSocket(wsUrl);
        this.ws = ws;

        ws.onopen = () => {
          this.wsReconnectMs = 1000;
          this._setTransportStatus("live", "WS LIVE");
          this._closeSseFallback();
          this._startWsHeartbeat();
        };

        ws.onmessage = (ev) => {
          try {
            const payload = JSON.parse(ev.data);
            this.handleEvent(payload);
          } catch (err) {
            console.warn("[HoloDeck] Non-JSON WS frame:", ev.data);
          }
        };

        ws.onerror = () => {
          this._ensureSseFallback();
        };

        ws.onclose = () => {
          this._stopWsHeartbeat();
          this.ws = null;
          this._ensureSseFallback();
          const delay = this.wsReconnectMs;
          this.wsReconnectMs = Math.min(10000, this.wsReconnectMs * 1.7);
          this.wsReconnectTimer = setTimeout(() => this._connectWebSocket(), delay);
        };
      } catch (_) {
        this._ensureSseFallback();
      }
    }

    _startWsHeartbeat() {
      this._stopWsHeartbeat();
      this.wsHeartbeatTimer = setInterval(() => {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
          try {
            this.ws.send(JSON.stringify({ type: "ping" }));
          } catch (_) {}
        }
      }, 25000);
    }

    _stopWsHeartbeat() {
      if (this.wsHeartbeatTimer) {
        clearInterval(this.wsHeartbeatTimer);
        this.wsHeartbeatTimer = null;
      }
    }

    _ensureSseFallback() {
      if (this.sse || !("EventSource" in global)) {
        if (!this.sse) this._setTransportStatus("offline", "OFFLINE");
        return;
      }
      const sseUrl = "/api/events?session_id=" + encodeURIComponent(this.sessionId);
      try {
        const es = new EventSource(sseUrl);
        this.sse = es;
        es.onopen = () => {
          this._setTransportStatus("sse", "SSE LINK");
        };
        es.onmessage = (ev) => {
          try {
            const payload = JSON.parse(ev.data);
            this.handleEvent(payload);
          } catch (_) {}
        };
        es.onerror = () => {
          if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
            this._setTransportStatus("offline", "RECONNECTING");
          }
        };
      } catch (_) {
        this._setTransportStatus("offline", "OFFLINE");
      }
    }

    _closeSseFallback() {
      if (this.sse) {
        try { this.sse.close(); } catch (_) {}
        this.sse = null;
      }
    }

    sendClientState(state) {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        try {
          this.ws.send(
            JSON.stringify({
              type: "client_state",
              session_id: this.sessionId,
              state: state,
            })
          );
        } catch (_) {}
      }
    }

    async sendChatMessage(message) {
      const text = String(message || "").trim();
      if (!text) return;

      this.voice.stopSpeaking();
      this.setSubtitle("YOU", text, "user");
      this.setAvatarState("THINKING");
      if (this.scene) this.scene.pushDeskLine("> USER: " + text);

      // Prefer WebSocket when live; fallback to POST /api/chat
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        try {
          this.ws.send(
            JSON.stringify({
              type: "chat",
              session_id: this.sessionId,
              message: text,
            })
          );
          return;
        } catch (_) {}
      }

      try {
        const resp = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: this.sessionId, message: text }),
        });
        const data = await resp.json();
        // If SSE didn't already deliver the final reply/error, handle HTTP response directly
        if (!resp.ok || data.ok === false) {
          this.handleEvent({
            type: "error",
            code: data.code || "llm_unreachable",
            message: data.error || data.detail || "Chat request failed.",
          });
        } else if (data.reply && (!this.sse || this.sse.readyState !== EventSource.OPEN)) {
          this.handleEvent({ type: "assistant_reply", text: data.reply });
        }
      } catch (err) {
        this.handleEvent({
          type: "error",
          code: "network_error",
          message: "Could not reach HoloDeck backend: " + (err.message || err),
        });
      }
    }

    /* ----------------------------------------------------------------------
       Backend Event Dispatcher
       ---------------------------------------------------------------------- */
    handleEvent(ev) {
      if (!ev || typeof ev !== "object") return;
      const type = ev.type || "";
      if (type === "pong" || type === "heartbeat" || type === "connected") return;

      // Light deduplication if both WS and SSE briefly overlap
      const fp = type + ":" + (ev.state || ev.line || ev.text || ev.reply || ev.message || "");
      const now = Date.now();
      if (fp && fp === this.lastEventFingerprint && now - this.lastEventTime < 120) {
        return;
      }
      this.lastEventFingerprint = fp;
      this.lastEventTime = now;

      switch (type) {
        case "state": {
          const next = normalizeState(ev.state || (ev.data && ev.data.state));
          this.setAvatarState(next);
          break;
        }

        case "tool_start":
        case "tool_call": {
          const toolName = ev.name || ev.tool || "tool";
          const argStr = ev.args || ev.arguments ? JSON.stringify(ev.args || ev.arguments) : "";
          this.setSubtitle("EXEC", "Running " + toolName + (argStr ? " " + argStr : ""), "assistant");
          if (this.scene) this.scene.pushDeskLine("$ " + toolName + " " + argStr);
          break;
        }

        case "tool_result": {
          const toolName = ev.name || ev.tool || "tool";
          const summary = ev.summary || (ev.ok ? "completed" : "failed");
          if (this.scene) this.scene.pushDeskLine("[TOOL " + toolName + "] " + summary);
          if (ev.panel) {
            this._handlePanelPayload(ev.panel);
          }
          break;
        }

        case "terminal_line": {
          const line = ev.line !== undefined ? String(ev.line) : "";
          const stream = ev.stream || "stdout";
          if (this.scene) this.scene.pushDeskLine(line);
          this.appendTerminalLine(line, stream, ev.cmd_id);
          break;
        }

        case "panel": {
          const panelObj = ev.panel || ev;
          this._handlePanelPayload(panelObj);
          break;
        }

        case "assistant_reply": {
          const reply = ev.text || ev.reply || ev.content || "";
          if (!this.config || !this.config.demo_mode) {
            this.setLlmStatus("online", "LLM ONLINE");
            this.hideAlertBanner();
          }
          if (reply) {
            this.setSubtitle("HOLODECK", reply, "assistant");
            if (this.scene) this.scene.pushDeskLine("> " + reply.slice(0, 64));
            this.voice.speak(reply);
          }
          break;
        }

        case "error": {
          const code = ev.code || "error";
          const msg = ev.message || ev.error || "Unknown error occurred.";
          this.setAvatarState("IDLE");
          this.setSubtitle("ERROR", msg, "error");
          if (this.scene) this.scene.pushDeskLine("[ERR] " + msg);
          if (code === "llm_unreachable" || /unreachable|api key|connection|provider/i.test(msg)) {
            this.setLlmStatus("error", "LLM UNREACHABLE");
            this.showAlertBanner("LLM UNREACHABLE", msg);
          } else {
            this.toast(msg, "red");
          }
          break;
        }

        default:
          break;
      }
    }

    setAvatarState(canonicalState) {
      const st = normalizeState(canonicalState);
      this.currentState = st;
      this.dom.stateLabel.textContent = st;
      this.dom.statePill.className = "state-pill state-" + st.toLowerCase();
      if (this.scene) {
        this.scene.setState(st);
      }
    }

    setSubtitle(speaker, text, kind) {
      this.dom.subtitleSpeaker.textContent = speaker;
      this.dom.subtitleSpeaker.className =
        "subtitle-speaker" +
        (kind === "user" ? " speaker-user" : kind === "error" ? " speaker-error" : "");
      this.dom.subtitleText.textContent = text;
    }

    setLlmStatus(kind, label) {
      this.dom.llmStatusPill.className = "status-pill status-" + kind;
      this.dom.llmStatusText.textContent = label;
    }

    showAlertBanner(title, message) {
      this.dom.alertTitle.textContent = title || "LLM UNREACHABLE";
      this.dom.alertMessage.textContent =
        message || "Configured LLM could not be reached. Open Settings to configure or enable Demo Mode.";
      this.dom.alertBanner.classList.remove("hidden");
    }

    hideAlertBanner() {
      this.dom.alertBanner.classList.add("hidden");
    }

    toast(message, tone) {
      const el = document.createElement("div");
      el.className = "toast" + (tone ? " toast-" + tone : "");
      el.textContent = message;
      this.dom.toastStack.appendChild(el);
      setTimeout(() => {
        el.remove();
      }, 4200);
    }

    /* ----------------------------------------------------------------------
       Bootstrap Config, Allowlist & Initial Reachability Check
       ---------------------------------------------------------------------- */
    async _bootstrapData() {
      await Promise.all([this.loadConfig(), this.loadAllowlist()]);
      if (this.config && this.config.demo_mode) {
        this.setLlmStatus("demo", "DEMO MODE");
        this.hideAlertBanner();
      } else {
        await this.testConnection(true);
      }
    }

    async loadConfig() {
      try {
        const resp = await fetch("/api/config");
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        const cfg = await resp.json();
        this.config = cfg;
        this._syncConfigToForm(cfg);
      } catch (err) {
        this.setLlmStatus("error", "BACKEND OFFLINE");
        this.showAlertBanner(
          "BACKEND UNREACHABLE",
          "Could not load /api/config from HoloDeck server: " + (err.message || err)
        );
      }
    }

    _syncConfigToForm(cfg) {
      const d = this.dom;
      d.cfgMode.value = cfg.mode || "openai_compatible";
      d.cfgBaseUrl.value = cfg.base_url || "";
      // NEVER prefill raw api_key — always keep password input empty!
      d.cfgApiKey.value = "";
      if (cfg.api_key_set) {
        d.cfgApiKeyStatus.textContent = "Set (" + (cfg.api_key_masked || "••••") + ")";
        d.cfgApiKeyStatus.classList.add("key-set");
      } else {
        d.cfgApiKeyStatus.textContent = "Not set";
        d.cfgApiKeyStatus.classList.remove("key-set");
      }
      d.cfgModelName.value = cfg.model_name || "";
      d.cfgMaxSteps.value = cfg.max_steps || 5;
      d.cfgSystemPrompt.value = cfg.system_prompt || "";
      d.cfgDemoMode.checked = !!cfg.demo_mode;
      d.cfgTtsUrl.value = cfg.tts_audio_url || "";

      this.voice.setTtsAudioUrl(cfg.tts_audio_url || "");
      d.demoBadge.classList.toggle("hidden", !cfg.demo_mode);
      if (cfg.demo_mode) {
        this.setLlmStatus("demo", "DEMO MODE");
        this.hideAlertBanner();
      }
    }

    async saveConfig(extraPatch) {
      const d = this.dom;
      const patch = Object.assign(
        {
          mode: d.cfgMode.value,
          base_url: d.cfgBaseUrl.value.trim(),
          model_name: d.cfgModelName.value.trim(),
          max_steps: Math.max(1, Math.min(15, Number(d.cfgMaxSteps.value) || 5)),
          system_prompt: d.cfgSystemPrompt.value.trim(),
          demo_mode: !!d.cfgDemoMode.checked,
          tts_audio_url: d.cfgTtsUrl.value.trim(),
        },
        extraPatch || {}
      );

      const newKey = d.cfgApiKey.value.trim();
      if (newKey && !patch.clear_api_key) {
        patch.api_key = newKey;
      }

      try {
        const resp = await fetch("/api/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(patch),
        });
        if (!resp.ok) {
          const errData = await resp.json().catch(() => ({}));
          throw new Error(errData.detail || "HTTP " + resp.status);
        }
        const updated = await resp.json();
        this.config = updated;
        this._syncConfigToForm(updated);
        this.toast(
          patch.clear_api_key ? "Stored API key cleared." : "HoloDeck settings saved.",
          "cyan"
        );
        if (!updated.demo_mode) {
          await this.testConnection(true);
        }
      } catch (err) {
        this.toast("Failed to save settings: " + (err.message || err), "red");
      }
    }

    async testConnection(silentToast) {
      const d = this.dom;
      d.cfgTestResult.classList.remove("hidden", "ok", "fail");
      d.cfgTestResult.textContent = "Testing LLM connection...";
      this.setLlmStatus("checking", "CHECKING LLM...");

      try {
        const resp = await fetch("/api/config/test", { method: "POST" });
        const data = await resp.json();
        if (data.ok) {
          const detail = data.detail || "Provider reachable.";
          d.cfgTestResult.classList.add("ok");
          d.cfgTestResult.textContent = "✓ CONNECTED: " + detail;
          if (this.config && this.config.demo_mode) {
            this.setLlmStatus("demo", "DEMO MODE");
          } else {
            this.setLlmStatus("online", "LLM ONLINE");
          }
          this.hideAlertBanner();
          if (!silentToast) this.toast("LLM connection verified!", "cyan");
        } else {
          const errMsg = data.error || data.detail || "Provider unreachable.";
          d.cfgTestResult.classList.add("fail");
          d.cfgTestResult.textContent = "✕ UNREACHABLE: " + errMsg;
          if (this.config && this.config.demo_mode) {
            this.setLlmStatus("demo", "DEMO MODE");
          } else {
            this.setLlmStatus("error", "LLM UNREACHABLE");
            this.showAlertBanner("LLM UNREACHABLE", errMsg);
          }
          if (!silentToast) this.toast("LLM unreachable: " + errMsg, "red");
        }
      } catch (err) {
        const msg = "Connection test failed: " + (err.message || err);
        d.cfgTestResult.classList.add("fail");
        d.cfgTestResult.textContent = "✕ " + msg;
        if (!this.config || !this.config.demo_mode) {
          this.setLlmStatus("error", "LLM UNREACHABLE");
          this.showAlertBanner("LLM UNREACHABLE", msg);
        }
      }
    }

    async loadAllowlist() {
      try {
        const resp = await fetch("/api/allowlist");
        if (!resp.ok) return;
        const data = await resp.json();
        this.allowlist = Array.isArray(data) ? data : data.commands || [];
        // Refresh open terminal allowlist chips if terminal already exists
        if (this.terminalPanelId && this.panels.has(this.terminalPanelId)) {
          this._renderAllowlistChips(this.panels.get(this.terminalPanelId).el);
        }
      } catch (_) {}
    }

    openSettings() {
      this.dom.settingsBackdrop.classList.remove("hidden");
      this.dom.settingsDrawer.classList.add("open");
      this.dom.settingsDrawer.setAttribute("aria-hidden", "false");
    }

    closeSettings() {
      this.dom.settingsBackdrop.classList.add("hidden");
      this.dom.settingsDrawer.classList.remove("open");
      this.dom.settingsDrawer.setAttribute("aria-hidden", "true");
    }

    /* ----------------------------------------------------------------------
       Floating Draggable & Resizable Holographic Content Panels
       ---------------------------------------------------------------------- */
    _handlePanelPayload(panel) {
      if (!panel) return;
      const action = (panel.action || "open").toLowerCase();
      const pType = (panel.panel_type || "").toLowerCase();

      if (action === "dismiss" || pType === "all") {
        this.dismissAllPanels(false);
        return;
      }

      if (pType === "youtube") {
        this.openYouTubePanel(panel.title || "YouTube", panel.payload || {});
      } else if (pType === "web") {
        this.openWebPanel(panel.title || "Web View", panel.payload || {});
      } else if (pType === "terminal") {
        this.openTerminalPanel({
          title: panel.title || "Holographic Terminal",
          lines: (panel.payload && panel.payload.lines) || [],
          cmdId: panel.payload && panel.payload.cmd_id,
          exitCode: panel.payload && panel.payload.exit_code,
        });
      }
    }

    async dismissAllPanels(notifyServer) {
      for (const entry of this.panels.values()) {
        entry.el.remove();
      }
      this.panels.clear();
      this.terminalPanelId = null;
      if (notifyServer) {
        try {
          await fetch("/api/panels/dismiss", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: this.sessionId }),
          });
        } catch (_) {}
      }
    }

    _createPanelShell(id, tagText, tagClass, title, defaultSize) {
      // Reuse existing panel with same id if present
      if (this.panels.has(id)) {
        const existing = this.panels.get(id);
        existing.el.querySelector(".panel-title").textContent = title;
        this._focusPanel(id);
        return existing;
      }

      const stage = this.dom.panelStage;
      const stageRect = stage.getBoundingClientRect();
      const offset = (this.panels.size % 4) * 28;
      const w = Math.min(defaultSize.w, Math.max(360, stageRect.width - 36));
      const h = Math.min(defaultSize.h, Math.max(260, stageRect.height - 20));
      const left = Math.max(12, Math.round((stageRect.width - w) * 0.64) + offset);
      const top = Math.max(8, Math.round((stageRect.height - h) * 0.35) + offset);

      const el = document.createElement("section");
      el.className = "holo-panel";
      el.style.width = w + "px";
      el.style.height = h + "px";
      el.style.left = Math.min(left, Math.max(12, stageRect.width - w - 12)) + "px";
      el.style.top = Math.min(top, Math.max(8, stageRect.height - h - 8)) + "px";
      el.style.zIndex = String(++this.panelZCounter);

      el.innerHTML =
        '<div class="panel-header">' +
        '  <div class="panel-title-wrap">' +
        '    <span class="panel-type-tag ' + escapeHtml(tagClass) + '">' + escapeHtml(tagText) + "</span>" +
        '    <span class="panel-title">' + escapeHtml(title) + "</span>" +
        "  </div>" +
        '  <div class="panel-controls">' +
        '    <button class="panel-ctrl-btn btn-expand-panel" type="button" title="Expand / Restore" aria-label="Expand Panel">⤢</button>' +
        '    <button class="panel-ctrl-btn btn-close-panel" type="button" title="Close Panel" aria-label="Close Panel">✕</button>' +
        "  </div>" +
        "</div>" +
        '<div class="panel-body"></div>' +
        '<div class="panel-resize-handle" title="Drag to resize"></div>';

      stage.appendChild(el);

      const entry = { id, el, body: el.querySelector(".panel-body") };
      this.panels.set(id, entry);
      this._focusPanel(id);

      // Focus on pointerdown
      el.addEventListener("pointerdown", () => this._focusPanel(id));

      // Close & Expand buttons
      el.querySelector(".btn-close-panel").addEventListener("click", (ev) => {
        ev.stopPropagation();
        el.remove();
        this.panels.delete(id);
        if (this.terminalPanelId === id) this.terminalPanelId = null;
      });

      const expandBtn = el.querySelector(".btn-expand-panel");
      expandBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const expanded = el.classList.toggle("expanded");
        expandBtn.textContent = expanded ? "⤡" : "⤢";
      });

      // Drag via header (mouse + touch)
      this._enablePanelDrag(el, el.querySelector(".panel-header"));
      // Resize via bottom-right handle (mouse + touch)
      this._enablePanelResize(el, el.querySelector(".panel-resize-handle"));

      return entry;
    }

    _focusPanel(id) {
      for (const [pid, entry] of this.panels.entries()) {
        entry.el.classList.toggle("focused", pid === id);
      }
      const target = this.panels.get(id);
      if (target) {
        target.el.style.zIndex = String(++this.panelZCounter);
      }
    }

    _enablePanelDrag(panelEl, handleEl) {
      let dragging = false;
      let startX = 0, startY = 0, origLeft = 0, origTop = 0;

      handleEl.addEventListener("pointerdown", (ev) => {
        if (ev.target.closest("button") || panelEl.classList.contains("expanded")) return;
        dragging = true;
        startX = ev.clientX;
        startY = ev.clientY;
        origLeft = panelEl.offsetLeft;
        origTop = panelEl.offsetTop;
        handleEl.setPointerCapture(ev.pointerId);
      });

      handleEl.addEventListener("pointermove", (ev) => {
        if (!dragging) return;
        const stageRect = this.dom.panelStage.getBoundingClientRect();
        const nx = Math.max(0, Math.min(stageRect.width - 120, origLeft + (ev.clientX - startX)));
        const ny = Math.max(0, Math.min(stageRect.height - 80, origTop + (ev.clientY - startY)));
        panelEl.style.left = nx + "px";
        panelEl.style.top = ny + "px";
      });

      const stop = () => { dragging = false; };
      handleEl.addEventListener("pointerup", stop);
      handleEl.addEventListener("pointercancel", stop);
    }

    _enablePanelResize(panelEl, handleEl) {
      let resizing = false;
      let startX = 0, startY = 0, origW = 0, origH = 0;

      handleEl.addEventListener("pointerdown", (ev) => {
        if (panelEl.classList.contains("expanded")) return;
        ev.stopPropagation();
        resizing = true;
        startX = ev.clientX;
        startY = ev.clientY;
        origW = panelEl.offsetWidth;
        origH = panelEl.offsetHeight;
        handleEl.setPointerCapture(ev.pointerId);
      });

      handleEl.addEventListener("pointermove", (ev) => {
        if (!resizing) return;
        const nw = Math.max(340, origW + (ev.clientX - startX));
        const nh = Math.max(240, origH + (ev.clientY - startY));
        panelEl.style.width = nw + "px";
        panelEl.style.height = nh + "px";
      });

      const stop = () => { resizing = false; };
      handleEl.addEventListener("pointerup", stop);
      handleEl.addEventListener("pointercancel", stop);
    }

    /* YouTube Embed Card */
    openYouTubePanel(title, payload) {
      const entry = this._createPanelShell("panel-youtube", "YOUTUBE", "tag-youtube", title, {
        w: 680,
        h: 440,
      });

      const videos = Array.isArray(payload.videos) ? payload.videos : [];
      const query = payload.query || title;
      const first = videos[0] || null;
      const fallbackSearchUrl = "https://www.youtube.com/results?search_query=" + encodeURIComponent(query);

      const getEmbedUrl = (v) => {
        if (!v) return "";
        if (v.embed_url && isSafeHttpUrl(v.embed_url)) return v.embed_url;
        if (v.video_id || v.id) {
          return "https://www.youtube-nocookie.com/embed/" + encodeURIComponent(v.video_id || v.id) + "?autoplay=1&rel=0";
        }
        return "";
      };

      const initialEmbed = getEmbedUrl(first);
      const initialWatch =
        (first && first.url && isSafeHttpUrl(first.url) ? first.url : null) ||
        (first && (first.video_id || first.id)
          ? "https://www.youtube.com/watch?v=" + encodeURIComponent(first.video_id || first.id)
          : fallbackSearchUrl);

      entry.body.innerHTML =
        '<div class="yt-stage">' +
        (initialEmbed
          ? '<iframe id="yt-iframe" src="' + escapeHtml(initialEmbed) + '" allow="autoplay; encrypted-media; picture-in-picture" allowfullscreen referrerpolicy="strict-origin-when-cross-origin"></iframe>'
          : '<div class="web-summary-view"><p>No playable video ID returned for "' + escapeHtml(query) + '".</p><a class="web-open-external" href="' + escapeHtml(fallbackSearchUrl) + '" target="_blank" rel="noopener noreferrer">Open YouTube Search ↗</a></div>') +
        "</div>" +
        '<div class="yt-bar">' +
        '  <a class="web-open-external" id="yt-ext-link" href="' + escapeHtml(initialWatch) + '" target="_blank" rel="noopener noreferrer">Open on YouTube ↗</a>' +
        "</div>";

      const bar = entry.body.querySelector(".yt-bar");
      const iframe = entry.body.querySelector("#yt-iframe");
      const extLink = entry.body.querySelector("#yt-ext-link");

      videos.slice(0, 6).forEach((vid, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "yt-chip" + (idx === 0 ? " active" : "");
        btn.textContent = (idx + 1) + ". " + (vid.title || vid.video_id || "Video");
        btn.addEventListener("click", () => {
          bar.querySelectorAll(".yt-chip").forEach((c) => c.classList.remove("active"));
          btn.classList.add("active");
          const emb = getEmbedUrl(vid);
          if (iframe && emb) iframe.src = emb;
          if (extLink && (vid.url || vid.video_id || vid.id)) {
            extLink.href =
              vid.url && isSafeHttpUrl(vid.url)
                ? vid.url
                : "https://www.youtube.com/watch?v=" + encodeURIComponent(vid.video_id || vid.id);
          }
        });
        bar.appendChild(btn);
      });
    }

    /* Web Iframe Card with X-Frame-Options Fallback + Server-Side Readable Summary Tab */
    openWebPanel(title, payload) {
      const entry = this._createPanelShell("panel-web", "WEB", "", title, {
        w: 680,
        h: 460,
      });

      const rawUrl = payload.url || "";
      const safeUrl = isSafeHttpUrl(rawUrl) ? rawUrl : "";
      const summary = payload.summary || "No server-side summary extracted for this page.";
      const embeddable = payload.embeddable_hint !== false && !!safeUrl;

      entry.body.innerHTML =
        '<div class="web-toolbar">' +
        '  <div class="web-tabs">' +
        '    <button class="web-tab-btn" data-tab="embed" type="button">Live Embed</button>' +
        '    <button class="web-tab-btn" data-tab="summary" type="button">Readable Summary</button>' +
        "  </div>" +
        (safeUrl
          ? '<a class="web-open-external" href="' + escapeHtml(safeUrl) + '" target="_blank" rel="noopener noreferrer">Open in Browser ↗</a>'
          : "") +
        "</div>" +
        (!embeddable
          ? '<div class="web-embed-notice"><span>This site restricts iframe embedding (X-Frame-Options / CSP). Showing server-side readable summary — or open directly in browser.</span></div>'
          : "") +
        '<div class="web-iframe-wrap" data-pane="embed">' +
        (safeUrl
          ? '<iframe src="' + escapeHtml(safeUrl) + '" sandbox="allow-scripts allow-same-origin allow-forms allow-popups" referrerpolicy="no-referrer"></iframe>'
          : '<div class="web-summary-view">Invalid or non-HTTP(S) URL.</div>') +
        "</div>" +
        '<div class="web-summary-view" data-pane="summary">' +
        (safeUrl ? '<div class="web-summary-url">' + escapeHtml(safeUrl) + "</div>" : "") +
        '  <p class="web-summary-text">' + escapeHtml(summary) + "</p>" +
        "</div>";

      const tabButtons = entry.body.querySelectorAll(".web-tab-btn");
      const embedPane = entry.body.querySelector('[data-pane="embed"]');
      const summaryPane = entry.body.querySelector('[data-pane="summary"]');

      const selectTab = (tabName) => {
        tabButtons.forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
        embedPane.classList.toggle("hidden", tabName !== "embed");
        summaryPane.classList.toggle("hidden", tabName !== "summary");
      };

      tabButtons.forEach((btn) => {
        btn.addEventListener("click", () => selectTab(btn.dataset.tab));
      });

      // Default to Summary when site blocks embedding, otherwise Live Embed
      selectTab(embeddable ? "embed" : "summary");
    }

    /* Live Scrolling Holographic Terminal Panel + Allowlist Quick-Run Chips */
    openTerminalPanel(opts) {
      const o = opts || {};
      const id = "panel-terminal";
      const isNew = !this.panels.has(id);
      const entry = this._createPanelShell(
        id,
        "TERMINAL",
        "tag-terminal",
        o.title || "Holographic Terminal",
        { w: 660, h: 400 }
      );
      this.terminalPanelId = id;

      if (isNew) {
        entry.body.innerHTML =
          '<div class="term-allowlist-bar"></div>' +
          '<div class="term-output" role="log" aria-live="polite"></div>';
        this._renderAllowlistChips(entry.el);
      }

      if (Array.isArray(o.lines) && o.lines.length > 0) {
        const out = entry.body.querySelector(".term-output");
        if (o.cmdId) {
          this._appendLineNode(out, "=== " + o.cmdId + (o.exitCode !== undefined ? " (exit " + o.exitCode + ")" : "") + " ===", "meta");
        }
        for (const ln of o.lines) {
          this._appendLineNode(out, String(ln), "stdout");
        }
      }
      return entry;
    }

    _renderAllowlistChips(panelEl) {
      const bar = panelEl.querySelector(".term-allowlist-bar");
      if (!bar) return;
      bar.innerHTML = "";

      if (!this.allowlist.length) {
        const span = document.createElement("span");
        span.className = "field-hint";
        span.textContent = "Allowlist quick-run commands loading...";
        bar.appendChild(span);
        return;
      }

      for (const cmd of this.allowlist) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "term-chip";
        btn.title = cmd.description || cmd.label || cmd.id;
        btn.textContent = "▶ " + (cmd.label || cmd.id);
        btn.addEventListener("click", () => {
          this.sendChatMessage("Run allowlisted command " + cmd.id);
        });
        bar.appendChild(btn);
      }
    }

    appendTerminalLine(line, stream, cmdId) {
      const entry = this.openTerminalPanel({
        title: cmdId ? "Terminal // " + cmdId : "Holographic Terminal",
      });
      const out = entry.body.querySelector(".term-output");
      if (!out) return;
      this._appendLineNode(out, line, stream || "stdout");
    }

    _appendLineNode(outEl, text, stream) {
      const div = document.createElement("div");
      div.className = "term-line" + (stream === "stderr" ? " stderr" : stream === "meta" ? " meta" : "");
      div.textContent = text;
      outEl.appendChild(div);
      // Cap DOM buffer to 400 lines for smooth mobile performance
      while (outEl.childNodes.length > 400) {
        outEl.removeChild(outEl.firstChild);
      }
      outEl.scrollTop = outEl.scrollHeight;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    global.holoDeckApp = new HoloDeckApp();
  });
})(window);
