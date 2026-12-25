/* ==========================================================================
   HoloDeck Voice & Real-Time Lip-Sync Engine
   - Push-To-Talk via Web Speech API (SpeechRecognition / webkitSpeechRecognition)
   - Browser SpeechSynthesis TTS with voice picker
   - Real-time lip-sync amplitude (0..1) fed to scene.setMouthAmplitude(amp):
       * Mode A (Pluggable tts_audio_url): real Web Audio API AudioContext ->
         MediaElementAudioSourceNode -> AnalyserNode RMS time-domain meter
       * Mode B (Web Speech SpeechSynthesis): utterance.onboundary syllable
         envelope + silent Web Audio AnalyserNode formant oscillator fallback
   ========================================================================== */
(function (global) {
  "use strict";

  class HoloVoice {
    constructor(opts) {
      this.opts = opts || {};
      this.onListeningChange = this.opts.onListeningChange || function () {};
      this.onInterimTranscript = this.opts.onInterimTranscript || function () {};
      this.onFinalTranscript = this.opts.onFinalTranscript || function () {};
      this.onSpeakingChange = this.opts.onSpeakingChange || function () {};
      this.onAmplitude = this.opts.onAmplitude || function () {};
      this.onError = this.opts.onError || function () {};
      this.onVoicesChanged = this.opts.onVoicesChanged || function () {};

      this.isListening = false;
      this.isSpeaking = false;
      this.selectedVoiceUri = localStorage.getItem("holodeck_voice_uri") || "";
      this.ttsAudioUrl = "";

      // SpeechRecognition setup
      const SpeechRec = global.SpeechRecognition || global.webkitSpeechRecognition || null;
      this.recognitionSupported = !!SpeechRec;
      this.recognition = null;
      if (SpeechRec) {
        this._initRecognition(SpeechRec);
      }

      // SpeechSynthesis voices
      this.voices = [];
      if ("speechSynthesis" in global) {
        this._refreshVoices();
        global.speechSynthesis.onvoiceschanged = () => this._refreshVoices();
      }

      // Web Audio AnalyserNode state
      this.audioCtx = null;
      this.analyser = null;
      this.timeData = null;
      this.activeAudioEl = null;
      this.activeAudioUrl = null;
      this.lipSyncRaf = null;

      // Synthetic formant / boundary envelope state for SpeechSynthesis
      this.synthActive = false;
      this.synthEnergy = 0;
      this.synthPhase = 0;
      this.synthOsc = null;
      this.synthGain = null;
      this.synthLastTime = 0;
    }

    _initRecognition(SpeechRec) {
      const rec = new SpeechRec();
      rec.continuous = false;
      rec.interimResults = true;
      rec.maxAlternatives = 1;
      rec.lang = navigator.language || "en-US";

      rec.onstart = () => {
        this.isListening = true;
        this.onListeningChange(true);
      };

      rec.onresult = (event) => {
        let interim = "";
        let finalText = "";
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const res = event.results[i];
          const text = (res[0] && res[0].transcript) || "";
          if (res.isFinal) {
            finalText += text;
          } else {
            interim += text;
          }
        }
        if (interim.trim()) {
          this.onInterimTranscript(interim.trim());
        }
        if (finalText.trim()) {
          this.onFinalTranscript(finalText.trim());
        }
      };

      rec.onerror = (event) => {
        const code = event && event.error ? event.error : "unknown";
        if (code !== "no-speech" && code !== "aborted") {
          this.onError("Voice input error: " + code);
        }
        this.isListening = false;
        this.onListeningChange(false);
      };

      rec.onend = () => {
        this.isListening = false;
        this.onListeningChange(false);
      };

      this.recognition = rec;
    }

    _refreshVoices() {
      if (!("speechSynthesis" in global)) return;
      const list = global.speechSynthesis.getVoices() || [];
      this.voices = list;
      this.onVoicesChanged(list);
    }

    getVoices() {
      if (!this.voices.length && "speechSynthesis" in global) {
        this.voices = global.speechSynthesis.getVoices() || [];
      }
      return this.voices;
    }

    setVoiceUri(uri) {
      this.selectedVoiceUri = uri || "";
      try {
        localStorage.setItem("holodeck_voice_uri", this.selectedVoiceUri);
      } catch (_) {}
    }

    setTtsAudioUrl(url) {
      this.ttsAudioUrl = (url || "").trim();
    }

    startListening() {
      if (!this.recognitionSupported || !this.recognition) {
        this.onError("Browser SpeechRecognition is unavailable. Use the text command bar.");
        return false;
      }
      if (this.isListening) return true;
      // Stop any ongoing speech so the mic does not hear our own TTS
      this.stopSpeaking();
      try {
        this.recognition.start();
        return true;
      } catch (err) {
        // Already started race
        return false;
      }
    }

    stopListening() {
      if (!this.recognition || !this.isListening) return;
      try {
        this.recognition.stop();
      } catch (_) {}
    }

    toggleListening() {
      if (this.isListening) {
        this.stopListening();
      } else {
        this.startListening();
      }
    }

    _ensureAudioContext() {
      const AudioCtx = global.AudioContext || global.webkitAudioContext;
      if (!AudioCtx) return null;
      if (!this.audioCtx) {
        this.audioCtx = new AudioCtx();
      }
      if (this.audioCtx.state === "suspended") {
        this.audioCtx.resume().catch(() => {});
      }
      return this.audioCtx;
    }

    async speak(text) {
      const clean = String(text || "").trim();
      if (!clean) return;

      this.stopSpeaking();
      this.isSpeaking = true;
      this.onSpeakingChange(true);

      // Mode A: Pluggable TTS Audio URL via Web Audio AnalyserNode
      if (this.ttsAudioUrl) {
        const ok = await this._speakViaAudioUrl(clean);
        if (ok) return;
        // Graceful fallback to browser SpeechSynthesis if custom TTS URL fails
      }

      // Mode B: Browser SpeechSynthesis with boundary + synthetic AnalyserNode envelope
      this._speakViaSpeechSynthesis(clean);
    }

    async _speakViaAudioUrl(text) {
      try {
        const ctx = this._ensureAudioContext();
        let resp = await fetch(this.ttsAudioUrl, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: text, voice: this.selectedVoiceUri || "default" }),
        });

        if (!resp.ok) {
          const sep = this.ttsAudioUrl.includes("?") ? "&" : "?";
          resp = await fetch(this.ttsAudioUrl + sep + "text=" + encodeURIComponent(text));
        }
        if (!resp.ok) {
          throw new Error("TTS HTTP " + resp.status);
        }

        const blob = await resp.blob();
        const objUrl = URL.createObjectURL(blob);
        this.activeAudioUrl = objUrl;

        const audio = new Audio();
        audio.crossOrigin = "anonymous";
        audio.src = objUrl;
        this.activeAudioEl = audio;

        let analyser = null;
        let dataArr = null;
        if (ctx) {
          const srcNode = ctx.createMediaElementSource(audio);
          analyser = ctx.createAnalyser();
          analyser.fftSize = 256;
          analyser.smoothingTimeConstant = 0.65;
          srcNode.connect(analyser);
          analyser.connect(ctx.destination);
          dataArr = new Uint8Array(analyser.fftSize);
        }

        const finish = () => {
          this._stopLipSyncLoop();
          this._cleanupAudioEl();
          this.isSpeaking = false;
          this.onAmplitude(0);
          this.onSpeakingChange(false);
        };

        audio.onended = finish;
        audio.onerror = finish;

        await audio.play();

        const pump = () => {
          if (!this.isSpeaking || !this.activeAudioEl) return;
          if (analyser && dataArr) {
            analyser.getByteTimeDomainData(dataArr);
            let sumSq = 0;
            for (let i = 0; i < dataArr.length; i++) {
              const norm = (dataArr[i] - 128) / 128;
              sumSq += norm * norm;
            }
            const rms = Math.sqrt(sumSq / dataArr.length);
            const amp = Math.min(1, rms * 4.2);
            this.onAmplitude(amp);
          } else {
            this.onAmplitude(0.35 + Math.abs(Math.sin(performance.now() * 0.014)) * 0.45);
          }
          this.lipSyncRaf = requestAnimationFrame(pump);
        };
        this.lipSyncRaf = requestAnimationFrame(pump);
        return true;
      } catch (err) {
        console.warn("[HoloVoice] Custom TTS Audio URL failed, falling back to Web Speech:", err);
        this._cleanupAudioEl();
        return false;
      }
    }

    _speakViaSpeechSynthesis(text) {
      if (!("speechSynthesis" in global)) {
        // Still run brief synthetic lip-sync if SpeechSynthesis unavailable
        this._startSyntheticLipSync(Math.min(5000, Math.max(1200, text.length * 55)));
        return;
      }

      const utter = new SpeechSynthesisUtterance(text);
      const voices = this.getVoices();
      if (this.selectedVoiceUri) {
        const found = voices.find((v) => v.voiceURI === this.selectedVoiceUri || v.name === this.selectedVoiceUri);
        if (found) utter.voice = found;
      }
      utter.rate = 1.02;
      utter.pitch = 1.0;

      // Hook syllable/word boundaries for natural mouth peaks
      utter.onboundary = (ev) => {
        if (!this.synthActive) return;
        const wordLen = ev && ev.charLength ? ev.charLength : 4;
        this.synthEnergy = Math.min(1, 0.55 + Math.min(wordLen, 8) * 0.055);
      };

      const finish = () => {
        this._stopSynthNodes();
        this._stopLipSyncLoop();
        this.synthActive = false;
        this.isSpeaking = false;
        this.onAmplitude(0);
        this.onSpeakingChange(false);
      };

      utter.onend = finish;
      utter.onerror = finish;

      this._startSyntheticEnvelopeLoop();
      global.speechSynthesis.speak(utter);
    }

    _startSyntheticEnvelopeLoop() {
      this.synthActive = true;
      this.synthEnergy = 0.65;
      this.synthPhase = 0;
      this.synthLastTime = performance.now();

      // Optional silent Web Audio AnalyserNode formant modulator (never routed to speakers!)
      let analyser = null;
      let buf = null;
      try {
        const ctx = this._ensureAudioContext();
        if (ctx && ctx.state === "running") {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          analyser = ctx.createAnalyser();
          analyser.fftSize = 128;
          osc.type = "triangle";
          osc.frequency.value = 180;
          gain.gain.value = 0.4;
          osc.connect(gain);
          gain.connect(analyser);
          osc.start();
          this.synthOsc = osc;
          this.synthGain = gain;
          buf = new Uint8Array(analyser.fftSize);
        }
      } catch (_) {
        analyser = null;
      }

      const pump = (now) => {
        if (!this.synthActive || !this.isSpeaking) return;
        const dt = Math.min((now - this.synthLastTime) / 1000, 0.1);
        this.synthLastTime = now;
        this.synthPhase += dt;

        // Smooth syllable cadence even on browsers where onboundary fires sparsely
        const cadence =
          0.32 +
          0.32 * Math.abs(Math.sin(this.synthPhase * 8.4)) +
          0.22 * Math.abs(Math.sin(this.synthPhase * 14.7 + 1.1));

        this.synthEnergy = Math.max(0.18, this.synthEnergy * Math.exp(-5.2 * dt));
        let amp = Math.min(1, cadence * 0.65 + this.synthEnergy * 0.55);

        if (analyser && buf && this.synthGain) {
          this.synthGain.gain.value = amp;
          analyser.getByteTimeDomainData(buf);
          let peak = 0;
          for (let i = 0; i < buf.length; i++) {
            const v = Math.abs(buf[i] - 128) / 128;
            if (v > peak) peak = v;
          }
          amp = Math.min(1, peak * 1.15);
        }

        this.onAmplitude(amp);
        this.lipSyncRaf = requestAnimationFrame(pump);
      };

      this.lipSyncRaf = requestAnimationFrame(pump);
    }

    _startSyntheticLipSync(durationMs) {
      this._startSyntheticEnvelopeLoop();
      setTimeout(() => {
        if (this.isSpeaking) {
          this.stopSpeaking();
        }
      }, durationMs);
    }

    _stopSynthNodes() {
      if (this.synthOsc) {
        try { this.synthOsc.stop(); } catch (_) {}
        try { this.synthOsc.disconnect(); } catch (_) {}
        this.synthOsc = null;
      }
      if (this.synthGain) {
        try { this.synthGain.disconnect(); } catch (_) {}
        this.synthGain = null;
      }
    }

    _cleanupAudioEl() {
      if (this.activeAudioEl) {
        try {
          this.activeAudioEl.pause();
          this.activeAudioEl.src = "";
        } catch (_) {}
        this.activeAudioEl = null;
      }
      if (this.activeAudioUrl) {
        try { URL.revokeObjectURL(this.activeAudioUrl); } catch (_) {}
        this.activeAudioUrl = null;
      }
    }

    _stopLipSyncLoop() {
      if (this.lipSyncRaf) {
        cancelAnimationFrame(this.lipSyncRaf);
        this.lipSyncRaf = null;
      }
    }

    stopSpeaking() {
      this.synthActive = false;
      this._stopSynthNodes();
      this._stopLipSyncLoop();
      this._cleanupAudioEl();
      if ("speechSynthesis" in global) {
        try { global.speechSynthesis.cancel(); } catch (_) {}
      }
      if (this.isSpeaking) {
        this.isSpeaking = false;
        this.onAmplitude(0);
        this.onSpeakingChange(false);
      }
    }
  }

  global.HoloVoice = HoloVoice;
})(window);
