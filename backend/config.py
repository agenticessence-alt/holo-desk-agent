"""Configuration management and secret-safe persistence for HoloDeck."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

DEFAULT_SYSTEM_PROMPT = (
    "You are HoloDeck, a concise, capable holographic AI assistant running on a "
    "voice-first car head unit and desk HUD. Keep spoken answers crisp, clear, and "
    "scannable. Use your tools whenever the user asks for live web information, "
    "YouTube videos, webpages, system telemetry, allowlisted diagnostics, or to "
    "dismiss holographic panels."
)

LLMMode = Literal["openai_compatible", "agent_zero", "hermes"]


def mask_secret(secret: str) -> str:
    """Return a non-reversible masked preview of a secret string."""
    if not secret:
        return ""
    if len(secret) <= 4:
        return "••••"
    return f"••••{secret[-4:]}"


def _parse_bool_env(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class AppConfig(BaseModel):
    """Runtime configuration for HoloDeck (secrets stay server-side only)."""

    mode: LLMMode = "openai_compatible"
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key: str = ""
    model_name: str = "llama3.2"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_steps: int = Field(default=5)
    demo_mode: bool = False
    tts_audio_url: str = ""
    youtube_api_key: str = ""

    @field_validator("max_steps", mode="before")
    @classmethod
    def _clamp_max_steps(cls, value: Any) -> int:
        try:
            num = int(value)
        except (TypeError, ValueError):
            num = 5
        return max(1, min(15, num))

    @field_validator("base_url", "model_name", "system_prompt", "tts_audio_url", mode="before")
    @classmethod
    def _coerce_str(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @field_validator("api_key", "youtube_api_key", mode="before")
    @classmethod
    def _coerce_secret(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()


class ConfigStore:
    """Thread-safe persistent configuration store backed by config.json + .env."""

    _NON_SECRET_FIELDS = (
        "mode",
        "base_url",
        "model_name",
        "system_prompt",
        "max_steps",
        "demo_mode",
        "tts_audio_url",
    )

    def __init__(self, config_path: Path, env_path: Optional[Path] = None) -> None:
        self.config_path = Path(config_path)
        self.env_path = Path(env_path) if env_path is not None else self.config_path.parent / ".env"
        self._lock = threading.RLock()
        self._load_dotenv()

    def _load_dotenv(self) -> None:
        if self.env_path.is_file():
            load_dotenv(dotenv_path=self.env_path, override=False)

    def _read_raw_file(self) -> dict[str, Any]:
        if not self.config_path.is_file():
            return {}
        try:
            raw_text = self.config_path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_raw_file(self, data: dict[str, Any]) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".config-",
            suffix=".tmp",
            dir=str(self.config_path.parent),
        )
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
            os.replace(tmp_name, self.config_path)
            os.chmod(self.config_path, 0o600)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def load(self) -> AppConfig:
        """Load effective AppConfig from config.json with .env / environment fallbacks."""
        with self._lock:
            self._load_dotenv()
            file_data = self._read_raw_file()
            merged: dict[str, Any] = {}

            # Non-secret defaults from environment if not explicitly persisted in config.json
            env_defaults: dict[str, Any] = {}
            if os.environ.get("HOLODECK_MODE"):
                env_defaults["mode"] = os.environ["HOLODECK_MODE"].strip()
            if os.environ.get("HOLODECK_BASE_URL"):
                env_defaults["base_url"] = os.environ["HOLODECK_BASE_URL"].strip()
            if os.environ.get("HOLODECK_MODEL_NAME"):
                env_defaults["model_name"] = os.environ["HOLODECK_MODEL_NAME"].strip()
            if os.environ.get("HOLODECK_SYSTEM_PROMPT"):
                env_defaults["system_prompt"] = os.environ["HOLODECK_SYSTEM_PROMPT"].strip()
            if os.environ.get("HOLODECK_MAX_STEPS"):
                env_defaults["max_steps"] = os.environ["HOLODECK_MAX_STEPS"].strip()
            if os.environ.get("HOLODECK_DEMO_MODE") is not None:
                env_defaults["demo_mode"] = _parse_bool_env(os.environ.get("HOLODECK_DEMO_MODE"))
            if os.environ.get("HOLODECK_TTS_AUDIO_URL"):
                env_defaults["tts_audio_url"] = os.environ["HOLODECK_TTS_AUDIO_URL"].strip()

            merged.update(env_defaults)
            merged.update(file_data)

            # Secret resolution: config.json value takes precedence; fallback to env if empty
            api_key = str(file_data.get("api_key") or "").strip()
            if not api_key:
                api_key = (
                    os.environ.get("HOLODECK_API_KEY", "").strip()
                    or os.environ.get("OPENAI_API_KEY", "").strip()
                )
            merged["api_key"] = api_key

            youtube_api_key = str(file_data.get("youtube_api_key") or "").strip()
            if not youtube_api_key:
                youtube_api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
            merged["youtube_api_key"] = youtube_api_key

            # Guard against invalid mode values from manual edits
            if merged.get("mode") not in ("openai_compatible", "agent_zero", "hermes"):
                merged["mode"] = "openai_compatible"

            return AppConfig(**merged)

    def update(self, patch: dict[str, Any]) -> AppConfig:
        """Apply a partial configuration patch and persist config.json with 0600 permissions."""
        if not isinstance(patch, dict):
            raise TypeError("Config patch must be a dictionary.")

        with self._lock:
            current_effective = self.load()
            persisted = self._read_raw_file()

            updated: dict[str, Any] = {
                field: getattr(current_effective, field)
                for field in self._NON_SECRET_FIELDS
            }
            updated["api_key"] = str(persisted.get("api_key") or "").strip()
            updated["youtube_api_key"] = str(persisted.get("youtube_api_key") or "").strip()

            for field in self._NON_SECRET_FIELDS:
                if field in patch and patch[field] is not None:
                    updated[field] = patch[field]

            # Preserve existing secret unless explicitly overwritten with non-empty value or cleared
            if patch.get("clear_api_key"):
                updated["api_key"] = ""
            elif "api_key" in patch and isinstance(patch["api_key"], str) and patch["api_key"].strip():
                updated["api_key"] = patch["api_key"].strip()

            if patch.get("clear_youtube_api_key"):
                updated["youtube_api_key"] = ""
            elif (
                "youtube_api_key" in patch
                and isinstance(patch["youtube_api_key"], str)
                and patch["youtube_api_key"].strip()
            ):
                updated["youtube_api_key"] = patch["youtube_api_key"].strip()

            validated = AppConfig(**updated)
            self._write_raw_file(validated.model_dump())
            return self.load()

    def public_dict(self) -> dict[str, Any]:
        """Return safe UI-facing configuration dictionary with all secrets stripped/masked."""
        cfg = self.load()
        return {
            "mode": cfg.mode,
            "base_url": cfg.base_url,
            "model_name": cfg.model_name,
            "system_prompt": cfg.system_prompt,
            "max_steps": cfg.max_steps,
            "demo_mode": cfg.demo_mode,
            "tts_audio_url": cfg.tts_audio_url,
            "api_key_set": bool(cfg.api_key),
            "api_key_masked": mask_secret(cfg.api_key),
            "youtube_api_key_set": bool(cfg.youtube_api_key),
            "youtube_api_key_masked": mask_secret(cfg.youtube_api_key),
        }
