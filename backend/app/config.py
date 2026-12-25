from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

AsrEngine = Literal["earlybird", "google_agy"]
RefinementProviderName = Literal["google_agy", "stub", "local_llm"]

_DEFAULT_AGY_PATH = Path(r"C:\Users\micah\AppData\Local\agy\bin\agy.exe")
_DEFAULT_FFMPEG_PATH = Path(r"C:\ffmpeg\bin\ffmpeg.exe")
_PERSISTED_KEYS = (
    "default_asr_engine",
    "default_input_device",
    "agy_model",
    "default_refinement_provider",
    "live_transcription_enabled",
    "auto_discard_audio",
    "auto_chunk_seconds",
    "rolling_buffer_enabled",
    "hybrid_uncertainty_routing",
    "local_llm_base_url",
    "local_llm_model",
    "local_llm_thinking_enabled",
    "smtp_host",
    "smtp_port",
    "smtp_username",
    "smtp_from_email",
    "smtp_use_tls",
    "default_email_to",
    "personal_dictionary",
)
_OPTIONAL_STR_PERSISTED_KEYS = (
    "local_llm_model",
    "smtp_host",
    "smtp_username",
    "smtp_from_email",
    "default_email_to",
)
_VALID_ASR_ENGINES = {"earlybird", "google_agy"}
_VALID_REFINEMENT_PROVIDERS = {"google_agy", "stub", "local_llm"}


def _default_workspace_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_executable(name: str, fallback: Path) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    if fallback.exists():
        return str(fallback)
    return None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    workspace_root: Path = Field(default_factory=_default_workspace_root)
    data_dir: Path | None = None
    db_path: Path | None = None
    audio_dir: Path | None = None
    spectrogram_dir: Path | None = None
    tmp_dir: Path | None = None

    default_asr_engine: AsrEngine = "earlybird"
    default_input_device: int | None = None
    default_refinement_provider: RefinementProviderName = "google_agy"
    live_transcription_enabled: bool = True
    auto_discard_audio: bool = True
    auto_chunk_seconds: int = 480
    rolling_buffer_enabled: bool = False
    hybrid_uncertainty_routing: bool = True
    local_llm_base_url: str = "http://127.0.0.1:11434"
    local_llm_model: str | None = None
    local_llm_thinking_enabled: bool = False

    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: str | None = None  # ENV-ONLY: never persisted or returned by API.
    smtp_from_email: str | None = None
    smtp_use_tls: bool = True
    default_email_to: str | None = None
    personal_dictionary: str = ""

    agy_executable: str | None = None
    agy_model: str = "gemini-helium-low"
    ffmpeg_executable: str | None = None

    vad_min_silence_ms: int = 1200
    vad_speech_pad_ms: int = 150
    vad_max_segment_ms: int = 25000

    earlybird_repo: str = "sahilmahendrakar/Earlybird-29M"
    earlybird_threads: int = 1

    def model_post_init(self, __context: Any) -> None:
        self.resolve_paths()
        if self.agy_executable is None:
            self.agy_executable = _resolve_executable("agy", _DEFAULT_AGY_PATH)
        if self.ffmpeg_executable is None:
            self.ffmpeg_executable = _resolve_executable("ffmpeg", _DEFAULT_FFMPEG_PATH)

    def resolve_paths(self) -> None:
        self.workspace_root = Path(self.workspace_root)
        if self.data_dir is None:
            self.data_dir = self.workspace_root / "data"
        else:
            self.data_dir = Path(self.data_dir)

        if self.db_path is None:
            self.db_path = self.data_dir / "openplaud.db"
        else:
            self.db_path = Path(self.db_path)

        if self.audio_dir is None:
            self.audio_dir = self.data_dir / "audio"
        else:
            self.audio_dir = Path(self.audio_dir)

        if self.spectrogram_dir is None:
            self.spectrogram_dir = self.data_dir / "spectrograms"
        else:
            self.spectrogram_dir = Path(self.spectrogram_dir)

        if self.tmp_dir is None:
            self.tmp_dir = self.data_dir / "tmp"
        else:
            self.tmp_dir = Path(self.tmp_dir)

    @property
    def settings_file(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "settings.json"

    @property
    def smtp_password_configured(self) -> bool:
        return bool(self.smtp_password)

    @property
    def smtp_configured(self) -> bool:
        return bool(
            self.smtp_host
            and (self.smtp_from_email or self.smtp_username)
            and (self.smtp_password or not self.smtp_username)
        )

    def ensure_dirs(self) -> None:
        self.resolve_paths()
        assert self.data_dir is not None
        assert self.audio_dir is not None
        assert self.spectrogram_dir is not None
        assert self.tmp_dir is not None
        for directory in (
            self.data_dir,
            self.audio_dir,
            self.spectrogram_dir,
            self.tmp_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def load_persisted_settings(self) -> dict[str, Any]:
        if not self.settings_file.exists():
            return {}
        try:
            raw = json.loads(self.settings_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(raw, dict):
            return {}

        applied: dict[str, Any] = {}
        if "default_asr_engine" in raw and raw["default_asr_engine"] in _VALID_ASR_ENGINES:
            self.default_asr_engine = raw["default_asr_engine"]
            applied["default_asr_engine"] = self.default_asr_engine
        if "default_input_device" in raw:
            value = raw["default_input_device"]
            if value is None or (isinstance(value, int) and not isinstance(value, bool)):
                self.default_input_device = value
                applied["default_input_device"] = self.default_input_device
        if "agy_model" in raw and isinstance(raw["agy_model"], str) and raw["agy_model"].strip():
            self.agy_model = raw["agy_model"].strip()
            applied["agy_model"] = self.agy_model
        if (
            "default_refinement_provider" in raw
            and raw["default_refinement_provider"] in _VALID_REFINEMENT_PROVIDERS
        ):
            self.default_refinement_provider = raw["default_refinement_provider"]
            applied["default_refinement_provider"] = self.default_refinement_provider
        if "live_transcription_enabled" in raw and isinstance(
            raw["live_transcription_enabled"], bool
        ):
            self.live_transcription_enabled = raw["live_transcription_enabled"]
            applied["live_transcription_enabled"] = self.live_transcription_enabled
        if "auto_discard_audio" in raw and isinstance(
            raw["auto_discard_audio"], bool
        ):
            self.auto_discard_audio = raw["auto_discard_audio"]
            applied["auto_discard_audio"] = self.auto_discard_audio
        if "auto_chunk_seconds" in raw:
            value = raw["auto_chunk_seconds"]
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                self.auto_chunk_seconds = value
                applied["auto_chunk_seconds"] = self.auto_chunk_seconds
        if "rolling_buffer_enabled" in raw and isinstance(
            raw["rolling_buffer_enabled"], bool
        ):
            self.rolling_buffer_enabled = raw["rolling_buffer_enabled"]
            applied["rolling_buffer_enabled"] = self.rolling_buffer_enabled
        if "hybrid_uncertainty_routing" in raw and isinstance(
            raw["hybrid_uncertainty_routing"], bool
        ):
            self.hybrid_uncertainty_routing = raw["hybrid_uncertainty_routing"]
            applied["hybrid_uncertainty_routing"] = self.hybrid_uncertainty_routing
        if "local_llm_thinking_enabled" in raw and isinstance(
            raw["local_llm_thinking_enabled"], bool
        ):
            self.local_llm_thinking_enabled = raw["local_llm_thinking_enabled"]
            applied["local_llm_thinking_enabled"] = self.local_llm_thinking_enabled
        if (
            "local_llm_base_url" in raw
            and isinstance(raw["local_llm_base_url"], str)
            and raw["local_llm_base_url"].strip()
        ):
            self.local_llm_base_url = raw["local_llm_base_url"].strip()
            applied["local_llm_base_url"] = self.local_llm_base_url
        for key in _OPTIONAL_STR_PERSISTED_KEYS:
            if key in raw:
                value = raw[key]
                if value is None:
                    setattr(self, key, None)
                    applied[key] = None
                elif isinstance(value, str):
                    cleaned = value.strip()
                    normalized = cleaned if cleaned else None
                    setattr(self, key, normalized)
                    applied[key] = normalized
        if "smtp_port" in raw:
            value = raw["smtp_port"]
            if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 65535:
                self.smtp_port = value
                applied["smtp_port"] = self.smtp_port
        if "smtp_use_tls" in raw and isinstance(raw["smtp_use_tls"], bool):
            self.smtp_use_tls = raw["smtp_use_tls"]
            applied["smtp_use_tls"] = self.smtp_use_tls
        if "personal_dictionary" in raw:
            value = raw["personal_dictionary"]
            if value is None:
                self.personal_dictionary = ""
                applied["personal_dictionary"] = ""
            elif isinstance(value, str):
                self.personal_dictionary = value
                applied["personal_dictionary"] = value
        return applied

    def save_persisted_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        self.ensure_dirs()
        current: dict[str, Any] = {}
        if self.settings_file.exists():
            try:
                loaded = json.loads(self.settings_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    current = {k: loaded[k] for k in _PERSISTED_KEYS if k in loaded}
            except (OSError, json.JSONDecodeError):
                current = {}

        for key in _PERSISTED_KEYS:
            if key not in updates:
                continue
            value = updates[key]
            if key == "default_asr_engine":
                if value not in _VALID_ASR_ENGINES:
                    raise ValueError(f"Unsupported default_asr_engine: {value!r}")
                current[key] = value
                self.default_asr_engine = value
            elif key == "default_input_device":
                if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
                    raise ValueError(f"default_input_device must be int or None, got {value!r}")
                current[key] = value
                self.default_input_device = value
            elif key == "agy_model":
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"agy_model must be a non-empty string, got {value!r}")
                cleaned = value.strip()
                current[key] = cleaned
                self.agy_model = cleaned
            elif key == "default_refinement_provider":
                if value not in _VALID_REFINEMENT_PROVIDERS:
                    raise ValueError(f"Unsupported default_refinement_provider: {value!r}")
                current[key] = value
                self.default_refinement_provider = value
            elif key == "live_transcription_enabled":
                if not isinstance(value, bool):
                    raise ValueError(
                        f"live_transcription_enabled must be bool, got {value!r}"
                    )
                current[key] = value
                self.live_transcription_enabled = value
            elif key == "auto_discard_audio":
                if not isinstance(value, bool):
                    raise ValueError(
                        f"auto_discard_audio must be bool, got {value!r}"
                    )
                current[key] = value
                self.auto_discard_audio = value
            elif key == "auto_chunk_seconds":
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    raise ValueError(
                        f"auto_chunk_seconds must be a non-negative int, got {value!r}"
                    )
                current[key] = value
                self.auto_chunk_seconds = value
            elif key == "rolling_buffer_enabled":
                if not isinstance(value, bool):
                    raise ValueError(
                        f"rolling_buffer_enabled must be bool, got {value!r}"
                    )
                current[key] = value
                self.rolling_buffer_enabled = value
            elif key == "hybrid_uncertainty_routing":
                if not isinstance(value, bool):
                    raise ValueError(
                        f"hybrid_uncertainty_routing must be bool, got {value!r}"
                    )
                current[key] = value
                self.hybrid_uncertainty_routing = value
            elif key == "local_llm_thinking_enabled":
                if not isinstance(value, bool):
                    raise ValueError(
                        f"local_llm_thinking_enabled must be bool, got {value!r}"
                    )
                current[key] = value
                self.local_llm_thinking_enabled = value
            elif key == "local_llm_base_url":
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"local_llm_base_url must be a non-empty string, got {value!r}"
                    )
                cleaned = value.strip()
                current[key] = cleaned
                self.local_llm_base_url = cleaned
            elif key in _OPTIONAL_STR_PERSISTED_KEYS:
                if value is None:
                    current[key] = None
                    setattr(self, key, None)
                elif isinstance(value, str):
                    cleaned = value.strip()
                    normalized = cleaned if cleaned else None
                    current[key] = normalized
                    setattr(self, key, normalized)
                else:
                    raise ValueError(
                        f"{key} must be str or None, got {value!r}"
                    )
            elif key == "smtp_port":
                if not isinstance(value, int) or isinstance(value, bool) or not (1 <= value <= 65535):
                    raise ValueError(
                        f"smtp_port must be an int between 1 and 65535, got {value!r}"
                    )
                current[key] = value
                self.smtp_port = value
            elif key == "smtp_use_tls":
                if not isinstance(value, bool):
                    raise ValueError(f"smtp_use_tls must be bool, got {value!r}")
                current[key] = value
                self.smtp_use_tls = value
            elif key == "personal_dictionary":
                if value is None:
                    current[key] = ""
                    self.personal_dictionary = ""
                elif isinstance(value, str):
                    current[key] = value
                    self.personal_dictionary = value
                else:
                    raise ValueError(
                        f"personal_dictionary must be str or None, got {value!r}"
                    )

        persisted_snapshot = {
            "default_asr_engine": current.get("default_asr_engine", self.default_asr_engine),
            "default_input_device": current.get("default_input_device", self.default_input_device),
            "agy_model": current.get("agy_model", self.agy_model),
            "default_refinement_provider": current.get(
                "default_refinement_provider", self.default_refinement_provider
            ),
            "live_transcription_enabled": current.get(
                "live_transcription_enabled", self.live_transcription_enabled
            ),
            "auto_discard_audio": current.get(
                "auto_discard_audio", self.auto_discard_audio
            ),
            "auto_chunk_seconds": current.get(
                "auto_chunk_seconds", self.auto_chunk_seconds
            ),
            "rolling_buffer_enabled": current.get(
                "rolling_buffer_enabled", self.rolling_buffer_enabled
            ),
            "hybrid_uncertainty_routing": current.get(
                "hybrid_uncertainty_routing", self.hybrid_uncertainty_routing
            ),
            "local_llm_base_url": current.get("local_llm_base_url", self.local_llm_base_url),
            "local_llm_model": current.get("local_llm_model", self.local_llm_model),
            "local_llm_thinking_enabled": current.get(
                "local_llm_thinking_enabled", self.local_llm_thinking_enabled
            ),
            "smtp_host": current.get("smtp_host", self.smtp_host),
            "smtp_port": current.get("smtp_port", self.smtp_port),
            "smtp_username": current.get("smtp_username", self.smtp_username),
            "smtp_from_email": current.get("smtp_from_email", self.smtp_from_email),
            "smtp_use_tls": current.get("smtp_use_tls", self.smtp_use_tls),
            "default_email_to": current.get("default_email_to", self.default_email_to),
            "personal_dictionary": current.get(
                "personal_dictionary", self.personal_dictionary
            ),
        }
        self.settings_file.write_text(
            json.dumps(persisted_snapshot, indent=2) + "\n",
            encoding="utf-8",
        )
        return persisted_snapshot


def get_settings() -> Settings:
    settings = Settings()
    settings.load_persisted_settings()
    return settings
