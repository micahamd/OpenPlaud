"""Pydantic v2 request and response schemas for the OpenPlaud REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

AsrEngineLiteral = Literal["earlybird", "google_agy"]
RefinementProviderLiteral = Literal["stub", "google_agy", "local_llm"]


class SettingsUpdateRequest(BaseModel):
    default_asr_engine: AsrEngineLiteral | None = None
    default_input_device: int | None = None
    agy_model: str | None = None
    default_refinement_provider: RefinementProviderLiteral | None = None
    live_transcription_enabled: bool | None = None
    auto_discard_audio: bool | None = None
    auto_chunk_seconds: int | None = Field(default=None, ge=0)
    rolling_buffer_enabled: bool | None = None
    hybrid_uncertainty_routing: bool | None = None
    local_llm_base_url: str | None = None
    local_llm_model: str | None = None
    local_llm_thinking_enabled: bool | None = None
    smtp_host: str | None = None
    smtp_port: int | None = None
    smtp_username: str | None = None
    smtp_from_email: str | None = None
    smtp_use_tls: bool | None = None
    default_email_to: str | None = None
    personal_dictionary: str | None = None


class StartRecordingRequest(BaseModel):
    title: str | None = None
    engine: AsrEngineLiteral | None = None
    device_index: int | None = None


class RetranscribeRequest(BaseModel):
    engine: AsrEngineLiteral | None = None


class UpdateRecordingRequest(BaseModel):
    title: str | None = None
    archived: bool | None = None
    active_revision_id: str | None = None


class ManualEditRequest(BaseModel):
    segment_edits: dict[str, str]


class RefineRequest(BaseModel):
    provider: RefinementProviderLiteral | None = None


class SplitRequest(BaseModel):
    split_ms: int
    smart_snap: bool = True
    keep_original: bool = True


class StitchRequest(BaseModel):
    recording_ids: list[str]
    title: str | None = None
    trim_dead_air: bool = True
    pause_gap_ms: int = Field(default=500, ge=0)
    fade_ms: int = Field(default=25, ge=0)
    normalize_loudness: bool = True


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "0.1.0"


class PauseResumeResponse(BaseModel):
    id: str
    is_paused: bool
    elapsed_ms: int


class DevicesResponse(BaseModel):
    devices: list[dict[str, Any]]


class SettingsResponse(BaseModel):
    default_asr_engine: AsrEngineLiteral
    default_input_device: int | None
    agy_model: str
    default_refinement_provider: RefinementProviderLiteral
    live_transcription_enabled: bool
    auto_discard_audio: bool
    auto_chunk_seconds: int = 480
    rolling_buffer_enabled: bool = False
    hybrid_uncertainty_routing: bool = True
    local_llm_base_url: str
    local_llm_model: str | None = None
    local_llm_thinking_enabled: bool = False
    smtp_host: str | None = None
    smtp_port: int
    smtp_username: str | None = None
    smtp_from_email: str | None = None
    smtp_use_tls: bool
    default_email_to: str | None = None
    personal_dictionary: str = ""
    smtp_password_configured: bool
    smtp_configured: bool
    agy_executable: str | None = None
    ffmpeg_executable: str | None = None
    vad_min_silence_ms: int
    vad_speech_pad_ms: int
    vad_max_segment_ms: int
    polish_prompt_summary: str


class GoogleModelsResponse(BaseModel):
    available: bool
    models: list[dict[str, Any]]
    default_model: str
    error: str | None = None


class OllamaModelsResponse(BaseModel):
    running: bool
    source: str
    base_url: str
    models: list[dict[str, Any]]
    error: str | None = None


class RefinementPromptResponse(BaseModel):
    prompt_version: str
    summary: str


class GoogleAuthStatusResponse(BaseModel):
    available: bool
    authenticated: bool
    executable: str | None = None
    model: str
    model_available: bool
    quota_summary: str


class RecordingsListResponse(BaseModel):
    recordings: list[dict[str, Any]]


class RefreshStatesResponse(BaseModel):
    auto_discard_audio: bool
    discarded_count: int
    remaining_with_audio: int
    recordings: list[dict[str, Any]]


class SpectrogramMetaResponse(BaseModel):
    spec_path: str | None = None
    sample_rate: int
    hop_length: int
    n_mels: int
    n_frames: int
    duration_ms: int
    frame_ms: float


class SplitResponse(BaseModel):
    effective_split_ms: int
    split_sample: int
    boundary_repolish_suggested: bool
    part1: dict[str, Any]
    part2: dict[str, Any]


class EmailExportRequest(BaseModel):
    to_email: str | None = None
    subject: str | None = None
    version: Literal["active", "raw"] = "active"
    include_timestamps: bool = False
    attach_txt: bool = False


class EmailExportResponse(BaseModel):
    sent: bool
    to_email: str
    subject: str
    bytes_sent: int
    attached_filename: str | None = None
