export type AsrEngine =
  | "earlybird"
  | "google_agy"
  | "apple_speech"
  | "apple_dictation";

export type RefinementProvider =
  | "google_agy"
  | "stub"
  | "local_llm"
  | "apple_foundation";

export type RevisionProvider =
  | "stub"
  | "google_agy"
  | "local_llm"
  | "apple_foundation"
  | "manual";

export interface AppleSpeechStatus {
  available: boolean;
  installed: boolean;
  locale: string;
  message: string;
}

export interface AppleFoundationStatus {
  available: boolean;
  reason: string;
}

export interface EarlybirdModelStatus {
  available: boolean;
  installed: boolean;
  size_bytes: number;
  message: string;
}

export interface LocalGGUFModelInfo {
  id: string;
  display_name: string;
  filename: string;
  source: string;
  size_bytes: number;
  sha256: string | null;
  added_at: string;
}

export interface LocalGGUFStatus {
  available: boolean;
  installed: boolean;
  active_model_id: string | null;
  models: LocalGGUFModelInfo[];
  preset_ref: string;
  preset_size_bytes: number;
  download_state:
    | "idle"
    | "resolving"
    | "downloading"
    | "verifying"
    | "ready"
    | "error"
    | "cancelled";
  download_target: string | null;
  download_progress: number;
  bytes_written: number;
  total_bytes: number;
  has_resume_data: boolean;
  message: string;
  error: string | null;
}

export interface ActiveRecordingState {
  recording_id: string | null;
  is_paused: boolean;
  elapsed_ms: number;
  part_index: number;
  rolling_buffer_armed: boolean;
  rolling_buffer_ms: number;
}

export interface PauseResumeResult {
  id: string;
  is_paused: boolean;
  elapsed_ms: number;
}

export type RecordingStatus = "recording" | "transcribing" | "ready" | "error";

export type TimingSource = "earlybird_stream" | "vad_interpolated";

export interface HealthData {
  status: string;
  version: string;
}

export interface AudioDevice {
  index: number;
  name: string;
  max_input_channels: number;
  default_samplerate: number;
  is_default: boolean;
}

export interface SettingsData {
  default_asr_engine: AsrEngine;
  default_refinement_provider: RefinementProvider;
  default_input_device: number | null;
  agy_model: string;
  agy_executable: string | null;
  ffmpeg_executable: string | null;
  vad_min_silence_ms: number;
  vad_speech_pad_ms: number;
  vad_max_segment_ms: number;
  live_transcription_enabled: boolean;
  auto_discard_audio: boolean;
  auto_chunk_seconds?: number;
  rolling_buffer_enabled?: boolean;
  hybrid_uncertainty_routing?: boolean;
  use_bluetooth_mic?: boolean;
  personal_dictionary?: string;
  local_llm_base_url: string;
  local_llm_model: string | null;
  local_llm_thinking_enabled?: boolean;
  smtp_host: string | null;
  smtp_port: number;
  smtp_username: string | null;
  smtp_from_email: string | null;
  smtp_use_tls: boolean;
  default_email_to: string | null;
  smtp_password_configured: boolean;
  smtp_configured: boolean;
  polish_prompt_summary?: string;
  apple_speech_status?: AppleSpeechStatus;
  apple_dictation_status?: AppleSpeechStatus;
  apple_foundation_status?: AppleFoundationStatus;
  earlybird_status?: EarlybirdModelStatus;
  local_gguf_status?: LocalGGUFStatus;
}

export interface ModelOption {
  id: string;
  label: string;
  size_bytes?: number;
  is_embedding?: boolean;
}

export interface GoogleModelsResponse {
  available: boolean;
  models: ModelOption[];
  default_model: string;
  error: string | null;
}

export interface OllamaModelsResponse {
  running: boolean;
  source: string;
  base_url: string;
  models: ModelOption[];
  error: string | null;
}

export interface RefinementPromptResponse {
  prompt_version: string;
  prompt_summary: string;
}

export type GlobalWsEvent =
  | {
      type: "recording_updated";
      recording_id: string;
      status: string;
    }
  | {
      type: "local_gguf_progress";
      status: LocalGGUFStatus;
    };

export interface SettingsUpdate {
  default_asr_engine?: AsrEngine;
  default_refinement_provider?: RefinementProvider;
  default_input_device?: number | null;
  agy_model?: string;
  live_transcription_enabled?: boolean;
  auto_discard_audio?: boolean;
  auto_chunk_seconds?: number;
  rolling_buffer_enabled?: boolean;
  hybrid_uncertainty_routing?: boolean;
  use_bluetooth_mic?: boolean;
  personal_dictionary?: string;
  local_llm_base_url?: string;
  local_llm_model?: string | null;
  local_llm_thinking_enabled?: boolean;
  smtp_host?: string | null;
  smtp_port?: number;
  smtp_username?: string | null;
  smtp_from_email?: string | null;
  smtp_use_tls?: boolean;
  default_email_to?: string | null;
  smtp_password?: string | null;
}

export type ExportVersion = "active" | "raw";

export interface EmailExportRequest {
  to_email?: string | null;
  subject?: string | null;
  version?: ExportVersion;
  include_timestamps?: boolean;
  attach_txt?: boolean;
}

export interface EmailExportResponse {
  sent: boolean;
  to_email: string;
  subject: string;
  bytes_sent: number;
  attached_filename: string | null;
}

export interface GoogleAuthStatus {
  available: boolean;
  authenticated: boolean;
  executable: string | null;
  model: string;
  model_available: boolean;
  quota_summary: string;
}

export interface AudioAsset {
  id: string;
  file_path: string;
  sample_rate: number;
  channels: number;
  duration_ms: number;
  sha256: string;
  created_at: string;
}

export interface RecordingClip {
  id: string;
  recording_id: string;
  order_index: number;
  source_asset_id: string;
  source_start_ms: number;
  source_end_ms: number;
  timeline_start_ms: number;
  timeline_end_ms: number;
  source_recording_id: string | null;
}

export interface TranscriptWord {
  id: string;
  segment_id: string;
  recording_id: string;
  order_index: number;
  word: string;
  start_ms: number;
  end_ms: number;
  confidence: number;
  timing_source: TimingSource;
}

export interface TranscriptSegment {
  id: string;
  recording_id: string;
  clip_id: string;
  order_index: number;
  start_ms: number;
  end_ms: number;
  raw_text: string;
  pause_before_ms: number;
  words: TranscriptWord[];
}

export interface RefinementRevision {
  id: string;
  recording_id: string;
  provider: RevisionProvider;
  model_name: string;
  prompt_version: string;
  parent_revision_id: string | null;
  segment_map: Record<string, string>;
  segment_map_json: string;
  full_refined_text: string;
  retention_score: number;
  flagged_segment_ids: string[];
  flagged_segment_ids_json: string;
  created_at: string;
}

export interface RecordingSummary {
  id: string;
  title: string;
  status: RecordingStatus;
  transcription_engine: AsrEngine;
  active_audio_asset_id: string | null;
  active_revision_id: string | null;
  spectrogram_path?: string | null;
  has_audio: boolean;
  has_spectrogram: boolean;
  total_duration_ms: number;
  is_stitched: boolean;
  error_message: string | null;
  archived: boolean;
  created_at: string;
  updated_at: string;
  revision_count: number;
  active_provider: RevisionProvider | null;
  preview_text: string;
}

export interface RefreshStatesResponse {
  auto_discard_audio: boolean;
  discarded_count: number;
  remaining_with_audio: number;
  recordings: RecordingSummary[];
}

export interface RecordingDetail {
  id: string;
  title: string;
  status: RecordingStatus;
  transcription_engine: AsrEngine;
  active_audio_asset_id: string | null;
  active_revision_id: string | null;
  spectrogram_path?: string | null;
  has_audio: boolean;
  has_spectrogram: boolean;
  total_duration_ms: number;
  is_stitched: boolean;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  archived: boolean;
  audio_asset: AudioAsset | null;
  clips: RecordingClip[];
  segments: TranscriptSegment[];
  revisions: RefinementRevision[];
  active_revision: RefinementRevision | null;
  raw_text: string;
  active_text: string;
}

export interface SpectrogramMeta {
  spec_path: string | null;
  sample_rate: number;
  hop_length: number;
  n_mels: number;
  n_frames: number;
  duration_ms: number;
  frame_ms: number;
}

export interface SpectrogramData {
  sampleRate: number;
  hopLength: number;
  nMels: number;
  nFrames: number;
  durationMs: number;
  frameMs: number;
  data: Uint8Array;
}

export interface SplitResponse {
  effective_split_ms: number;
  split_sample: number;
  boundary_repolish_suggested: boolean;
  part1: RecordingDetail;
  part2: RecordingDetail;
}

export interface LivePartialWsEvent {
  type: "live_partial";
  utterance_index: number;
  committed: string[];
  partial_text: string;
  guess: string[];
}

export type WsEvent =
  | {
      type: "level";
      rms: number;
      peak: number;
      elapsed_ms: number;
      is_paused?: boolean;
    }
  | {
      type: "pause_state";
      is_paused: boolean;
      elapsed_ms: number;
      part_index?: number;
    }
  | {
      type: "chunk_rolled";
      completed_recording_id: string;
      new_recording_id: string;
      part_index: number;
    }
  | {
      type: "state_sync";
      elapsed_ms: number;
      is_paused: boolean;
      part_index: number;
    }
  | { type: "status"; status: RecordingStatus; segments_total: number }
  | LivePartialWsEvent
  | {
      type: "segment";
      index: number;
      total: number;
      text: string;
      start_ms: number;
      end_ms: number;
    }
  | { type: "ready"; recording_id: string }
  | { type: "error"; error: string };
