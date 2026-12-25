import {
  Capacitor,
  registerPlugin,
  type PluginListenerHandle,
} from "@capacitor/core";
import type { httpApi } from "./httpClient";
import type {
  ActiveRecordingState,
  AppleSpeechStatus,
  AsrEngine,
  AudioDevice,
  EarlybirdModelStatus,
  EmailExportRequest,
  EmailExportResponse,
  ExportVersion,
  GlobalWsEvent,
  GoogleAuthStatus,
  GoogleModelsResponse,
  HealthData,
  LocalGGUFStatus,
  OllamaModelsResponse,
  PauseResumeResult,
  RecordingDetail,
  RecordingSummary,
  RefinementPromptResponse,
  RefinementProvider,
  RefreshStatesResponse,
  SettingsData,
  SettingsUpdate,
  SpectrogramData,
  SplitResponse,
  WsEvent,
} from "./types";

interface SpectrogramBinaryPayload {
  sample_rate: number;
  hop_length: number;
  n_mels: number;
  n_frames: number;
  duration_ms: number;
  frame_ms: number;
  data_base64: string;
}

type RecordingEventPayload = WsEvent & { recording_id?: string };

interface OpenPlaudNativeBridge {
  health(): Promise<HealthData>;
  listDevices(): Promise<{ devices: AudioDevice[] }>;
  getSettings(): Promise<SettingsData>;
  updateSettings(updates: SettingsUpdate): Promise<SettingsData>;
  getGoogleAuthStatus(): Promise<GoogleAuthStatus>;
  listGoogleModels(): Promise<GoogleModelsResponse>;
  listOllamaModels(): Promise<OllamaModelsResponse>;
  getRefinementPrompt(): Promise<RefinementPromptResponse>;
  listRecordings(params: {
    q?: string;
    include_archived?: boolean;
  }): Promise<{ recordings: RecordingSummary[] }>;
  getRecording(params: { id: string }): Promise<RecordingDetail>;
  startRecording(params: {
    title?: string;
    engine?: AsrEngine;
    device_index?: number | null;
  }): Promise<RecordingDetail>;
  stopRecording(params: { id: string }): Promise<RecordingDetail>;
  pauseRecording(params: { id: string }): Promise<{
    id?: string;
    recording_id?: string;
    is_paused: boolean;
    elapsed_ms: number;
    part_index?: number;
  }>;
  resumeRecording(params: { id: string }): Promise<{
    id?: string;
    recording_id?: string;
    is_paused: boolean;
    elapsed_ms: number;
    part_index?: number;
  }>;
  commitRollingBuffer(params?: {
    title?: string;
    engine?: AsrEngine;
  }): Promise<RecordingDetail>;
  getActiveRecordingState(): Promise<ActiveRecordingState>;
  importRecording(params: {
    filename: string;
    mime_type: string;
    data_base64: string;
    title?: string;
    engine?: AsrEngine;
    sync?: boolean;
  }): Promise<RecordingDetail>;
  retranscribeRecording(params: {
    id: string;
    engine?: AsrEngine;
  }): Promise<RecordingDetail>;
  updateRecording(params: {
    id: string;
    title?: string;
    archived?: boolean;
    active_revision_id?: string | null;
  }): Promise<RecordingDetail>;
  deleteRecording(params: {
    id: string;
  }): Promise<{ deleted: boolean; id: string }>;
  refreshRecordingStates(): Promise<RefreshStatesResponse>;
  fetchExportTxt(params: {
    id: string;
    version: ExportVersion;
    include_timestamps: boolean;
  }): Promise<{ filename: string; text: string }>;
  shareExportTxt(params: {
    id: string;
    version: ExportVersion;
    include_timestamps: boolean;
  }): Promise<{ shared: boolean }>;
  downloadSpeechModel(params?: {
    engine?: "apple_speech" | "apple_dictation";
  }): Promise<AppleSpeechStatus>;
  downloadEarlybirdModel(): Promise<EarlybirdModelStatus>;
  deleteEarlybirdModel(): Promise<EarlybirdModelStatus>;
  downloadLocalLlmModel(params?: {
    source?: string;
    resume?: boolean;
  }): Promise<LocalGGUFStatus>;
  cancelLocalLlmDownload(): Promise<LocalGGUFStatus>;
  importLocalLlmModel(): Promise<LocalGGUFStatus>;
  deleteLocalLlmModel(params: { id: string }): Promise<LocalGGUFStatus>;
  sendExportEmail(
    params: { id: string } & EmailExportRequest,
  ): Promise<EmailExportResponse>;
  fetchSpectrogram(params: { id: string }): Promise<SpectrogramBinaryPayload>;
  manualEdit(params: {
    id: string;
    segment_edits: Record<string, string>;
  }): Promise<RecordingDetail>;
  refine(params: {
    id: string;
    provider?: RefinementProvider;
  }): Promise<RecordingDetail>;
  splitRecording(params: {
    id: string;
    split_ms: number;
    smart_snap?: boolean;
    keep_original?: boolean;
  }): Promise<SplitResponse>;
  stitchRecordings(params: {
    recording_ids: string[];
    title?: string;
    trim_dead_air?: boolean;
    pause_gap_ms?: number;
    fade_ms?: number;
    normalize_loudness?: boolean;
  }): Promise<RecordingDetail>;
  addListener(
    eventName: "recordingEvent",
    listenerFunc: (event: RecordingEventPayload) => void,
  ): Promise<PluginListenerHandle>;
  addListener(
    eventName: "globalEvent",
    listenerFunc: (event: GlobalWsEvent) => void,
  ): Promise<PluginListenerHandle>;
}

const native = registerPlugin<OpenPlaudNativeBridge>("OpenPlaudNative");

const audioPathCache = new Map<string, string>();

function cacheRecordingAudio(detail: RecordingDetail): RecordingDetail {
  if (!detail.has_audio || !detail.audio_asset || !detail.audio_asset.file_path) {
    audioPathCache.delete(detail.id);
  } else {
    audioPathCache.set(detail.id, detail.audio_asset.file_path);
  }
  return detail;
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  const chunks: string[] = [];
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    chunks.push(String.fromCharCode(...slice));
  }
  return btoa(chunks.join(""));
}

function base64ToUint8Array(base64: string): Uint8Array {
  const binary = atob(base64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

export const iosNativeApi: typeof httpApi = {
  health(): Promise<HealthData> {
    return native.health();
  },

  async listDevices(): Promise<AudioDevice[]> {
    const res = await native.listDevices();
    return res.devices;
  },

  getSettings(): Promise<SettingsData> {
    return native.getSettings();
  },

  updateSettings(updates: SettingsUpdate): Promise<SettingsData> {
    const payload: SettingsUpdate = {};
    if (Object.prototype.hasOwnProperty.call(updates, "default_asr_engine")) {
      payload.default_asr_engine = updates.default_asr_engine;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "default_refinement_provider")) {
      payload.default_refinement_provider = updates.default_refinement_provider;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "default_input_device")) {
      payload.default_input_device = updates.default_input_device;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "agy_model")) {
      payload.agy_model = updates.agy_model;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "live_transcription_enabled")) {
      payload.live_transcription_enabled = updates.live_transcription_enabled;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "auto_discard_audio")) {
      payload.auto_discard_audio = updates.auto_discard_audio;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "auto_chunk_seconds")) {
      payload.auto_chunk_seconds = updates.auto_chunk_seconds;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "rolling_buffer_enabled")) {
      payload.rolling_buffer_enabled = updates.rolling_buffer_enabled;
    }
    if (
      Object.prototype.hasOwnProperty.call(updates, "hybrid_uncertainty_routing")
    ) {
      payload.hybrid_uncertainty_routing = updates.hybrid_uncertainty_routing;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "use_bluetooth_mic")) {
      payload.use_bluetooth_mic = updates.use_bluetooth_mic;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "personal_dictionary")) {
      payload.personal_dictionary = updates.personal_dictionary;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "local_llm_base_url")) {
      payload.local_llm_base_url = updates.local_llm_base_url;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "local_llm_model")) {
      payload.local_llm_model = updates.local_llm_model;
    }
    if (
      Object.prototype.hasOwnProperty.call(updates, "local_llm_thinking_enabled")
    ) {
      payload.local_llm_thinking_enabled = updates.local_llm_thinking_enabled;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "smtp_host")) {
      payload.smtp_host = updates.smtp_host;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "smtp_port")) {
      payload.smtp_port = updates.smtp_port;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "smtp_username")) {
      payload.smtp_username = updates.smtp_username;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "smtp_from_email")) {
      payload.smtp_from_email = updates.smtp_from_email;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "smtp_use_tls")) {
      payload.smtp_use_tls = updates.smtp_use_tls;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "default_email_to")) {
      payload.default_email_to = updates.default_email_to;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "smtp_password")) {
      payload.smtp_password = updates.smtp_password;
    }
    return native.updateSettings(payload);
  },

  getGoogleAuthStatus(): Promise<GoogleAuthStatus> {
    return native.getGoogleAuthStatus();
  },

  listGoogleModels(): Promise<GoogleModelsResponse> {
    return native.listGoogleModels();
  },

  listOllamaModels(): Promise<OllamaModelsResponse> {
    return native.listOllamaModels();
  },

  getRefinementPrompt(): Promise<RefinementPromptResponse> {
    return native.getRefinementPrompt();
  },

  async listRecordings(q?: string, includeArchived = false): Promise<RecordingSummary[]> {
    const res = await native.listRecordings({
      q: q !== undefined && q.trim() !== "" ? q : undefined,
      include_archived: includeArchived,
    });
    return res.recordings;
  },

  async getRecording(id: string): Promise<RecordingDetail> {
    return cacheRecordingAudio(await native.getRecording({ id }));
  },

  async startRecording(params?: {
    title?: string;
    engine?: AsrEngine;
    device_index?: number | null;
  }): Promise<RecordingDetail> {
    return cacheRecordingAudio(await native.startRecording(params ?? {}));
  },

  async stopRecording(id: string): Promise<RecordingDetail> {
    return cacheRecordingAudio(await native.stopRecording({ id }));
  },

  async pauseRecording(id: string): Promise<PauseResumeResult> {
    const res = await native.pauseRecording({ id });
    return {
      id: res.id ?? res.recording_id ?? id,
      is_paused: res.is_paused,
      elapsed_ms: res.elapsed_ms,
    };
  },

  async resumeRecording(id: string): Promise<PauseResumeResult> {
    const res = await native.resumeRecording({ id });
    return {
      id: res.id ?? res.recording_id ?? id,
      is_paused: res.is_paused,
      elapsed_ms: res.elapsed_ms,
    };
  },

  async commitRollingBuffer(): Promise<RecordingDetail> {
    return cacheRecordingAudio(await native.commitRollingBuffer({}));
  },

  getActiveRecordingState(): Promise<ActiveRecordingState> {
    return native.getActiveRecordingState();
  },

  async importRecording(
    file: File,
    opts?: { title?: string; engine?: AsrEngine; sync?: boolean },
  ): Promise<RecordingDetail> {
    const buffer = await file.arrayBuffer();
    const data_base64 = arrayBufferToBase64(buffer);
    return cacheRecordingAudio(
      await native.importRecording({
        filename: file.name || "recording.m4a",
        mime_type: file.type || "application/octet-stream",
        data_base64,
        title: opts?.title,
        engine: opts?.engine,
        sync: opts?.sync,
      }),
    );
  },

  async retranscribeRecording(id: string, engine?: AsrEngine): Promise<RecordingDetail> {
    return cacheRecordingAudio(
      await native.retranscribeRecording({
        id,
        engine,
      }),
    );
  },

  async updateRecording(
    id: string,
    patch: { title?: string; archived?: boolean; active_revision_id?: string | null },
  ): Promise<RecordingDetail> {
    const payload: {
      id: string;
      title?: string;
      archived?: boolean;
      active_revision_id?: string | null;
    } = { id };
    if (Object.prototype.hasOwnProperty.call(patch, "title")) {
      payload.title = patch.title;
    }
    if (Object.prototype.hasOwnProperty.call(patch, "archived")) {
      payload.archived = patch.archived;
    }
    if (Object.prototype.hasOwnProperty.call(patch, "active_revision_id")) {
      payload.active_revision_id = patch.active_revision_id;
    }
    return cacheRecordingAudio(await native.updateRecording(payload));
  },

  async deleteRecording(id: string): Promise<{ deleted: boolean; id: string }> {
    audioPathCache.delete(id);
    return native.deleteRecording({ id });
  },

  async refreshRecordingStates(): Promise<RefreshStatesResponse> {
    const res = await native.refreshRecordingStates();
    for (const rec of res.recordings) {
      if (!rec.has_audio) {
        audioPathCache.delete(rec.id);
      }
    }
    return res;
  },

  audioUrl(id: string): string {
    const cachedPath = audioPathCache.get(id);
    return cachedPath ? Capacitor.convertFileSrc(cachedPath) : "";
  },

  exportTxtUrl(
    _id: string,
    _opts?: { version?: ExportVersion; includeTimestamps?: boolean },
  ): string {
    return "";
  },

  fetchExportTxt(
    id: string,
    opts?: { version?: ExportVersion; includeTimestamps?: boolean },
  ): Promise<{ filename: string; text: string }> {
    return native.fetchExportTxt({
      id,
      version: opts?.version ?? "active",
      include_timestamps: Boolean(opts?.includeTimestamps),
    });
  },

  shareExportTxt(
    id: string,
    opts?: { version?: ExportVersion; includeTimestamps?: boolean },
  ): Promise<{ shared: boolean }> {
    return native.shareExportTxt({
      id,
      version: opts?.version ?? "active",
      include_timestamps: Boolean(opts?.includeTimestamps),
    });
  },

  downloadSpeechModel(
    engine?: "apple_speech" | "apple_dictation",
  ): Promise<AppleSpeechStatus> {
    return native.downloadSpeechModel(engine ? { engine } : {});
  },

  downloadEarlybirdModel(): Promise<EarlybirdModelStatus> {
    return native.downloadEarlybirdModel();
  },

  deleteEarlybirdModel(): Promise<EarlybirdModelStatus> {
    return native.deleteEarlybirdModel();
  },

  downloadLocalLlmModel(params?: {
    source?: string;
    resume?: boolean;
  }): Promise<LocalGGUFStatus> {
    return native.downloadLocalLlmModel(params ?? {});
  },

  cancelLocalLlmDownload(): Promise<LocalGGUFStatus> {
    return native.cancelLocalLlmDownload();
  },

  importLocalLlmModel(): Promise<LocalGGUFStatus> {
    return native.importLocalLlmModel();
  },

  deleteLocalLlmModel(id: string): Promise<LocalGGUFStatus> {
    return native.deleteLocalLlmModel({ id });
  },

  onLocalGgufProgress(onEvent: (status: LocalGGUFStatus) => void): () => void {
    let disposed = false;
    let handle: PluginListenerHandle | null = null;

    void native
      .addListener("globalEvent", (payload) => {
        if (disposed) return;
        if (payload && payload.type === "local_gguf_progress" && payload.status) {
          onEvent(payload.status);
        }
      })
      .then((listener) => {
        if (disposed) {
          void listener.remove();
        } else {
          handle = listener;
        }
      })
      .catch(() => {
        // Ignore listener registration errors if plugin bridge is unavailable.
      });

    return () => {
      disposed = true;
      if (handle) {
        const activeHandle = handle;
        handle = null;
        void activeHandle.remove();
      }
    };
  },

  sendExportEmail(
    id: string,
    payload: EmailExportRequest,
  ): Promise<EmailExportResponse> {
    return native.sendExportEmail({ id, ...payload });
  },

  async fetchSpectrogram(id: string): Promise<SpectrogramData> {
    const res = await native.fetchSpectrogram({ id });
    return {
      sampleRate: res.sample_rate,
      hopLength: res.hop_length,
      nMels: res.n_mels,
      nFrames: res.n_frames,
      durationMs: res.duration_ms,
      frameMs: res.frame_ms,
      data: base64ToUint8Array(res.data_base64),
    };
  },

  async manualEdit(id: string, segmentEdits: Record<string, string>): Promise<RecordingDetail> {
    return cacheRecordingAudio(
      await native.manualEdit({
        id,
        segment_edits: segmentEdits,
      }),
    );
  },

  async refine(id: string, provider?: RefinementProvider): Promise<RecordingDetail> {
    return cacheRecordingAudio(
      await native.refine({
        id,
        provider,
      }),
    );
  },

  async splitRecording(
    id: string,
    body: { split_ms: number; smart_snap?: boolean; keep_original?: boolean },
  ): Promise<SplitResponse> {
    const res = await native.splitRecording({ id, ...body });
    cacheRecordingAudio(res.part1);
    cacheRecordingAudio(res.part2);
    return res;
  },

  async stitchRecordings(body: {
    recording_ids: string[];
    title?: string;
    trim_dead_air?: boolean;
    pause_gap_ms?: number;
    fade_ms?: number;
    normalize_loudness?: boolean;
  }): Promise<RecordingDetail> {
    return cacheRecordingAudio(await native.stitchRecordings(body));
  },

  connectRecordingWs(
    id: string,
    onEvent: (ev: WsEvent) => void,
    _onClose?: () => void,
  ): () => void {
    let disposed = false;
    let handle: PluginListenerHandle | null = null;

    void native
      .addListener("recordingEvent", (payload) => {
        if (disposed) return;
        if (payload.recording_id !== undefined && payload.recording_id !== id) {
          return;
        }
        onEvent(payload);
      })
      .then((listener) => {
        if (disposed) {
          void listener.remove();
        } else {
          handle = listener;
        }
      })
      .catch(() => {
        // Ignore listener registration errors if plugin bridge is unavailable.
      });

    return () => {
      disposed = true;
      if (handle) {
        const activeHandle = handle;
        handle = null;
        void activeHandle.remove();
      }
    };
  },

  connectGlobalEventsWs(
    onEvent: (ev: Extract<GlobalWsEvent, { type: "recording_updated" }>) => void,
    _onClose?: () => void,
  ): () => void {
    let disposed = false;
    let handle: PluginListenerHandle | null = null;

    void native
      .addListener("globalEvent", (payload) => {
        if (disposed) return;
        if (payload && payload.type === "recording_updated") {
          onEvent(payload);
        }
      })
      .then((listener) => {
        if (disposed) {
          void listener.remove();
        } else {
          handle = listener;
        }
      })
      .catch(() => {
        // Ignore listener registration errors if plugin bridge is unavailable.
      });

    return () => {
      disposed = true;
      if (handle) {
        const activeHandle = handle;
        handle = null;
        void activeHandle.remove();
      }
    };
  },
};
