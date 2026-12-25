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
  SpectrogramMeta,
  SplitResponse,
  WsEvent,
} from "./types";

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function parseErrorDetail(res: Response): Promise<string> {
  const fallback = res.statusText || `Request failed (${res.status})`;
  try {
    const contentType = res.headers.get("content-type") ?? "";
    if (contentType.includes("application/json")) {
      const payload = (await res.json()) as { detail?: unknown; message?: unknown };
      if (typeof payload.detail === "string" && payload.detail.trim()) {
        return payload.detail;
      }
      if (Array.isArray(payload.detail) && payload.detail.length > 0) {
        return payload.detail
          .map((item) => {
            if (typeof item === "string") return item;
            if (item && typeof item === "object" && "msg" in item) {
              return String((item as { msg: unknown }).msg);
            }
            return JSON.stringify(item);
          })
          .join("; ");
      }
      if (typeof payload.message === "string" && payload.message.trim()) {
        return payload.message;
      }
      return fallback;
    }
    const text = (await res.text()).trim();
    return text || fallback;
  } catch {
    return fallback;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

function jsonInit(method: string, body?: unknown): RequestInit {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  return {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  };
}

function parsePositiveNumberHeader(headers: Headers, name: string): number {
  const raw = headers.get(name);
  if (raw === null || raw.trim() === "") return NaN;
  const num = Number(raw);
  return Number.isFinite(num) ? num : NaN;
}

function parseContentDispositionFilename(
  header: string | null,
  fallback: string,
): string {
  if (!header) return fallback;

  const utf8Match = /filename\*\s*=\s*UTF-8''([^;\r\n]+)/i.exec(header);
  if (utf8Match && utf8Match[1]) {
    try {
      const decoded = decodeURIComponent(utf8Match[1].trim().replace(/^"|"$/g, ""));
      if (decoded) return decoded;
    } catch {
      // Ignore malformed percent-encoding and try standard filename=.
    }
  }

  const quotedMatch = /filename\s*=\s*"([^"]+)"/i.exec(header);
  if (quotedMatch && quotedMatch[1]?.trim()) {
    return quotedMatch[1].trim();
  }

  const unquotedMatch = /filename\s*=\s*([^;\r\n]+)/i.exec(header);
  if (unquotedMatch && unquotedMatch[1]?.trim()) {
    return unquotedMatch[1].trim().replace(/^"|"$/g, "") || fallback;
  }

  return fallback;
}

function buildExportTxtUrl(
  id: string,
  opts?: { version?: ExportVersion; includeTimestamps?: boolean },
): string {
  const params = new URLSearchParams();
  params.set("version", opts?.version ?? "active");
  params.set("include_timestamps", opts?.includeTimestamps ? "true" : "false");
  return `/api/recordings/${encodeURIComponent(id)}/export/txt?${params.toString()}`;
}

export const httpApi = {
  health(): Promise<HealthData> {
    return requestJson<HealthData>("/api/health");
  },

  async listDevices(): Promise<AudioDevice[]> {
    const res = await requestJson<{ devices: AudioDevice[] }>("/api/devices");
    return res.devices;
  },

  getSettings(): Promise<SettingsData> {
    return requestJson<SettingsData>("/api/settings");
  },

  updateSettings(updates: SettingsUpdate): Promise<SettingsData> {
    const payload: Record<string, unknown> = {};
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
    return requestJson<SettingsData>("/api/settings", jsonInit("PATCH", payload));
  },

  getGoogleAuthStatus(): Promise<GoogleAuthStatus> {
    return requestJson<GoogleAuthStatus>("/api/auth/google/status");
  },

  listGoogleModels(): Promise<GoogleModelsResponse> {
    return requestJson<GoogleModelsResponse>("/api/models/google");
  },

  listOllamaModels(): Promise<OllamaModelsResponse> {
    return requestJson<OllamaModelsResponse>("/api/models/ollama");
  },

  getRefinementPrompt(): Promise<RefinementPromptResponse> {
    return requestJson<RefinementPromptResponse>("/api/refinement/prompt");
  },

  async listRecordings(q?: string, includeArchived = false): Promise<RecordingSummary[]> {
    const params = new URLSearchParams();
    if (q !== undefined && q.trim() !== "") {
      params.set("q", q);
    }
    if (includeArchived) {
      params.set("include_archived", "true");
    }
    const qs = params.toString();
    const url = qs ? `/api/recordings?${qs}` : "/api/recordings";
    const res = await requestJson<{ recordings: RecordingSummary[] }>(url);
    return res.recordings;
  },

  getRecording(id: string): Promise<RecordingDetail> {
    return requestJson<RecordingDetail>(`/api/recordings/${encodeURIComponent(id)}`);
  },

  startRecording(params?: {
    title?: string;
    engine?: AsrEngine;
    device_index?: number | null;
  }): Promise<RecordingDetail> {
    return requestJson<RecordingDetail>(
      "/api/recordings/start",
      jsonInit("POST", params ?? {}),
    );
  },

  stopRecording(id: string): Promise<RecordingDetail> {
    return requestJson<RecordingDetail>(
      `/api/recordings/${encodeURIComponent(id)}/stop`,
      { method: "POST" },
    );
  },

  pauseRecording(id: string): Promise<PauseResumeResult> {
    return requestJson<PauseResumeResult>(
      `/api/recordings/${encodeURIComponent(id)}/pause`,
      { method: "POST" },
    );
  },

  resumeRecording(id: string): Promise<PauseResumeResult> {
    return requestJson<PauseResumeResult>(
      `/api/recordings/${encodeURIComponent(id)}/resume`,
      { method: "POST" },
    );
  },

  async commitRollingBuffer(): Promise<RecordingDetail> {
    throw new Error("Rolling buffer is available on iOS.");
  },

  async getActiveRecordingState(): Promise<ActiveRecordingState> {
    return {
      recording_id: null,
      is_paused: false,
      elapsed_ms: 0,
      part_index: 0,
      rolling_buffer_armed: false,
      rolling_buffer_ms: 0,
    };
  },

  importRecording(
    file: File,
    opts?: { title?: string; engine?: AsrEngine; sync?: boolean },
  ): Promise<RecordingDetail> {
    const form = new FormData();
    form.append("file", file);
    if (opts?.title !== undefined) {
      form.append("title", opts.title);
    }
    if (opts?.engine !== undefined) {
      form.append("engine", opts.engine);
    }
    const params = new URLSearchParams();
    if (opts?.sync) {
      params.set("sync", "true");
    }
    const qs = params.toString();
    const url = qs ? `/api/recordings/import?${qs}` : "/api/recordings/import";
    return requestJson<RecordingDetail>(url, { method: "POST", body: form });
  },

  retranscribeRecording(id: string, engine?: AsrEngine): Promise<RecordingDetail> {
    return requestJson<RecordingDetail>(
      `/api/recordings/${encodeURIComponent(id)}/retranscribe`,
      jsonInit("POST", engine ? { engine } : {}),
    );
  },

  updateRecording(
    id: string,
    patch: { title?: string; archived?: boolean; active_revision_id?: string | null },
  ): Promise<RecordingDetail> {
    const payload: Record<string, unknown> = {};
    if (Object.prototype.hasOwnProperty.call(patch, "title")) {
      payload.title = patch.title;
    }
    if (Object.prototype.hasOwnProperty.call(patch, "archived")) {
      payload.archived = patch.archived;
    }
    if (Object.prototype.hasOwnProperty.call(patch, "active_revision_id")) {
      payload.active_revision_id = patch.active_revision_id;
    }
    return requestJson<RecordingDetail>(
      `/api/recordings/${encodeURIComponent(id)}`,
      jsonInit("PATCH", payload),
    );
  },

  deleteRecording(id: string): Promise<{ deleted: boolean; id: string }> {
    return requestJson<{ deleted: boolean; id: string }>(
      `/api/recordings/${encodeURIComponent(id)}`,
      { method: "DELETE" },
    );
  },

  refreshRecordingStates(): Promise<RefreshStatesResponse> {
    return requestJson<RefreshStatesResponse>(
      "/api/recordings/refresh-states",
      { method: "POST" },
    );
  },

  audioUrl(id: string): string {
    return `/api/recordings/${encodeURIComponent(id)}/audio`;
  },

  exportTxtUrl(
    id: string,
    opts?: { version?: ExportVersion; includeTimestamps?: boolean },
  ): string {
    return buildExportTxtUrl(id, opts);
  },

  async fetchExportTxt(
    id: string,
    opts?: { version?: ExportVersion; includeTimestamps?: boolean },
  ): Promise<{ filename: string; text: string }> {
    const res = await fetch(buildExportTxtUrl(id, opts));
    if (!res.ok) {
      const detail = await parseErrorDetail(res);
      throw new ApiError(res.status, detail);
    }
    const text = await res.text();
    const fallback = `${id.replace(/[^a-zA-Z0-9_-]/g, "_") || "transcript"}.txt`;
    const filename = parseContentDispositionFilename(
      res.headers.get("content-disposition"),
      fallback,
    );
    return { filename, text };
  },

  async shareExportTxt(
    id: string,
    opts?: { version?: ExportVersion; includeTimestamps?: boolean },
  ): Promise<{ shared: boolean }> {
    if (typeof document !== "undefined") {
      const link = document.createElement("a");
      link.href = buildExportTxtUrl(id, opts);
      link.download = `${id.replace(/[^a-zA-Z0-9_-]/g, "_") || "transcript"}.txt`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }
    return { shared: false };
  },

  async downloadSpeechModel(
    _engine?: "apple_speech" | "apple_dictation",
  ): Promise<AppleSpeechStatus> {
    throw new Error("Only available on iOS.");
  },

  async downloadEarlybirdModel(): Promise<EarlybirdModelStatus> {
    throw new Error("Managed automatically on Windows.");
  },

  async deleteEarlybirdModel(): Promise<EarlybirdModelStatus> {
    throw new Error("Managed automatically on Windows.");
  },

  async downloadLocalLlmModel(_params?: {
    source?: string;
    resume?: boolean;
  }): Promise<LocalGGUFStatus> {
    throw new Error("Local GGUF download is only available on iOS.");
  },

  async cancelLocalLlmDownload(): Promise<LocalGGUFStatus> {
    throw new Error("Local GGUF download is only available on iOS.");
  },

  async importLocalLlmModel(): Promise<LocalGGUFStatus> {
    throw new Error("Local GGUF import is only available on iOS.");
  },

  async deleteLocalLlmModel(_id: string): Promise<LocalGGUFStatus> {
    throw new Error("Local GGUF management is only available on iOS.");
  },

  onLocalGgufProgress(_onEvent: (status: LocalGGUFStatus) => void): () => void {
    return () => {};
  },

  sendExportEmail(
    id: string,
    payload: EmailExportRequest,
  ): Promise<EmailExportResponse> {
    return requestJson<EmailExportResponse>(
      `/api/recordings/${encodeURIComponent(id)}/export/email`,
      jsonInit("POST", payload),
    );
  },

  async fetchSpectrogram(id: string): Promise<SpectrogramData> {
    const encodedId = encodeURIComponent(id);
    const res = await fetch(`/api/recordings/${encodedId}/spectrogram/binary`);
    if (!res.ok) {
      const detail = await parseErrorDetail(res);
      throw new ApiError(res.status, detail);
    }

    let sampleRate = parsePositiveNumberHeader(res.headers, "X-Sample-Rate");
    let hopLength = parsePositiveNumberHeader(res.headers, "X-Hop-Length");
    let nMels = parsePositiveNumberHeader(res.headers, "X-N-Mels");
    let nFrames = parsePositiveNumberHeader(res.headers, "X-N-Frames");
    let durationMs = parsePositiveNumberHeader(res.headers, "X-Duration-Ms");
    let frameMs = parsePositiveNumberHeader(res.headers, "X-Frame-Ms");

    const buffer = await res.arrayBuffer();
    const data = new Uint8Array(buffer);

    if (
      Number.isNaN(sampleRate) ||
      Number.isNaN(hopLength) ||
      Number.isNaN(nMels) ||
      Number.isNaN(nFrames) ||
      Number.isNaN(durationMs) ||
      Number.isNaN(frameMs)
    ) {
      const meta = await requestJson<SpectrogramMeta>(
        `/api/recordings/${encodedId}/spectrogram`,
      );
      sampleRate = meta.sample_rate;
      hopLength = meta.hop_length;
      nMels = meta.n_mels;
      nFrames = meta.n_frames;
      durationMs = meta.duration_ms;
      frameMs = meta.frame_ms;
    }

    return {
      sampleRate,
      hopLength,
      nMels,
      nFrames,
      durationMs,
      frameMs,
      data,
    };
  },

  manualEdit(id: string, segmentEdits: Record<string, string>): Promise<RecordingDetail> {
    return requestJson<RecordingDetail>(
      `/api/recordings/${encodeURIComponent(id)}/manual-edit`,
      jsonInit("POST", { segment_edits: segmentEdits }),
    );
  },

  refine(id: string, provider?: RefinementProvider): Promise<RecordingDetail> {
    const body = provider !== undefined ? { provider } : {};
    return requestJson<RecordingDetail>(
      `/api/recordings/${encodeURIComponent(id)}/refine`,
      jsonInit("POST", body),
    );
  },

  splitRecording(
    id: string,
    body: { split_ms: number; smart_snap?: boolean; keep_original?: boolean },
  ): Promise<SplitResponse> {
    return requestJson<SplitResponse>(
      `/api/recordings/${encodeURIComponent(id)}/split`,
      jsonInit("POST", body),
    );
  },

  stitchRecordings(body: {
    recording_ids: string[];
    title?: string;
    trim_dead_air?: boolean;
    pause_gap_ms?: number;
    fade_ms?: number;
    normalize_loudness?: boolean;
  }): Promise<RecordingDetail> {
    return requestJson<RecordingDetail>(
      "/api/recordings/stitch",
      jsonInit("POST", body),
    );
  },

  connectRecordingWs(
    id: string,
    onEvent: (ev: WsEvent) => void,
    onClose?: () => void,
  ): () => void {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/recordings/${encodeURIComponent(id)}`;
    let closedByCaller = false;
    const socket = new WebSocket(wsUrl);

    socket.onmessage = (event) => {
      try {
        const parsed = JSON.parse(String(event.data)) as WsEvent;
        onEvent(parsed);
      } catch {
        // Ignore malformed event payloads
      }
    };

    socket.onclose = () => {
      if (!closedByCaller && onClose) {
        onClose();
      }
    };

    return () => {
      closedByCaller = true;
      if (
        socket.readyState === WebSocket.OPEN ||
        socket.readyState === WebSocket.CONNECTING
      ) {
        socket.close();
      }
    };
  },

  connectGlobalEventsWs(
    onEvent: (ev: Extract<GlobalWsEvent, { type: "recording_updated" }>) => void,
    onClose?: () => void,
  ): () => void {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/events`;
    let closedByCaller = false;
    const socket = new WebSocket(wsUrl);

    socket.onmessage = (event) => {
      try {
        const parsed = JSON.parse(String(event.data)) as GlobalWsEvent;
        if (parsed && parsed.type === "recording_updated") {
          onEvent(parsed);
        }
      } catch {
        // Ignore malformed event payloads
      }
    };

    socket.onclose = () => {
      if (!closedByCaller && onClose) {
        onClose();
      }
    };

    return () => {
      closedByCaller = true;
      if (
        socket.readyState === WebSocket.OPEN ||
        socket.readyState === WebSocket.CONNECTING
      ) {
        socket.close();
      }
    };
  },
};
