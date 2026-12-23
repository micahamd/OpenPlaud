import type {
  AsrEngine,
  AudioDevice,
  GlobalWsEvent,
  GoogleAuthStatus,
  GoogleModelsResponse,
  HealthData,
  OllamaModelsResponse,
  RecordingDetail,
  RecordingSummary,
  RefinementPromptResponse,
  RefinementProvider,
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

export const api = {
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
    if (Object.prototype.hasOwnProperty.call(updates, "local_llm_base_url")) {
      payload.local_llm_base_url = updates.local_llm_base_url;
    }
    if (Object.prototype.hasOwnProperty.call(updates, "local_llm_model")) {
      payload.local_llm_model = updates.local_llm_model;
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

  audioUrl(id: string): string {
    return `/api/recordings/${encodeURIComponent(id)}/audio`;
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
    onEvent: (ev: GlobalWsEvent) => void,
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
