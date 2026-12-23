import { useEffect, useState } from "react";
import type {
  AsrEngine,
  AudioDevice,
  GoogleAuthStatus,
  RefinementProvider,
  SettingsData,
  SettingsUpdate,
} from "../api/types";

const DEFAULT_LOCAL_LLM_BASE_URL = "http://127.0.0.1:11434";

export interface SettingsModalProps {
  open: boolean;
  settings: SettingsData | null;
  devices: AudioDevice[];
  googleStatus: GoogleAuthStatus | null;
  isRefreshingAuth: boolean;
  onClose: () => void;
  onUpdateSettings: (patch: SettingsUpdate) => Promise<void>;
  onRefreshGoogleStatus: () => Promise<void>;
}

export function SettingsModal(props: SettingsModalProps) {
  if (!props.open) {
    return null;
  }
  return <SettingsModalContent {...props} />;
}

function SettingsModalContent({
  settings,
  devices,
  googleStatus,
  isRefreshingAuth,
  onClose,
  onUpdateSettings,
  onRefreshGoogleStatus,
}: SettingsModalProps) {
  const [isSaving, setIsSaving] = useState(false);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [localLlmBaseUrlDraft, setLocalLlmBaseUrlDraft] = useState<string | null>(
    null,
  );
  const [localLlmModelDraft, setLocalLlmModelDraft] = useState<string | null>(
    null,
  );

  const localLlmBaseUrl =
    localLlmBaseUrlDraft ??
    (settings?.local_llm_base_url || DEFAULT_LOCAL_LLM_BASE_URL);
  const localLlmModel = localLlmModelDraft ?? (settings?.local_llm_model ?? "");

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  const applyUpdate = async (patch: SettingsUpdate): Promise<boolean> => {
    setIsSaving(true);
    setSaveMessage(null);
    setErrorMessage(null);
    try {
      await onUpdateSettings(patch);
      setSaveMessage("Saved");
      return true;
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to save settings.",
      );
      return false;
    } finally {
      setIsSaving(false);
    }
  };

  const handleEngineSelect = (engine: AsrEngine) => {
    if (!settings || settings.default_asr_engine === engine) return;
    void applyUpdate({ default_asr_engine: engine });
  };

  const handleRefinementProviderChange = (provider: RefinementProvider) => {
    if (!settings || settings.default_refinement_provider === provider) return;
    void applyUpdate({ default_refinement_provider: provider });
  };

  const handleSaveLocalLlm = async () => {
    if (!settings || isSaving) return;
    const trimmedBaseUrl = localLlmBaseUrl.trim() || DEFAULT_LOCAL_LLM_BASE_URL;
    const trimmedModel = localLlmModel.trim();
    const ok = await applyUpdate({
      local_llm_base_url: trimmedBaseUrl,
      local_llm_model: trimmedModel || null,
    });
    if (ok) {
      setLocalLlmBaseUrlDraft(null);
      setLocalLlmModelDraft(null);
    }
  };

  const handleLiveCaptionsToggle = (enabled: boolean) => {
    if (!settings || settings.live_transcription_enabled === enabled) return;
    void applyUpdate({ live_transcription_enabled: enabled });
  };

  const handleDeviceChange = (rawValue: string) => {
    const nextDevice = rawValue === "" ? null : Number(rawValue);
    if (rawValue !== "" && !Number.isInteger(nextDevice)) return;
    void applyUpdate({ default_input_device: nextDevice });
  };

  const handleRefreshAuth = async () => {
    setErrorMessage(null);
    try {
      await onRefreshGoogleStatus();
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to refresh Google status.",
      );
    }
  };

  const currentEngine: AsrEngine = settings?.default_asr_engine ?? "earlybird";
  const currentRefinementProvider: RefinementProvider =
    settings?.default_refinement_provider ?? "google_agy";
  const liveCaptionsEnabled = settings?.live_transcription_enabled ?? false;
  const currentDeviceValue =
    settings?.default_input_device === null ||
    settings?.default_input_device === undefined
      ? ""
      : String(settings.default_input_device);

  return (
    <div
      className="modal-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        className="modal-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-modal-title"
        style={{ maxWidth: 500 }}
      >
        <div className="modal-header">
          <h2 id="settings-modal-title">Settings</h2>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            {isSaving && (
              <span className="field-help" aria-live="polite">
                Saving...
              </span>
            )}
            {!isSaving && saveMessage && (
              <span
                className="field-help"
                style={{ color: "var(--accent)" }}
                aria-live="polite"
              >
                {saveMessage}
              </span>
            )}
            <button
              type="button"
              className="btn btn-ghost btn-icon btn-sm"
              onClick={onClose}
              aria-label="Close settings"
            >
              &times;
            </button>
          </div>
        </div>

        <div className="modal-body">
          {errorMessage && (
            <div className="banner banner-error" role="alert" style={{ marginBottom: 0 }}>
              <span>{errorMessage}</span>
            </div>
          )}

          <div className="field-row">
            <span className="field-label">Default Transcription Engine</span>
            <div
              className="segmented"
              role="radiogroup"
              aria-label="Default transcription engine"
              style={{ width: "100%", display: "grid", gridTemplateColumns: "1fr 1fr" }}
            >
              <button
                type="button"
                role="radio"
                aria-checked={currentEngine === "earlybird"}
                className={currentEngine === "earlybird" ? "active" : ""}
                disabled={!settings || isSaving}
                onClick={() => handleEngineSelect("earlybird")}
              >
                Local (Earlybird-29M)
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={currentEngine === "google_agy"}
                className={currentEngine === "google_agy" ? "active" : ""}
                disabled={!settings || isSaving}
                onClick={() => handleEngineSelect("google_agy")}
              >
                Google (Antigravity CLI)
              </button>
            </div>
            <span className="field-help">
              Applied to new recordings and imports unless overridden in the recorder bar.
            </span>
          </div>

          <div className="field-row">
            <label htmlFor="settings-refinement-provider" className="field-label">
              &ldquo;Polish with AI&rdquo; Provider
            </label>
            <select
              id="settings-refinement-provider"
              className="select-input"
              value={currentRefinementProvider}
              disabled={!settings || isSaving}
              onChange={(e) =>
                handleRefinementProviderChange(e.target.value as RefinementProvider)
              }
            >
              <option value="google_agy">Google (Antigravity CLI)</option>
              <option value="stub">Deterministic Stub</option>
              <option value="local_llm">Local LLM (future)</option>
            </select>
            <span className="field-help">
              Provider used when clicking Polish with AI on a recording.
            </span>
          </div>

          {settings?.default_refinement_provider === "local_llm" && (
            <div
              className="field-row"
              style={{
                padding: 12,
                borderRadius: "var(--radius-sm)",
                background: "var(--surface-subtle)",
                border: "1px solid var(--border)",
                gap: 10,
              }}
            >
              <div className="field-row">
                <label htmlFor="settings-local-llm-url" className="field-label">
                  Local LLM Base URL
                </label>
                <input
                  id="settings-local-llm-url"
                  type="url"
                  className="text-input"
                  value={localLlmBaseUrl}
                  placeholder={DEFAULT_LOCAL_LLM_BASE_URL}
                  disabled={isSaving}
                  onChange={(e) => setLocalLlmBaseUrlDraft(e.target.value)}
                />
              </div>

              <div className="field-row">
                <label htmlFor="settings-local-llm-model" className="field-label">
                  Local LLM Model Name
                </label>
                <input
                  id="settings-local-llm-model"
                  type="text"
                  className="text-input"
                  value={localLlmModel}
                  placeholder="llama3.2:3b"
                  disabled={isSaving}
                  onChange={(e) => setLocalLlmModelDraft(e.target.value)}
                />
              </div>

              <div style={{ display: "flex", justifyContent: "flex-end" }}>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  disabled={isSaving}
                  onClick={() => {
                    void handleSaveLocalLlm();
                  }}
                >
                  Save Local LLM
                </button>
              </div>
            </div>
          )}

          <div className="field-row">
            <span className="field-label">Live In-Vivo Captions</span>
            <label
              htmlFor="settings-live-captions"
              style={{
                display: "flex",
                alignItems: "flex-start",
                gap: 8,
                cursor: !settings || isSaving ? "not-allowed" : "pointer",
                fontSize: 13,
                color: "var(--ink)",
              }}
            >
              <input
                id="settings-live-captions"
                type="checkbox"
                checked={liveCaptionsEnabled}
                disabled={!settings || isSaving}
                style={{ marginTop: 3, accentColor: "var(--accent)" }}
                onChange={(e) => handleLiveCaptionsToggle(e.target.checked)}
              />
              <span>Show live captions while recording with Local Earlybird-29M</span>
            </label>
          </div>

          <div className="field-row">
            <label htmlFor="settings-device-select" className="field-label">
              Microphone Input Device
            </label>
            <select
              id="settings-device-select"
              className="select-input"
              value={currentDeviceValue}
              disabled={!settings || isSaving}
              onChange={(e) => handleDeviceChange(e.target.value)}
            >
              <option value="">System Default</option>
              {devices.map((device) => (
                <option key={device.index} value={String(device.index)}>
                  {device.name}
                  {device.is_default ? " (Default)" : ""}
                </option>
              ))}
            </select>
            {devices.length === 0 && (
              <span className="field-help">No explicit input devices reported.</span>
            )}
          </div>

          <div
            className="field-row"
            style={{
              padding: 12,
              borderRadius: "var(--radius-sm)",
              background: "var(--surface-subtle)",
              border: "1px solid var(--border)",
              gap: 10,
            }}
          >
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                flexWrap: "wrap",
              }}
            >
              <span className="field-label">Google Account (agy CLI)</span>
              <button
                type="button"
                className="btn btn-sm"
                disabled={isRefreshingAuth}
                onClick={() => {
                  void handleRefreshAuth();
                }}
              >
                {isRefreshingAuth ? "Checking..." : "Refresh Status"}
              </button>
            </div>

            {googleStatus ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <span
                    className={
                      googleStatus.available ? "pill pill-accent" : "pill pill-warn"
                    }
                  >
                    {googleStatus.available ? "Available" : "Unavailable"}
                  </span>
                  <span
                    className={
                      googleStatus.authenticated ? "pill pill-accent" : "pill pill-warn"
                    }
                  >
                    {googleStatus.authenticated ? "Authenticated" : "Not Authenticated"}
                  </span>
                  {googleStatus.available && !googleStatus.model_available && (
                    <span className="pill pill-warn">Model unavailable</span>
                  )}
                </div>

                <div style={{ fontSize: 12.5, color: "var(--ink)" }}>
                  <span style={{ color: "var(--muted)" }}>Model: </span>
                  <span style={{ fontFamily: "var(--font-mono)" }}>
                    {googleStatus.model || "—"}
                  </span>
                </div>

                {googleStatus.quota_summary && (
                  <div className="field-help" style={{ color: "var(--ink)" }}>
                    <span style={{ color: "var(--muted)" }}>Quota: </span>
                    {googleStatus.quota_summary}
                  </div>
                )}

                {googleStatus.executable && (
                  <div
                    className="field-help"
                    style={{
                      fontFamily: "var(--font-mono)",
                      fontSize: 11,
                      wordBreak: "break-all",
                    }}
                  >
                    {googleStatus.executable}
                  </div>
                )}
              </div>
            ) : (
              <span className="field-help">
                {isRefreshingAuth
                  ? "Checking agy CLI status..."
                  : "Status not loaded yet. Click Refresh Status to check."}
              </span>
            )}
          </div>
        </div>

        <div className="modal-footer">
          <button type="button" className="btn btn-primary" onClick={onClose}>
            Done
          </button>
        </div>
      </div>
    </div>
  );
}
