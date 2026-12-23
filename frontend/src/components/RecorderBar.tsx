import { isIosNative } from "../api/client";
import type { AsrEngine } from "../api/types";
import { formatDuration } from "../utils/format";

export interface RecorderBarProps {
  isRecording: boolean;
  isBusy: boolean;
  engine: AsrEngine;
  elapsedMs: number;
  levelRms: number;
  onEngineChange: (engine: AsrEngine) => void;
  onStart: () => void;
  onStop: () => void;
}

export function RecorderBar({
  isRecording,
  isBusy,
  engine,
  elapsedMs,
  levelRms,
  onEngineChange,
  onStart,
  onStop,
}: RecorderBarProps) {
  const isIos = isIosNative();
  const safeRms = Number.isFinite(levelRms) ? Math.max(0, levelRms) : 0;
  const levelPercent = Math.min(1, Math.sqrt(safeRms) * 2.2) * 100;
  const clampedPercent = Math.max(0, Math.min(100, levelPercent));

  if (isRecording) {
    return (
      <div
        className="recorder-bar recording"
        style={{
          borderBottom: "none",
          borderTop: "1px solid var(--record)",
          padding: "12px 14px calc(12px + env(safe-area-inset-bottom, 0px))",
        }}
        aria-label="Active recording controls"
      >
        <div
          className="recorder-controls"
          style={{ width: "100%", flexWrap: "nowrap", gap: 10 }}
        >
          <button
            type="button"
            onClick={onStop}
            disabled={isBusy}
            aria-label="Stop recording"
            style={{
              width: 38,
              height: 38,
              borderRadius: "50%",
              border: "2px solid var(--record)",
              background: "var(--surface)",
              display: "inline-flex",
              alignItems: "center",
              justifyContent: "center",
              cursor: isBusy ? "not-allowed" : "pointer",
              opacity: isBusy ? 0.55 : 1,
              flexShrink: 0,
              padding: 0,
              boxShadow: "var(--shadow-sm)",
            }}
          >
            <span
              aria-hidden="true"
              style={{
                width: 14,
                height: 14,
                borderRadius: 3,
                background: "var(--record)",
                display: "block",
              }}
            />
          </button>

          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 8,
              flex: "1 1 auto",
              minWidth: 0,
            }}
          >
            <span className="record-dot pulsing" aria-hidden="true" />
            <span className="recorder-timer" aria-live="off">
              {formatDuration(elapsedMs)}
            </span>
            <div
              className="level-meter"
              role="meter"
              aria-label="Microphone input level"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(clampedPercent)}
              style={{ flex: "1 1 auto", width: "auto", minWidth: 48 }}
            >
              <div
                className="level-meter-fill"
                style={{ width: `${clampedPercent.toFixed(1)}%` }}
              />
            </div>
          </div>
        </div>
        <span className="sr-only" aria-live="polite">
          Recording in progress
        </span>
      </div>
    );
  }

  return (
    <div
      className="recorder-bar"
      style={{
        borderBottom: "none",
        borderTop: "1px solid var(--border)",
        padding: "12px 14px calc(12px + env(safe-area-inset-bottom, 0px))",
        flexWrap: "nowrap",
      }}
      aria-label="Recording controls"
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          width: "100%",
          gap: 10,
        }}
      >
        <button
          type="button"
          onClick={onStart}
          disabled={isBusy}
          aria-label="Start recording"
          title="Start recording"
          style={{
            width: 40,
            height: 40,
            borderRadius: "50%",
            border: "2px solid var(--border)",
            background: "var(--surface)",
            display: "inline-flex",
            alignItems: "center",
            justifyContent: "center",
            cursor: isBusy ? "not-allowed" : "pointer",
            opacity: isBusy ? 0.55 : 1,
            flexShrink: 0,
            padding: 0,
            boxShadow: "var(--shadow-sm)",
            transition: "transform 120ms ease, border-color 120ms ease",
          }}
        >
          <span
            aria-hidden="true"
            style={{
              width: 28,
              height: 28,
              borderRadius: "50%",
              background: "var(--record)",
              display: "block",
            }}
          />
        </button>

        {isIos ? (
          <span
            className="pill pill-accent"
            title="Apple SpeechAnalyzer (On-Device Offline)"
          >
            On-Device
          </span>
        ) : (
          <div
            className="segmented"
            role="group"
            aria-label="Transcription engine"
          >
            <button
              type="button"
              className={engine === "earlybird" ? "active" : ""}
              aria-pressed={engine === "earlybird"}
              disabled={isBusy}
              onClick={() => onEngineChange("earlybird")}
              title="Local (Earlybird-29M)"
            >
              Local
            </button>
            <button
              type="button"
              className={engine === "google_agy" ? "active" : ""}
              aria-pressed={engine === "google_agy"}
              disabled={isBusy}
              onClick={() => onEngineChange("google_agy")}
              title="Google (Antigravity CLI)"
            >
              Google
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
