import { isIosNative } from "../api/client";
import type { AsrEngine } from "../api/types";
import { formatDuration } from "../utils/format";

export interface RecorderEngineOption {
  value: AsrEngine;
  label: string;
  title: string;
}

export interface RecorderBarProps {
  isRecording: boolean;
  isBusy: boolean;
  engine: AsrEngine;
  elapsedMs: number;
  levelRms: number;
  onEngineChange: (engine: AsrEngine) => void;
  onStart: () => void;
  onStop: () => void;
  isPaused?: boolean;
  partIndex?: number;
  onPause?: () => void;
  onResume?: () => void;
  rollingBufferEnabled?: boolean;
  rollingBufferMs?: number;
  onCommitRollingBuffer?: () => void;
  engineOptions?: RecorderEngineOption[];
  variant?: "library" | "workspace-dock";
}

const IOS_DEFAULT_ENGINE_OPTIONS: RecorderEngineOption[] = [
  {
    value: "apple_speech",
    label: "Apple",
    title: "Apple SpeechAnalyzer (On-Device Offline)",
  },
  {
    value: "apple_dictation",
    label: "Dictation",
    title: "Apple Dictation (On-Device Offline)",
  },
  {
    value: "earlybird",
    label: "Earlybird",
    title: "Earlybird-29M (On-Device Offline)",
  },
];

const DESKTOP_DEFAULT_ENGINE_OPTIONS: RecorderEngineOption[] = [
  {
    value: "earlybird",
    label: "Local",
    title: "Local (Earlybird-29M)",
  },
  {
    value: "google_agy",
    label: "Google",
    title: "Google (Antigravity CLI)",
  },
];

export function RecorderBar({
  isRecording,
  isBusy,
  engine,
  elapsedMs,
  levelRms,
  onEngineChange,
  onStart,
  onStop,
  isPaused = false,
  partIndex = 1,
  onPause,
  onResume,
  rollingBufferEnabled = false,
  rollingBufferMs = 0,
  onCommitRollingBuffer,
  engineOptions,
  variant = "library",
}: RecorderBarProps) {
  const isIos = isIosNative();
  const safeRms = Number.isFinite(levelRms) ? Math.max(0, levelRms) : 0;
  const levelPercent = isPaused ? 0 : Math.min(1, Math.sqrt(safeRms) * 2.2) * 100;
  const clampedPercent = Math.max(0, Math.min(100, levelPercent));
  const options =
    engineOptions ??
    (isIos ? IOS_DEFAULT_ENGINE_OPTIONS : DESKTOP_DEFAULT_ENGINE_OPTIONS);

  const rootClasses = [
    "recorder-bar",
    isRecording ? "recording" : "",
    isRecording && isPaused ? "paused" : "",
    variant === "workspace-dock" ? "recorder-workspace-dock" : "",
    variant === "library" && isRecording ? "recorder-library-recording" : "",
  ]
    .filter(Boolean)
    .join(" ");

  if (isRecording) {
    return (
      <div className={rootClasses} aria-label="Active recording controls">
        <div className="recorder-telemetry">
          <span
            className={`record-dot${isPaused ? " paused" : " pulsing"}`}
            aria-hidden="true"
          />
          <span className="recorder-timer" aria-live="off">
            {formatDuration(elapsedMs)}
          </span>
          {partIndex > 1 && (
            <span className="pill recorder-part-pill">Part {partIndex}</span>
          )}
          <div
            className="level-meter recorder-telemetry-meter"
            role="meter"
            aria-label="Microphone input level"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(clampedPercent)}
          >
            <div
              className="level-meter-fill"
              style={{ width: `${clampedPercent.toFixed(1)}%` }}
            />
          </div>
        </div>

        <div className="recorder-dock-grid">
          <div className="recorder-dock-left">
            <button
              type="button"
              className="record-btn-secondary"
              disabled={isBusy}
              aria-label={isPaused ? "Resume recording" : "Pause recording"}
              title={isPaused ? "Resume recording" : "Pause recording"}
              onClick={() => {
                if (isPaused) {
                  onResume?.();
                } else {
                  onPause?.();
                }
              }}
            >
              {isPaused ? (
                <svg
                  width="18"
                  height="18"
                  viewBox="0 0 24 24"
                  fill="currentColor"
                  aria-hidden="true"
                >
                  <polygon points="7 5 19 12 7 19 7 5" />
                </svg>
              ) : (
                <svg
                  width="18"
                  height="18"
                  viewBox="0 0 24 24"
                  fill="currentColor"
                  aria-hidden="true"
                >
                  <rect x="6" y="5" width="4" height="14" rx="1" />
                  <rect x="14" y="5" width="4" height="14" rx="1" />
                </svg>
              )}
            </button>
          </div>

          <div className="recorder-dock-center">
            <button
              type="button"
              className="record-btn-lg recording"
              onClick={onStop}
              disabled={isBusy}
              aria-label="Stop recording"
              title="Stop recording"
            >
              <span className="record-btn-stop-glyph" aria-hidden="true" />
            </button>
          </div>

          <div className="recorder-dock-right">
            <span
              className={
                isPaused
                  ? "pill pill-warn recorder-state-pill"
                  : "pill pill-record recorder-state-pill"
              }
            >
              {isPaused ? "Paused" : "Live"}
            </span>
          </div>
        </div>

        <span className="sr-only" aria-live="polite">
          {isPaused ? "Recording paused" : "Recording in progress"}
        </span>
      </div>
    );
  }

  const bufferedSec =
    rollingBufferMs > 0 ? Math.min(30, Math.round(rollingBufferMs / 1000)) : 0;

  return (
    <div className={rootClasses} aria-label="Recording controls">
      <div className="recorder-dock-grid">
        <div className="recorder-dock-left">
          {rollingBufferEnabled && (
            <button
              type="button"
              className="btn btn-sm recorder-rolling-btn"
              disabled={isBusy}
              onClick={onCommitRollingBuffer}
              title={
                bufferedSec > 0
                  ? `Save last ${bufferedSec}s from volatile RAM`
                  : "Save rolling 30-second privacy buffer"
              }
            >
              Save 30s
            </button>
          )}
        </div>

        <div className="recorder-dock-center">
          <button
            type="button"
            className="record-btn-lg"
            onClick={onStart}
            disabled={isBusy}
            aria-label="Start recording"
            title="Start recording"
          >
            <span className="record-btn-core" aria-hidden="true" />
          </button>
        </div>

        <div className="recorder-dock-right">
          {isIos ? (
            <select
              className="select-input recorder-engine-select"
              aria-label="Transcription engine"
              value={engine}
              disabled={isBusy}
              onChange={(e) => onEngineChange(e.target.value as AsrEngine)}
            >
              {options.map((opt) => (
                <option key={opt.value} value={opt.value} title={opt.title}>
                  {opt.label}
                </option>
              ))}
            </select>
          ) : (
            <div
              className="segmented recorder-engine-seg"
              role="group"
              aria-label="Transcription engine"
            >
              {options.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  className={engine === opt.value ? "active" : ""}
                  aria-pressed={engine === opt.value}
                  disabled={isBusy}
                  onClick={() => onEngineChange(opt.value)}
                  title={opt.title}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
