import { useEffect, type RefObject, type SyntheticEvent } from "react";
import { api } from "../api/client";
import { formatDuration } from "../utils/format";

export interface AudioPlayerBarProps {
  audioRef: RefObject<HTMLAudioElement | null>;
  recordingId: string;
  hasAudio: boolean;
  hasSpectrogram: boolean;
  durationMs: number;
  currentTimeMs: number;
  isPlaying: boolean;
  playbackRate: number;
  splitMode: boolean;
  disabled?: boolean;
  onTogglePlay: () => void;
  onSeekMs: (ms: number) => void;
  onCycleRate: () => void;
  onToggleSplitMode: () => void;
  onTimeUpdateMs: (ms: number) => void;
  onPlayingChange: (playing: boolean) => void;
}

export function AudioPlayerBar({
  audioRef,
  recordingId,
  hasAudio,
  hasSpectrogram,
  durationMs,
  currentTimeMs,
  isPlaying,
  playbackRate,
  splitMode,
  disabled = false,
  onTogglePlay,
  onSeekMs,
  onCycleRate,
  onToggleSplitMode,
  onTimeUpdateMs,
  onPlayingChange,
}: AudioPlayerBarProps) {
  useEffect(() => {
    if (!hasAudio) return;
    const el = audioRef.current;
    if (el) {
      el.playbackRate = playbackRate;
    }
  }, [audioRef, hasAudio, playbackRate, recordingId]);

  const safeDurationMs = Math.max(0, Math.round(durationMs));
  const clampedCurrentMs = Math.min(Math.max(0, Math.round(currentTimeMs)), safeDurationMs);
  const controlsDisabled = disabled || !recordingId;

  if (!hasAudio) {
    return (
      <div
        className="audio-player-bar audio-discarded-bar"
        role="region"
        aria-label="Audio status"
      >
        <span className="audio-discarded-text">
          {hasSpectrogram
            ? "Audio discarded · text and spectrogram retained"
            : "Audio discarded · text only"}
        </span>

        <button
          type="button"
          className={`btn btn-sm${splitMode ? " btn-primary" : " btn-ghost"}`}
          aria-pressed={splitMode}
          disabled={controlsDisabled || !hasSpectrogram}
          onClick={onToggleSplitMode}
        >
          Spectrogram / Split
        </button>
      </div>
    );
  }

  const handleTimeUpdate = (event: SyntheticEvent<HTMLAudioElement>) => {
    onTimeUpdateMs(Math.round(event.currentTarget.currentTime * 1000));
  };

  const handleLoadedMetadata = (event: SyntheticEvent<HTMLAudioElement>) => {
    event.currentTarget.playbackRate = playbackRate;
  };

  const handlePlay = () => {
    onPlayingChange(true);
  };

  const handlePause = () => {
    onPlayingChange(false);
  };

  const handleEnded = (event: SyntheticEvent<HTMLAudioElement>) => {
    onPlayingChange(false);
    onTimeUpdateMs(Math.round(event.currentTarget.currentTime * 1000));
  };

  return (
    <div className="audio-player-bar" role="region" aria-label="Audio playback">
      <audio
        ref={audioRef}
        src={recordingId ? api.audioUrl(recordingId) : undefined}
        preload="metadata"
        hidden
        onTimeUpdate={handleTimeUpdate}
        onLoadedMetadata={handleLoadedMetadata}
        onPlay={handlePlay}
        onPause={handlePause}
        onEnded={handleEnded}
      />

      <button
        type="button"
        className="btn btn-icon"
        aria-label={isPlaying ? "Pause" : "Play"}
        disabled={controlsDisabled}
        onClick={onTogglePlay}
      >
        {isPlaying ? (
          <svg
            width="17"
            height="17"
            viewBox="0 0 16 16"
            fill="currentColor"
            aria-hidden="true"
          >
            <rect x="3" y="2.5" width="3.5" height="11" rx="1" />
            <rect x="9.5" y="2.5" width="3.5" height="11" rx="1" />
          </svg>
        ) : (
          <svg
            width="17"
            height="17"
            viewBox="0 0 16 16"
            fill="currentColor"
            aria-hidden="true"
          >
            <path d="M4.2 2.4a.8.8 0 0 1 1.2-.69l8.2 4.9a.8.8 0 0 1 0 1.38l-8.2 4.9a.8.8 0 0 1-1.2-.69V2.4Z" />
          </svg>
        )}
      </button>

      <input
        type="range"
        className="audio-scrubber"
        aria-label="Seek playback position"
        min={0}
        max={safeDurationMs}
        step={10}
        value={clampedCurrentMs}
        disabled={controlsDisabled || safeDurationMs === 0}
        onChange={(e) => onSeekMs(Number(e.target.value))}
      />

      <span className="audio-time" aria-live="off">
        {formatDuration(currentTimeMs)} / {formatDuration(durationMs)}
      </span>

      <button
        type="button"
        className="btn btn-sm"
        aria-label={`Playback speed ${playbackRate}x`}
        title="Cycle playback speed"
        disabled={controlsDisabled}
        onClick={onCycleRate}
        style={{
          fontFamily: "var(--font-mono)",
          fontVariantNumeric: "tabular-nums",
          minWidth: 46,
        }}
      >
        {playbackRate}x
      </button>

      <button
        type="button"
        className={`btn btn-sm${splitMode ? " btn-primary" : " btn-ghost"}`}
        aria-pressed={splitMode}
        disabled={controlsDisabled}
        onClick={onToggleSplitMode}
      >
        Spectrogram / Split
      </button>
    </div>
  );
}
