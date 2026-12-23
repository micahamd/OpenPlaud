import { useRef, type ChangeEvent } from "react";
import type { RecordingSummary } from "../api/types";
import {
  engineLabel,
  formatDuration,
  formatRelativeDate,
  providerLabel,
} from "../utils/format";
import { RecorderBar, type RecorderBarProps } from "./RecorderBar";

export interface LibraryViewProps {
  recordings: RecordingSummary[];
  selectedId: string | null;
  searchQuery: string;
  onSearchChange: (q: string) => void;
  onSelectRecording: (id: string) => void;
  onDeleteRecording: (id: string) => void;
  onImportFile: (file: File) => void;
  isImporting: boolean;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  onOpenSettings: () => void;
  selectMode: boolean;
  selectedForStitch: string[];
  onToggleSelectMode: () => void;
  onToggleStitchItem: (id: string) => void;
  onOpenStitchModal: () => void;
  autoDiscardAudio: boolean;
  isRefreshingStates: boolean;
  onRefreshStates: () => void;
  isLoadingList: boolean;
  recorderProps: RecorderBarProps;
}

const ACCEPTED_AUDIO_EXTENSIONS = ".wav,.m4a,.mp3,.ogg,.flac,.webm";

function renderStatusBadge(rec: RecordingSummary) {
  switch (rec.status) {
    case "recording":
      return <span className="pill pill-record">Recording...</span>;
    case "transcribing":
      return <span className="pill pill-accent">Transcribing...</span>;
    case "error":
      return <span className="pill pill-record">Error</span>;
    case "ready":
      return null;
  }
}

export function LibraryView({
  recordings,
  selectedId,
  searchQuery,
  onSearchChange,
  onSelectRecording,
  onDeleteRecording,
  onImportFile,
  isImporting,
  theme,
  onToggleTheme,
  onOpenSettings,
  selectMode,
  selectedForStitch,
  onToggleSelectMode,
  onToggleStitchItem,
  onOpenStitchModal,
  autoDiscardAudio,
  isRefreshingStates,
  onRefreshStates,
  isLoadingList,
  recorderProps,
}: LibraryViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleImportClick = () => {
    fileInputRef.current?.click();
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) {
      onImportFile(file);
    }
  };

  const hasSearch = searchQuery.trim().length > 0;
  const refreshTooltipText = autoDiscardAudio
    ? "Refresh recording states. Auto-discard is ON: permanently deletes retained audio from earlier recordings while keeping transcripts and spectrograms. This action cannot be reversed."
    : "Refresh recording states. Auto-discard is OFF (new recordings keep audio). Previously deleted audio cannot be restored.";

  return (
    <aside className="library-pane" aria-label="Recordings library">
      <header className="library-header">
        <h1 className="library-brand">OpenPlaud</h1>

        <div className="library-header-actions">
          <input
            ref={fileInputRef}
            type="file"
            accept={ACCEPTED_AUDIO_EXTENSIONS}
            onChange={handleFileChange}
            className="sr-only"
            tabIndex={-1}
            aria-label="Import audio file"
          />

          <button
            type="button"
            className="btn btn-ghost btn-sm library-header-text-btn"
            onClick={handleImportClick}
            disabled={isImporting}
            title="Import audio file"
          >
            {isImporting ? "Importing..." : "Import"}
          </button>

          <button
            type="button"
            className={
              selectMode
                ? "btn btn-primary btn-sm library-header-text-btn"
                : "btn btn-ghost btn-sm library-header-text-btn"
            }
            onClick={onToggleSelectMode}
            aria-pressed={selectMode}
            title={selectMode ? "Exit stitch selection" : "Select recordings to stitch"}
          >
            Stitch
          </button>

          <span className="refresh-tooltip-wrap">
            <button
              type="button"
              className="btn btn-ghost btn-icon btn-sm library-header-icon-btn"
              onClick={onRefreshStates}
              disabled={isRefreshingStates}
              aria-label="Refresh recording states"
              aria-describedby="refresh-states-tooltip"
              title={refreshTooltipText}
            >
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                className={isRefreshingStates ? "icon-spin" : undefined}
                aria-hidden="true"
              >
                <path d="M21 12a9 9 0 1 1-2.64-6.36" />
                <polyline points="21 3 21 9 15 9" />
              </svg>
            </button>
            <span
              id="refresh-states-tooltip"
              role="tooltip"
              className="refresh-tooltip"
            >
              {refreshTooltipText}
            </span>
          </span>

          <button
            type="button"
            className="btn btn-ghost btn-icon btn-sm library-header-icon-btn"
            onClick={onToggleTheme}
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            title={theme === "dark" ? "Light" : "Dark"}
          >
            {theme === "dark" ? (
              <svg
                width="15"
                height="15"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <circle cx="12" cy="12" r="4" />
                <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
              </svg>
            ) : (
              <svg
                width="15"
                height="15"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
              </svg>
            )}
          </button>

          <button
            type="button"
            className="btn btn-ghost btn-icon btn-sm library-header-icon-btn"
            onClick={onOpenSettings}
            aria-label="Open settings"
            title="Settings"
          >
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <circle cx="12" cy="12" r="3" />
              <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.01a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.01a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.01a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
            </svg>
          </button>
        </div>
      </header>

      <div className="library-toolbar">
        <div style={{ position: "relative", display: "flex", alignItems: "center" }}>
          <input
            type="search"
            className="search-input"
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Search transcripts..."
            aria-label="Search transcripts"
            style={hasSearch ? { paddingRight: 28 } : undefined}
          />
          {hasSearch && (
            <button
              type="button"
              onClick={() => onSearchChange("")}
              aria-label="Clear search"
              title="Clear search"
              style={{
                position: "absolute",
                right: 6,
                width: 20,
                height: 20,
                border: "none",
                borderRadius: "50%",
                background: "transparent",
                color: "var(--muted)",
                cursor: "pointer",
                display: "inline-flex",
                alignItems: "center",
                justifyContent: "center",
                fontSize: 15,
                lineHeight: 1,
                padding: 0,
              }}
            >
              &times;
            </button>
          )}
        </div>

        {selectMode && (
          <div
            style={{
              fontSize: 12,
              color: "var(--muted)",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
            }}
          >
            <span>Select 2 or more ready recordings in order</span>
            <span style={{ fontVariantNumeric: "tabular-nums" }}>
              {selectedForStitch.length} selected
            </span>
          </div>
        )}
      </div>

      <div className="library-list" role="list">
        {isLoadingList && recordings.length === 0 ? (
          <div
            style={{
              padding: "28px 16px",
              textAlign: "center",
              color: "var(--muted)",
              fontSize: 13,
            }}
          >
            Loading recordings...
          </div>
        ) : recordings.length === 0 ? (
          <div
            style={{
              padding: "32px 18px",
              textAlign: "center",
              color: "var(--muted)",
              fontSize: 13,
              lineHeight: 1.5,
            }}
          >
            {hasSearch
              ? "No matching transcripts."
              : "No recordings yet. Tap Record or Import an audio file."}
          </div>
        ) : (
          recordings.map((rec) => {
            const stitchIndex = selectedForStitch.indexOf(rec.id);
            const isSelectedForStitch = stitchIndex !== -1;
            const canSelectForStitch = rec.status === "ready";
            const isActive = !selectMode && selectedId === rec.id;
            const isRowDisabled = selectMode && !canSelectForStitch;
            const revisionTag =
              rec.active_provider !== null ? providerLabel(rec.active_provider) : null;

            return (
              <div
                key={rec.id}
                role="listitem"
                className={[
                  "library-row-wrap",
                  isActive || (selectMode && isSelectedForStitch) ? "active" : "",
                  rec.archived ? "archived" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
              >
                <button
                  type="button"
                  disabled={isRowDisabled}
                  className="library-row"
                  style={
                    isRowDisabled
                      ? { opacity: 0.5, cursor: "not-allowed" }
                      : undefined
                  }
                  aria-current={isActive ? "true" : undefined}
                  aria-pressed={selectMode ? isSelectedForStitch : undefined}
                  onClick={() => {
                    if (selectMode) {
                      if (canSelectForStitch) {
                        onToggleStitchItem(rec.id);
                      }
                    } else {
                      onSelectRecording(rec.id);
                    }
                  }}
                >
                  {selectMode && (
                    <span
                      aria-hidden="true"
                      style={{
                        width: 22,
                        height: 22,
                        borderRadius: "50%",
                        flexShrink: 0,
                        marginTop: 1,
                        display: "inline-flex",
                        alignItems: "center",
                        justifyContent: "center",
                        fontSize: 11.5,
                        fontWeight: 650,
                        fontVariantNumeric: "tabular-nums",
                        border: isSelectedForStitch
                          ? "1px solid var(--accent)"
                          : "1.5px solid var(--border)",
                        background: isSelectedForStitch
                          ? "var(--accent)"
                          : "var(--bg)",
                        color: isSelectedForStitch
                          ? theme === "dark"
                            ? "#0f1419"
                            : "#ffffff"
                          : "var(--muted)",
                      }}
                    >
                      {isSelectedForStitch ? stitchIndex + 1 : ""}
                    </span>
                  )}

                  <div className="library-row-body">
                    <div className="library-row-title">
                      {rec.title || "Untitled Recording"}
                    </div>

                    <div className="library-row-meta">
                      <span>{formatRelativeDate(rec.created_at)}</span>
                      <span aria-hidden="true">&middot;</span>
                      <span style={{ fontVariantNumeric: "tabular-nums" }}>
                        {formatDuration(rec.total_duration_ms)}
                      </span>
                    </div>

                    <div className="library-row-meta">
                      {renderStatusBadge(rec)}
                      <span className="pill">
                        {engineLabel(rec.transcription_engine)}
                      </span>
                      {rec.has_audio && <span className="pill">Audio</span>}
                      {rec.is_stitched && <span className="pill">Stitched</span>}
                      {revisionTag && (
                        <span className="pill pill-accent">{revisionTag}</span>
                      )}
                      {rec.archived && <span className="pill">Archived</span>}
                    </div>

                    {rec.preview_text && (
                      <div className="library-row-preview">{rec.preview_text}</div>
                    )}
                  </div>
                </button>

                {!selectMode && (
                  <button
                    type="button"
                    className="library-row-delete"
                    aria-label={`Delete ${rec.title}`}
                    title="Delete recording"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteRecording(rec.id);
                    }}
                  >
                    &times;
                  </button>
                )}
              </div>
            );
          })
        )}
      </div>

      {selectMode ? (
        <div className="library-footer">
          <button
            type="button"
            className="btn"
            onClick={onToggleSelectMode}
          >
            Cancel
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={selectedForStitch.length < 2}
            onClick={onOpenStitchModal}
          >
            Stitch {selectedForStitch.length} Selected
          </button>
        </div>
      ) : (
        <RecorderBar {...recorderProps} variant="library" />
      )}
    </aside>
  );
}
