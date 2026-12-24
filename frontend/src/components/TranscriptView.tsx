import { Fragment, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import type { RecordingDetail, TranscriptWord } from "../api/types";
import { analyzeSemanticEntityChanges, computeWordDiff } from "../utils/diff";
import { formatDuration } from "../utils/format";

export interface LiveSegment {
  index: number;
  total: number;
  text: string;
  start_ms: number;
  end_ms: number;
}

export interface LivePartialState {
  committed: string[];
  partialText: string;
  guess: string[];
}

export interface TranscriptViewProps {
  recording: RecordingDetail;
  viewMode: "raw" | "refined" | "diff";
  currentTimeMs: number;
  isEditing: boolean;
  splitMode: boolean;
  splitMs: number;
  hasAudio?: boolean;
  liveSegments: LiveSegment[];
  livePartial?: LivePartialState | null;
  liveCaptionsEnabled?: boolean;
  onSeekAndPlay: (ms: number) => void;
  onSelectSplitMs: (ms: number) => void;
  onSaveManualEdit: (segmentEdits: Record<string, string>) => Promise<void>;
  onCancelEdit: () => void;
  onSwitchToDiff: () => void;
  onRevertToRaw: () => void;
  onOpenSpectrogramAt?: (ms: number) => void;
  isSavingEdit: boolean;
}

interface OrderedWordEntry {
  globalIndex: number;
  word: TranscriptWord;
  segmentId: string;
}

interface CutBoundary {
  boundaryMs: number;
  nextWordText: string;
}

function joinSegmentTexts<T>(
  segments: T[],
  mapFn: (seg: T) => string,
  sep: string,
): string {
  return segments
    .map((seg) => mapFn(seg).trim())
    .filter((text) => text.length > 0)
    .join(sep);
}

function autoResizeTextarea(el: HTMLTextAreaElement | null) {
  if (!el) return;
  el.style.height = "auto";
  el.style.height = `${Math.max(240, el.scrollHeight)}px`;
}

function clampBoundaryMs(rawMs: number, durationMs: number): number {
  if (durationMs <= 2) return Math.max(0, Math.round(rawMs));
  return Math.min(durationMs - 1, Math.max(1, Math.round(rawMs)));
}

export function TranscriptView({
  recording,
  viewMode,
  currentTimeMs,
  isEditing,
  splitMode,
  splitMs,
  hasAudio = true,
  liveSegments,
  livePartial = null,
  liveCaptionsEnabled = false,
  onSeekAndPlay,
  onSelectSplitMs,
  onSaveManualEdit,
  onCancelEdit,
  onSwitchToDiff,
  onRevertToRaw,
  onOpenSpectrogramAt,
  isSavingEdit,
}: TranscriptViewProps) {
  const activeRevision = recording.active_revision;

  const fullRawText = useMemo(
    () => joinSegmentTexts(recording.segments, (s) => s.raw_text, " "),
    [recording.segments],
  );

  const fullRefinedText = useMemo(() => {
    if (!activeRevision) return fullRawText;
    const precomputed = activeRevision.full_refined_text.trim();
    if (precomputed.length > 0) return precomputed;
    return joinSegmentTexts(
      recording.segments,
      (s) => activeRevision.segment_map[s.id] ?? s.raw_text,
      " ",
    );
  }, [activeRevision, fullRawText, recording.segments]);

  const unifiedInitialEditText = activeRevision ? fullRefinedText : fullRawText;

  const editSessionKey = `${recording.id}:${activeRevision?.id ?? "raw"}:${isEditing ? "1" : "0"}`;
  const [draftState, setDraftState] = useState<{
    sessionKey: string;
    text: string;
  }>({ sessionKey: editSessionKey, text: unifiedInitialEditText });
  const unifiedTextareaRef = useRef<HTMLTextAreaElement | null>(null);

  const unifiedDraft =
    draftState.sessionKey === editSessionKey
      ? draftState.text
      : unifiedInitialEditText;

  useEffect(() => {
    if (!isEditing) return;
    autoResizeTextarea(unifiedTextareaRef.current);
  }, [isEditing, unifiedDraft]);

  const orderedWords = useMemo<OrderedWordEntry[]>(() => {
    const out: OrderedWordEntry[] = [];
    for (const seg of recording.segments) {
      for (const word of seg.words) {
        out.push({ globalIndex: out.length, word, segmentId: seg.id });
      }
    }
    return out;
  }, [recording.segments]);

  const nonEmptyRawSegments = useMemo(
    () =>
      recording.segments.filter(
        (seg) => seg.words.length > 0 || seg.raw_text.trim().length > 0,
      ),
    [recording.segments],
  );

  const { wordIndexById, cutBoundaries, closestCutIndex } = useMemo(() => {
    const indexMap = new Map<string, number>();
    const boundaries = new Map<number, CutBoundary>();

    for (let i = 0; i < orderedWords.length; i += 1) {
      indexMap.set(orderedWords[i].word.id, i);
    }

    let bestIndex = -1;
    let bestDistance = Number.POSITIVE_INFINITY;

    for (let i = 0; i < orderedWords.length - 1; i += 1) {
      const prev = orderedWords[i].word;
      const next = orderedWords[i + 1].word;
      const midpoint = (prev.end_ms + next.start_ms) / 2;
      const boundaryMs = clampBoundaryMs(midpoint, recording.total_duration_ms);
      boundaries.set(i, { boundaryMs, nextWordText: next.word });

      const dist = Math.abs(boundaryMs - splitMs);
      if (dist < bestDistance) {
        bestDistance = dist;
        bestIndex = i;
      }
    }

    return {
      wordIndexById: indexMap,
      cutBoundaries: boundaries,
      closestCutIndex: bestIndex,
    };
  }, [orderedWords, recording.total_duration_ms, splitMs]);

  const sortedLiveSegments = useMemo(
    () => [...liveSegments].sort((a, b) => a.index - b.index),
    [liveSegments],
  );

  const liveJoinedText = useMemo(
    () => joinSegmentTexts(sortedLiveSegments, (s) => s.text, " "),
    [sortedLiveSegments],
  );

  const unifiedDiffTokens = useMemo(() => {
    if (viewMode !== "diff" || !activeRevision) return [];
    return computeWordDiff(fullRawText, fullRefinedText);
  }, [viewMode, activeRevision, fullRawText, fullRefinedText]);

  const showRetentionWarning =
    viewMode === "refined" &&
    activeRevision !== null &&
    (activeRevision.retention_score < 0.85 ||
      activeRevision.flagged_segment_ids.length > 0);

  const entityWarnings = useMemo(() => {
    if (!activeRevision) return [];
    return analyzeSemanticEntityChanges(fullRawText, fullRefinedText);
  }, [activeRevision, fullRawText, fullRefinedText]);

  const canInspectSpectrogram = Boolean(
    onOpenSpectrogramAt && (recording.has_spectrogram || recording.has_audio),
  );

  const renderEntityWarnings = () => {
    if (entityWarnings.length === 0) return null;
    return (
      <div className="entity-warn-row">
        {entityWarnings.map((w, idx) => (
          <span
            key={`ew-${w.kind}-${idx}`}
            className="entity-warn-chip"
            title={
              w.rawTokens.length > 0 || w.polishedTokens.length > 0
                ? `${w.summary}: raw [${w.rawTokens.join(", ") || "none"}] vs polished [${w.polishedTokens.join(", ") || "none"}]`
                : w.summary
            }
          >
            {w.summary}
          </span>
        ))}
        <button
          type="button"
          className="entity-action-btn"
          onClick={(e) => {
            e.stopPropagation();
            onRevertToRaw();
          }}
        >
          Restore Raw
        </button>
        {canInspectSpectrogram && onOpenSpectrogramAt && (
          <button
            type="button"
            className="entity-action-btn"
            onClick={(e) => {
              e.stopPropagation();
              onOpenSpectrogramAt(0);
            }}
          >
            Spectrogram
          </button>
        )}
      </div>
    );
  };

  const handleSubmitEdit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (isSavingEdit || recording.segments.length === 0) return;
    const segmentEdits: Record<string, string> = {
      [recording.segments[0].id]: unifiedDraft,
    };
    for (let i = 1; i < recording.segments.length; i += 1) {
      segmentEdits[recording.segments[i].id] = "";
    }
    void onSaveManualEdit(segmentEdits);
  };

  if (recording.status === "recording") {
    const committed = (livePartial?.committed ?? []).filter(
      (line) => line.trim().length > 0,
    );
    const partialText = livePartial?.partialText.trim() ?? "";
    const guessWords = (livePartial?.guess ?? []).filter(
      (word) => word.trim().length > 0,
    );
    const hasLiveContent =
      committed.length > 0 || partialText.length > 0 || guessWords.length > 0;

    if (hasLiveContent) {
      return (
        <div className="transcript-container" role="status" aria-live="polite">
          <div style={{ marginBottom: 18 }}>
            <span className="live-caption-pill">
              <span className="record-dot pulsing" aria-hidden="true" />
              Live captions active
            </span>
          </div>

          {committed.map((utterance, idx) => (
            <p
              key={`live-committed-${idx}`}
              style={{ margin: "0 0 16px", color: "var(--ink)" }}
            >
              {utterance}
            </p>
          ))}

          {(partialText.length > 0 || guessWords.length > 0) && (
            <p style={{ margin: 0 }}>
              {partialText.length > 0 && (
                <span className="live-partial-text">{partialText}</span>
              )}
              {guessWords.length > 0 && (
                <>
                  {partialText.length > 0 ? " " : null}
                  <span className="live-guess-text">
                    {guessWords.join(" ")}
                  </span>
                </>
              )}
            </p>
          )}
        </div>
      );
    }

    return (
      <div className="transcript-container" role="status" aria-live="polite">
        <div className="banner banner-info">
          <div className="row-inline">
            <span className="record-dot pulsing" aria-hidden="true" />
            <span>
              <strong>Listening...</strong>{" "}
              {recording.total_duration_ms > 0
                ? `${formatDuration(recording.total_duration_ms)} elapsed`
                : "Stop when you are ready to transcribe."}
            </span>
          </div>
        </div>
        <p style={{ color: "var(--muted)", fontSize: 15, margin: 0 }}>
          {liveCaptionsEnabled
            ? "Live captions will appear here as you speak."
            : "Live captions are off. Enable them in Settings to see words as you speak."}
        </p>
      </div>
    );
  }

  if (recording.status === "transcribing") {
    const reportedTotal = sortedLiveSegments[sortedLiveSegments.length - 1]?.total ?? 0;
    return (
      <div className="transcript-container">
        <div className="banner banner-info" role="status">
          <span>
            Transcribing audio
            {reportedTotal > 0
              ? ` (${sortedLiveSegments.length} of ${reportedTotal} segments)...`
              : "..."}
          </span>
        </div>

        {liveJoinedText.length > 0 ? (
          <div className="transcript-unified">
            <p style={{ margin: 0 }}>{liveJoinedText}</p>
          </div>
        ) : (
          <p style={{ color: "var(--muted)", fontSize: 15 }}>
            Preparing speech segments. Text will appear here as it finishes.
          </p>
        )}
      </div>
    );
  }

  if (recording.status === "error") {
    return (
      <div className="transcript-container">
        <div className="banner banner-error" role="alert">
          <div>
            <strong>Transcription failed.</strong>{" "}
            {recording.error_message || "An unknown error occurred."}
          </div>
        </div>
      </div>
    );
  }

  const renderCutTarget = (afterWordGlobalIdx: number) => {
    const boundary = cutBoundaries.get(afterWordGlobalIdx);
    if (!boundary) return null;
    const isSelected = afterWordGlobalIdx === closestCutIndex;

    return (
      <span
        style={{
          position: "relative",
          display: "inline-flex",
          alignItems: "center",
          verticalAlign: "middle",
          margin: "0 1px",
        }}
      >
        <button
          type="button"
          aria-label={`Split before ${boundary.nextWordText}`}
          title={`Split here (${formatDuration(boundary.boundaryMs)})`}
          onClick={(e) => {
            e.stopPropagation();
            onSelectSplitMs(boundary.boundaryMs);
          }}
          style={{
            appearance: "none",
            border: "none",
            padding: "0 2px",
            margin: 0,
            background: "transparent",
            cursor: "pointer",
            display: "inline-flex",
            alignItems: "center",
            justifyContent: "center",
            height: "1.35em",
            minWidth: isSelected ? 8 : 6,
            borderRadius: 3,
          }}
        >
          <span
            aria-hidden="true"
            style={{
              display: "inline-block",
              width: isSelected ? 3 : 1,
              height: isSelected ? "1.3em" : "0.9em",
              borderRadius: 2,
              background: isSelected ? "#f59e0b" : "var(--border)",
              boxShadow: isSelected ? "0 0 0 2px rgba(245, 158, 11, 0.28)" : "none",
              transition: "background-color 100ms ease, width 100ms ease",
            }}
          />
        </button>
      </span>
    );
  };

  return (
    <div className="transcript-container">
      {recording.is_stitched && (
        <div
          style={{
            fontSize: 12,
            color: "var(--muted)",
            marginBottom: 14,
            paddingBottom: 10,
            borderBottom: "1px solid var(--border)",
          }}
        >
          Stitched from {recording.clips.length}{" "}
          {recording.clips.length === 1 ? "clip" : "clips"}
        </div>
      )}

      {showRetentionWarning && activeRevision && (
        <div className="banner banner-warn" role="status">
          <span>
            Polished text changed substantially (
            {Math.round(activeRevision.retention_score * 100)}% retained
            {activeRevision.flagged_segment_ids.length > 0
              ? `, ${activeRevision.flagged_segment_ids.length} flagged`
              : ""}
            ).
          </span>
          <div className="row-inline" style={{ gap: 6, flexShrink: 0 }}>
            <button type="button" className="btn btn-sm" onClick={onSwitchToDiff}>
              Inspect Diff
            </button>
            <button type="button" className="btn btn-sm" onClick={onRevertToRaw}>
              Revert to Raw
            </button>
          </div>
        </div>
      )}

      {recording.segments.length === 0 ? (
        <p style={{ color: "var(--muted)", fontSize: 15 }}>
          No speech detected in this recording.
        </p>
      ) : isEditing ? (
        <form onSubmit={handleSubmitEdit} className="transcript-unified">
          <textarea
            id="transcript-unified-edit"
            ref={unifiedTextareaRef}
            aria-label="Edit transcript"
            className="transcript-edit-textarea transcript-edit-unified"
            value={unifiedDraft}
            disabled={isSavingEdit}
            onChange={(e) => {
              const val = e.target.value;
              setDraftState({ sessionKey: editSessionKey, text: val });
              autoResizeTextarea(e.currentTarget);
            }}
          />

          <div className="transcript-edit-actions">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={isSavingEdit}
            >
              {isSavingEdit ? "Saving..." : "Save Edits"}
            </button>
            <button
              type="button"
              className="btn"
              disabled={isSavingEdit}
              onClick={onCancelEdit}
            >
              Cancel
            </button>
          </div>
        </form>
      ) : viewMode === "diff" ? (
        activeRevision ? (
          <div className="transcript-unified">
            <p style={{ margin: 0 }}>
              {unifiedDiffTokens.length === 0 ? (
                <span style={{ color: "var(--muted)" }}>(empty)</span>
              ) : (
                unifiedDiffTokens.map((tok, i) => (
                  <Fragment key={`tok-${i}`}>
                    {i > 0 && " "}
                    {tok.type === "add" ? (
                      <ins className="diff-add">{tok.text}</ins>
                    ) : tok.type === "remove" ? (
                      <del className="diff-remove">{tok.text}</del>
                    ) : (
                      <span>{tok.text}</span>
                    )}
                  </Fragment>
                ))
              )}
            </p>
            {renderEntityWarnings()}
          </div>
        ) : (
          <div className="banner banner-info">
            <span>No polished or edited version yet to compare against raw text.</span>
          </div>
        )
      ) : viewMode === "refined" && activeRevision ? (
        <div className="transcript-unified">
          <p style={{ margin: 0, whiteSpace: "pre-wrap" }}>
            {fullRefinedText.length > 0 ? (
              fullRefinedText
            ) : (
              <span style={{ color: "var(--muted)" }}>(empty)</span>
            )}
          </p>
          {renderEntityWarnings()}
        </div>
      ) : (
        <div className="transcript-unified">
          <p style={{ margin: 0 }}>
            {nonEmptyRawSegments.map((seg, sIdx) => {
              const hasNextSeg = sIdx < nonEmptyRawSegments.length - 1;
              if (seg.words.length > 0) {
                return (
                  <Fragment key={seg.id}>
                    {seg.words.map((w, wIdx) => {
                      const globalIdx = wordIndexById.get(w.id) ?? -1;
                      const isWordActive =
                        hasAudio &&
                        currentTimeMs >= w.start_ms &&
                        currentTimeMs < w.end_ms;
                      const hasNextWordInSeg = wIdx < seg.words.length - 1;
                      const hasNextWordGlobal =
                        globalIdx >= 0 && globalIdx < orderedWords.length - 1;
                      const isLowConfidence =
                        w.confidence > 0 && w.confidence < 0.7;

                      return (
                        <Fragment key={w.id}>
                          <span
                            className={`transcript-word${hasAudio ? "" : " no-audio"}${isWordActive ? " active" : ""}${isLowConfidence ? " word-low-confidence" : ""}`}
                            title={
                              isLowConfidence
                                ? `${Math.round(w.confidence * 100)}% confidence`
                                : undefined
                            }
                            onClick={
                              hasAudio ? () => onSeekAndPlay(w.start_ms) : undefined
                            }
                          >
                            {w.word}
                          </span>
                          {splitMode && hasNextWordGlobal
                            ? renderCutTarget(globalIdx)
                            : hasNextWordInSeg || hasNextSeg
                              ? " "
                              : null}
                        </Fragment>
                      );
                    })}
                  </Fragment>
                );
              }

              const trimmed = seg.raw_text.trim();
              return (
                <Fragment key={seg.id}>
                  <span
                    className={`transcript-word${hasAudio ? "" : " no-audio"}`}
                    onClick={hasAudio ? () => onSeekAndPlay(seg.start_ms) : undefined}
                  >
                    {trimmed}
                  </span>
                  {hasNextSeg ? " " : null}
                </Fragment>
              );
            })}
          </p>
        </div>
      )}
    </div>
  );
}
