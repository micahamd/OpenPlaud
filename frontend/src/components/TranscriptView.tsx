import { Fragment, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import type {
  RecordingDetail,
  TranscriptSegment,
  TranscriptWord,
} from "../api/types";
import {
  analyzeSemanticEntityChanges,
  computeWordDiff,
  type EntityDiffWarning,
} from "../utils/diff";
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
  onRestoreRawSegment?: (segId: string, rawText: string) => void;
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

function autoResizeTextarea(el: HTMLTextAreaElement | null) {
  if (!el) return;
  el.style.height = "auto";
  el.style.height = `${Math.max(76, el.scrollHeight)}px`;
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
  onRestoreRawSegment,
  isSavingEdit,
}: TranscriptViewProps) {
  const activeRevision = recording.active_revision;
  const flaggedIds = useMemo(
    () => new Set(activeRevision?.flagged_segment_ids ?? []),
    [activeRevision],
  );

  const editSessionKey = `${recording.id}:${activeRevision?.id ?? "raw"}:${isEditing ? "1" : "0"}`;
  const [draftState, setDraftState] = useState<{
    sessionKey: string;
    values: Record<string, string>;
  }>({ sessionKey: editSessionKey, values: {} });
  const textareaRefs = useRef<Record<string, HTMLTextAreaElement | null>>({});

  const drafts = useMemo<Record<string, string>>(() => {
    const out: Record<string, string> = {};
    const overrides =
      draftState.sessionKey === editSessionKey ? draftState.values : null;
    for (const seg of recording.segments) {
      out[seg.id] =
        overrides && Object.prototype.hasOwnProperty.call(overrides, seg.id)
          ? overrides[seg.id]
          : (activeRevision?.segment_map[seg.id] ?? seg.raw_text);
    }
    return out;
  }, [recording.segments, activeRevision, draftState, editSessionKey]);

  useEffect(() => {
    if (!isEditing) return;
    for (const seg of recording.segments) {
      autoResizeTextarea(textareaRefs.current[seg.id] ?? null);
    }
  }, [isEditing, drafts, recording.segments]);

  const orderedWords = useMemo<OrderedWordEntry[]>(() => {
    const out: OrderedWordEntry[] = [];
    for (const seg of recording.segments) {
      for (const word of seg.words) {
        out.push({ globalIndex: out.length, word, segmentId: seg.id });
      }
    }
    return out;
  }, [recording.segments]);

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

  const paragraphs = useMemo<TranscriptSegment[][]>(() => {
    const groups: TranscriptSegment[][] = [];
    for (let idx = 0; idx < recording.segments.length; idx += 1) {
      const seg = recording.segments[idx];
      if (idx === 0 || seg.pause_before_ms >= 2500 || groups.length === 0) {
        groups.push([seg]);
      } else {
        groups[groups.length - 1].push(seg);
      }
    }
    return groups;
  }, [recording.segments]);

  const sortedLiveSegments = useMemo(
    () => [...liveSegments].sort((a, b) => a.index - b.index),
    [liveSegments],
  );

  const showRetentionWarning =
    viewMode === "refined" &&
    activeRevision !== null &&
    (activeRevision.retention_score < 0.85 ||
      activeRevision.flagged_segment_ids.length > 0);

  const entityWarningsBySegment = useMemo(() => {
    const map = new Map<string, EntityDiffWarning[]>();
    if (!activeRevision) return map;
    for (const seg of recording.segments) {
      const refinedText = activeRevision.segment_map[seg.id] ?? seg.raw_text;
      const warnings = analyzeSemanticEntityChanges(seg.raw_text, refinedText);
      if (warnings.length > 0) {
        map.set(seg.id, warnings);
      }
    }
    return map;
  }, [activeRevision, recording.segments]);

  const canInspectSpectrogram = Boolean(
    onOpenSpectrogramAt && (recording.has_spectrogram || recording.has_audio),
  );

  const renderEntityWarnings = (seg: TranscriptSegment) => {
    const warnings = entityWarningsBySegment.get(seg.id);
    if (!warnings || warnings.length === 0) return null;
    return (
      <div className="entity-warn-row">
        {warnings.map((w, idx) => (
          <span
            key={`${seg.id}-ew-${w.kind}-${idx}`}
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
        {onRestoreRawSegment && (
          <button
            type="button"
            className="entity-action-btn"
            onClick={(e) => {
              e.stopPropagation();
              onRestoreRawSegment(seg.id, seg.raw_text);
            }}
          >
            Restore Raw
          </button>
        )}
        {canInspectSpectrogram && onOpenSpectrogramAt && (
          <button
            type="button"
            className="entity-action-btn"
            onClick={(e) => {
              e.stopPropagation();
              onOpenSpectrogramAt(seg.start_ms);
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
    if (isSavingEdit) return;
    void onSaveManualEdit(drafts);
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

        {sortedLiveSegments.length > 0 ? (
          <div>
            {sortedLiveSegments.map((seg) => (
              <div key={`${seg.index}-${seg.start_ms}`} className="transcript-segment">
                <div className="transcript-segment-header">
                  <span className="segment-timestamp">
                    {formatDuration(seg.start_ms)}
                  </span>
                </div>
                <p style={{ margin: 0 }}>{seg.text}</p>
              </div>
            ))}
          </div>
        ) : (
          <p style={{ color: "var(--muted)", fontSize: 15 }}>
            Preparing speech segments. Lines will appear here as they finish.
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
        <form onSubmit={handleSubmitEdit}>
          {recording.segments.map((seg) => (
            <div key={seg.id} className="transcript-segment">
              <div className="transcript-segment-header">
                <label
                  htmlFor={`seg-edit-${seg.id}`}
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: 11.5,
                    color: "var(--muted)",
                  }}
                >
                  [{formatDuration(seg.start_ms)} - {formatDuration(seg.end_ms)}]
                </label>
              </div>
              <textarea
                id={`seg-edit-${seg.id}`}
                ref={(el) => {
                  textareaRefs.current[seg.id] = el;
                }}
                className="transcript-edit-textarea"
                value={drafts[seg.id] ?? ""}
                disabled={isSavingEdit}
                onChange={(e) => {
                  const val = e.target.value;
                  setDraftState((prev) => ({
                    sessionKey: editSessionKey,
                    values: {
                      ...(prev.sessionKey === editSessionKey ? prev.values : {}),
                      [seg.id]: val,
                    },
                  }));
                  autoResizeTextarea(e.currentTarget);
                }}
              />
            </div>
          ))}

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
          <div>
            {recording.segments.map((seg) => {
              const refinedText = activeRevision.segment_map[seg.id] ?? seg.raw_text;
              const tokens = computeWordDiff(seg.raw_text, refinedText);
              const isFlagged = flaggedIds.has(seg.id);

              return (
                <div
                  key={seg.id}
                  className={`transcript-segment${isFlagged ? " flagged" : ""}`}
                >
                  <div className="transcript-segment-header">
                    {hasAudio ? (
                      <button
                        type="button"
                        className="segment-timestamp"
                        onClick={() => onSeekAndPlay(seg.start_ms)}
                      >
                        {formatDuration(seg.start_ms)}
                      </button>
                    ) : (
                      <span className="segment-timestamp no-audio">
                        {formatDuration(seg.start_ms)}
                      </span>
                    )}
                    {isFlagged && <span className="pill pill-warn">Flagged</span>}
                  </div>
                    <p style={{ margin: 0 }}>
                    {tokens.length === 0 ? (
                      <span style={{ color: "var(--muted)" }}>(empty)</span>
                    ) : (
                      tokens.map((tok, i) => (
                        <Fragment key={`${seg.id}-tok-${i}`}>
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
                  {renderEntityWarnings(seg)}
                </div>
              );
            })}
          </div>
        ) : (
          <div className="banner banner-info">
            <span>No polished or edited version yet to compare against raw text.</span>
          </div>
        )
      ) : viewMode === "refined" && activeRevision ? (
        <div>
          {recording.segments.map((seg) => {
            const text = activeRevision.segment_map[seg.id] ?? seg.raw_text;
            const isActive =
              currentTimeMs >= seg.start_ms && currentTimeMs < seg.end_ms;
            const isFlagged = flaggedIds.has(seg.id);

            return (
              <div
                key={seg.id}
                className={`transcript-segment${isFlagged ? " flagged" : ""}`}
                style={
                  isActive
                    ? {
                        background: isFlagged ? "var(--warn-bg)" : "var(--accent-soft)",
                      }
                    : undefined
                }
                onClick={hasAudio ? () => onSeekAndPlay(seg.start_ms) : undefined}
                role={hasAudio ? "button" : undefined}
                tabIndex={hasAudio ? 0 : undefined}
                onKeyDown={
                  hasAudio
                    ? (e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          onSeekAndPlay(seg.start_ms);
                        }
                      }
                    : undefined
                }
              >
                <div className="transcript-segment-header">
                  <span className={`segment-timestamp${hasAudio ? "" : " no-audio"}`}>
                    {formatDuration(seg.start_ms)}
                  </span>
                  {isFlagged && <span className="pill pill-warn">Flagged</span>}
                </div>
                <p style={{ margin: 0 }}>{text}</p>
                {renderEntityWarnings(seg)}
              </div>
            );
          })}
        </div>
      ) : (
        <div>
          {paragraphs.map((group, pIdx) => {
            const firstSeg = group[0];
            return (
              <div key={`para-${firstSeg.id}-${pIdx}`} className="transcript-segment">
                <div className="transcript-segment-header">
                  {hasAudio ? (
                    <button
                      type="button"
                      className="segment-timestamp"
                      onClick={() => onSeekAndPlay(firstSeg.start_ms)}
                    >
                      {formatDuration(firstSeg.start_ms)}
                    </button>
                  ) : (
                    <span className="segment-timestamp no-audio">
                      {formatDuration(firstSeg.start_ms)}
                    </span>
                  )}
                </div>

                <p style={{ margin: 0 }}>
                  {group.map((seg, sIdx) => (
                    <Fragment key={seg.id}>
                      {seg.words.length > 0 ? (
                        seg.words.map((w, wIdx) => {
                          const globalIdx = wordIndexById.get(w.id) ?? -1;
                          const isWordActive =
                            hasAudio &&
                            currentTimeMs >= w.start_ms &&
                            currentTimeMs < w.end_ms;
                          const hasNextWordInSameGroup =
                            wIdx < seg.words.length - 1 || sIdx < group.length - 1;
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
                                : hasNextWordInSameGroup
                                  ? " "
                                  : null}
                            </Fragment>
                          );
                        })
                      ) : (
                        <>
                          <span
                            className={`transcript-word${hasAudio ? "" : " no-audio"}`}
                            onClick={
                              hasAudio ? () => onSeekAndPlay(seg.start_ms) : undefined
                            }
                          >
                            {seg.raw_text}
                          </span>
                          {sIdx < group.length - 1 ? " " : null}
                        </>
                      )}
                    </Fragment>
                  ))}
                </p>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
