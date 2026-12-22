import { useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import type { RecordingSummary } from "../api/types";
import { engineLabel, formatDuration } from "../utils/format";

export interface StitchPayload {
  recording_ids: string[];
  title?: string;
  trim_dead_air: boolean;
  pause_gap_ms: number;
  fade_ms: number;
  normalize_loudness: boolean;
}

export interface StitchModalProps {
  open: boolean;
  availableRecordings: RecordingSummary[];
  initialOrderedIds: string[];
  onClose: () => void;
  onStitch: (payload: StitchPayload) => Promise<void>;
  isSubmitting: boolean;
  error: string | null;
}

interface SequenceItem {
  key: string;
  recordingId: string;
}

const PAUSE_OPTIONS = [0, 300, 500, 1000] as const;
const DEFAULT_FADE_MS = 25;

export function StitchModal({
  open,
  availableRecordings,
  initialOrderedIds,
  onClose,
  onStitch,
  isSubmitting,
  error,
}: StitchModalProps) {
  const nextKeyRef = useRef(1);
  const wasOpenRef = useRef(false);

  const [items, setItems] = useState<SequenceItem[]>([]);
  const [title, setTitle] = useState("");
  const [trimDeadAir, setTrimDeadAir] = useState(true);
  const [normalizeLoudness, setNormalizeLoudness] = useState(true);
  const [pauseGapMs, setPauseGapMs] = useState<number>(500);
  const [dragIndex, setDragIndex] = useState<number | null>(null);
  const [dragOverIndex, setDragOverIndex] = useState<number | null>(null);

  const recordingsById = useMemo(() => {
    const map = new Map<string, RecordingSummary>();
    for (const rec of availableRecordings) {
      map.set(rec.id, rec);
    }
    return map;
  }, [availableRecordings]);

  const readyRecordings = useMemo(
    () =>
      availableRecordings.filter(
        (rec) => rec.status === "ready" && Boolean(rec.active_audio_asset_id),
      ),
    [availableRecordings],
  );

  useEffect(() => {
    if (open && !wasOpenRef.current) {
      const initial: SequenceItem[] = initialOrderedIds
        .filter((id) => recordingsById.has(id))
        .map((id) => ({
          key: `clip-${nextKeyRef.current++}`,
          recordingId: id,
        }));
      setItems(initial);
      setTitle("");
      setTrimDeadAir(true);
      setNormalizeLoudness(true);
      setPauseGapMs(500);
      setDragIndex(null);
      setDragOverIndex(null);
    }
    wasOpenRef.current = open;
  }, [open, initialOrderedIds, recordingsById]);

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !isSubmitting) {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, isSubmitting, onClose]);

  if (!open) {
    return null;
  }

  const moveItem = (fromIndex: number, toIndex: number) => {
    if (
      fromIndex === toIndex ||
      fromIndex < 0 ||
      toIndex < 0 ||
      fromIndex >= items.length ||
      toIndex >= items.length
    ) {
      return;
    }
    setItems((prev) => {
      const next = [...prev];
      const [moved] = next.splice(fromIndex, 1);
      if (!moved) return prev;
      next.splice(toIndex, 0, moved);
      return next;
    });
  };

  const removeItem = (index: number) => {
    setItems((prev) => prev.filter((_, i) => i !== index));
  };

  const addRecording = (recordingId: string) => {
    if (!recordingId || !recordingsById.has(recordingId)) return;
    setItems((prev) => [
      ...prev,
      { key: `clip-${nextKeyRef.current++}`, recordingId },
    ]);
  };

  const handleDragStart = (index: number, event: DragEvent<HTMLDivElement>) => {
    if (isSubmitting) return;
    setDragIndex(index);
    event.dataTransfer.effectAllowed = "move";
    event.dataTransfer.setData("text/plain", String(index));
  };

  const handleDragOver = (index: number, event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
    if (dragOverIndex !== index) {
      setDragOverIndex(index);
    }
  };

  const handleDrop = (targetIndex: number, event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    const raw = event.dataTransfer.getData("text/plain");
    const parsed = raw !== "" ? Number(raw) : NaN;
    const sourceIndex = dragIndex ?? (Number.isInteger(parsed) ? parsed : -1);
    if (sourceIndex >= 0 && sourceIndex !== targetIndex) {
      moveItem(sourceIndex, targetIndex);
    }
    setDragIndex(null);
    setDragOverIndex(null);
  };

  const handleDragEnd = () => {
    setDragIndex(null);
    setDragOverIndex(null);
  };

  const totalDurationMs =
    items.reduce((sum, item) => {
      const rec = recordingsById.get(item.recordingId);
      return sum + (rec ? rec.total_duration_ms : 0);
    }, 0) + (items.length > 1 ? (items.length - 1) * pauseGapMs : 0);

  const canSubmit = items.length >= 2 && !isSubmitting;

  const handleSubmit = async () => {
    if (!canSubmit) return;
    const trimmedTitle = title.trim();
    const payload: StitchPayload = {
      recording_ids: items.map((item) => item.recordingId),
      trim_dead_air: trimDeadAir,
      pause_gap_ms: pauseGapMs,
      fade_ms: DEFAULT_FADE_MS,
      normalize_loudness: normalizeLoudness,
    };
    if (trimmedTitle) {
      payload.title = trimmedTitle;
    }
    await onStitch(payload);
  };

  const notYetInList = readyRecordings.filter(
    (rec) => !items.some((item) => item.recordingId === rec.id),
  );
  const alreadyInList = readyRecordings.filter((rec) =>
    items.some((item) => item.recordingId === rec.id),
  );

  return (
    <div
      className="modal-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget && !isSubmitting) {
          onClose();
        }
      }}
    >
      <div
        className="modal-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="stitch-modal-title"
        style={{ maxWidth: 520 }}
      >
        <div className="modal-header">
          <h2 id="stitch-modal-title">Stitch Recordings</h2>
          <button
            type="button"
            className="btn btn-ghost btn-icon btn-sm"
            onClick={onClose}
            disabled={isSubmitting}
            aria-label="Close dialog"
          >
            &times;
          </button>
        </div>

        <div className="modal-body">
          {error && (
            <div className="banner banner-error" role="alert" style={{ marginBottom: 0 }}>
              <span>{error}</span>
            </div>
          )}

          <div className="field-row">
            <label htmlFor="stitch-title-input" className="field-label">
              Title (optional)
            </label>
            <input
              id="stitch-title-input"
              type="text"
              className="text-input"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Stitched Recording"
              disabled={isSubmitting}
            />
          </div>

          <div className="field-row">
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
              }}
            >
              <span className="field-label">
                Sequence ({items.length} clip{items.length === 1 ? "" : "s"})
              </span>
              {items.length > 0 && (
                <span
                  className="field-help"
                  style={{ fontVariantNumeric: "tabular-nums" }}
                >
                  Est. {formatDuration(totalDurationMs)}
                </span>
              )}
            </div>

            <div
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 6,
                maxHeight: 240,
                overflowY: "auto",
                padding: 2,
              }}
            >
              {items.length === 0 ? (
                <div
                  style={{
                    padding: "16px 12px",
                    textAlign: "center",
                    fontSize: 12.5,
                    color: "var(--muted)",
                    border: "1px dashed var(--border)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  Add at least 2 recordings below to stitch them together.
                </div>
              ) : (
                items.map((item, idx) => {
                  const rec = recordingsById.get(item.recordingId);
                  if (!rec) return null;
                  const isDragOver = dragOverIndex === idx && dragIndex !== idx;

                  return (
                    <div
                      key={item.key}
                      draggable={!isSubmitting}
                      onDragStart={(e) => handleDragStart(idx, e)}
                      onDragOver={(e) => handleDragOver(idx, e)}
                      onDrop={(e) => handleDrop(idx, e)}
                      onDragEnd={handleDragEnd}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 8,
                        padding: "8px 10px",
                        borderRadius: "var(--radius-sm)",
                        border: isDragOver
                          ? "1px solid var(--accent)"
                          : "1px solid var(--border)",
                        background: isDragOver
                          ? "var(--accent-soft)"
                          : "var(--bg)",
                        opacity: dragIndex === idx ? 0.55 : 1,
                        cursor: isSubmitting ? "default" : "grab",
                      }}
                    >
                      <span
                        aria-hidden="true"
                        style={{
                          width: 22,
                          height: 22,
                          borderRadius: "50%",
                          background: "var(--surface-subtle)",
                          border: "1px solid var(--border)",
                          fontSize: 11.5,
                          fontWeight: 650,
                          fontVariantNumeric: "tabular-nums",
                          display: "inline-flex",
                          alignItems: "center",
                          justifyContent: "center",
                          flexShrink: 0,
                          color: "var(--ink)",
                        }}
                      >
                        {idx + 1}
                      </span>

                      <div style={{ flex: "1 1 auto", minWidth: 0 }}>
                        <div
                          style={{
                            fontSize: 13,
                            fontWeight: 600,
                            whiteSpace: "nowrap",
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                          }}
                        >
                          {rec.title || "Untitled Recording"}
                        </div>
                        <div
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: 6,
                            fontSize: 11.5,
                            color: "var(--muted)",
                            fontVariantNumeric: "tabular-nums",
                          }}
                        >
                          <span>{formatDuration(rec.total_duration_ms)}</span>
                          <span aria-hidden="true">&middot;</span>
                          <span>{engineLabel(rec.transcription_engine)}</span>
                        </div>
                      </div>

                      <div
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 2,
                          flexShrink: 0,
                        }}
                      >
                        <button
                          type="button"
                          className="btn btn-ghost btn-icon btn-sm"
                          disabled={isSubmitting || idx === 0}
                          onClick={() => moveItem(idx, idx - 1)}
                          aria-label={`Move ${rec.title || "clip"} up`}
                          title="Move up"
                        >
                          &#8593;
                        </button>
                        <button
                          type="button"
                          className="btn btn-ghost btn-icon btn-sm"
                          disabled={isSubmitting || idx === items.length - 1}
                          onClick={() => moveItem(idx, idx + 1)}
                          aria-label={`Move ${rec.title || "clip"} down`}
                          title="Move down"
                        >
                          &#8595;
                        </button>
                        <button
                          type="button"
                          className="btn btn-ghost btn-icon btn-sm"
                          disabled={isSubmitting}
                          onClick={() => removeItem(idx)}
                          aria-label={`Remove ${rec.title || "clip"}`}
                          title="Remove"
                        >
                          &times;
                        </button>
                      </div>
                    </div>
                  );
                })
              )}
            </div>

            {readyRecordings.length > 0 && (
              <select
                className="select-input"
                aria-label="Add recording to stitch sequence"
                value=""
                disabled={isSubmitting}
                onChange={(e) => addRecording(e.target.value)}
              >
                <option value="">+ Add recording</option>
                {notYetInList.map((rec) => (
                  <option key={rec.id} value={rec.id}>
                    {rec.title || "Untitled Recording"} (
                    {formatDuration(rec.total_duration_ms)})
                  </option>
                ))}
                {alreadyInList.length > 0 && notYetInList.length > 0 && (
                  <option disabled value="__sep__">
                    ──────────
                  </option>
                )}
                {alreadyInList.map((rec) => (
                  <option key={`dup-${rec.id}`} value={rec.id}>
                    {rec.title || "Untitled Recording"} (
                    {formatDuration(rec.total_duration_ms)}) — add again
                  </option>
                ))}
              </select>
            )}
          </div>

          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 10,
              padding: 12,
              borderRadius: "var(--radius-sm)",
              background: "var(--surface-subtle)",
              border: "1px solid var(--border)",
            }}
          >
            <label
              style={{
                display: "flex",
                alignItems: "center",
                gap: 8,
                fontSize: 13,
                cursor: isSubmitting ? "default" : "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={trimDeadAir}
                disabled={isSubmitting}
                onChange={(e) => setTrimDeadAir(e.target.checked)}
              />
              <span>Trim leading and trailing dead air</span>
            </label>

            <label
              style={{
                display: "flex",
                alignItems: "center",
                gap: 8,
                fontSize: 13,
                cursor: isSubmitting ? "default" : "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={normalizeLoudness}
                disabled={isSubmitting}
                onChange={(e) => setNormalizeLoudness(e.target.checked)}
              />
              <span>Level volume across clips</span>
            </label>

            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 12,
                paddingTop: 2,
              }}
            >
              <label
                htmlFor="stitch-pause-select"
                style={{ fontSize: 13, color: "var(--ink)" }}
              >
                Pause between clips
              </label>
              <select
                id="stitch-pause-select"
                className="select-input"
                value={pauseGapMs}
                disabled={isSubmitting}
                onChange={(e) => setPauseGapMs(Number(e.target.value))}
              >
                {PAUSE_OPTIONS.map((ms) => (
                  <option key={ms} value={ms}>
                    {ms} ms
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        <div className="modal-footer">
          <button
            type="button"
            className="btn"
            onClick={onClose}
            disabled={isSubmitting}
          >
            Cancel
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={!canSubmit}
            onClick={() => {
              void handleSubmit();
            }}
          >
            {isSubmitting ? "Stitching..." : "Stitch Recordings"}
          </button>
        </div>
      </div>
    </div>
  );
}
