import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { api } from "../api/client";
import type { SpectrogramData, TranscriptWord } from "../api/types";
import { formatDuration, formatPreciseTime } from "../utils/format";

export interface SpectrogramEditorProps {
  recordingId: string;
  hasAudio: boolean;
  durationMs: number;
  currentTimeMs: number;
  words: TranscriptWord[];
  splitMs: number;
  isSplitting: boolean;
  onChangeSplitMs: (ms: number) => void;
  onPreviewRange: (startMs: number, endMs: number) => void;
  onExecuteSplit: (opts: {
    split_ms: number;
    smart_snap: boolean;
    keep_original: boolean;
  }) => Promise<void>;
  onClose: () => void;
}

const ZOOM_LEVELS = [1, 2, 4, 8] as const;
type ZoomLevel = (typeof ZOOM_LEVELS)[number];

const CANVAS_HEIGHT = 148;
const TOP_WORD_TICK_HEIGHT = 6;
const BOTTOM_AXIS_HEIGHT = 18;

const COLOR_STOPS: Array<{ t: number; r: number; g: number; b: number }> = [
  { t: 0.0, r: 15, g: 23, b: 42 }, // #0f172a deep slate
  { t: 0.42, r: 30, g: 96, b: 120 }, // #1e6078 muted steel/teal
  { t: 0.82, r: 246, g: 208, b: 134 }, // #f6d086 soft amber
  { t: 1.0, r: 255, g: 250, b: 240 }, // #fffaf0 warm ivory
];

const COLORMAP_LUT: Uint8Array = (() => {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i += 1) {
    const t = i / 255;
    let low = COLOR_STOPS[0];
    let high = COLOR_STOPS[COLOR_STOPS.length - 1];
    for (let s = 0; s < COLOR_STOPS.length - 1; s += 1) {
      if (t >= COLOR_STOPS[s].t && t <= COLOR_STOPS[s + 1].t) {
        low = COLOR_STOPS[s];
        high = COLOR_STOPS[s + 1];
        break;
      }
    }
    const span = high.t - low.t || 1;
    const f = Math.min(1, Math.max(0, (t - low.t) / span));
    lut[i * 3] = Math.round(low.r + (high.r - low.r) * f);
    lut[i * 3 + 1] = Math.round(low.g + (high.g - low.g) * f);
    lut[i * 3 + 2] = Math.round(low.b + (high.b - low.b) * f);
  }
  return lut;
})();

function pickTickIntervalMs(visibleDurationMs: number): number {
  const candidates = [500, 1000, 2000, 5000, 10000, 15000, 30000, 60000, 120000, 300000];
  const target = visibleDurationMs / 8;
  for (const c of candidates) {
    if (c >= target) return c;
  }
  return 600000;
}

function clampSplitMs(ms: number, totalDurationMs: number): number {
  if (totalDurationMs <= 0) return 0;
  const maxMs = Math.max(100, totalDurationMs - 100);
  return Math.round(Math.min(maxMs, Math.max(100, ms)));
}

function buildOffscreenSpectrogram(spec: SpectrogramData): HTMLCanvasElement {
  const offscreen = document.createElement("canvas");
  const nFrames = Math.max(1, spec.nFrames);
  const nMels = Math.max(1, spec.nMels);
  offscreen.width = nFrames;
  offscreen.height = nMels;

  const ctx = offscreen.getContext("2d");
  if (!ctx) return offscreen;

  const image = ctx.createImageData(nFrames, nMels);
  const pixels = image.data;
  const src = spec.data;

  for (let t = 0; t < nFrames; t += 1) {
    const frameOffset = t * nMels;
    for (let m = 0; m < nMels; m += 1) {
      const value = frameOffset + m < src.length ? src[frameOffset + m] : 0;
      const lutIdx = value * 3;
      // Bin 0 is lowest frequency -> draw at bottom so high frequencies are on top.
      const y = nMels - 1 - m;
      const px = (y * nFrames + t) * 4;
      pixels[px] = COLORMAP_LUT[lutIdx];
      pixels[px + 1] = COLORMAP_LUT[lutIdx + 1];
      pixels[px + 2] = COLORMAP_LUT[lutIdx + 2];
      pixels[px + 3] = 255;
    }
  }

  ctx.putImageData(image, 0, 0);
  return offscreen;
}

export function SpectrogramEditor({
  recordingId,
  hasAudio,
  durationMs,
  currentTimeMs,
  words,
  splitMs,
  isSplitting,
  onChangeSplitMs,
  onPreviewRange,
  onExecuteSplit,
  onClose,
}: SpectrogramEditorProps) {
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const isDraggingRef = useRef(false);

  const [specState, setSpecState] = useState<{
    recordingId: string;
    data: SpectrogramData | null;
    error: string | null;
  } | null>(null);
  const [zoom, setZoom] = useState<ZoomLevel>(1);
  const [smartSnap, setSmartSnap] = useState(true);
  const [keepOriginal, setKeepOriginal] = useState(true);
  const [viewportWidth, setViewportWidth] = useState(720);

  const isCurrentState = specState !== null && specState.recordingId === recordingId;
  const spec = isCurrentState ? specState.data : null;
  const error = isCurrentState ? specState.error : null;
  const loading = !isCurrentState;

  useEffect(() => {
    let aborted = false;
    offscreenRef.current = null;

    api
      .fetchSpectrogram(recordingId)
      .then((data) => {
        if (aborted) return;
        offscreenRef.current = buildOffscreenSpectrogram(data);
        setSpecState({ recordingId, data, error: null });
      })
      .catch((err: unknown) => {
        if (aborted) return;
        const message = err instanceof Error ? err.message : "Failed to load spectrogram";
        setSpecState({ recordingId, data: null, error: message });
      });

    return () => {
      aborted = true;
    };
  }, [recordingId]);

  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) return;

    const updateWidth = () => {
      const next = Math.max(240, Math.floor(el.clientWidth));
      setViewportWidth(next);
    };

    updateWidth();
    if (typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", updateWidth);
      return () => window.removeEventListener("resize", updateWidth);
    }

    const observer = new ResizeObserver(updateWidth);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const effectiveDurationMs =
    durationMs > 0 ? durationMs : spec?.durationMs && spec.durationMs > 0 ? spec.durationMs : 0;

  const logicalWidth = Math.max(viewportWidth, Math.round(viewportWidth * zoom));

  const boundarySnippet = useMemo(() => {
    if (words.length === 0) {
      return "No word timestamps available";
    }
    const before: string[] = [];
    const after: string[] = [];
    for (const w of words) {
      const midpoint = (w.start_ms + w.end_ms) / 2;
      if (midpoint <= splitMs) {
        before.push(w.word);
      } else {
        after.push(w.word);
      }
    }
    const beforeSlice = before.slice(-3);
    const afterSlice = after.slice(0, 3);
    const left =
      beforeSlice.length > 0
        ? `${before.length > 3 ? "... " : ""}${beforeSlice.join(" ")}`
        : "(start)";
    const right =
      afterSlice.length > 0
        ? `${afterSlice.join(" ")}${after.length > 3 ? " ..." : ""}`
        : "(end)";
    return `${left}  |  ${right}`;
  }, [words, splitMs]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const pixelW = Math.max(1, Math.round(logicalWidth * dpr));
    const pixelH = Math.max(1, Math.round(CANVAS_HEIGHT * dpr));

    if (canvas.width !== pixelW || canvas.height !== pixelH) {
      canvas.width = pixelW;
      canvas.height = pixelH;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Base slate background
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, logicalWidth, CANVAS_HEIGHT);

    const imageHeight = CANVAS_HEIGHT - BOTTOM_AXIS_HEIGHT;

    if (spec && offscreenRef.current) {
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(offscreenRef.current, 0, 0, logicalWidth, imageHeight);
    }

    // Subtle horizontal grid lines
    ctx.strokeStyle = "rgba(255, 250, 240, 0.08)";
    ctx.lineWidth = 1;
    for (let row = 1; row <= 3; row += 1) {
      const y = Math.round((imageHeight * row) / 4) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(logicalWidth, y);
      ctx.stroke();
    }

    // Bottom axis bar
    ctx.fillStyle = "rgba(15, 23, 42, 0.94)";
    ctx.fillRect(0, imageHeight, logicalWidth, BOTTOM_AXIS_HEIGHT);
    ctx.strokeStyle = "rgba(255, 250, 240, 0.14)";
    ctx.beginPath();
    ctx.moveTo(0, imageHeight + 0.5);
    ctx.lineTo(logicalWidth, imageHeight + 0.5);
    ctx.stroke();

    if (effectiveDurationMs > 0) {
      // Time grid & tick labels
      const visibleMs = effectiveDurationMs / zoom;
      const tickStepMs = pickTickIntervalMs(visibleMs);
      ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
      ctx.textBaseline = "middle";
      ctx.fillStyle = "rgba(226, 232, 240, 0.78)";
      ctx.strokeStyle = "rgba(255, 250, 240, 0.12)";

      let lastLabelRight = -100;
      for (let t = 0; t <= effectiveDurationMs; t += tickStepMs) {
        const x = (t / effectiveDurationMs) * logicalWidth;
        const crispX = Math.round(x) + 0.5;

        ctx.beginPath();
        ctx.moveTo(crispX, 0);
        ctx.lineTo(crispX, imageHeight + 3);
        ctx.stroke();

        const label = formatDuration(t);
        const textWidth = ctx.measureText(label).width;
        let labelX = x + 3;
        if (labelX + textWidth > logicalWidth - 2) {
          labelX = Math.max(2, logicalWidth - textWidth - 2);
        }
        if (labelX > lastLabelRight + 6) {
          ctx.fillText(label, labelX, imageHeight + BOTTOM_AXIS_HEIGHT / 2 + 0.5);
          lastLabelRight = labelX + textWidth;
        }
      }

      // Word-boundary ticks along top edge at zoom >= 2
      if (zoom >= 2 && words.length > 0) {
        ctx.strokeStyle = "rgba(255, 250, 240, 0.42)";
        ctx.lineWidth = 1;
        for (const w of words) {
          const x = Math.round((w.start_ms / effectiveDurationMs) * logicalWidth) + 0.5;
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, TOP_WORD_TICK_HEIGHT);
          ctx.stroke();
        }
      }

      // Playhead line (only when raw audio is retained)
      if (hasAudio) {
        const playX = Math.min(
          logicalWidth,
          Math.max(0, (currentTimeMs / effectiveDurationMs) * logicalWidth),
        );
        ctx.save();
        ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(playX, 0);
        ctx.lineTo(playX, imageHeight);
        ctx.stroke();
        ctx.restore();
      }

      // Prominent draggable vertical split handle
      const splitX = Math.min(
        logicalWidth,
        Math.max(0, (splitMs / effectiveDurationMs) * logicalWidth),
      );
      ctx.save();
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2;
      ctx.shadowColor = "rgba(0, 0, 0, 0.45)";
      ctx.shadowBlur = 4;
      ctx.beginPath();
      ctx.moveTo(splitX, 0);
      ctx.lineTo(splitX, CANVAS_HEIGHT);
      ctx.stroke();

      // Small grab knob at top
      const knobWidth = 14;
      const knobHeight = 10;
      const knobX = Math.min(
        logicalWidth - knobWidth / 2,
        Math.max(knobWidth / 2, splitX),
      );
      ctx.fillStyle = "#f59e0b";
      ctx.beginPath();
      ctx.moveTo(knobX - knobWidth / 2, 0);
      ctx.lineTo(knobX + knobWidth / 2, 0);
      ctx.lineTo(knobX + knobWidth / 2, knobHeight - 4);
      ctx.lineTo(knobX, knobHeight);
      ctx.lineTo(knobX - knobWidth / 2, knobHeight - 4);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
  }, [spec, hasAudio, logicalWidth, effectiveDurationMs, zoom, words, currentTimeMs, splitMs]);

  const updateSplitFromClientX = useCallback(
    (clientX: number) => {
      const canvas = canvasRef.current;
      if (!canvas || effectiveDurationMs <= 0) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0) return;
      const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
      const rawMs = ratio * effectiveDurationMs;
      onChangeSplitMs(clampSplitMs(rawMs, effectiveDurationMs));
    },
    [effectiveDurationMs, onChangeSplitMs],
  );

  const handlePointerDown = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (effectiveDurationMs <= 0) return;
    isDraggingRef.current = true;
    event.currentTarget.setPointerCapture(event.pointerId);
    updateSplitFromClientX(event.clientX);
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!isDraggingRef.current) return;
    updateSplitFromClientX(event.clientX);
  };

  const handlePointerUp = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!isDraggingRef.current) return;
    isDraggingRef.current = false;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const handleExecuteSplit = () => {
    if (isSplitting || effectiveDurationMs <= 200) return;
    void onExecuteSplit({
      split_ms: clampSplitMs(splitMs, effectiveDurationMs),
      smart_snap: smartSnap,
      keep_original: keepOriginal,
    });
  };

  return (
    <section className="spectrogram-panel" aria-label="Spectrogram and split editor">
      <div className="spectrogram-toolbar">
        <div className="row-inline" style={{ flexWrap: "wrap", gap: 8 }}>
          <span style={{ fontSize: 12.5, fontWeight: 600, color: "var(--ink)" }}>
            Spectrogram Split
          </span>
          <span
            className="pill pill-warn"
            style={{
              fontFamily: "var(--font-mono)",
              fontVariantNumeric: "tabular-nums",
            }}
          >
            {formatPreciseTime(splitMs)}
          </span>
          <span
            style={{
              fontSize: 12,
              color: "var(--muted)",
              maxWidth: 340,
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
            title={boundarySnippet}
          >
            {boundarySnippet}
          </span>
        </div>

        <div className="row-inline" style={{ gap: 6 }}>
          <div className="segmented" role="group" aria-label="Spectrogram zoom">
            {ZOOM_LEVELS.map((level) => (
              <button
                key={level}
                type="button"
                className={zoom === level ? "active" : undefined}
                aria-pressed={zoom === level}
                onClick={() => setZoom(level)}
              >
                {level}x
              </button>
            ))}
          </div>
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={onClose}
            aria-label="Close spectrogram editor"
          >
            Close
          </button>
        </div>
      </div>

      <div
        ref={scrollContainerRef}
        className="spectrogram-viewport"
        style={{
          overflowX: "auto",
          overflowY: "hidden",
          cursor: effectiveDurationMs > 0 ? "ew-resize" : "default",
        }}
      >
        <canvas
          ref={canvasRef}
          className="spectrogram-canvas"
          style={{
            width: `${logicalWidth}px`,
            height: `${CANVAS_HEIGHT}px`,
            touchAction: "none",
          }}
          aria-label="Audio spectrogram timeline. Click or drag to position split point."
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
        />

        {loading && (
          <div
            style={{
              position: "absolute",
              inset: 0,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              background: "rgba(15, 23, 42, 0.72)",
              color: "#e2e8f0",
              fontSize: 12.5,
              pointerEvents: "none",
            }}
          >
            Loading spectrogram...
          </div>
        )}

        {!loading && error && (
          <div
            style={{
              position: "absolute",
              inset: 0,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              background: "rgba(15, 23, 42, 0.85)",
              color: "#fca5a5",
              fontSize: 12.5,
              padding: 12,
              textAlign: "center",
              pointerEvents: "none",
            }}
          >
            Could not load spectrogram: {error}
          </div>
        )}
      </div>

      <div
        className="row-inline"
        style={{
          marginTop: 8,
          justifyContent: "space-between",
          flexWrap: "wrap",
          gap: 8,
        }}
      >
        <div className="row-inline" style={{ flexWrap: "wrap", gap: 6 }}>
          {hasAudio && (
            <>
              <button
                type="button"
                className="btn btn-sm"
                disabled={effectiveDurationMs <= 0}
                onClick={() => onPreviewRange(Math.max(0, splitMs - 2000), splitMs)}
              >
                Play 2s before
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={effectiveDurationMs <= 0}
                onClick={() =>
                  onPreviewRange(splitMs, Math.min(effectiveDurationMs, splitMs + 2000))
                }
              >
                Play 2s after
              </button>
            </>
          )}
        </div>

        <div className="row-inline" style={{ flexWrap: "wrap", gap: 12 }}>
          <label
            className="row-inline"
            style={{ fontSize: 12.5, color: "var(--muted)", cursor: "pointer", gap: 5 }}
          >
            <input
              type="checkbox"
              checked={smartSnap}
              onChange={(e) => setSmartSnap(e.target.checked)}
            />
            Smart Snap
          </label>
          <label
            className="row-inline"
            style={{ fontSize: 12.5, color: "var(--muted)", cursor: "pointer", gap: 5 }}
          >
            <input
              type="checkbox"
              checked={keepOriginal}
              onChange={(e) => setKeepOriginal(e.target.checked)}
            />
            Keep original
          </label>
          <button
            type="button"
            className="btn btn-sm btn-primary"
            disabled={isSplitting || effectiveDurationMs <= 200}
            onClick={handleExecuteSplit}
          >
            {isSplitting ? "Splitting..." : "Split Here"}
          </button>
        </div>
      </div>
    </section>
  );
}
