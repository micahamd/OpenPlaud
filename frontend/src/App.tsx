import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
} from "react";
import { api, isIosNative } from "./api/client";
import type {
  AsrEngine,
  AudioDevice,
  GoogleAuthStatus,
  RecordingDetail,
  RecordingSummary,
  SettingsData,
  SettingsUpdate,
  TranscriptWord,
  WsEvent,
} from "./api/types";
import { AudioPlayerBar } from "./components/AudioPlayerBar";
import { CleanupButton } from "./components/CleanupButton";
import { ExportModal } from "./components/ExportModal";
import { LibraryView } from "./components/LibraryView";
import { RecorderBar, type RecorderBarProps } from "./components/RecorderBar";
import { SettingsModal } from "./components/SettingsModal";
import { SpectrogramEditor } from "./components/SpectrogramEditor";
import { StitchModal, type StitchPayload } from "./components/StitchModal";
import {
  TranscriptView,
  type LivePartialState,
  type LiveSegment,
} from "./components/TranscriptView";
import { copyTextToClipboard } from "./utils/clipboard";
import { providerLabel } from "./utils/format";

type Theme = "light" | "dark";
type MobileView = "library" | "note";
type ViewMode = "raw" | "refined" | "diff";
type ToastTone = "info" | "success" | "warn" | "error";

interface ToastState {
  id: number;
  message: string;
  tone: ToastTone;
}

const THEME_STORAGE_KEY = "openplaud-theme";
const PLAYBACK_RATES = [1, 1.25, 1.5] as const;
const SEARCH_DEBOUNCE_MS = 220;
const TOAST_DURATION_MS = 4000;
const POLL_INTERVAL_MS = 1800;
const MAX_POLL_ATTEMPTS = 120;

function readInitialTheme(): Theme {
  try {
    const stored = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (stored === "light" || stored === "dark") {
      return stored;
    }
  } catch {
    // Ignore storage access errors.
  }
  if (
    typeof window !== "undefined" &&
    window.matchMedia?.("(prefers-color-scheme: dark)").matches
  ) {
    return "dark";
  }
  return "light";
}

function clampSplitMs(ms: number, durationMs: number): number {
  if (durationMs <= 0) return 0;
  const maxMs = Math.max(100, durationMs - 100);
  return Math.round(Math.min(maxMs, Math.max(100, ms)));
}

function errorMessage(err: unknown, fallback: string): string {
  if (err instanceof Error && err.message.trim()) {
    return err.message;
  }
  return fallback;
}

function selectTitleInputAll(input: HTMLInputElement) {
  try {
    input.setSelectionRange(0, input.value.length);
  } catch {
    input.select();
  }
}

function App() {
  const [theme, setTheme] = useState<Theme>(readInitialTheme);
  const [mobileView, setMobileView] = useState<MobileView>("library");

  // Settings & devices
  const [settings, setSettings] = useState<SettingsData | null>(null);
  const [devices, setDevices] = useState<AudioDevice[]>([]);
  const [googleStatus, setGoogleStatus] = useState<GoogleAuthStatus | null>(null);
  const [isRefreshingAuth, setIsRefreshingAuth] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);

  // Library & search
  const [recordings, setRecordings] = useState<RecordingSummary[]>([]);
  const [isLoadingList, setIsLoadingList] = useState(true);
  const [isRefreshingStates, setIsRefreshingStates] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");

  // Selected recording
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedRecording, setSelectedRecording] = useState<RecordingDetail | null>(null);
  const [isLoadingDetail, setIsLoadingDetail] = useState(false);
  const [titleDraft, setTitleDraft] = useState("");
  const [viewMode, setViewMode] = useState<ViewMode>("raw");
  const [isEditing, setIsEditing] = useState(false);
  const [isSavingEdit, setIsSavingEdit] = useState(false);
  const [isPolishing, setIsPolishing] = useState(false);
  const [moreMenuOpen, setMoreMenuOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [copiedTranscript, setCopiedTranscript] = useState(false);
  const copiedTimerRef = useRef<number | null>(null);

  // Recording / import lifecycle
  const isIos = isIosNative();
  const [engine, setEngine] = useState<AsrEngine>(() =>
    isIosNative() ? "apple_speech" : "earlybird",
  );
  const [activeRecordingId, setActiveRecordingId] = useState<string | null>(null);
  const [isPaused, setIsPaused] = useState(false);
  const [recordingPartIndex, setRecordingPartIndex] = useState(1);
  const [rollingBufferMs, setRollingBufferMs] = useState(0);
  const [isRecorderBusy, setIsRecorderBusy] = useState(false);
  const [isImporting, setIsImporting] = useState(false);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [levelRms, setLevelRms] = useState(0);
  const [liveSegments, setLiveSegments] = useState<LiveSegment[]>([]);
  const [livePartial, setLivePartial] = useState<LivePartialState | null>(null);

  // Audio playback
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [currentTimeMs, setCurrentTimeMs] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState<number>(1);

  // Bidirectional split mode
  const [splitMode, setSplitMode] = useState(false);
  const [splitMs, setSplitMs] = useState(0);
  const [isSplitting, setIsSplitting] = useState(false);

  // Stitch flow
  const [selectMode, setSelectMode] = useState(false);
  const [selectedForStitch, setSelectedForStitch] = useState<string[]>([]);
  const [stitchModalOpen, setStitchModalOpen] = useState(false);
  const [isStitching, setIsStitching] = useState(false);
  const [stitchError, setStitchError] = useState<string | null>(null);

  // Toast notifications
  const [toast, setToast] = useState<ToastState | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const toastIdRef = useRef(1);

  // Refs for async lifecycle & cleanup
  const selectedIdRef = useRef<string | null>(null);
  const selectedStatusRef = useRef<string | null>(null);
  const activeRecordingIdRef = useRef<string | null>(null);
  const debouncedQueryRef = useRef("");
  const detailRequestSeqRef = useRef(0);
  const listRequestSeqRef = useRef(0);
  const wsCloseRef = useRef<(() => void) | null>(null);
  const wsRecordingIdRef = useRef<string | null>(null);
  const openRecordingWsRef = useRef<((recordingId: string) => void) | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const pollRecordingIdRef = useRef<string | null>(null);
  const pollAttemptsRef = useRef(0);
  const previewTimerRef = useRef<number | null>(null);
  const previewMetaHandlerRef = useRef<(() => void) | null>(null);
  const titleInputRef = useRef<HTMLInputElement | null>(null);
  const titleMouseUpGuardRef = useRef(false);
  const titleAutoSelectPendingRef = useRef(false);
  const titleSelectTimerRef = useRef<number | null>(null);
  const moreMenuRef = useRef<HTMLDivElement | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    selectedIdRef.current = selectedId;
  }, [selectedId]);

  useEffect(() => {
    selectedStatusRef.current = selectedRecording?.status ?? null;
  }, [selectedRecording?.status]);

  useEffect(() => {
    activeRecordingIdRef.current = activeRecordingId;
  }, [activeRecordingId]);

  useEffect(() => {
    debouncedQueryRef.current = debouncedQuery;
  }, [debouncedQuery]);

  // Theme application + persistence
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage access errors.
    }
  }, [theme]);

  const showToast = useCallback((message: string, tone: ToastTone = "info") => {
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
      toastTimerRef.current = null;
    }
    const id = toastIdRef.current++;
    setToast({ id, message, tone });
    toastTimerRef.current = window.setTimeout(() => {
      setToast((prev) => (prev && prev.id === id ? null : prev));
      toastTimerRef.current = null;
    }, TOAST_DURATION_MS);
  }, []);

  const dismissToast = useCallback(() => {
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
      toastTimerRef.current = null;
    }
    setToast(null);
  }, []);

  const cancelPreview = useCallback(() => {
    if (previewTimerRef.current !== null) {
      window.clearTimeout(previewTimerRef.current);
      previewTimerRef.current = null;
    }
    const el = audioRef.current;
    if (el && previewMetaHandlerRef.current) {
      el.removeEventListener("loadedmetadata", previewMetaHandlerRef.current);
      previewMetaHandlerRef.current = null;
    }
  }, []);

  const clearPoll = useCallback(() => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    pollRecordingIdRef.current = null;
    pollAttemptsRef.current = 0;
  }, []);

  const closeWs = useCallback(() => {
    if (wsCloseRef.current) {
      wsCloseRef.current();
      wsCloseRef.current = null;
    }
    wsRecordingIdRef.current = null;
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      closeWs();
      clearPoll();
      cancelPreview();
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
        toastTimerRef.current = null;
      }
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
        copiedTimerRef.current = null;
      }
      if (titleSelectTimerRef.current !== null) {
        window.clearTimeout(titleSelectTimerRef.current);
        titleSelectTimerRef.current = null;
      }
      titleAutoSelectPendingRef.current = false;
    };
  }, [closeWs, clearPoll, cancelPreview]);

  // Close overflow menu on outside click or Escape
  useEffect(() => {
    if (!moreMenuOpen) return;
    const handlePointerDown = (event: MouseEvent) => {
      if (
        moreMenuRef.current &&
        !moreMenuRef.current.contains(event.target as Node)
      ) {
        setMoreMenuOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setMoreMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [moreMenuOpen]);

  // Debounce search query
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedQuery(searchQuery);
    }, SEARCH_DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [searchQuery]);

  const refreshList = useCallback(async (queryOverride?: string) => {
    const seq = ++listRequestSeqRef.current;
    const q = queryOverride !== undefined ? queryOverride : debouncedQueryRef.current;
    try {
      const list = await api.listRecordings(q);
      if (!mountedRef.current || seq !== listRequestSeqRef.current) return;
      setRecordings(list);
    } catch (err) {
      if (!mountedRef.current || seq !== listRequestSeqRef.current) return;
      showToast(errorMessage(err, "Failed to load recordings."), "error");
    } finally {
      if (mountedRef.current && seq === listRequestSeqRef.current) {
        setIsLoadingList(false);
      }
    }
  }, [showToast]);

  // Load initial settings & devices
  useEffect(() => {
    let active = true;
    void (async () => {
      const [settingsResult, devicesResult] = await Promise.allSettled([
        api.getSettings(),
        api.listDevices(),
      ]);
      if (!active) return;

      if (settingsResult.status === "fulfilled") {
        setSettings(settingsResult.value);
        setEngine(settingsResult.value.default_asr_engine);
      } else {
        showToast(
          errorMessage(settingsResult.reason, "Failed to load settings."),
          "error",
        );
      }

      if (devicesResult.status === "fulfilled") {
        setDevices(devicesResult.value);
      }
    })();

    return () => {
      active = false;
    };
  }, [showToast]);

  // Refresh library list whenever debounced search query changes (including mount)
  useEffect(() => {
    void refreshList(debouncedQuery);
  }, [debouncedQuery, refreshList]);

  // Fallback polling while any recording is transcribing
  const hasTranscribingRecordings = recordings.some(
    (rec) => rec.status === "transcribing",
  );

  useEffect(() => {
    if (!hasTranscribingRecordings) return;
    const timer = window.setInterval(() => {
      void refreshList();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [hasTranscribingRecordings, refreshList]);

  const applySelectedDetail = useCallback(
    (detail: RecordingDetail, opts?: { preserveViewMode?: boolean; resetPlayback?: boolean }) => {
      setSelectedRecording(detail);
      setTitleDraft(detail.title);
      if (!opts?.preserveViewMode) {
        setViewMode(detail.active_revision ? "refined" : "raw");
      } else if (!detail.active_revision) {
        setViewMode("raw");
      }
      if (opts?.resetPlayback) {
        setCurrentTimeMs(0);
        setIsPlaying(false);
      }
    },
    [],
  );

  const fetchRecordingDetail = useCallback(
    async (
      id: string,
      opts?: { preserveViewMode?: boolean; resetPlayback?: boolean; showSpinner?: boolean },
    ): Promise<RecordingDetail | null> => {
      const seq = ++detailRequestSeqRef.current;
      if (opts?.showSpinner) {
        setIsLoadingDetail(true);
      }
      try {
        const detail = await api.getRecording(id);
        if (!mountedRef.current || seq !== detailRequestSeqRef.current) return null;
        if (selectedIdRef.current === id) {
          applySelectedDetail(detail, opts);
        }
        return detail;
      } catch (err) {
        if (!mountedRef.current || seq !== detailRequestSeqRef.current) return null;
        showToast(errorMessage(err, "Failed to load recording."), "error");
        return null;
      } finally {
        if (mountedRef.current && seq === detailRequestSeqRef.current && opts?.showSpinner) {
          setIsLoadingDetail(false);
        }
      }
    },
    [applySelectedDetail, showToast],
  );

  const handleTerminalRecordingEvent = useCallback(
    async (recordingId: string, kind: "ready" | "error", errText?: string) => {
      if (wsRecordingIdRef.current === recordingId) {
        closeWs();
      }
      if (pollRecordingIdRef.current === recordingId) {
        clearPoll();
      }
      if (activeRecordingIdRef.current === recordingId) {
        setActiveRecordingId(null);
        setIsPaused(false);
        setRecordingPartIndex(1);
        setElapsedMs(0);
        setLevelRms(0);
      }
      if (selectedIdRef.current === recordingId) {
        setLiveSegments([]);
        setLivePartial(null);
        await fetchRecordingDetail(recordingId, { preserveViewMode: false });
      }
      await refreshList();
      if (kind === "error") {
        showToast(errText || "Transcription failed.", "error");
      }
    },
    [clearPoll, closeWs, fetchRecordingDetail, refreshList, showToast],
  );

  const startFallbackPoll = useCallback(
    (recordingId: string) => {
      if (pollRecordingIdRef.current === recordingId && pollTimerRef.current !== null) {
        return;
      }
      clearPoll();
      pollRecordingIdRef.current = recordingId;
      pollAttemptsRef.current = 0;

      const tick = async () => {
        if (!mountedRef.current || pollRecordingIdRef.current !== recordingId) return;
        pollAttemptsRef.current += 1;
        if (pollAttemptsRef.current > MAX_POLL_ATTEMPTS) {
          clearPoll();
          return;
        }
        try {
          const detail = await api.getRecording(recordingId);
          if (!mountedRef.current || pollRecordingIdRef.current !== recordingId) return;
          if (detail.status === "ready") {
            await handleTerminalRecordingEvent(recordingId, "ready");
            return;
          }
          if (detail.status === "error") {
            await handleTerminalRecordingEvent(
              recordingId,
              "error",
              detail.error_message ?? undefined,
            );
            return;
          }
          if (selectedIdRef.current === recordingId) {
            setSelectedRecording(detail);
          }
        } catch {
          // Keep polling quietly on transient errors.
        }
        if (mountedRef.current && pollRecordingIdRef.current === recordingId) {
          pollTimerRef.current = window.setTimeout(() => {
            void tick();
          }, POLL_INTERVAL_MS);
        }
      };

      pollTimerRef.current = window.setTimeout(() => {
        void tick();
      }, POLL_INTERVAL_MS);
    },
    [clearPoll, handleTerminalRecordingEvent],
  );

  const openRecordingWs = useCallback(
    (recordingId: string) => {
      closeWs();
      wsRecordingIdRef.current = recordingId;

      const cleanup = api.connectRecordingWs(
        recordingId,
        (ev: WsEvent) => {
          if (!mountedRef.current) return;
          switch (ev.type) {
            case "level": {
              if (activeRecordingIdRef.current === recordingId) {
                setElapsedMs(ev.elapsed_ms);
                setLevelRms(ev.rms);
                if (ev.is_paused !== undefined) {
                  setIsPaused(ev.is_paused);
                }
              }
              break;
            }
            case "pause_state": {
              if (activeRecordingIdRef.current === recordingId) {
                setIsPaused(ev.is_paused);
                setElapsedMs(ev.elapsed_ms);
                if (ev.part_index !== undefined && ev.part_index > 0) {
                  setRecordingPartIndex(ev.part_index);
                }
              }
              break;
            }
            case "state_sync": {
              if (activeRecordingIdRef.current === recordingId) {
                setElapsedMs(ev.elapsed_ms);
                setIsPaused(ev.is_paused);
                setRecordingPartIndex(Math.max(1, ev.part_index || 1));
              }
              break;
            }
            case "chunk_rolled": {
              const nextId = ev.new_recording_id;
              const nextPart = Math.max(1, ev.part_index || 1);
              const prevPart = Math.max(1, nextPart - 1);
              setActiveRecordingId(nextId);
              activeRecordingIdRef.current = nextId;
              setSelectedId(nextId);
              selectedIdRef.current = nextId;
              setRecordingPartIndex(nextPart);
              setLiveSegments([]);
              setLivePartial(null);
              openRecordingWsRef.current?.(nextId);
              void refreshList();
              void fetchRecordingDetail(nextId, { preserveViewMode: false });
              showToast(`Saved Part ${prevPart} — recording continues.`, "info");
              break;
            }
            case "status": {
              if (selectedIdRef.current === recordingId) {
                setSelectedRecording((prev) =>
                  prev && prev.id === recordingId
                    ? { ...prev, status: ev.status }
                    : prev,
                );
                if (ev.status !== "recording") {
                  setLivePartial(null);
                }
              }
              if (ev.status === "transcribing") {
                void refreshList();
              }
              break;
            }
            case "live_partial": {
              if (selectedIdRef.current === recordingId) {
                setLivePartial({
                  committed: ev.committed,
                  partialText: ev.partial_text,
                  guess: ev.guess,
                });
              }
              break;
            }
            case "segment": {
              if (selectedIdRef.current === recordingId) {
                setLiveSegments((prev) => {
                  const next = prev.filter((item) => item.index !== ev.index);
                  next.push({
                    index: ev.index,
                    total: ev.total,
                    text: ev.text,
                    start_ms: ev.start_ms,
                    end_ms: ev.end_ms,
                  });
                  return next;
                });
              }
              break;
            }
            case "ready": {
              void handleTerminalRecordingEvent(recordingId, "ready");
              break;
            }
            case "error": {
              void handleTerminalRecordingEvent(recordingId, "error", ev.error);
              break;
            }
          }
        },
        () => {
          if (!mountedRef.current) return;
          if (wsRecordingIdRef.current === recordingId) {
            wsCloseRef.current = null;
            wsRecordingIdRef.current = null;
          }
          // Start fallback poll if the recording has not reached a terminal state.
          startFallbackPoll(recordingId);
        },
      );

      wsCloseRef.current = cleanup;
    },
    [
      closeWs,
      fetchRecordingDetail,
      handleTerminalRecordingEvent,
      refreshList,
      showToast,
      startFallbackPoll,
    ],
  );

  useEffect(() => {
    openRecordingWsRef.current = openRecordingWs;
  }, [openRecordingWs]);

  const syncActiveRecordingState = useCallback(
    async (opts?: { navigateToNote?: boolean }) => {
      try {
        const state = await api.getActiveRecordingState();
        if (!mountedRef.current) return;
        setRollingBufferMs(state.rolling_buffer_ms ?? 0);
        if (state.recording_id) {
          const recId = state.recording_id;
          setActiveRecordingId(recId);
          activeRecordingIdRef.current = recId;
          setIsPaused(state.is_paused);
          setElapsedMs(state.elapsed_ms);
          setRecordingPartIndex(Math.max(1, state.part_index || 1));
          if (opts?.navigateToNote !== false) {
            setSelectedId(recId);
            selectedIdRef.current = recId;
            setMobileView("note");
          }
          if (wsRecordingIdRef.current !== recId) {
            openRecordingWs(recId);
          }
          await fetchRecordingDetail(recId, { preserveViewMode: true });
        } else if (activeRecordingIdRef.current !== null) {
          setActiveRecordingId(null);
          activeRecordingIdRef.current = null;
          setIsPaused(false);
          setElapsedMs(0);
          setLevelRms(0);
          setRecordingPartIndex(1);
        }
        await refreshList();
      } catch {
        // Ignore transient native sync errors.
      }
    },
    [fetchRecordingDetail, openRecordingWs, refreshList],
  );

  // Sync active recording state on cold launch (e.g., iPhone Action Button)
  useEffect(() => {
    if (!isIos) return;
    let active = true;
    void api
      .getActiveRecordingState()
      .then((state) => {
        if (!active || !mountedRef.current) return;
        setRollingBufferMs(state.rolling_buffer_ms ?? 0);
        if (state.recording_id) {
          const recId = state.recording_id;
          setActiveRecordingId(recId);
          activeRecordingIdRef.current = recId;
          setIsPaused(state.is_paused);
          setElapsedMs(state.elapsed_ms);
          setRecordingPartIndex(Math.max(1, state.part_index || 1));
          setSelectedId(recId);
          selectedIdRef.current = recId;
          setMobileView("note");
          if (wsRecordingIdRef.current !== recId) {
            openRecordingWs(recId);
          }
          void fetchRecordingDetail(recId, { preserveViewMode: true });
          void refreshList();
        }
      })
      .catch(() => {
        // Ignore transient native sync errors.
      });
    return () => {
      active = false;
    };
  }, [fetchRecordingDetail, isIos, openRecordingWs, refreshList]);

  // Global recording status WebSocket
  useEffect(() => {
    const cleanup = api.connectGlobalEventsWs((ev) => {
      if (!mountedRef.current) return;
      if (ev.status === "intent_toggled") {
        void syncActiveRecordingState({ navigateToNote: true });
        return;
      }
      void refreshList();
      if (ev.recording_id !== selectedIdRef.current) return;

      if (ev.status === "deleted") {
        cancelPreview();
        if (wsRecordingIdRef.current === ev.recording_id) {
          closeWs();
        }
        if (pollRecordingIdRef.current === ev.recording_id) {
          clearPoll();
        }
        if (activeRecordingIdRef.current === ev.recording_id) {
          setActiveRecordingId(null);
          setIsPaused(false);
          setRecordingPartIndex(1);
          setElapsedMs(0);
          setLevelRms(0);
        }
        if (audioRef.current) {
          audioRef.current.pause();
        }
        setSelectedId(null);
        setSelectedRecording(null);
        setTitleDraft("");
        setIsEditing(false);
        setSplitMode(false);
        setLiveSegments([]);
        setLivePartial(null);
        setCurrentTimeMs(0);
        setIsPlaying(false);
        setMobileView("library");
        setSelectedForStitch((prev) => prev.filter((item) => item !== ev.recording_id));
        return;
      }

      if (ev.status !== selectedStatusRef.current) {
        if (ev.status === "ready" || ev.status === "error") {
          void handleTerminalRecordingEvent(ev.recording_id, ev.status);
        } else {
          void fetchRecordingDetail(ev.recording_id, { preserveViewMode: true });
        }
      }
    });
    return cleanup;
  }, [
    cancelPreview,
    clearPoll,
    closeWs,
    fetchRecordingDetail,
    handleTerminalRecordingEvent,
    refreshList,
    syncActiveRecordingState,
  ]);

  // Select recording from library
  const handleSelectRecording = useCallback(
    (id: string) => {
      cancelPreview();
      setMoreMenuOpen(false);
      setIsEditing(false);
      setSplitMode(false);
      setMobileView("note");
      setLiveSegments([]);
      setLivePartial(null);

      if (id === selectedIdRef.current && selectedRecording?.id === id) {
        return;
      }

      setSelectedId(id);
      setCopiedTranscript(false);
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
        copiedTimerRef.current = null;
      }
      setCurrentTimeMs(0);
      setIsPlaying(false);
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current.currentTime = 0;
      }

      void fetchRecordingDetail(id, {
        preserveViewMode: false,
        resetPlayback: true,
        showSpinner: true,
      }).then((detail) => {
        if (!detail || !mountedRef.current) return;
        if (detail.status === "transcribing" || detail.status === "recording") {
          if (wsRecordingIdRef.current !== detail.id) {
            openRecordingWs(detail.id);
          }
          if (detail.status === "transcribing") {
            startFallbackPoll(detail.id);
          }
        }
      });
    },
    [
      cancelPreview,
      fetchRecordingDetail,
      openRecordingWs,
      selectedRecording?.id,
      startFallbackPoll,
    ],
  );

  // Recording start / stop
  const handleStartRecording = useCallback(async () => {
    if (isRecorderBusy || activeRecordingId) return;
    cancelPreview();
    setIsRecorderBusy(true);
    setMoreMenuOpen(false);
    setIsEditing(false);
    setSplitMode(false);
    setLiveSegments([]);
    setLivePartial(null);
    setElapsedMs(0);
    setLevelRms(0);
    setIsPaused(false);
    setRecordingPartIndex(1);

    try {
      const rec = await api.startRecording({ engine });
      if (!mountedRef.current) return;
      setActiveRecordingId(rec.id);
      setIsPaused(false);
      setRecordingPartIndex(1);
      setSelectedId(rec.id);
      applySelectedDetail(rec, { preserveViewMode: false, resetPlayback: true });
      setMobileView("note");
      openRecordingWs(rec.id);
      void refreshList();
    } catch (err) {
      showToast(errorMessage(err, "Failed to start recording."), "error");
    } finally {
      if (mountedRef.current) {
        setIsRecorderBusy(false);
      }
    }
  }, [
    activeRecordingId,
    applySelectedDetail,
    cancelPreview,
    engine,
    isRecorderBusy,
    openRecordingWs,
    refreshList,
    showToast,
  ]);

  const handleStopRecording = useCallback(async () => {
    const recId = activeRecordingIdRef.current;
    if (!recId || isRecorderBusy) return;
    setIsRecorderBusy(true);
    try {
      const updated = await api.stopRecording(recId);
      if (!mountedRef.current) return;
      setActiveRecordingId(null);
      setIsPaused(false);
      setRecordingPartIndex(1);
      setLevelRms(0);
      setElapsedMs(0);
      setLivePartial(null);
      if (selectedIdRef.current === recId) {
        applySelectedDetail(updated, { preserveViewMode: false });
      }
      await refreshList();

      if (updated.status === "ready") {
        await handleTerminalRecordingEvent(recId, "ready");
      } else if (updated.status === "error") {
        await handleTerminalRecordingEvent(
          recId,
          "error",
          updated.error_message ?? undefined,
        );
      } else {
        // Keep WS open for live segment events and attach fallback polling.
        if (wsRecordingIdRef.current !== recId) {
          openRecordingWs(recId);
        }
        startFallbackPoll(recId);
      }
    } catch (err) {
      showToast(errorMessage(err, "Failed to stop recording."), "error");
    } finally {
      if (mountedRef.current) {
        setIsRecorderBusy(false);
      }
    }
  }, [
    applySelectedDetail,
    handleTerminalRecordingEvent,
    isRecorderBusy,
    openRecordingWs,
    refreshList,
    startFallbackPoll,
    showToast,
  ]);

  const handlePauseRecording = useCallback(async () => {
    const recId = activeRecordingIdRef.current;
    if (!recId || isRecorderBusy) return;
    setIsRecorderBusy(true);
    try {
      const res = await api.pauseRecording(recId);
      if (!mountedRef.current) return;
      setIsPaused(res.is_paused);
      setElapsedMs(res.elapsed_ms);
      setLevelRms(0);
    } catch (err) {
      showToast(errorMessage(err, "Failed to pause recording."), "error");
    } finally {
      if (mountedRef.current) {
        setIsRecorderBusy(false);
      }
    }
  }, [isRecorderBusy, showToast]);

  const handleResumeRecording = useCallback(async () => {
    const recId = activeRecordingIdRef.current;
    if (!recId || isRecorderBusy) return;
    setIsRecorderBusy(true);
    try {
      const res = await api.resumeRecording(recId);
      if (!mountedRef.current) return;
      setIsPaused(res.is_paused);
      setElapsedMs(res.elapsed_ms);
    } catch (err) {
      showToast(errorMessage(err, "Failed to resume recording."), "error");
    } finally {
      if (mountedRef.current) {
        setIsRecorderBusy(false);
      }
    }
  }, [isRecorderBusy, showToast]);

  const handleCommitRollingBuffer = useCallback(async () => {
    if (isRecorderBusy || activeRecordingIdRef.current) return;
    cancelPreview();
    setIsRecorderBusy(true);
    setMoreMenuOpen(false);
    setIsEditing(false);
    setSplitMode(false);
    setLiveSegments([]);
    setLivePartial(null);
    try {
      const rec = await api.commitRollingBuffer();
      if (!mountedRef.current) return;
      setSelectedId(rec.id);
      applySelectedDetail(rec, { preserveViewMode: false, resetPlayback: true });
      setMobileView("note");
      setRollingBufferMs(0);
      await refreshList();
      if (rec.status === "transcribing" || rec.status === "recording") {
        openRecordingWs(rec.id);
        if (rec.status === "transcribing") {
          startFallbackPoll(rec.id);
        }
      }
      showToast("Saved last 30 seconds.", "success");
    } catch (err) {
      showToast(errorMessage(err, "Failed to save rolling buffer."), "error");
    } finally {
      if (mountedRef.current) {
        setIsRecorderBusy(false);
      }
    }
  }, [
    applySelectedDetail,
    cancelPreview,
    isRecorderBusy,
    openRecordingWs,
    refreshList,
    showToast,
    startFallbackPoll,
  ]);

  // File import
  const handleImportFile = useCallback(
    async (file: File) => {
      if (isImporting) return;
      cancelPreview();
      setIsImporting(true);
      setMoreMenuOpen(false);
      setIsEditing(false);
      setSplitMode(false);
      setLiveSegments([]);
      setLivePartial(null);

      try {
        const rec = await api.importRecording(file, { engine });
        if (!mountedRef.current) return;
        setSelectedId(rec.id);
        applySelectedDetail(rec, { preserveViewMode: false, resetPlayback: true });
        setMobileView("note");
        await refreshList();

        if (rec.status === "transcribing" || rec.status === "recording") {
          openRecordingWs(rec.id);
          if (rec.status === "transcribing") {
            startFallbackPoll(rec.id);
          }
        } else if (rec.status === "error") {
          showToast(rec.error_message || "Import transcription failed.", "error");
        } else {
          showToast("Recording imported.", "info");
        }
      } catch (err) {
        showToast(errorMessage(err, "Failed to import audio file."), "error");
      } finally {
        if (mountedRef.current) {
          setIsImporting(false);
        }
      }
    },
    [
      applySelectedDetail,
      cancelPreview,
      engine,
      isImporting,
      openRecordingWs,
      refreshList,
      showToast,
      startFallbackPoll,
    ],
  );

  // Title inline editing
  const cancelTitleAutoSelect = useCallback(() => {
    if (titleSelectTimerRef.current !== null) {
      window.clearTimeout(titleSelectTimerRef.current);
      titleSelectTimerRef.current = null;
    }
    titleAutoSelectPendingRef.current = false;
  }, []);

  const handleSaveTitle = useCallback(async () => {
    const rec = selectedRecording;
    if (!rec) return;
    const trimmed = titleDraft.trim();
    if (!trimmed) {
      setTitleDraft(rec.title);
      return;
    }
    if (trimmed === rec.title) {
      return;
    }
    try {
      const updated = await api.updateRecording(rec.id, { title: trimmed });
      if (!mountedRef.current) return;
      if (selectedIdRef.current === rec.id) {
        setSelectedRecording(updated);
        setTitleDraft(updated.title);
      }
      void refreshList();
    } catch (err) {
      setTitleDraft(rec.title);
      showToast(errorMessage(err, "Failed to rename recording."), "error");
    }
  }, [refreshList, selectedRecording, showToast, titleDraft]);

  const handleTitleKeyDown = (event: ReactKeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter") {
      event.preventDefault();
      titleInputRef.current?.blur();
    } else if (event.key === "Escape") {
      event.preventDefault();
      if (selectedRecording) {
        setTitleDraft(selectedRecording.title);
      }
      titleInputRef.current?.blur();
    }
  };

  // Audio playback handlers
  const handleTogglePlay = useCallback(() => {
    if (!selectedRecording?.has_audio) return;
    cancelPreview();
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      void el.play().catch(() => {
        setIsPlaying(false);
      });
    } else {
      el.pause();
    }
  }, [cancelPreview, selectedRecording?.has_audio]);

  const handleSeekMs = useCallback(
    (ms: number) => {
      if (!selectedRecording?.has_audio) return;
      cancelPreview();
      const duration = selectedRecording.total_duration_ms;
      const clamped = Math.max(0, duration > 0 ? Math.min(ms, duration) : ms);
      setCurrentTimeMs(clamped);
      const el = audioRef.current;
      if (el && el.readyState >= 1) {
        el.currentTime = clamped / 1000;
      }
    },
    [cancelPreview, selectedRecording],
  );

  const handleOpenSpectrogramAt = useCallback(
    (ms: number) => {
      const rec = selectedRecording;
      if (!rec || (!rec.has_audio && !rec.has_spectrogram)) return;
      cancelPreview();
      setIsEditing(false);
      setSplitMode(true);
      const clamped = clampSplitMs(ms, rec.total_duration_ms);
      setSplitMs(clamped);
      if (rec.has_audio) {
        handleSeekMs(ms);
      }
    },
    [cancelPreview, handleSeekMs, selectedRecording],
  );

  const handleCycleRate = useCallback(() => {
    setPlaybackRate((prev) => {
      const idx = PLAYBACK_RATES.indexOf(prev as (typeof PLAYBACK_RATES)[number]);
      return PLAYBACK_RATES[(idx + 1) % PLAYBACK_RATES.length];
    });
  }, []);

  const handleSeekAndPlay = useCallback(
    (ms: number) => {
      if (!selectedRecording?.has_audio) return;
      cancelPreview();
      const el = audioRef.current;
      if (!el) return;
      const duration = selectedRecording.total_duration_ms;
      const clamped = Math.max(0, duration > 0 ? Math.min(ms, duration) : ms);
      setCurrentTimeMs(clamped);

      const startAt = () => {
        el.currentTime = clamped / 1000;
        el.playbackRate = playbackRate;
        void el.play().catch(() => {
          setIsPlaying(false);
        });
      };

      if (el.readyState < 1) {
        const onLoaded = () => {
          el.removeEventListener("loadedmetadata", onLoaded);
          if (previewMetaHandlerRef.current === onLoaded) {
            previewMetaHandlerRef.current = null;
          }
          startAt();
        };
        previewMetaHandlerRef.current = onLoaded;
        el.addEventListener("loadedmetadata", onLoaded, { once: true });
        el.load();
      } else {
        startAt();
      }
    },
    [cancelPreview, playbackRate, selectedRecording],
  );

  const handlePreviewRange = useCallback(
    (startMs: number, endMs: number) => {
      if (!selectedRecording?.has_audio) return;
      cancelPreview();
      const el = audioRef.current;
      if (!el) return;
      const duration = selectedRecording.total_duration_ms;
      const safeStart = Math.max(0, duration > 0 ? Math.min(startMs, duration) : startMs);
      const safeEnd = Math.max(
        safeStart,
        duration > 0 ? Math.min(endMs, duration) : endMs,
      );
      if (safeEnd <= safeStart) return;

      const runPreview = () => {
        el.currentTime = safeStart / 1000;
        el.playbackRate = playbackRate;
        setCurrentTimeMs(safeStart);
        const spanMs = Math.max(50, (safeEnd - safeStart) / playbackRate);

        const scheduleStop = () => {
          if (previewTimerRef.current !== null) {
            window.clearTimeout(previewTimerRef.current);
          }
          previewTimerRef.current = window.setTimeout(() => {
            previewTimerRef.current = null;
            el.pause();
            setCurrentTimeMs(safeEnd);
          }, spanMs);
        };

        const playPromise = el.play();
        if (playPromise && typeof playPromise.then === "function") {
          playPromise
            .then(() => {
              if (mountedRef.current && !el.paused) {
                scheduleStop();
              }
            })
            .catch(() => {
              setIsPlaying(false);
            });
        } else {
          scheduleStop();
        }
      };

      if (el.readyState < 1) {
        const onLoaded = () => {
          el.removeEventListener("loadedmetadata", onLoaded);
          if (previewMetaHandlerRef.current === onLoaded) {
            previewMetaHandlerRef.current = null;
          }
          runPreview();
        };
        previewMetaHandlerRef.current = onLoaded;
        el.addEventListener("loadedmetadata", onLoaded, { once: true });
        el.load();
      } else {
        runPreview();
      }
    },
    [cancelPreview, playbackRate, selectedRecording],
  );

  // Split mode handlers
  const handleToggleSplitMode = useCallback(() => {
    cancelPreview();
    if (!selectedRecording) return;
    if (!selectedRecording.has_audio && !selectedRecording.has_spectrogram) return;
    setSplitMode((prev) => {
      if (prev) {
        return false;
      }
      setIsEditing(false);
      setSplitMs(
        clampSplitMs(
          Math.round(selectedRecording.total_duration_ms / 2),
          selectedRecording.total_duration_ms,
        ),
      );
      return true;
    });
  }, [cancelPreview, selectedRecording]);

  const handleExecuteSplit = useCallback(
    async (opts: {
      split_ms: number;
      smart_snap: boolean;
      keep_original: boolean;
    }) => {
      const rec = selectedRecording;
      if (!rec || isSplitting) return;
      cancelPreview();
      setIsSplitting(true);
      try {
        const result = await api.splitRecording(rec.id, opts);
        if (!mountedRef.current) return;
        setSplitMode(false);
        setSelectedId(result.part1.id);
        applySelectedDetail(result.part1, {
          preserveViewMode: false,
          resetPlayback: true,
        });
        setMobileView("note");
        await refreshList();
        if (result.boundary_repolish_suggested) {
          showToast(
            "Split complete. Cut fell mid-utterance; consider re-polishing the new parts.",
            "warn",
          );
        } else {
          showToast("Split into 2 recordings.", "info");
        }
      } catch (err) {
        showToast(errorMessage(err, "Failed to split recording."), "error");
      } finally {
        if (mountedRef.current) {
          setIsSplitting(false);
        }
      }
    },
    [applySelectedDetail, cancelPreview, isSplitting, refreshList, selectedRecording, showToast],
  );

  // Manual Edit
  const handleSaveManualEdit = useCallback(
    async (segmentEdits: Record<string, string>) => {
      const rec = selectedRecording;
      if (!rec || isSavingEdit) return;
      setIsSavingEdit(true);
      try {
        const updated = await api.manualEdit(rec.id, segmentEdits);
        if (!mountedRef.current) return;
        if (selectedIdRef.current === rec.id) {
          setSelectedRecording(updated);
          setViewMode("refined");
          setIsEditing(false);
        }
        await refreshList();
        showToast("Manual edits saved.", "info");
      } catch (err) {
        showToast(errorMessage(err, "Failed to save edits."), "error");
      } finally {
        if (mountedRef.current) {
          setIsSavingEdit(false);
        }
      }
    },
    [isSavingEdit, refreshList, selectedRecording, showToast],
  );

  // Polish with configured refinement provider
  const handlePolish = useCallback(async () => {
    const rec = selectedRecording;
    if (!rec || isPolishing || rec.status !== "ready") return;
    setIsPolishing(true);
    const requestedProvider = settings?.default_refinement_provider;
    try {
      const updated = await api.refine(rec.id, requestedProvider);
      if (!mountedRef.current) return;
      if (selectedIdRef.current === rec.id) {
        setSelectedRecording(updated);
        setViewMode("refined");
      }
      await refreshList();
      const revision = updated.active_revision;
      const usedProvider = revision?.provider ?? requestedProvider ?? "stub";
      if (usedProvider === "google_agy") {
        if (revision && revision.retention_score < 0.85) {
          showToast(
            `Polished with Google (${Math.round(revision.retention_score * 100)}% retained). Review diff.`,
            "warn",
          );
        } else {
          showToast("Polished with Google.", "info");
        }
      } else if (usedProvider === "apple_foundation") {
        if (revision && revision.retention_score < 0.85) {
          showToast(
            `Polished with Apple Intelligence (${Math.round(revision.retention_score * 100)}% retained). Review diff.`,
            "warn",
          );
        } else {
          showToast("Polished with Apple Intelligence.", "info");
        }
      } else if (usedProvider === "local_llm") {
        showToast("Polished with Ollama.", "info");
      } else {
        showToast("Polished with Stub.", "info");
      }
    } catch (err) {
      showToast(errorMessage(err, "Failed to polish transcript."), "error");
    } finally {
      if (mountedRef.current) {
        setIsPolishing(false);
      }
    }
  }, [
    isPolishing,
    refreshList,
    selectedRecording,
    settings?.default_refinement_provider,
    showToast,
  ]);

  // Revert to raw (keeps revision history intact)
  const handleRevertToRaw = useCallback(async () => {
    const rec = selectedRecording;
    if (!rec || !rec.active_revision_id) return;
    setMoreMenuOpen(false);
    try {
      const updated = await api.updateRecording(rec.id, { active_revision_id: null });
      if (!mountedRef.current) return;
      if (selectedIdRef.current === rec.id) {
        setSelectedRecording(updated);
        setViewMode("raw");
      }
      await refreshList();
      showToast("Reverted to raw transcript.", "info");
    } catch (err) {
      showToast(errorMessage(err, "Failed to revert transcript."), "error");
    }
  }, [refreshList, selectedRecording, showToast]);

  // Re-transcribe
  const handleRetranscribe = useCallback(
    async (targetEngine: AsrEngine) => {
      const rec = selectedRecording;
      if (!rec) return;
      setMoreMenuOpen(false);
      cancelPreview();
      setIsEditing(false);
      setSplitMode(false);
      setLiveSegments([]);
      setLivePartial(null);
      try {
        const updated = await api.retranscribeRecording(rec.id, targetEngine);
        if (!mountedRef.current) return;
        applySelectedDetail(updated, { preserveViewMode: false });
        await refreshList();
        showToast(
          `Re-transcribing with ${
            targetEngine === "apple_dictation"
              ? "Apple Dictation"
              : targetEngine === "apple_speech"
                ? "SpeechAnalyzer"
                : targetEngine === "earlybird"
                  ? isIos
                    ? "Earlybird-29M"
                    : "Local"
                  : "Google"
          }...`,
          "info",
        );
        if (updated.status === "transcribing" || updated.status === "recording") {
          openRecordingWs(updated.id);
          if (updated.status === "transcribing") {
            startFallbackPoll(updated.id);
          }
        } else if (updated.status === "error") {
          showToast(updated.error_message || "Re-transcription failed.", "error");
        }
      } catch (err) {
        showToast(errorMessage(err, "Failed to start re-transcription."), "error");
      }
    },
    [
      applySelectedDetail,
      cancelPreview,
      isIos,
      openRecordingWs,
      refreshList,
      selectedRecording,
      showToast,
      startFallbackPoll,
    ],
  );

  // Delete recording (immediate, no confirmation dialog)
  const handleDeleteRecording = useCallback(
    async (id: string) => {
      setMoreMenuOpen(false);
      if (selectedIdRef.current === id) {
        cancelPreview();
        if (audioRef.current) {
          audioRef.current.pause();
        }
      }
      if (wsRecordingIdRef.current === id) {
        closeWs();
      }
      if (pollRecordingIdRef.current === id) {
        clearPoll();
      }
      const wasActive = activeRecordingIdRef.current === id;
      if (wasActive) {
        setActiveRecordingId(null);
        setIsPaused(false);
        setRecordingPartIndex(1);
        setElapsedMs(0);
        setLevelRms(0);
      }

      try {
        await api.deleteRecording(id);
        if (!mountedRef.current) return;
        if (selectedIdRef.current === id) {
          setSelectedId(null);
          setSelectedRecording(null);
          setTitleDraft("");
          setIsEditing(false);
          setSplitMode(false);
          setLiveSegments([]);
          setLivePartial(null);
          setCurrentTimeMs(0);
          setIsPlaying(false);
          setMobileView("library");
        }
        setSelectedForStitch((prev) => prev.filter((item) => item !== id));
        await refreshList();
        showToast("Deleted recording.", "info");
      } catch (err) {
        showToast(errorMessage(err, "Failed to delete recording."), "error");
      }
    },
    [cancelPreview, clearPoll, closeWs, refreshList, showToast],
  );

  // Stitch flow
  const readyVisibleIds = useMemo(() => {
    return recordings
      .filter((rec) => rec.status === "ready")
      .reverse()
      .sort((a, b) => a.created_at.localeCompare(b.created_at))
      .map((rec) => rec.id);
  }, [recordings]);

  const handleToggleSelectMode = useCallback(() => {
    setSelectMode((prev) => {
      if (prev) {
        setSelectedForStitch([]);
      }
      return !prev;
    });
  }, []);

  const handleToggleStitchItem = useCallback((id: string) => {
    setSelectedForStitch((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    );
  }, []);

  const handleSelectAllForStitch = useCallback(() => {
    setSelectedForStitch((prev) => {
      const existing = new Set(prev);
      const next = [...prev];
      for (const id of readyVisibleIds) {
        if (!existing.has(id)) {
          existing.add(id);
          next.push(id);
        }
      }
      return next;
    });
  }, [readyVisibleIds]);

  const handleDeselectAllForStitch = useCallback(() => {
    const visibleSet = new Set(readyVisibleIds);
    setSelectedForStitch((prev) => prev.filter((id) => !visibleSet.has(id)));
  }, [readyVisibleIds]);

  const handleOpenStitchModal = useCallback(() => {
    setStitchError(null);
    setStitchModalOpen(true);
  }, []);

  const handleStitch = useCallback(
    async (payload: StitchPayload) => {
      setIsStitching(true);
      setStitchError(null);
      try {
        const stitched = await api.stitchRecordings(payload);
        if (!mountedRef.current) return;
        setStitchModalOpen(false);
        setSelectMode(false);
        setSelectedForStitch([]);
        setSelectedId(stitched.id);
        applySelectedDetail(stitched, {
          preserveViewMode: false,
          resetPlayback: true,
        });
        setMobileView("note");
        await refreshList();
        showToast("Stitched recording created.", "info");
      } catch (err) {
        setStitchError(errorMessage(err, "Failed to stitch recordings."));
      } finally {
        if (mountedRef.current) {
          setIsStitching(false);
        }
      }
    },
    [applySelectedDetail, refreshList, showToast],
  );

  // Settings modal handlers
  const handleRefreshGoogleStatus = useCallback(async () => {
    setIsRefreshingAuth(true);
    try {
      const status = await api.getGoogleAuthStatus();
      if (mountedRef.current) {
        setGoogleStatus(status);
      }
    } finally {
      if (mountedRef.current) {
        setIsRefreshingAuth(false);
      }
    }
  }, []);

  const handleOpenSettings = useCallback(() => {
    setSettingsOpen(true);
    void handleRefreshGoogleStatus().catch(() => {
      // Errors are handled inside SettingsModal when explicitly refreshed.
    });
  }, [handleRefreshGoogleStatus]);

  const handleRefreshStates = useCallback(async () => {
    if (isRefreshingStates) return;
    setIsRefreshingStates(true);
    try {
      const res = await api.refreshRecordingStates();
      if (!mountedRef.current) return;
      setRecordings(res.recordings);
      setSettings((prev) =>
        prev ? { ...prev, auto_discard_audio: res.auto_discard_audio } : prev,
      );

      const currentSelectedId = selectedIdRef.current;
      if (
        currentSelectedId &&
        res.recordings.some((rec) => rec.id === currentSelectedId)
      ) {
        const detail = await fetchRecordingDetail(currentSelectedId, {
          preserveViewMode: true,
        });
        if (!mountedRef.current) return;
        if (detail && !detail.has_audio) {
          cancelPreview();
          if (audioRef.current) {
            audioRef.current.pause();
          }
          setIsPlaying(false);
          setCurrentTimeMs(0);
          if (!detail.has_spectrogram) {
            setSplitMode(false);
          }
        }
      }

      if (res.discarded_count > 0) {
        showToast(
          `Refreshed: permanently discarded audio from ${res.discarded_count} recording(s). Transcripts and spectrograms kept.`,
          "info",
        );
      } else if (res.auto_discard_audio) {
        showToast(
          "Refreshed: all recordings are text and spectrogram only.",
          "info",
        );
      } else {
        showToast(
          "Refreshed recording states. Previously deleted audio cannot be restored.",
          "info",
        );
      }
    } catch (err) {
      if (!mountedRef.current) return;
      showToast(
        errorMessage(err, "Failed to refresh recording states."),
        "error",
      );
    } finally {
      if (mountedRef.current) {
        setIsRefreshingStates(false);
      }
    }
  }, [cancelPreview, fetchRecordingDetail, isRefreshingStates, showToast]);

  const handleUpdateSettings = useCallback(async (patch: SettingsUpdate) => {
    const updated = await api.updateSettings(patch);
    if (!mountedRef.current) return;
    setSettings(updated);
    if (patch.default_asr_engine !== undefined) {
      setEngine(updated.default_asr_engine);
    }
  }, []);

  const handleCopyVisibleTranscript = useCallback(async () => {
    const rec = selectedRecording;
    if (!rec || rec.status !== "ready") return;
    const textToCopy =
      viewMode === "raw" ? rec.raw_text : rec.active_text || rec.raw_text;
    const ok = await copyTextToClipboard(textToCopy);
    if (!mountedRef.current) return;
    if (!ok) {
      showToast("Could not copy transcript to clipboard.", "error");
      return;
    }
    setCopiedTranscript(true);
    if (copiedTimerRef.current !== null) {
      window.clearTimeout(copiedTimerRef.current);
    }
    copiedTimerRef.current = window.setTimeout(() => {
      if (mountedRef.current) {
        setCopiedTranscript(false);
      }
      copiedTimerRef.current = null;
    }, 1800);
    showToast("Copied transcript to clipboard.", "success");
  }, [selectedRecording, showToast, viewMode]);

  const allWords = useMemo<TranscriptWord[]>(() => {
    if (!selectedRecording) return [];
    const out: TranscriptWord[] = [];
    for (const seg of selectedRecording.segments) {
      for (const word of seg.words) {
        out.push(word);
      }
    }
    return out;
  }, [selectedRecording]);

  const activeProviderLabel = useMemo(() => {
    const provider =
      settings?.default_refinement_provider ??
      (isIos ? "apple_foundation" : "google_agy");
    if (provider === "apple_foundation") {
      return "Apple Intelligence";
    }
    if (provider === "google_agy") {
      return `Google · ${settings?.agy_model || "gemini-helium-low"}`;
    }
    if (provider === "local_llm") {
      return settings?.local_llm_model
        ? `Ollama · ${settings.local_llm_model}`
        : "Ollama";
    }
    return "Deterministic Stub";
  }, [isIos, settings]);

  const hasActiveRevision = Boolean(selectedRecording?.active_revision);
  const canOpenSpectrogram =
    selectedRecording !== null &&
    selectedRecording.status === "ready" &&
    (selectedRecording.has_audio || selectedRecording.has_spectrogram);

  const recorderProps: RecorderBarProps = {
    isRecording: activeRecordingId !== null,
    isBusy: isRecorderBusy,
    engine,
    elapsedMs,
    levelRms,
    isPaused,
    partIndex: recordingPartIndex,
    rollingBufferEnabled: settings?.rolling_buffer_enabled ?? false,
    rollingBufferMs,
    onEngineChange: setEngine,
    onStart: () => {
      void handleStartRecording();
    },
    onStop: () => {
      void handleStopRecording();
    },
    onPause: () => {
      void handlePauseRecording();
    },
    onResume: () => {
      void handleResumeRecording();
    },
    onCommitRollingBuffer: () => {
      void handleCommitRollingBuffer();
    },
  };

  return (
    <div className="app-shell" data-mobile-view={mobileView}>
      <LibraryView
        recordings={recordings}
        selectedId={selectedId}
        searchQuery={searchQuery}
        onSearchChange={setSearchQuery}
        onSelectRecording={handleSelectRecording}
        onDeleteRecording={(id) => {
          void handleDeleteRecording(id);
        }}
        onImportFile={(file) => {
          void handleImportFile(file);
        }}
        isImporting={isImporting}
        theme={theme}
        onToggleTheme={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
        onOpenSettings={handleOpenSettings}
        selectMode={selectMode}
        selectedForStitch={selectedForStitch}
        onToggleSelectMode={handleToggleSelectMode}
        onToggleStitchItem={handleToggleStitchItem}
        onSelectAllStitch={handleSelectAllForStitch}
        onDeselectAllStitch={handleDeselectAllForStitch}
        onOpenStitchModal={handleOpenStitchModal}
        autoDiscardAudio={settings?.auto_discard_audio ?? true}
        isRefreshingStates={isRefreshingStates}
        onRefreshStates={() => {
          void handleRefreshStates();
        }}
        isLoadingList={isLoadingList}
        recorderProps={recorderProps}
      />

      <main className="workspace-pane" aria-label="Note workspace">
        {!selectedRecording ? (
          <div className="empty-state">
            {isLoadingDetail ? (
              <p>Loading recording...</p>
            ) : (
              <>
                <h2>No recording selected</h2>
                <p>
                  Select a note from the library, tap Record to capture audio, or
                  import a recording file.
                </p>
              </>
            )}
          </div>
        ) : (
          <>
            <header className="workspace-header" style={{ flexWrap: "nowrap" }}>
              <div className="workspace-title-group">
                <button
                  type="button"
                  className="btn btn-ghost btn-icon mobile-back-btn"
                  aria-label="Back to library"
                  onClick={() => setMobileView("library")}
                >
                  <svg
                    width="20"
                    height="20"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                  >
                    <path d="M15 18l-6-6 6-6" />
                  </svg>
                </button>

                <input
                  ref={titleInputRef}
                  type="text"
                  enterKeyHint="done"
                  className="note-title-input"
                  value={titleDraft}
                  aria-label="Recording title"
                  onPointerDown={(e) => {
                    if (document.activeElement === e.currentTarget) {
                      cancelTitleAutoSelect();
                      titleMouseUpGuardRef.current = false;
                    }
                  }}
                  onFocus={(e) => {
                    const input = e.currentTarget;
                    titleMouseUpGuardRef.current = true;
                    titleAutoSelectPendingRef.current = true;
                    selectTitleInputAll(input);
                    if (titleSelectTimerRef.current !== null) {
                      window.clearTimeout(titleSelectTimerRef.current);
                    }
                    titleSelectTimerRef.current = window.setTimeout(() => {
                      titleSelectTimerRef.current = null;
                      if (
                        titleAutoSelectPendingRef.current &&
                        document.activeElement === input
                      ) {
                        selectTitleInputAll(input);
                      }
                      titleAutoSelectPendingRef.current = false;
                    }, 50);
                  }}
                  onMouseUp={(e) => {
                    if (titleMouseUpGuardRef.current) {
                      e.preventDefault();
                      titleMouseUpGuardRef.current = false;
                    }
                  }}
                  onChange={(e) => {
                    cancelTitleAutoSelect();
                    setTitleDraft(e.target.value);
                  }}
                  onBlur={() => {
                    cancelTitleAutoSelect();
                    titleMouseUpGuardRef.current = false;
                    void handleSaveTitle();
                  }}
                  onKeyDown={(e) => {
                    cancelTitleAutoSelect();
                    handleTitleKeyDown(e);
                  }}
                />
              </div>

              <div className="workspace-actions" style={{ flexWrap: "nowrap" }}>
                {hasActiveRevision &&
                  selectedRecording.status === "ready" &&
                  !isEditing && (
                    <div
                      className="segmented"
                      role="group"
                      aria-label="Transcript view mode"
                    >
                      <button
                        type="button"
                        className={viewMode === "raw" ? "active" : undefined}
                        aria-pressed={viewMode === "raw"}
                        onClick={() => setViewMode("raw")}
                      >
                        Raw
                      </button>
                      <button
                        type="button"
                        className={viewMode === "refined" ? "active" : undefined}
                        aria-pressed={viewMode === "refined"}
                        onClick={() => setViewMode("refined")}
                      >
                        {providerLabel(selectedRecording.active_revision?.provider)}
                      </button>
                      <button
                        type="button"
                        className={viewMode === "diff" ? "active" : undefined}
                        aria-pressed={viewMode === "diff"}
                        onClick={() => setViewMode("diff")}
                      >
                        Diff
                      </button>
                    </div>
                  )}

                {selectedRecording.status === "ready" && (
                  <div className="workspace-action-buttons">
                    <button
                      type="button"
                      className="btn"
                      onClick={() => {
                        void handleCopyVisibleTranscript();
                      }}
                    >
                      {copiedTranscript ? "Copied" : "Copy"}
                    </button>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => {
                        setMoreMenuOpen(false);
                        setExportOpen(true);
                      }}
                    >
                      Export
                    </button>
                    <button
                      type="button"
                      className={`btn${isEditing ? " btn-primary" : ""}`}
                      onClick={() => {
                        setSplitMode(false);
                        setIsEditing((prev) => !prev);
                      }}
                    >
                      {isEditing ? "Editing" : "Edit"}
                    </button>
                  </div>
                )}

                <div
                  ref={moreMenuRef}
                  className="workspace-more-menu"
                  style={{ position: "relative" }}
                >
                  <button
                    type="button"
                    className="btn btn-ghost btn-icon workspace-more-btn"
                    aria-label="More actions"
                    aria-haspopup="menu"
                    aria-expanded={moreMenuOpen}
                    onClick={() => setMoreMenuOpen((prev) => !prev)}
                  >
                    <svg
                      width="20"
                      height="20"
                      viewBox="0 0 24 24"
                      fill="currentColor"
                      aria-hidden="true"
                    >
                      <circle cx="12" cy="5" r="1.8" />
                      <circle cx="12" cy="12" r="1.8" />
                      <circle cx="12" cy="19" r="1.8" />
                    </svg>
                  </button>

                  {moreMenuOpen && (
                    <div
                      role="menu"
                      style={{
                        position: "absolute",
                        top: "calc(100% + 6px)",
                        right: 0,
                        minWidth: 204,
                        padding: 6,
                        background: "var(--surface)",
                        border: "1px solid var(--border)",
                        borderRadius: "var(--radius-md)",
                        boxShadow: "var(--shadow-md)",
                        zIndex: 40,
                        display: "flex",
                        flexDirection: "column",
                        gap: 2,
                      }}
                    >
                      {isIos ? (
                        <>
                          <button
                            type="button"
                            role="menuitem"
                            className="btn btn-ghost btn-sm"
                            style={{ justifyContent: "flex-start", width: "100%" }}
                            title={
                              !selectedRecording.has_audio
                                ? "Audio discarded; cannot re-transcribe"
                                : undefined
                            }
                            disabled={
                              !selectedRecording.has_audio ||
                              selectedRecording.status === "recording" ||
                              selectedRecording.status === "transcribing"
                            }
                            onClick={() => {
                              void handleRetranscribe("apple_speech");
                            }}
                          >
                            Re-transcribe (SpeechAnalyzer)
                          </button>

                          <button
                            type="button"
                            role="menuitem"
                            className="btn btn-ghost btn-sm"
                            style={{ justifyContent: "flex-start", width: "100%" }}
                            title={
                              !selectedRecording.has_audio
                                ? "Audio discarded; cannot re-transcribe"
                                : undefined
                            }
                            disabled={
                              !selectedRecording.has_audio ||
                              selectedRecording.status === "recording" ||
                              selectedRecording.status === "transcribing"
                            }
                            onClick={() => {
                              void handleRetranscribe("apple_dictation");
                            }}
                          >
                            Re-transcribe (Apple Dictation)
                          </button>

                          <button
                            type="button"
                            role="menuitem"
                            className="btn btn-ghost btn-sm"
                            style={{ justifyContent: "flex-start", width: "100%" }}
                            title={
                              !selectedRecording.has_audio
                                ? "Audio discarded; cannot re-transcribe"
                                : undefined
                            }
                            disabled={
                              !selectedRecording.has_audio ||
                              selectedRecording.status === "recording" ||
                              selectedRecording.status === "transcribing"
                            }
                            onClick={() => {
                              void handleRetranscribe("earlybird");
                            }}
                          >
                            Re-transcribe (Earlybird-29M)
                          </button>
                        </>
                      ) : (
                        <>
                          <button
                            type="button"
                            role="menuitem"
                            className="btn btn-ghost btn-sm"
                            style={{ justifyContent: "flex-start", width: "100%" }}
                            title={
                              !selectedRecording.has_audio
                                ? "Audio discarded; cannot re-transcribe"
                                : undefined
                            }
                            disabled={
                              !selectedRecording.has_audio ||
                              selectedRecording.status === "recording" ||
                              selectedRecording.status === "transcribing"
                            }
                            onClick={() => {
                              void handleRetranscribe("earlybird");
                            }}
                          >
                            Re-transcribe Local
                          </button>

                          <button
                            type="button"
                            role="menuitem"
                            className="btn btn-ghost btn-sm"
                            style={{ justifyContent: "flex-start", width: "100%" }}
                            title={
                              !selectedRecording.has_audio
                                ? "Audio discarded; cannot re-transcribe"
                                : undefined
                            }
                            disabled={
                              !selectedRecording.has_audio ||
                              selectedRecording.status === "recording" ||
                              selectedRecording.status === "transcribing"
                            }
                            onClick={() => {
                              void handleRetranscribe("google_agy");
                            }}
                          >
                            Re-transcribe Google
                          </button>
                        </>
                      )}

                      {hasActiveRevision && (
                        <button
                          type="button"
                          role="menuitem"
                          className="btn btn-ghost btn-sm"
                          style={{ justifyContent: "flex-start", width: "100%" }}
                          onClick={() => {
                            void handleRevertToRaw();
                          }}
                        >
                          Revert to Raw
                        </button>
                      )}

                      <div
                        role="separator"
                        style={{
                          height: 1,
                          background: "var(--border)",
                          margin: "4px 2px",
                        }}
                      />

                      <button
                        type="button"
                        role="menuitem"
                        className="btn btn-ghost btn-sm"
                        style={{
                          justifyContent: "flex-start",
                          width: "100%",
                          color: "var(--record)",
                        }}
                        onClick={() => {
                          void handleDeleteRecording(selectedRecording.id);
                        }}
                      >
                        Delete
                      </button>
                    </div>
                  )}
                </div>
              </div>
            </header>

            {selectedRecording.status !== "recording" &&
              (selectedRecording.status === "ready" || selectedRecording.has_audio) && (
                <AudioPlayerBar
                  audioRef={audioRef}
                  recordingId={selectedRecording.id}
                  hasAudio={selectedRecording.has_audio}
                  hasSpectrogram={selectedRecording.has_spectrogram}
                  durationMs={selectedRecording.total_duration_ms}
                  currentTimeMs={currentTimeMs}
                  isPlaying={isPlaying}
                  playbackRate={playbackRate}
                  splitMode={splitMode}
                  disabled={selectedRecording.status !== "ready"}
                  onTogglePlay={handleTogglePlay}
                  onSeekMs={handleSeekMs}
                  onCycleRate={handleCycleRate}
                  onToggleSplitMode={handleToggleSplitMode}
                  onTimeUpdateMs={setCurrentTimeMs}
                  onPlayingChange={setIsPlaying}
                />
              )}

            {splitMode && canOpenSpectrogram && (
              <SpectrogramEditor
                recordingId={selectedRecording.id}
                hasAudio={selectedRecording.has_audio}
                durationMs={selectedRecording.total_duration_ms}
                currentTimeMs={currentTimeMs}
                words={allWords}
                splitMs={splitMs}
                isSplitting={isSplitting}
                onChangeSplitMs={setSplitMs}
                onPreviewRange={handlePreviewRange}
                onExecuteSplit={handleExecuteSplit}
                onClose={() => {
                  cancelPreview();
                  setSplitMode(false);
                }}
              />
            )}

            <div className="workspace-scroll">
              <TranscriptView
                recording={selectedRecording}
                viewMode={viewMode}
                currentTimeMs={currentTimeMs}
                isEditing={isEditing}
                splitMode={splitMode}
                splitMs={splitMs}
                hasAudio={selectedRecording.has_audio}
                liveSegments={liveSegments}
                livePartial={livePartial}
                liveCaptionsEnabled={settings?.live_transcription_enabled ?? false}
                onSeekAndPlay={handleSeekAndPlay}
                onSelectSplitMs={setSplitMs}
                onSaveManualEdit={handleSaveManualEdit}
                onCancelEdit={() => setIsEditing(false)}
                onSwitchToDiff={() => setViewMode("diff")}
                onRevertToRaw={() => {
                  void handleRevertToRaw();
                }}
                onOpenSpectrogramAt={handleOpenSpectrogramAt}
                isSavingEdit={isSavingEdit}
              />
            </div>

            {selectedRecording.status === "ready" && !isEditing && (
              <CleanupButton
                busy={isPolishing}
                promptSummary={settings?.polish_prompt_summary}
                activeProviderLabel={activeProviderLabel}
                onClick={() => {
                  void handlePolish();
                }}
              />
            )}
          </>
        )}

        {activeRecordingId !== null && (
          <RecorderBar {...recorderProps} variant="workspace-dock" />
        )}
      </main>

      <SettingsModal
        open={settingsOpen}
        settings={settings}
        devices={devices}
        googleStatus={googleStatus}
        isRefreshingAuth={isRefreshingAuth}
        onClose={() => setSettingsOpen(false)}
        onUpdateSettings={handleUpdateSettings}
        onRefreshGoogleStatus={handleRefreshGoogleStatus}
      />

      <ExportModal
        open={exportOpen}
        recording={selectedRecording}
        settings={settings}
        onClose={() => setExportOpen(false)}
        onNotify={showToast}
        onOpenSettings={() => {
          setExportOpen(false);
          handleOpenSettings();
        }}
      />

      <StitchModal
        open={stitchModalOpen}
        availableRecordings={recordings}
        initialOrderedIds={selectedForStitch}
        onClose={() => {
          if (!isStitching) {
            setStitchModalOpen(false);
            setStitchError(null);
          }
        }}
        onStitch={handleStitch}
        isSubmitting={isStitching}
        error={stitchError}
      />

      {toast && (
        <div className="toast-container" role="status" aria-live="polite">
          <div
            className={`toast${
              toast.tone === "error"
                ? " error"
                : toast.tone === "warn"
                  ? " warn"
                  : toast.tone === "success"
                    ? " success"
                    : ""
            }`}
          >
            <span>{toast.message}</span>
            <button
              type="button"
              className="toast-dismiss-btn"
              onClick={dismissToast}
              aria-label="Dismiss notification"
            >
              &times;
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
