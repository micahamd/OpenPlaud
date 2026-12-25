import { useCallback, useEffect, useRef, useState } from "react";
import { api, isIosNative } from "../api/client";
import type {
  AppleSpeechStatus,
  AsrEngine,
  AudioDevice,
  EarlybirdModelStatus,
  GoogleAuthStatus,
  GoogleModelsResponse,
  LocalGGUFStatus,
  OllamaModelsResponse,
  RefinementProvider,
  SettingsData,
  SettingsUpdate,
} from "../api/types";

const DEFAULT_LOCAL_LLM_BASE_URL = "http://127.0.0.1:11434";
const DEFAULT_AGY_MODEL = "gemini-helium-low";
const DEFAULT_GGUF_PRESET_REF = "maternion/spark-x2.5-heretic:4b";
const DEFAULT_GGUF_PRESET_BYTES = 2_600_000_000;
const PERSONAL_DICTIONARY_MAX_TERMS = 100;
const PERSONAL_DICTIONARY_MAX_TERM_LENGTH = 80;
const PERSONAL_DICTIONARY_SPLIT_RE = /[\r\n,]+/;
const CONTROL_CHARS_RE = /\p{C}/gu;

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes >= 1_000_000_000) {
    return `${(bytes / 1_000_000_000).toFixed(2)} GB`;
  }
  if (bytes >= 1_000_000) {
    return `${Math.round(bytes / 1_000_000)} MB`;
  }
  if (bytes >= 1_000) {
    return `${Math.round(bytes / 1_000)} KB`;
  }
  return `${Math.round(bytes)} B`;
}

function parsePersonalDictionary(raw: string | null | undefined): string[] {
  if (!raw) return [];
  const terms: string[] = [];
  const seen = new Set<string>();
  for (const part of raw.split(PERSONAL_DICTIONARY_SPLIT_RE)) {
    const cleaned = part.replace(CONTROL_CHARS_RE, "").trim();
    if (!cleaned || cleaned.length > PERSONAL_DICTIONARY_MAX_TERM_LENGTH) {
      continue;
    }
    const key = cleaned.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    terms.push(cleaned);
    if (terms.length >= PERSONAL_DICTIONARY_MAX_TERMS) break;
  }
  return terms;
}

function serializePersonalDictionary(terms: string[]): string {
  return terms.join("\n");
}

function RefreshIcon({ spinning }: { spinning: boolean }) {
  return (
    <svg
      width="17"
      height="17"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={spinning ? "icon-spin" : undefined}
      aria-hidden="true"
    >
      <path d="M21 12a9 9 0 1 1-2.64-6.36" />
      <polyline points="21 3 21 9 15 9" />
    </svg>
  );
}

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
  const isIos = isIosNative();
  const [isSaving, setIsSaving] = useState(false);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [downloadingSpeechEngine, setDownloadingSpeechEngine] = useState<
    "apple_speech" | "apple_dictation" | null
  >(null);
  const [speechStatusOverrides, setSpeechStatusOverrides] = useState<
    Partial<Record<"apple_speech" | "apple_dictation", AppleSpeechStatus>>
  >({});
  const [isMutatingEarlybird, setIsMutatingEarlybird] = useState(false);
  const [earlybirdStatusOverride, setEarlybirdStatusOverride] =
    useState<EarlybirdModelStatus | null>(null);
  const [ggufStatusOverride, setGgufStatusOverride] =
    useState<LocalGGUFStatus | null>(null);
  const [ggufCustomSource, setGgufCustomSource] = useState("");
  const [ggufBusy, setGgufBusy] = useState(false);
  const [ggufError, setGgufError] = useState<string | null>(null);
  const [ggufShowCustom, setGgufShowCustom] = useState(false);
  const prevGgufDownloadStateRef = useRef<LocalGGUFStatus["download_state"] | null>(
    null,
  );
  const [dictInput, setDictInput] = useState("");
  const [dictShowTextEditor, setDictShowTextEditor] = useState(false);
  const [dictTextDraft, setDictTextDraft] = useState<string | null>(null);
  const [dictError, setDictError] = useState<string | null>(null);
  const [dictMessage, setDictMessage] = useState<string | null>(null);
  const [smtpPasswordInput, setSmtpPasswordInput] = useState("");
  const [isSavingSmtpPassword, setIsSavingSmtpPassword] = useState(false);
  const [localLlmBaseUrlDraft, setLocalLlmBaseUrlDraft] = useState<string | null>(
    null,
  );
  const [googleModels, setGoogleModels] = useState<GoogleModelsResponse | null>(
    null,
  );
  const [isRefreshingGoogleModels, setIsRefreshingGoogleModels] = useState(false);
  const [ollamaModels, setOllamaModels] = useState<OllamaModelsResponse | null>(
    null,
  );
  const [isRefreshingOllamaModels, setIsRefreshingOllamaModels] = useState(false);
  const [fallbackPromptSummary, setFallbackPromptSummary] = useState<string | null>(
    null,
  );
  const [smtpHostDraft, setSmtpHostDraft] = useState<string | null>(null);
  const [smtpPortDraft, setSmtpPortDraft] = useState<string | null>(null);
  const [smtpUseTlsDraft, setSmtpUseTlsDraft] = useState<boolean | null>(null);
  const [smtpUsernameDraft, setSmtpUsernameDraft] = useState<string | null>(null);
  const [smtpFromEmailDraft, setSmtpFromEmailDraft] = useState<string | null>(null);
  const [defaultEmailToDraft, setDefaultEmailToDraft] = useState<string | null>(null);
  const [isSavingSmtp, setIsSavingSmtp] = useState(false);
  const [smtpSaveMessage, setSmtpSaveMessage] = useState<string | null>(null);
  const [smtpErrorMessage, setSmtpErrorMessage] = useState<string | null>(null);

  const currentRefinementProvider: RefinementProvider =
    settings?.default_refinement_provider ??
    (isIos ? "apple_foundation" : "google_agy");

  const localLlmBaseUrl =
    localLlmBaseUrlDraft ??
    (settings?.local_llm_base_url || DEFAULT_LOCAL_LLM_BASE_URL);

  const promptSummary =
    settings?.polish_prompt_summary ?? fallbackPromptSummary ?? null;

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  useEffect(() => {
    if (settings?.polish_prompt_summary) return;
    let cancelled = false;
    void api
      .getRefinementPrompt()
      .then((res) => {
        if (!cancelled) {
          setFallbackPromptSummary(res.prompt_summary);
        }
      })
      .catch(() => {
        // Leave empty if unavailable.
      });
    return () => {
      cancelled = true;
    };
  }, [settings?.polish_prompt_summary]);

  useEffect(() => {
    if (!isIos) return;
    return api.onLocalGgufProgress((status) => {
      const prevState = prevGgufDownloadStateRef.current;
      prevGgufDownloadStateRef.current = status.download_state;
      setGgufStatusOverride(status);
      if (status.error) {
        setGgufError(status.error);
      } else if (
        status.download_state === "resolving" ||
        status.download_state === "downloading" ||
        status.download_state === "verifying" ||
        status.download_state === "ready"
      ) {
        setGgufError(null);
      }
      if (
        (prevState === "resolving" ||
          prevState === "downloading" ||
          prevState === "verifying") &&
        status.download_state === "ready"
      ) {
        void onUpdateSettings({}).catch(() => {
          // Keep live status override visible if refresh fails.
        });
      }
    });
  }, [isIos, onUpdateSettings]);

  const fetchGoogleModels = useCallback(async () => {
    setIsRefreshingGoogleModels(true);
    try {
      const res = await api.listGoogleModels();
      setGoogleModels(res);
    } catch (err) {
      setGoogleModels({
        available: false,
        models: [],
        default_model: DEFAULT_AGY_MODEL,
        error:
          err instanceof Error ? err.message : "Failed to load Google models.",
      });
    } finally {
      setIsRefreshingGoogleModels(false);
    }
  }, []);

  const fetchOllamaModels = useCallback(async () => {
    setIsRefreshingOllamaModels(true);
    try {
      const res = await api.listOllamaModels();
      setOllamaModels(res);
    } catch (err) {
      setOllamaModels({
        running: false,
        source: "none",
        base_url: DEFAULT_LOCAL_LLM_BASE_URL,
        models: [],
        error:
          err instanceof Error ? err.message : "Failed to load Ollama models.",
      });
    } finally {
      setIsRefreshingOllamaModels(false);
    }
  }, []);

  useEffect(() => {
    if (isIos || currentRefinementProvider !== "google_agy") return;
    let cancelled = false;
    void api
      .listGoogleModels()
      .then((res) => {
        if (!cancelled) {
          setGoogleModels(res);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setGoogleModels({
            available: false,
            models: [],
            default_model: DEFAULT_AGY_MODEL,
            error:
              err instanceof Error
                ? err.message
                : "Failed to load Google models.",
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [isIos, currentRefinementProvider]);

  useEffect(() => {
    if (isIos || currentRefinementProvider !== "local_llm") return;
    let cancelled = false;
    void api
      .listOllamaModels()
      .then((res) => {
        if (!cancelled) {
          setOllamaModels(res);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setOllamaModels({
            running: false,
            source: "none",
            base_url: DEFAULT_LOCAL_LLM_BASE_URL,
            models: [],
            error:
              err instanceof Error
                ? err.message
                : "Failed to load Ollama models.",
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [isIos, currentRefinementProvider]);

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

  const handleGoogleModelChange = (model: string) => {
    if (!settings || !model || settings.agy_model === model) return;
    void applyUpdate({ agy_model: model });
  };

  const handleOllamaModelChange = (model: string) => {
    if (!settings) return;
    const next = model || null;
    if (settings.local_llm_model === next) return;
    void applyUpdate({ local_llm_model: next });
  };

  const handleSaveOllamaUrl = async () => {
    if (!settings || isSaving) return;
    const trimmedBaseUrl = localLlmBaseUrl.trim() || DEFAULT_LOCAL_LLM_BASE_URL;
    const ok = await applyUpdate({ local_llm_base_url: trimmedBaseUrl });
    if (ok) {
      setLocalLlmBaseUrlDraft(null);
      void fetchOllamaModels();
    }
  };

  const smtpHostValue = smtpHostDraft ?? (settings?.smtp_host ?? "");
  const smtpPortValue = smtpPortDraft ?? String(settings?.smtp_port ?? 587);
  const smtpUseTlsValue = smtpUseTlsDraft ?? (settings?.smtp_use_tls ?? true);
  const smtpUsernameValue = smtpUsernameDraft ?? (settings?.smtp_username ?? "");
  const smtpFromEmailValue = smtpFromEmailDraft ?? (settings?.smtp_from_email ?? "");
  const defaultEmailToValue =
    defaultEmailToDraft ?? (settings?.default_email_to ?? "");

  const handleSaveSmtpSettings = async () => {
    if (!settings || isSavingSmtp) return;
    const parsedPort = Number(smtpPortValue.trim());
    if (
      !Number.isInteger(parsedPort) ||
      parsedPort < 1 ||
      parsedPort > 65535
    ) {
      setSmtpSaveMessage(null);
      setSmtpErrorMessage("SMTP port must be an integer between 1 and 65535.");
      return;
    }

    const optionalString = (raw: string): string | null => {
      const trimmed = raw.trim();
      return trimmed === "" ? null : trimmed;
    };

    const patch: SettingsUpdate = {
      smtp_host: optionalString(smtpHostValue),
      smtp_port: parsedPort,
      smtp_use_tls: smtpUseTlsValue,
      smtp_username: optionalString(smtpUsernameValue),
      smtp_from_email: optionalString(smtpFromEmailValue),
      default_email_to: optionalString(defaultEmailToValue),
    };

    setIsSavingSmtp(true);
    setSmtpSaveMessage(null);
    setSmtpErrorMessage(null);
    try {
      await onUpdateSettings(patch);
      setSmtpHostDraft(null);
      setSmtpPortDraft(null);
      setSmtpUseTlsDraft(null);
      setSmtpUsernameDraft(null);
      setSmtpFromEmailDraft(null);
      setDefaultEmailToDraft(null);
      setSmtpSaveMessage("Email settings saved.");
    } catch (err) {
      setSmtpErrorMessage(
        err instanceof Error ? err.message : "Failed to save email settings.",
      );
    } finally {
      setIsSavingSmtp(false);
    }
  };

  const handleLiveCaptionsToggle = (enabled: boolean) => {
    if (!settings || settings.live_transcription_enabled === enabled) return;
    void applyUpdate({ live_transcription_enabled: enabled });
  };

  const handleAutoDiscardToggle = (enabled: boolean) => {
    if (!settings || settings.auto_discard_audio === enabled) return;
    void applyUpdate({ auto_discard_audio: enabled });
  };

  const handleAutoChunkChange = (rawValue: string) => {
    if (!settings) return;
    const seconds = Number(rawValue);
    if (!Number.isFinite(seconds) || seconds < 0) return;
    if ((settings.auto_chunk_seconds ?? 0) === seconds) return;
    void applyUpdate({ auto_chunk_seconds: seconds });
  };

  const handleRollingBufferToggle = (enabled: boolean) => {
    if (!settings || (settings.rolling_buffer_enabled ?? false) === enabled) return;
    void applyUpdate({ rolling_buffer_enabled: enabled });
  };

  const handleHybridRoutingToggle = (enabled: boolean) => {
    if (!settings || (settings.hybrid_uncertainty_routing ?? true) === enabled) return;
    void applyUpdate({ hybrid_uncertainty_routing: enabled });
  };

  const handleBluetoothMicToggle = (enabled: boolean) => {
    if (!settings || (settings.use_bluetooth_mic ?? false) === enabled) return;
    void applyUpdate({ use_bluetooth_mic: enabled });
  };

  const dictionaryTerms = parsePersonalDictionary(settings?.personal_dictionary);

  const persistDictionaryTerms = async (
    nextTerms: string[],
    successMsg: string,
  ): Promise<boolean> => {
    setDictError(null);
    setDictMessage(null);
    const serialized = serializePersonalDictionary(nextTerms);
    const ok = await applyUpdate({ personal_dictionary: serialized });
    if (ok) {
      setDictMessage(successMsg);
      setDictTextDraft(null);
    } else {
      setDictError("Failed to save personal dictionary.");
    }
    return ok;
  };

  const handleAddDictionaryTerm = async () => {
    if (!settings || isSaving) return;
    setDictError(null);
    setDictMessage(null);
    const cleaned = dictInput.replace(CONTROL_CHARS_RE, "").trim();
    if (!cleaned) return;
    if (cleaned.length > PERSONAL_DICTIONARY_MAX_TERM_LENGTH) {
      setDictError(
        `Terms must be ${PERSONAL_DICTIONARY_MAX_TERM_LENGTH} characters or fewer.`,
      );
      return;
    }
    const additions = parsePersonalDictionary(cleaned);
    if (additions.length === 0) {
      setDictError(
        `Enter a valid term (${PERSONAL_DICTIONARY_MAX_TERM_LENGTH} chars max).`,
      );
      return;
    }
    const existingLower = new Set(dictionaryTerms.map((t) => t.toLowerCase()));
    const next = [...dictionaryTerms];
    let addedCount = 0;
    let skippedDuplicate = 0;
    let capped = false;
    for (const term of additions) {
      if (existingLower.has(term.toLowerCase())) {
        skippedDuplicate += 1;
        continue;
      }
      if (next.length >= PERSONAL_DICTIONARY_MAX_TERMS) {
        capped = true;
        break;
      }
      existingLower.add(term.toLowerCase());
      next.push(term);
      addedCount += 1;
    }
    if (addedCount === 0) {
      if (capped) {
        setDictError(
          `Dictionary limit reached (${PERSONAL_DICTIONARY_MAX_TERMS} terms max).`,
        );
      } else if (skippedDuplicate > 0) {
        setDictError("That term is already in your dictionary.");
      }
      return;
    }
    const ok = await persistDictionaryTerms(
      next,
      capped
        ? `Added ${addedCount} term(s); capped at ${PERSONAL_DICTIONARY_MAX_TERMS}.`
        : "Dictionary updated.",
    );
    if (ok) {
      setDictInput("");
    }
  };

  const handleRemoveDictionaryTerm = async (termToRemove: string) => {
    if (!settings || isSaving) return;
    const next = dictionaryTerms.filter((t) => t !== termToRemove);
    await persistDictionaryTerms(next, "Term removed.");
  };

  const handleToggleDictTextEditor = () => {
    setDictError(null);
    setDictMessage(null);
    if (!dictShowTextEditor) {
      setDictTextDraft(serializePersonalDictionary(dictionaryTerms));
      setDictShowTextEditor(true);
    } else {
      setDictTextDraft(null);
      setDictShowTextEditor(false);
    }
  };

  const handleSaveDictionaryText = async () => {
    if (!settings || isSaving) return;
    const rawText =
      dictTextDraft ?? serializePersonalDictionary(dictionaryTerms);
    const parsed = parsePersonalDictionary(rawText);
    const ok = await persistDictionaryTerms(parsed, "Dictionary saved.");
    if (ok) {
      setDictTextDraft(serializePersonalDictionary(parsed));
    }
  };

  const handleDownloadEarlybirdModel = async () => {
    if (isMutatingEarlybird) return;
    setIsMutatingEarlybird(true);
    setSaveMessage(null);
    setErrorMessage(null);
    try {
      const status = await api.downloadEarlybirdModel();
      setEarlybirdStatusOverride(status);
      try {
        await onUpdateSettings({});
      } catch {
        // Keep local status override visible if refresh fails.
      }
      setSaveMessage(
        status.installed
          ? "Earlybird-29M model installed."
          : "Earlybird-29M status updated.",
      );
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : "Failed to download Earlybird-29M model.",
      );
    } finally {
      setIsMutatingEarlybird(false);
    }
  };

  const handleDeleteEarlybirdModel = async () => {
    if (isMutatingEarlybird) return;
    setIsMutatingEarlybird(true);
    setSaveMessage(null);
    setErrorMessage(null);
    try {
      const status = await api.deleteEarlybirdModel();
      setEarlybirdStatusOverride(status);
      try {
        await onUpdateSettings({});
      } catch {
        // Keep local status override visible if refresh fails.
      }
      setSaveMessage("Earlybird-29M model removed.");
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : "Failed to remove Earlybird-29M model.",
      );
    } finally {
      setIsMutatingEarlybird(false);
    }
  };

  const handleThinkingToggle = (enabled: boolean) => {
    if (!settings || (settings.local_llm_thinking_enabled ?? false) === enabled) {
      return;
    }
    void applyUpdate({ local_llm_thinking_enabled: enabled });
  };

  const handleGgufDownload = async (params: {
    source?: string;
    resume?: boolean;
  }) => {
    if (ggufBusy) return;
    setGgufBusy(true);
    setGgufError(null);
    setSaveMessage(null);
    try {
      const status = await api.downloadLocalLlmModel(params);
      prevGgufDownloadStateRef.current = status.download_state;
      setGgufStatusOverride(status);
      if (status.error) {
        setGgufError(status.error);
      }
      if (status.download_state === "ready" || status.installed) {
        try {
          await onUpdateSettings({});
        } catch {
          // Keep status override visible if refresh fails.
        }
      }
      if (status.download_state === "ready") {
        setSaveMessage("Local GGUF model ready.");
      }
    } catch (err) {
      setGgufError(
        err instanceof Error ? err.message : "Failed to download GGUF model.",
      );
    } finally {
      setGgufBusy(false);
    }
  };

  const handleGgufCancel = async () => {
    setGgufError(null);
    try {
      const status = await api.cancelLocalLlmDownload();
      prevGgufDownloadStateRef.current = status.download_state;
      setGgufStatusOverride(status);
      setSaveMessage("Download cancelled.");
    } catch (err) {
      setGgufError(
        err instanceof Error ? err.message : "Failed to cancel download.",
      );
    }
  };

  const handleGgufImport = async () => {
    if (ggufBusy) return;
    setGgufBusy(true);
    setGgufError(null);
    setSaveMessage(null);
    try {
      const status = await api.importLocalLlmModel();
      prevGgufDownloadStateRef.current = status.download_state;
      setGgufStatusOverride(status);
      if (status.error) {
        setGgufError(status.error);
      }
      try {
        await onUpdateSettings({});
      } catch {
        // Keep status override visible if refresh fails.
      }
      if (status.installed) {
        setSaveMessage("GGUF model imported.");
      }
    } catch (err) {
      setGgufError(
        err instanceof Error ? err.message : "Failed to import GGUF model.",
      );
    } finally {
      setGgufBusy(false);
    }
  };

  const handleGgufDelete = async (id: string) => {
    if (ggufBusy || !id) return;
    setGgufBusy(true);
    setGgufError(null);
    setSaveMessage(null);
    try {
      const status = await api.deleteLocalLlmModel(id);
      prevGgufDownloadStateRef.current = status.download_state;
      setGgufStatusOverride(status);
      try {
        await onUpdateSettings({});
      } catch {
        // Keep status override visible if refresh fails.
      }
      setSaveMessage("GGUF model removed.");
    } catch (err) {
      setGgufError(
        err instanceof Error ? err.message : "Failed to delete GGUF model.",
      );
    } finally {
      setGgufBusy(false);
    }
  };

  const handleDeviceChange = (rawValue: string) => {
    const nextDevice = rawValue === "" ? null : Number(rawValue);
    if (rawValue !== "" && !Number.isInteger(nextDevice)) return;
    void applyUpdate({ default_input_device: nextDevice });
  };

  const handleDownloadSpeechModel = async (
    targetEngine: "apple_speech" | "apple_dictation",
  ) => {
    if (downloadingSpeechEngine !== null) return;
    setDownloadingSpeechEngine(targetEngine);
    setSaveMessage(null);
    setErrorMessage(null);
    const label =
      targetEngine === "apple_dictation"
        ? "Apple Dictation"
        : "Apple SpeechAnalyzer";
    try {
      const status = await api.downloadSpeechModel(targetEngine);
      setSpeechStatusOverrides((prev) => ({ ...prev, [targetEngine]: status }));
      try {
        await onUpdateSettings({});
      } catch {
        // Keep local speech status override visible if refresh fails.
      }
      setSaveMessage(
        status.installed
          ? `${label} model ready.`
          : `${label} model status updated.`,
      );
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : `Failed to prepare ${label} English model.`,
      );
    } finally {
      setDownloadingSpeechEngine(null);
    }
  };

  const handleSaveSmtpPassword = async () => {
    if (!settings || isSavingSmtpPassword || !smtpPasswordInput) return;
    setIsSavingSmtpPassword(true);
    setSmtpSaveMessage(null);
    setSmtpErrorMessage(null);
    try {
      await onUpdateSettings({ smtp_password: smtpPasswordInput });
      setSmtpPasswordInput("");
      setSmtpSaveMessage("SMTP password saved to Keychain.");
    } catch (err) {
      setSmtpErrorMessage(
        err instanceof Error
          ? err.message
          : "Failed to save SMTP password.",
      );
    } finally {
      setIsSavingSmtpPassword(false);
    }
  };

  const handleClearSmtpPassword = async () => {
    if (!settings || isSavingSmtpPassword) return;
    setIsSavingSmtpPassword(true);
    setSmtpSaveMessage(null);
    setSmtpErrorMessage(null);
    try {
      await onUpdateSettings({ smtp_password: null });
      setSmtpPasswordInput("");
      setSmtpSaveMessage("SMTP password cleared from Keychain.");
    } catch (err) {
      setSmtpErrorMessage(
        err instanceof Error
          ? err.message
          : "Failed to clear SMTP password.",
      );
    } finally {
      setIsSavingSmtpPassword(false);
    }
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

  const effectiveSpeechStatus =
    speechStatusOverrides.apple_speech ?? settings?.apple_speech_status ?? null;
  const effectiveDictationStatus =
    speechStatusOverrides.apple_dictation ??
    settings?.apple_dictation_status ??
    null;
  const effectiveEarlybirdStatus =
    earlybirdStatusOverride ?? settings?.earlybird_status ?? null;
  const effectiveGgufStatus =
    ggufStatusOverride ?? settings?.local_gguf_status ?? null;
  const ggufModels = effectiveGgufStatus?.models ?? [];
  const ggufPresetRef =
    effectiveGgufStatus?.preset_ref || DEFAULT_GGUF_PRESET_REF;
  const ggufPresetBytes =
    effectiveGgufStatus?.preset_size_bytes &&
    effectiveGgufStatus.preset_size_bytes > 0
      ? effectiveGgufStatus.preset_size_bytes
      : DEFAULT_GGUF_PRESET_BYTES;
  const ggufDownloadState = effectiveGgufStatus?.download_state ?? "idle";
  const isGgufDownloading =
    ggufDownloadState === "resolving" ||
    ggufDownloadState === "downloading" ||
    ggufDownloadState === "verifying";
  const ggufBytesWritten = effectiveGgufStatus?.bytes_written ?? 0;
  const ggufTotalBytes = effectiveGgufStatus?.total_bytes ?? 0;
  const ggufRawProgress = effectiveGgufStatus?.download_progress ?? 0;
  const ggufPct =
    ggufTotalBytes > 0
      ? Math.min(100, Math.max(0, Math.round((ggufBytesWritten / ggufTotalBytes) * 100)))
      : Math.min(
          100,
          Math.max(
            0,
            Math.round(ggufRawProgress <= 1 ? ggufRawProgress * 100 : ggufRawProgress),
          ),
        );
  const ggufPresetInstalled = ggufModels.some(
    (m) => m.source === ggufPresetRef || m.id === ggufPresetRef,
  );
  const activeGgufModelId =
    settings?.local_llm_model &&
    ggufModels.some((m) => m.id === settings.local_llm_model)
      ? settings.local_llm_model
      : (effectiveGgufStatus?.active_model_id ?? ggufModels[0]?.id ?? "");
  const ggufStatusLabel =
    ggufDownloadState === "resolving"
      ? "Resolving..."
      : ggufDownloadState === "downloading"
        ? `Downloading ${ggufPct}%`
        : ggufDownloadState === "verifying"
          ? "Verifying"
          : ggufDownloadState === "error"
            ? "Error"
            : ggufDownloadState === "cancelled"
              ? "Cancelled"
              : effectiveGgufStatus?.installed
                ? "Ready"
                : "Not Installed";
  const ggufStatusIsReady =
    !isGgufDownloading &&
    ggufDownloadState !== "error" &&
    ggufDownloadState !== "cancelled" &&
    Boolean(effectiveGgufStatus?.installed);
  const localLlmThinkingEnabled = settings?.local_llm_thinking_enabled ?? false;
  const foundationStatus = settings?.apple_foundation_status ?? null;
  const autoChunkSeconds = settings?.auto_chunk_seconds ?? 0;
  const rollingBufferEnabled = settings?.rolling_buffer_enabled ?? false;
  const hybridUncertaintyRouting = settings?.hybrid_uncertainty_routing ?? true;
  const useBluetoothMic = settings?.use_bluetooth_mic ?? false;
  const currentEngine: AsrEngine =
    settings?.default_asr_engine ?? (isIos ? "apple_speech" : "earlybird");
  const currentAgyModel = settings?.agy_model || DEFAULT_AGY_MODEL;
  const currentOllamaModel = settings?.local_llm_model ?? "";
  const googleModelOptions = googleModels?.models ?? [];
  const hasCurrentAgyModelInList = googleModelOptions.some(
    (m) => m.id === currentAgyModel,
  );
  const ollamaModelOptions = ollamaModels?.models ?? [];
  const hasCurrentOllamaModelInList =
    currentOllamaModel !== "" &&
    ollamaModelOptions.some((m) => m.id === currentOllamaModel);
  const googleModelsLoading =
    isRefreshingGoogleModels ||
    (currentRefinementProvider === "google_agy" && googleModels === null);
  const ollamaModelsLoading =
    isRefreshingOllamaModels ||
    (currentRefinementProvider === "local_llm" && ollamaModels === null);
  const liveCaptionsEnabled = settings?.live_transcription_enabled ?? false;
  const autoDiscardAudio = settings?.auto_discard_audio ?? true;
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
              className="btn btn-ghost modal-close-btn"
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

          {isIos ? (
            <>
              <div className="field-row">
                <span className="field-label">Default Transcription Engine</span>
                <div
                  className="segmented"
                  role="radiogroup"
                  aria-label="Default transcription engine"
                  style={{
                    width: "100%",
                    display: "grid",
                    gridTemplateColumns: "1fr 1fr 1fr",
                  }}
                >
                  <button
                    type="button"
                    role="radio"
                    aria-checked={currentEngine === "apple_speech"}
                    className={currentEngine === "apple_speech" ? "active" : ""}
                    disabled={!settings || isSaving}
                    onClick={() => handleEngineSelect("apple_speech")}
                  >
                    SpeechAnalyzer
                  </button>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={currentEngine === "apple_dictation"}
                    className={currentEngine === "apple_dictation" ? "active" : ""}
                    disabled={!settings || isSaving}
                    onClick={() => handleEngineSelect("apple_dictation")}
                  >
                    Apple Dictation
                  </button>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={currentEngine === "earlybird"}
                    className={currentEngine === "earlybird" ? "active" : ""}
                    disabled={!settings || isSaving}
                    onClick={() => handleEngineSelect("earlybird")}
                  >
                    Earlybird-29M
                  </button>
                </div>
                <span className="field-help">
                  Switch between Apple SpeechAnalyzer, Apple Dictation (supports Personal Dictionary biasing), and the compact Earlybird-29M CoreML model.
                </span>
              </div>

              <div className="settings-subcard">
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 8,
                    flexWrap: "wrap",
                  }}
                >
                  <span className="field-label">
                    Apple SpeechAnalyzer (On-Device Offline)
                  </span>
                  {effectiveSpeechStatus && (
                    <span
                      className={
                        effectiveSpeechStatus.installed
                          ? "pill pill-accent"
                          : "pill pill-warn"
                      }
                    >
                      {effectiveSpeechStatus.installed
                        ? "Model Installed"
                        : effectiveSpeechStatus.available
                          ? "Model Not Installed"
                          : "Unavailable"}
                    </span>
                  )}
                </div>
                <span className="field-help">
                  {effectiveSpeechStatus?.message ||
                    "Uses on-device Apple speech recognition to transcribe recordings offline."}
                </span>
                {effectiveSpeechStatus?.locale && (
                  <span
                    className="field-help"
                    style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}
                  >
                    Locale: {effectiveSpeechStatus.locale}
                  </span>
                )}
                <div>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!settings || downloadingSpeechEngine !== null}
                    onClick={() => {
                      void handleDownloadSpeechModel("apple_speech");
                    }}
                  >
                    {downloadingSpeechEngine === "apple_speech"
                      ? "Preparing..."
                      : "Prepare / Download English Speech Model"}
                  </button>
                </div>
              </div>

              <div className="settings-subcard">
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 8,
                    flexWrap: "wrap",
                  }}
                >
                  <span className="field-label">
                    Apple Dictation (On-Device Offline)
                  </span>
                  {effectiveDictationStatus && (
                    <span
                      className={
                        effectiveDictationStatus.installed
                          ? "pill pill-accent"
                          : "pill pill-warn"
                      }
                    >
                      {effectiveDictationStatus.installed
                        ? "Model Installed"
                        : effectiveDictationStatus.available
                          ? "Model Not Installed"
                          : "Unavailable"}
                    </span>
                  )}
                </div>
                <span className="field-help">
                  {effectiveDictationStatus?.message ||
                    "Uses on-device Apple Dictation transcriber with Personal Dictionary vocabulary biasing."}
                </span>
                {effectiveDictationStatus?.locale && (
                  <span
                    className="field-help"
                    style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}
                  >
                    Locale: {effectiveDictationStatus.locale}
                  </span>
                )}
                <div>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!settings || downloadingSpeechEngine !== null}
                    onClick={() => {
                      void handleDownloadSpeechModel("apple_dictation");
                    }}
                  >
                    {downloadingSpeechEngine === "apple_dictation"
                      ? "Preparing..."
                      : "Prepare / Download Dictation Model"}
                  </button>
                </div>
              </div>

              <div className="settings-subcard">
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 8,
                    flexWrap: "wrap",
                  }}
                >
                  <span className="field-label">Earlybird-29M (On-Device)</span>
                  {effectiveEarlybirdStatus && (
                    <span
                      className={
                        effectiveEarlybirdStatus.installed
                          ? "pill pill-accent"
                          : "pill pill-warn"
                      }
                    >
                      {effectiveEarlybirdStatus.installed
                        ? "Installed"
                        : effectiveEarlybirdStatus.available
                          ? "Not Installed"
                          : "Unavailable"}
                    </span>
                  )}
                </div>
                <span className="field-help">
                  {effectiveEarlybirdStatus?.message ||
                    "Compact 17 MB on-device ASR model with confidence scoring."}
                </span>
                {effectiveEarlybirdStatus &&
                  effectiveEarlybirdStatus.size_bytes > 0 && (
                    <span
                      className="field-help"
                      style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}
                    >
                      Size:{" "}
                      {(
                        effectiveEarlybirdStatus.size_bytes /
                        (1024 * 1024)
                      ).toFixed(1)}{" "}
                      MB
                    </span>
                  )}
                <div>
                  {effectiveEarlybirdStatus?.installed ? (
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={!settings || isMutatingEarlybird}
                      onClick={() => {
                        void handleDeleteEarlybirdModel();
                      }}
                    >
                      {isMutatingEarlybird ? "Removing..." : "Remove Model"}
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={!settings || isMutatingEarlybird}
                      onClick={() => {
                        void handleDownloadEarlybirdModel();
                      }}
                    >
                      {isMutatingEarlybird
                        ? "Downloading..."
                        : "Download Earlybird-29M (17 MB)"}
                    </button>
                  )}
                </div>
              </div>

              <div className="field-row">
                <span className="field-label">Hybrid Uncertainty Cross-Check</span>
                <label
                  htmlFor="settings-hybrid-routing"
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
                    id="settings-hybrid-routing"
                    type="checkbox"
                    checked={hybridUncertaintyRouting}
                    disabled={!settings || isSaving}
                    style={{ marginTop: 3, accentColor: "var(--accent)" }}
                    onChange={(e) => handleHybridRoutingToggle(e.target.checked)}
                  />
                  <span>Cross-check uncertain spans before discarding audio</span>
                </label>
                <span className="field-help">
                  Automatically re-checks spans under 70% confidence with Apple SpeechAnalyzer before auto-discarding raw audio.
                </span>
              </div>

              <div className="settings-subcard">
                <span className="field-label">Microphone Input</span>
                <label
                  htmlFor="settings-use-bluetooth-mic"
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
                    id="settings-use-bluetooth-mic"
                    type="checkbox"
                    checked={useBluetoothMic}
                    disabled={!settings || isSaving}
                    style={{ marginTop: 3, accentColor: "var(--accent)" }}
                    onChange={(e) => handleBluetoothMicToggle(e.target.checked)}
                  />
                  <span>Use Bluetooth headset microphone</span>
                </label>
                <span className="field-help">
                  When off (default), OpenPlaud always uses the built-in iPhone microphone in Measurement mode, even if Bluetooth headphones are connected. When on, OpenPlaud allows connected Bluetooth mics using full-bandwidth mode on iOS 26+ (falling back to HFP if unsupported).
                </span>
              </div>

              <div className="settings-subcard">
                <span className="field-label">iPhone Action Button</span>
                <span
                  className="field-help"
                  style={{ fontFamily: "var(--font-mono)", fontSize: 11.5 }}
                >
                  Settings -&gt; Action Button -&gt; Shortcut -&gt; OpenPlaud -&gt; Toggle OpenPlaud Recording
                </span>
              </div>
            </>
          ) : (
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
          )}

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
              {isIos ? (
                <>
                  <option value="apple_foundation">
                    Apple Intelligence (FoundationModels)
                  </option>
                  <option value="local_llm">Local GGUF Model (On-Device)</option>
                  <option value="stub">Deterministic Stub</option>
                </>
              ) : (
                <>
                  <option value="google_agy">Google (Antigravity CLI)</option>
                  <option value="local_llm">Local (Ollama)</option>
                  <option value="stub">Deterministic Stub</option>
                </>
              )}
            </select>
            <span className="field-help">
              Provider used when clicking Polish with AI on a recording.
            </span>
          </div>

          {isIos && currentRefinementProvider === "apple_foundation" && (
            <div className="settings-subcard">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                  flexWrap: "wrap",
                }}
              >
                <span className="field-label">Apple Intelligence Status</span>
                {foundationStatus && (
                  <span
                    className={
                      foundationStatus.available
                        ? "pill pill-accent"
                        : "pill pill-warn"
                    }
                  >
                    {foundationStatus.available ? "Available" : "Unavailable"}
                  </span>
                )}
              </div>
              <span className="field-help">
                {foundationStatus?.reason ||
                  "Uses on-device Apple FoundationModels when supported on this device."}
              </span>
            </div>
          )}

          {isIos && currentRefinementProvider === "local_llm" && (
            <div className="settings-subcard">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                  flexWrap: "wrap",
                }}
              >
                <span className="field-label">On-Device GGUF Model</span>
                <span
                  className={
                    ggufStatusIsReady ? "pill pill-accent" : "pill pill-warn"
                  }
                >
                  {ggufStatusLabel}
                </span>
              </div>

              <span className="field-help">
                {effectiveGgufStatus?.message ||
                  "Runs a quantized GGUF model locally on device via llama.cpp."}
              </span>

              {effectiveGgufStatus && !effectiveGgufStatus.available && (
                <span
                  className="field-help"
                  style={{ color: "var(--warn-ink)" }}
                >
                  Local GGUF runtime is unavailable on this build or device.
                </span>
              )}

              {(ggufError || effectiveGgufStatus?.error) && (
                <span
                  className="field-help"
                  style={{ color: "var(--warn-ink)" }}
                  role="alert"
                >
                  {ggufError ?? effectiveGgufStatus?.error}
                </span>
              )}

              {ggufModels.length > 0 && (
                <div className="field-row">
                  <label htmlFor="settings-gguf-model" className="field-label">
                    Installed Model
                  </label>
                  <div
                    className="row-inline"
                    style={{ gap: 6, flexWrap: "wrap" }}
                  >
                    <select
                      id="settings-gguf-model"
                      className="select-input"
                      style={{ flex: "1 1 180px", minWidth: 0 }}
                      value={activeGgufModelId}
                      disabled={!settings || isSaving || ggufBusy}
                      onChange={(e) => {
                        const next = e.target.value;
                        if (next && settings?.local_llm_model !== next) {
                          void applyUpdate({ local_llm_model: next });
                        }
                      }}
                    >
                      {ggufModels.map((model) => (
                        <option key={model.id} value={model.id}>
                          {model.display_name} ({formatBytes(model.size_bytes)})
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={
                        !settings ||
                        ggufBusy ||
                        isGgufDownloading ||
                        !activeGgufModelId
                      }
                      onClick={() => {
                        void handleGgufDelete(activeGgufModelId);
                      }}
                    >
                      Delete Model
                    </button>
                  </div>
                </div>
              )}

              {isGgufDownloading && (
                <div className="field-row" style={{ gap: 6 }}>
                  <div
                    className="gguf-progress-track"
                    role="progressbar"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={ggufPct}
                  >
                    <div
                      className="gguf-progress-fill"
                      style={{ width: `${ggufPct}%` }}
                    />
                  </div>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 8,
                      flexWrap: "wrap",
                    }}
                  >
                    <span
                      className="field-help"
                      style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}
                    >
                      {ggufTotalBytes > 0
                        ? `${formatBytes(ggufBytesWritten)} / ${formatBytes(ggufTotalBytes)} (${ggufPct}%)`
                        : `${formatBytes(ggufBytesWritten)} (${ggufPct}%)`}
                    </span>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => {
                        void handleGgufCancel();
                      }}
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              )}

              {!isGgufDownloading && (
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  {effectiveGgufStatus?.has_resume_data ? (
                    <>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={!settings || ggufBusy}
                        onClick={() => {
                          void handleGgufDownload({ resume: true });
                        }}
                      >
                        Resume Download ({formatBytes(ggufBytesWritten)})
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={!settings || ggufBusy}
                        onClick={() => {
                          void handleGgufDownload({
                            source: ggufPresetRef,
                            resume: false,
                          });
                        }}
                      >
                        Start Fresh
                      </button>
                    </>
                  ) : (
                    !ggufPresetInstalled && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={!settings || ggufBusy}
                        onClick={() => {
                          void handleGgufDownload({ source: ggufPresetRef });
                        }}
                      >
                        Download Spark-X2.5 Heretic 4B (
                        {formatBytes(ggufPresetBytes)})
                      </button>
                    )
                  )}

                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!settings || ggufBusy}
                    onClick={() => setGgufShowCustom((prev) => !prev)}
                  >
                    Custom Ollama tag or URL
                  </button>
                </div>
              )}

              {ggufShowCustom && !isGgufDownloading && (
                <div className="field-row" style={{ gap: 6 }}>
                  <label htmlFor="settings-gguf-source" className="field-label">
                    Custom Ollama Tag or Direct GGUF URL
                  </label>
                  <div
                    className="row-inline"
                    style={{ gap: 6, flexWrap: "wrap" }}
                  >
                    <input
                      id="settings-gguf-source"
                      type="text"
                      className="text-input"
                      style={{ flex: "1 1 200px", minWidth: 0 }}
                      value={ggufCustomSource}
                      placeholder="maternion/spark-x2.5-heretic:4b or https://...gguf"
                      disabled={!settings || ggufBusy}
                      onChange={(e) => setGgufCustomSource(e.target.value)}
                    />
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={
                        !settings || ggufBusy || !ggufCustomSource.trim()
                      }
                      onClick={() => {
                        void handleGgufDownload({
                          source: ggufCustomSource.trim(),
                        });
                      }}
                    >
                      Download
                    </button>
                  </div>
                </div>
              )}

              <div
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <div>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!settings || ggufBusy || isGgufDownloading}
                    onClick={() => {
                      void handleGgufImport();
                    }}
                  >
                    Import .gguf from Files
                  </button>
                </div>
                <span className="field-help">
                  You can also copy .gguf files via USB File Sharing to{" "}
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>
                    OpenPlaud/models/gguf
                  </span>
                  .
                </span>
              </div>

              <div className="field-row">
                <label
                  htmlFor="settings-gguf-thinking"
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
                    id="settings-gguf-thinking"
                    type="checkbox"
                    checked={localLlmThinkingEnabled}
                    disabled={!settings || isSaving}
                    style={{ marginTop: 3, accentColor: "var(--accent)" }}
                    onChange={(e) => handleThinkingToggle(e.target.checked)}
                  />
                  <span>Thinking Mode (512-token budget)</span>
                </label>
                <span className="field-help">
                  Direct Mode is faster and runs whole-note single-pass up to
                  ~5,500 words; Thinking Mode runs a brief 512-token analysis
                  before polishing.
                </span>
              </div>
            </div>
          )}

          {!isIos && currentRefinementProvider === "google_agy" && (
            <div className="settings-subcard">
              <div className="field-row">
                <label htmlFor="settings-google-model" className="field-label">
                  Google Model
                </label>
                <div className="row-inline" style={{ gap: 6 }}>
                  <select
                    id="settings-google-model"
                    className="select-input"
                    style={{ flex: "1 1 auto", minWidth: 0 }}
                    value={currentAgyModel}
                    disabled={!settings || isSaving}
                    onChange={(e) => handleGoogleModelChange(e.target.value)}
                  >
                    {!hasCurrentAgyModelInList && (
                      <option value={currentAgyModel}>{currentAgyModel}</option>
                    )}
                    {googleModelOptions.map((model) => (
                      <option key={model.id} value={model.id}>
                        {model.label}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="btn btn-icon"
                    aria-label="Refresh Google models"
                    title="Refresh Google models"
                    disabled={googleModelsLoading}
                    onClick={() => {
                      void fetchGoogleModels();
                    }}
                  >
                    <RefreshIcon spinning={googleModelsLoading} />
                  </button>
                </div>
                {googleModels?.error && (
                  <span className="field-help" style={{ color: "var(--warn-ink)" }}>
                    {googleModels.error}
                  </span>
                )}
              </div>
            </div>
          )}

          {!isIos && currentRefinementProvider === "local_llm" && (
            <div className="settings-subcard">
              <div className="field-row">
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 8,
                    flexWrap: "wrap",
                  }}
                >
                  <label htmlFor="settings-ollama-model" className="field-label">
                    Ollama Model
                  </label>
                  {ollamaModels && (
                    <span
                      className={
                        ollamaModels.running
                          ? "pill pill-accent"
                          : "pill pill-warn"
                      }
                    >
                      {ollamaModels.running
                        ? "Ollama running"
                        : ollamaModels.source === "cli"
                          ? "Ollama offline (CLI list)"
                          : "Ollama offline"}
                    </span>
                  )}
                </div>
                <div className="row-inline" style={{ gap: 6 }}>
                  <select
                    id="settings-ollama-model"
                    className="select-input"
                    style={{ flex: "1 1 auto", minWidth: 0 }}
                    value={currentOllamaModel}
                    disabled={!settings || isSaving}
                    onChange={(e) => handleOllamaModelChange(e.target.value)}
                  >
                    <option value="">
                      {ollamaModelOptions.length === 0
                        ? ollamaModelsLoading
                          ? "Loading models..."
                          : "No Ollama models found"
                        : "Select a model..."}
                    </option>
                    {currentOllamaModel !== "" &&
                      !hasCurrentOllamaModelInList && (
                        <option value={currentOllamaModel}>
                          {currentOllamaModel}
                        </option>
                      )}
                    {ollamaModelOptions.map((model) => (
                      <option key={model.id} value={model.id}>
                        {model.label}
                        {model.is_embedding ? " [embedding]" : ""}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="btn btn-icon"
                    aria-label="Refresh Ollama models"
                    title="Refresh Ollama models"
                    disabled={ollamaModelsLoading}
                    onClick={() => {
                      void fetchOllamaModels();
                    }}
                  >
                    <RefreshIcon spinning={ollamaModelsLoading} />
                  </button>
                </div>
                {ollamaModels?.error && (
                  <span className="field-help" style={{ color: "var(--warn-ink)" }}>
                    {ollamaModels.error}
                  </span>
                )}
              </div>

              <div className="field-row">
                <label htmlFor="settings-local-llm-url" className="field-label">
                  Ollama Base URL
                </label>
                <div className="row-inline" style={{ gap: 6 }}>
                  <input
                    id="settings-local-llm-url"
                    type="url"
                    className="text-input"
                    style={{ flex: "1 1 auto", minWidth: 0 }}
                    value={localLlmBaseUrl}
                    placeholder={DEFAULT_LOCAL_LLM_BASE_URL}
                    disabled={isSaving}
                    onChange={(e) => setLocalLlmBaseUrlDraft(e.target.value)}
                  />
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isSaving}
                    onClick={() => {
                      void handleSaveOllamaUrl();
                    }}
                  >
                    Save URL
                  </button>
                </div>
              </div>

              <div className="field-row">
                <label
                  htmlFor="settings-ollama-thinking"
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
                    id="settings-ollama-thinking"
                    type="checkbox"
                    checked={localLlmThinkingEnabled}
                    disabled={!settings || isSaving}
                    style={{ marginTop: 3, accentColor: "var(--accent)" }}
                    onChange={(e) => handleThinkingToggle(e.target.checked)}
                  />
                  <span>Thinking Mode (512-token budget)</span>
                </label>
                <span className="field-help">
                  Compare thinking OFF (faster direct polish) vs ON (512-token
                  analysis) with models like{" "}
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>
                    maternion/spark-x2.5-heretic:4b
                  </span>
                  .
                </span>
              </div>
            </div>
          )}

          <div className="settings-subcard">
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                flexWrap: "wrap",
              }}
            >
              <span className="field-label">Personal Dictionary (Offline)</span>
              <span className="pill">
                {dictionaryTerms.length} / {PERSONAL_DICTIONARY_MAX_TERMS}
              </span>
            </div>
            <span className="field-help">
              Stored locally as plain text. Biases Apple Dictation on iOS and guides Polish with AI spelling on iOS and Windows.
            </span>

            <div className="row-inline" style={{ gap: 6 }}>
              <input
                id="settings-dict-input"
                type="text"
                className="text-input"
                style={{ flex: "1 1 auto", minWidth: 0 }}
                value={dictInput}
                placeholder="Add name, acronym, or term..."
                maxLength={PERSONAL_DICTIONARY_MAX_TERM_LENGTH}
                disabled={
                  !settings ||
                  isSaving ||
                  dictionaryTerms.length >= PERSONAL_DICTIONARY_MAX_TERMS
                }
                onChange={(e) => {
                  setDictInput(e.target.value);
                  if (dictError) setDictError(null);
                  if (dictMessage) setDictMessage(null);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void handleAddDictionaryTerm();
                  }
                }}
              />
              <button
                type="button"
                className="btn btn-sm"
                disabled={
                  !settings ||
                  isSaving ||
                  !dictInput.trim() ||
                  dictionaryTerms.length >= PERSONAL_DICTIONARY_MAX_TERMS
                }
                onClick={() => {
                  void handleAddDictionaryTerm();
                }}
              >
                Add
              </button>
            </div>

            {dictError && (
              <span className="field-help" style={{ color: "var(--warn-ink)" }}>
                {dictError}
              </span>
            )}
            {dictMessage && !dictError && (
              <span
                className="field-help"
                style={{ color: "var(--accent)" }}
                aria-live="polite"
              >
                {dictMessage}
              </span>
            )}

            {dictionaryTerms.length > 0 ? (
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  gap: 6,
                }}
              >
                {dictionaryTerms.map((term) => (
                  <span key={term} className="dict-chip">
                    <span className="dict-chip-label">{term}</span>
                    <button
                      type="button"
                      className="dict-chip-remove"
                      aria-label={`Remove ${term}`}
                      title={`Remove ${term}`}
                      disabled={!settings || isSaving}
                      onClick={() => {
                        void handleRemoveDictionaryTerm(term);
                      }}
                    >
                      &times;
                    </button>
                  </span>
                ))}
              </div>
            ) : (
              <span className="field-help">No custom terms saved yet.</span>
            )}

            <div>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!settings || isSaving}
                onClick={handleToggleDictTextEditor}
              >
                {dictShowTextEditor ? "Done editing text" : "Edit as text"}
              </button>
            </div>

            {dictShowTextEditor && (
              <div className="field-row" style={{ gap: 6 }}>
                <textarea
                  id="settings-dict-textarea"
                  className="text-input"
                  rows={5}
                  value={
                    dictTextDraft ??
                    serializePersonalDictionary(dictionaryTerms)
                  }
                  placeholder="One term per line (max 100 terms, 80 chars each)"
                  disabled={!settings || isSaving}
                  onChange={(e) => {
                    setDictTextDraft(e.target.value);
                    if (dictError) setDictError(null);
                    if (dictMessage) setDictMessage(null);
                  }}
                />
                <div style={{ display: "flex", justifyContent: "flex-end" }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!settings || isSaving}
                    onClick={() => {
                      void handleSaveDictionaryText();
                    }}
                  >
                    Save Dictionary
                  </button>
                </div>
              </div>
            )}
          </div>

          <div className="prompt-readonly-card">
            <span className="field-label">Polish with AI Prompt (Hardcoded)</span>
            <p className="prompt-readonly-text">
              {promptSummary ?? "Loading prompt..."}
            </p>
          </div>

          <div className="settings-subcard">
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                flexWrap: "wrap",
              }}
            >
              <span className="field-label">Email Export (SMTP)</span>
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <span
                  className={
                    settings?.smtp_configured ? "pill pill-accent" : "pill pill-warn"
                  }
                >
                  {settings?.smtp_configured ? "SMTP Ready" : "SMTP Not Configured"}
                </span>
                <span
                  className={
                    settings?.smtp_password_configured
                      ? "pill pill-accent"
                      : "pill pill-warn"
                  }
                >
                  {isIos
                    ? settings?.smtp_password_configured
                      ? "Password stored in Keychain"
                      : "No SMTP password set"
                    : settings?.smtp_password_configured
                      ? "Password set (.env)"
                      : "Set SMTP_PASSWORD in .env"}
                </span>
              </div>
            </div>

            {smtpErrorMessage && (
              <div className="banner banner-error" role="alert" style={{ marginBottom: 0 }}>
                <span>{smtpErrorMessage}</span>
              </div>
            )}

            <div className="smtp-form-grid">
              <div className="field-row">
                <label htmlFor="settings-smtp-host" className="field-label">
                  SMTP Host
                </label>
                <input
                  id="settings-smtp-host"
                  type="text"
                  className="text-input"
                  value={smtpHostValue}
                  placeholder="smtp.gmail.com"
                  disabled={!settings || isSavingSmtp}
                  onChange={(e) => {
                    setSmtpHostDraft(e.target.value);
                    if (smtpSaveMessage) setSmtpSaveMessage(null);
                  }}
                />
              </div>

              <div className="field-row">
                <label htmlFor="settings-smtp-port" className="field-label">
                  Port
                </label>
                <input
                  id="settings-smtp-port"
                  type="number"
                  min={1}
                  max={65535}
                  step={1}
                  className="text-input"
                  value={smtpPortValue}
                  placeholder="587"
                  disabled={!settings || isSavingSmtp}
                  onChange={(e) => {
                    setSmtpPortDraft(e.target.value);
                    if (smtpSaveMessage) setSmtpSaveMessage(null);
                    if (smtpErrorMessage) setSmtpErrorMessage(null);
                  }}
                />
              </div>
            </div>

            <label
              htmlFor="settings-smtp-tls"
              style={{
                display: "flex",
                alignItems: "center",
                gap: 8,
                cursor: !settings || isSavingSmtp ? "not-allowed" : "pointer",
                fontSize: 13,
                color: "var(--ink)",
              }}
            >
              <input
                id="settings-smtp-tls"
                type="checkbox"
                checked={smtpUseTlsValue}
                disabled={!settings || isSavingSmtp}
                style={{ accentColor: "var(--accent)" }}
                onChange={(e) => {
                  setSmtpUseTlsDraft(e.target.checked);
                  if (smtpSaveMessage) setSmtpSaveMessage(null);
                }}
              />
              <span>Use TLS</span>
            </label>

            <div className="smtp-form-grid">
              <div className="field-row">
                <label htmlFor="settings-smtp-username" className="field-label">
                  Username
                </label>
                <input
                  id="settings-smtp-username"
                  type="text"
                  className="text-input"
                  value={smtpUsernameValue}
                  placeholder="you@gmail.com"
                  disabled={!settings || isSavingSmtp}
                  onChange={(e) => {
                    setSmtpUsernameDraft(e.target.value);
                    if (smtpSaveMessage) setSmtpSaveMessage(null);
                  }}
                />
              </div>

              <div className="field-row">
                <label htmlFor="settings-smtp-from" className="field-label">
                  From Email
                </label>
                <input
                  id="settings-smtp-from"
                  type="email"
                  className="text-input"
                  value={smtpFromEmailValue}
                  placeholder="Optional (defaults to Username)"
                  disabled={!settings || isSavingSmtp}
                  onChange={(e) => {
                    setSmtpFromEmailDraft(e.target.value);
                    if (smtpSaveMessage) setSmtpSaveMessage(null);
                  }}
                />
              </div>
            </div>

            <div className="field-row">
              <label htmlFor="settings-default-email-to" className="field-label">
                Default Recipient
              </label>
              <input
                id="settings-default-email-to"
                type="email"
                className="text-input"
                value={defaultEmailToValue}
                placeholder="you@example.com"
                disabled={!settings || isSavingSmtp}
                onChange={(e) => {
                  setDefaultEmailToDraft(e.target.value);
                  if (smtpSaveMessage) setSmtpSaveMessage(null);
                }}
              />
            </div>

            {isIos && (
              <div className="field-row">
                <label htmlFor="settings-smtp-password" className="field-label">
                  SMTP Password (Keychain)
                </label>
                <div className="row-inline" style={{ gap: 6, flexWrap: "wrap" }}>
                  <input
                    id="settings-smtp-password"
                    type="password"
                    className="text-input"
                    style={{ flex: "1 1 180px", minWidth: 0 }}
                    autoComplete="new-password"
                    value={smtpPasswordInput}
                    placeholder="Enter new SMTP password"
                    disabled={!settings || isSavingSmtpPassword}
                    onChange={(e) => {
                      setSmtpPasswordInput(e.target.value);
                      if (smtpSaveMessage) setSmtpSaveMessage(null);
                      if (smtpErrorMessage) setSmtpErrorMessage(null);
                    }}
                  />
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={
                      !settings || isSavingSmtpPassword || !smtpPasswordInput
                    }
                    onClick={() => {
                      void handleSaveSmtpPassword();
                    }}
                  >
                    Save Password
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={
                      !settings ||
                      isSavingSmtpPassword ||
                      !settings.smtp_password_configured
                    }
                    onClick={() => {
                      void handleClearSmtpPassword();
                    }}
                  >
                    Clear Password
                  </button>
                </div>
              </div>
            )}

            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                flexWrap: "wrap",
              }}
            >
              <span
                className="field-help"
                style={smtpSaveMessage ? { color: "var(--accent)" } : undefined}
                aria-live="polite"
              >
                {isSavingSmtp || isSavingSmtpPassword
                  ? "Saving..."
                  : smtpSaveMessage ??
                    (isIos
                      ? "Stored securely in iOS Keychain; never displayed back."
                      : "Password is read only from SMTP_PASSWORD in .env.")}
              </span>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!settings || isSavingSmtp}
                onClick={() => {
                  void handleSaveSmtpSettings();
                }}
              >
                {isSavingSmtp ? "Saving..." : "Save Email Settings"}
              </button>
            </div>
          </div>

          <div className="field-row">
            <label htmlFor="settings-auto-chunk" className="field-label">
              Continuous Recording Auto-Split
            </label>
            <select
              id="settings-auto-chunk"
              className="select-input"
              value={String(autoChunkSeconds)}
              disabled={!settings || isSaving}
              onChange={(e) => handleAutoChunkChange(e.target.value)}
            >
              <option value="0">Off</option>
              <option value="300">5 minutes</option>
              <option value="480">8 minutes (Recommended)</option>
              <option value="600">10 minutes</option>
            </select>
            <span className="field-help">
              Automatically saves completed parts and continues recording seamlessly during long sessions.
            </span>
          </div>

          <div className="field-row">
            <span className="field-label">Rolling 30-Second Privacy Buffer</span>
            <label
              htmlFor="settings-rolling-buffer"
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
                id="settings-rolling-buffer"
                type="checkbox"
                checked={rollingBufferEnabled}
                disabled={!settings || isSaving}
                style={{ marginTop: 3, accentColor: "var(--accent)" }}
                onChange={(e) => handleRollingBufferToggle(e.target.checked)}
              />
              <span>Keep last 30 seconds ready in memory</span>
            </label>
            <span className="field-help">
              Audio stays strictly in volatile RAM and is continuously overwritten until you tap Save 30s.
            </span>
          </div>

          <div className="field-row">
            <span className="field-label">Audio Storage</span>
            <label
              htmlFor="settings-auto-discard-audio"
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
                id="settings-auto-discard-audio"
                type="checkbox"
                checked={autoDiscardAudio}
                disabled={!settings || isSaving}
                style={{ marginTop: 3, accentColor: "var(--accent)" }}
                onChange={(e) => handleAutoDiscardToggle(e.target.checked)}
              />
              <span>Auto-discard audio after transcription</span>
            </label>
            <span className="field-help">
              Default ON. Deletes raw audio once transcription and spectrogram generation complete, retaining only the transcript and spectrogram. Clicking Refresh on the main page permanently applies this to earlier recordings; deleted audio cannot be restored.
            </span>
          </div>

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
              <span>
                {isIos
                  ? "Show live captions while recording with Apple SpeechAnalyzer"
                  : "Show live captions while recording with Local Earlybird-29M"}
              </span>
            </label>
          </div>

          {!isIos && (
            <>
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
            </>
          )}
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
