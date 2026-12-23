import { useEffect, useMemo, useRef, useState } from "react";
import { api, isIosNative } from "../api/client";
import type {
  ExportVersion,
  RecordingDetail,
  SettingsData,
} from "../api/types";
import { copyTextToClipboard } from "../utils/clipboard";

const MAILTO_BODY_MAX_CHARS = 1800;
const COPIED_RESET_MS = 1800;

export interface ExportModalProps {
  open: boolean;
  recording: RecordingDetail | null;
  settings: SettingsData | null;
  onClose: () => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
  onOpenSettings?: () => void;
}

interface PreviewResult {
  key: string;
  filename: string;
  text: string;
  error: string | null;
}

function buildMailtoHref(
  toEmail: string,
  subject: string,
  fullText: string,
): string {
  const trimmedTo = toEmail.trim();
  const suffix =
    "\n\n[Transcript truncated for mailto link. Paste the copied plaintext for the full transcript.]";
  const body =
    fullText.length > MAILTO_BODY_MAX_CHARS
      ? fullText.slice(0, MAILTO_BODY_MAX_CHARS - suffix.length).trimEnd() + suffix
      : fullText;

  const params: string[] = [];
  if (subject.trim()) {
    params.push(`subject=${encodeURIComponent(subject.trim())}`);
  }
  if (body) {
    params.push(`body=${encodeURIComponent(body)}`);
  }
  const query = params.join("&");
  const target = trimmedTo ? encodeURIComponent(trimmedTo) : "";
  return query ? `mailto:${target}?${query}` : `mailto:${target}`;
}

export function ExportModal(props: ExportModalProps) {
  if (!props.open || !props.recording) {
    return null;
  }
  return (
    <ExportModalContent
      key={props.recording.id}
      recording={props.recording}
      settings={props.settings}
      onClose={props.onClose}
      onNotify={props.onNotify}
      onOpenSettings={props.onOpenSettings}
    />
  );
}

interface ExportModalContentProps {
  recording: RecordingDetail;
  settings: SettingsData | null;
  onClose: () => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
  onOpenSettings?: () => void;
}

function ExportModalContent({
  recording,
  settings,
  onClose,
  onNotify,
  onOpenSettings,
}: ExportModalContentProps) {
  const hasActiveRevision = Boolean(recording.active_revision);
  const [selectedVersion, setSelectedVersion] = useState<ExportVersion>(
    hasActiveRevision ? "active" : "raw",
  );
  const [includeTimestamps, setIncludeTimestamps] = useState(false);
  const [preview, setPreview] = useState<PreviewResult | null>(null);
  const isIos = isIosNative();
  const [copied, setCopied] = useState(false);
  const [isSharing, setIsSharing] = useState(false);

  const [toEmail, setToEmail] = useState(settings?.default_email_to ?? "");
  const [subject, setSubject] = useState(recording.title);
  const [attachTxt, setAttachTxt] = useState(false);
  const [isSending, setIsSending] = useState(false);
  const [sendError, setSendError] = useState<string | null>(null);

  const copiedTimerRef = useRef<number | null>(null);
  const isSendingRef = useRef(false);

  const effectiveVersion: ExportVersion = hasActiveRevision
    ? selectedVersion
    : "raw";

  const requestKey = `${recording.id}|${effectiveVersion}|${includeTimestamps ? "1" : "0"}`;
  const isPreviewLoading = preview === null || preview.key !== requestKey;
  const previewText =
    preview !== null && preview.key === requestKey && !preview.error
      ? preview.text
      : "";
  const previewError =
    preview !== null && preview.key === requestKey ? preview.error : null;
  const fallbackFilename = `${recording.id.replace(/[^a-zA-Z0-9_-]/g, "_") || "transcript"}.txt`;
  const previewFilename =
    preview !== null && preview.key === requestKey && preview.filename
      ? preview.filename
      : fallbackFilename;

  useEffect(() => {
    isSendingRef.current = isSending;
  }, [isSending]);

  useEffect(() => {
    return () => {
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
        copiedTimerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !isSendingRef.current) {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  useEffect(() => {
    let cancelled = false;
    void api
      .fetchExportTxt(recording.id, {
        version: effectiveVersion,
        includeTimestamps,
      })
      .then((res) => {
        if (!cancelled) {
          setPreview({
            key: requestKey,
            filename: res.filename,
            text: res.text,
            error: null,
          });
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setPreview({
            key: requestKey,
            filename: fallbackFilename,
            text: "",
            error:
              err instanceof Error
                ? err.message
                : "Failed to load export preview.",
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [recording.id, effectiveVersion, includeTimestamps, requestKey, fallbackFilename]);

  const downloadHref = useMemo(
    () =>
      api.exportTxtUrl(recording.id, {
        version: effectiveVersion,
        includeTimestamps,
      }),
    [recording.id, effectiveVersion, includeTimestamps],
  );

  const fallbackPlaintext =
    effectiveVersion === "raw"
      ? recording.raw_text
      : recording.active_text || recording.raw_text;

  const mailtoHref = useMemo(
    () =>
      buildMailtoHref(
        toEmail,
        subject || recording.title,
        previewText || fallbackPlaintext,
      ),
    [toEmail, subject, recording.title, previewText, fallbackPlaintext],
  );

  const smtpConfigured = Boolean(settings?.smtp_configured);

  const handleCopyPlaintext = async () => {
    const textToCopy = previewText;
    if (!textToCopy) return;
    const ok = await copyTextToClipboard(textToCopy);
    if (!ok) {
      onNotify("Could not copy transcript to clipboard.", "error");
      return;
    }
    setCopied(true);
    if (copiedTimerRef.current !== null) {
      window.clearTimeout(copiedTimerRef.current);
    }
    copiedTimerRef.current = window.setTimeout(() => {
      setCopied(false);
      copiedTimerRef.current = null;
    }, COPIED_RESET_MS);
    onNotify("Copied transcript to clipboard.", "success");
  };

  const handleShareTxt = async () => {
    if (isSharing) return;
    setIsSharing(true);
    try {
      const res = await api.shareExportTxt(recording.id, {
        version: effectiveVersion,
        includeTimestamps,
      });
      if (res.shared) {
        onNotify("Shared transcript file.", "success");
      }
    } catch (err) {
      onNotify(
        err instanceof Error ? err.message : "Failed to share transcript.",
        "error",
      );
    } finally {
      setIsSharing(false);
    }
  };

  const handleSendEmail = async () => {
    if (isSending || !smtpConfigured) return;
    const trimmedTo = toEmail.trim();
    if (!trimmedTo) {
      setSendError("Please enter a recipient email address.");
      return;
    }

    setIsSending(true);
    setSendError(null);
    try {
      const res = await api.sendExportEmail(recording.id, {
        to_email: trimmedTo,
        subject: subject.trim() || recording.title,
        version: effectiveVersion,
        include_timestamps: includeTimestamps,
        attach_txt: attachTxt,
      });
      onNotify(`Email sent to ${res.to_email}.`, "success");
      onClose();
    } catch (err) {
      setSendError(
        err instanceof Error ? err.message : "Failed to send email.",
      );
    } finally {
      setIsSending(false);
    }
  };

  return (
    <div
      className="modal-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget && !isSending) {
          onClose();
        }
      }}
    >
      <div
        className="modal-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="export-modal-title"
        style={{ maxWidth: 560 }}
      >
        <div className="modal-header">
          <h2 id="export-modal-title">Export Transcript</h2>
          <button
            type="button"
            className="btn btn-ghost btn-icon btn-sm"
            disabled={isSending}
            onClick={onClose}
            aria-label="Close export dialog"
          >
            &times;
          </button>
        </div>

        <div className="modal-body">
          <div className="export-options-row">
            <div className="field-row" style={{ flex: "1 1 220px", minWidth: 0 }}>
              <span className="field-label">Version</span>
              <div
                className="segmented"
                role="radiogroup"
                aria-label="Export transcript version"
                style={{
                  width: "100%",
                  display: "grid",
                  gridTemplateColumns: "1fr 1fr",
                }}
              >
                <button
                  type="button"
                  role="radio"
                  aria-checked={effectiveVersion === "active"}
                  className={effectiveVersion === "active" ? "active" : ""}
                  disabled={!hasActiveRevision || isSending}
                  onClick={() => setSelectedVersion("active")}
                  title={
                    hasActiveRevision
                      ? "Export polished or edited transcript"
                      : "No polished or edited revision yet"
                  }
                >
                  Active (Polished / Edited)
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked={effectiveVersion === "raw"}
                  className={effectiveVersion === "raw" ? "active" : ""}
                  disabled={isSending}
                  onClick={() => setSelectedVersion("raw")}
                >
                  Raw
                </button>
              </div>
              {!hasActiveRevision && (
                <span className="field-help">
                  No polished or edited revision available; locked to Raw.
                </span>
              )}
            </div>

            <label
              htmlFor="export-include-timestamps"
              className="export-checkbox-label"
            >
              <input
                id="export-include-timestamps"
                type="checkbox"
                checked={includeTimestamps}
                disabled={isSending}
                style={{ accentColor: "var(--accent)" }}
                onChange={(e) => setIncludeTimestamps(e.target.checked)}
              />
              <span>Include timestamps</span>
            </label>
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
              <span className="field-label">Plaintext Preview</span>
              <span className="field-help" style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>
                {previewFilename}
              </span>
            </div>

            {previewError ? (
              <div className="banner banner-error" role="alert" style={{ marginBottom: 0 }}>
                <span>{previewError}</span>
              </div>
            ) : (
              <pre
                className="export-preview-box"
                tabIndex={0}
                aria-label="Export plaintext preview"
              >
                {isPreviewLoading
                  ? "Loading preview..."
                  : previewText || "(Empty transcript)"}
              </pre>
            )}
          </div>

          <div className="export-quick-actions">
            <button
              type="button"
              className="btn"
              disabled={isPreviewLoading || Boolean(previewError) || !previewText}
              onClick={() => {
                void handleCopyPlaintext();
              }}
            >
              {copied ? "Copied" : "Copy Plaintext"}
            </button>
            {isIos ? (
              <button
                type="button"
                className="btn"
                disabled={isPreviewLoading || Boolean(previewError) || isSharing}
                onClick={() => {
                  void handleShareTxt();
                }}
              >
                {isSharing ? "Preparing..." : "Share / Save .txt"}
              </button>
            ) : (
              <a
                href={downloadHref}
                download={previewFilename}
                className="btn export-download-link"
              >
                Download .txt
              </a>
            )}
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
              <span className="field-label">Send via Email</span>
              <span className={smtpConfigured ? "pill pill-accent" : "pill pill-warn"}>
                {smtpConfigured ? "SMTP Ready" : "SMTP Not Configured"}
              </span>
            </div>

            {sendError && (
              <div className="banner banner-error" role="alert" style={{ marginBottom: 0 }}>
                <span>{sendError}</span>
              </div>
            )}

            <div className="export-form-grid">
              <div className="field-row">
                <label htmlFor="export-email-to" className="field-label">
                  Recipient Email
                </label>
                <input
                  id="export-email-to"
                  type="email"
                  className="text-input"
                  value={toEmail}
                  placeholder="you@example.com"
                  disabled={isSending}
                  onChange={(e) => {
                    setToEmail(e.target.value);
                    if (sendError) setSendError(null);
                  }}
                />
              </div>

              <div className="field-row">
                <label htmlFor="export-email-subject" className="field-label">
                  Subject
                </label>
                <input
                  id="export-email-subject"
                  type="text"
                  className="text-input"
                  value={subject}
                  placeholder={recording.title}
                  disabled={isSending}
                  onChange={(e) => setSubject(e.target.value)}
                />
              </div>
            </div>

            <label
              htmlFor="export-attach-txt"
              style={{
                display: "flex",
                alignItems: "center",
                gap: 8,
                cursor: isSending ? "not-allowed" : "pointer",
                fontSize: 13,
                color: "var(--ink)",
              }}
            >
              <input
                id="export-attach-txt"
                type="checkbox"
                checked={attachTxt}
                disabled={isSending}
                style={{ accentColor: "var(--accent)" }}
                onChange={(e) => setAttachTxt(e.target.checked)}
              />
              <span>Attach .txt file</span>
            </label>

            {!smtpConfigured && (
              <div className="banner banner-info" style={{ marginBottom: 0, flexWrap: "wrap" }}>
                <span>
                  {isIos
                    ? "Configure SMTP Host and Password in Settings (stored securely in Keychain) to send directly."
                    : "Configure SMTP in Settings and set SMTP_PASSWORD in .env to send directly."}
                </span>
                {onOpenSettings && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isSending}
                    onClick={onOpenSettings}
                  >
                    Open Settings
                  </button>
                )}
              </div>
            )}

            <div className="export-email-actions">
              {!smtpConfigured && (
                <a href={mailtoHref} className="btn">
                  Open in Email App
                </a>
              )}
              <button
                type="button"
                className="btn btn-primary"
                disabled={!smtpConfigured || isSending || !toEmail.trim()}
                onClick={() => {
                  void handleSendEmail();
                }}
              >
                {isSending ? "Sending..." : "Send Email"}
              </button>
            </div>
          </div>
        </div>

        <div className="modal-footer">
          <button
            type="button"
            className="btn"
            disabled={isSending}
            onClick={onClose}
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
