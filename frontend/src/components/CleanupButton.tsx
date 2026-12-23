import { useEffect, useRef, useState } from "react";

export interface CleanupButtonProps {
  busy: boolean;
  disabled?: boolean;
  onClick: () => void;
  promptSummary?: string;
  activeProviderLabel?: string;
}

export function CleanupButton({
  busy,
  disabled = false,
  onClick,
  promptSummary,
  activeProviderLabel,
}: CleanupButtonProps) {
  const [infoOpen, setInfoOpen] = useState(false);
  const groupRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!infoOpen) return;
    const handlePointerDown = (event: MouseEvent) => {
      if (
        groupRef.current &&
        !groupRef.current.contains(event.target as Node)
      ) {
        setInfoOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setInfoOpen(false);
      }
    };
    document.addEventListener("mousedown", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [infoOpen]);

  const hasInfo = Boolean(promptSummary || activeProviderLabel);

  return (
    <div ref={groupRef} className="fab-polish-group">
      {infoOpen && hasInfo && (
        <div
          className="fab-polish-popover"
          role="dialog"
          aria-label="Polish with AI prompt details"
        >
          {activeProviderLabel && (
            <div className="fab-polish-popover-header">
              <span className="fab-polish-popover-title">Polish with AI</span>
              <span className="pill pill-accent">{activeProviderLabel}</span>
            </div>
          )}
          {promptSummary && (
            <p className="fab-polish-popover-body">{promptSummary}</p>
          )}
        </div>
      )}

      {hasInfo && (
        <button
          type="button"
          className="fab-polish-info"
          aria-label="Show Polish with AI prompt"
          aria-expanded={infoOpen}
          title="View Polish with AI prompt"
          onClick={() => setInfoOpen((prev) => !prev)}
        >
          ?
        </button>
      )}

      <button
        type="button"
        className="fab-polish"
        disabled={busy || disabled}
        aria-busy={busy}
        onClick={onClick}
      >
        {busy ? (
          <>
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.4"
              strokeLinecap="round"
              aria-hidden="true"
            >
              <circle cx="12" cy="12" r="9" opacity="0.28" />
              <path d="M21 12a9 9 0 0 0-9-9">
                <animateTransform
                  attributeName="transform"
                  type="rotate"
                  from="0 12 12"
                  to="360 12 12"
                  dur="0.8s"
                  repeatCount="indefinite"
                />
              </path>
            </svg>
            Polishing...
          </>
        ) : (
          "Polish with AI"
        )}
      </button>
    </div>
  );
}
