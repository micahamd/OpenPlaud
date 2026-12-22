export interface CleanupButtonProps {
  busy: boolean;
  disabled?: boolean;
  onClick: () => void;
}

export function CleanupButton({
  busy,
  disabled = false,
  onClick,
}: CleanupButtonProps) {
  return (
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
  );
}
