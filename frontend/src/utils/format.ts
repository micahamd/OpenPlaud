import type { AsrEngine, RevisionProvider } from "../api/types";

export function formatDuration(ms: number): string {
  const safeMs = Number.isFinite(ms) ? Math.max(0, Math.round(ms)) : 0;
  const totalSeconds = Math.floor(safeMs / 1000);
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;

  const pad = (n: number): string => String(n).padStart(2, "0");
  if (hours > 0) {
    return `${hours}:${pad(minutes)}:${pad(seconds)}`;
  }
  return `${minutes}:${pad(seconds)}`;
}

export function formatPreciseTime(ms: number): string {
  const safeMs = Number.isFinite(ms) ? Math.max(0, Math.round(ms)) : 0;
  const tenths = Math.floor((safeMs % 1000) / 100);
  const totalSeconds = Math.floor(safeMs / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  const pad = (n: number): string => String(n).padStart(2, "0");
  return `${pad(minutes)}:${pad(seconds)}.${tenths}`;
}

export function formatRelativeDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }

  const now = new Date();
  const timeStr = date.toLocaleTimeString(undefined, {
    hour: "numeric",
    minute: "2-digit",
  });

  const startOfDay = (d: Date): number =>
    new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const diffDays = Math.round((startOfDay(now) - startOfDay(date)) / 86_400_000);

  if (diffDays === 0) {
    return `Today, ${timeStr}`;
  }
  if (diffDays === 1) {
    return `Yesterday, ${timeStr}`;
  }
  if (diffDays > 1 && diffDays < 7) {
    const weekday = date.toLocaleDateString(undefined, { weekday: "short" });
    return `${weekday}, ${timeStr}`;
  }

  const sameYear = date.getFullYear() === now.getFullYear();
  const dateStr = date.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    ...(sameYear ? {} : { year: "numeric" }),
  });
  return dateStr;
}

export function providerLabel(provider: RevisionProvider | null | undefined): string {
  switch (provider) {
    case "manual":
      return "Edited";
    case "stub":
    case "google_agy":
    case "local_llm":
    case "apple_foundation":
      return "Polished";
    default:
      return "Original";
  }
}

export function engineLabel(engine: AsrEngine): string {
  switch (engine) {
    case "earlybird":
      return "Local";
    case "google_agy":
      return "Google";
    case "apple_speech":
      return "On-Device";
    case "apple_dictation":
      return "Dictation";
  }
}
