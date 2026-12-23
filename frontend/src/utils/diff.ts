export interface DiffToken {
  type: "equal" | "add" | "remove";
  text: string;
}

const MAX_DP_CELLS = 160_000;

function tokenizeWords(input: string): string[] {
  const trimmed = input.trim();
  if (!trimmed) return [];
  return trimmed.split(/\s+/);
}

function mergeAdjacent(tokens: DiffToken[]): DiffToken[] {
  const out: DiffToken[] = [];
  for (const tok of tokens) {
    if (!tok.text) continue;
    const prev = out[out.length - 1];
    if (prev && prev.type === tok.type) {
      prev.text = `${prev.text} ${tok.text}`;
    } else {
      out.push({ type: tok.type, text: tok.text });
    }
  }
  return out;
}

export function computeWordDiff(rawText: string, editedText: string): DiffToken[] {
  const a = tokenizeWords(rawText);
  const b = tokenizeWords(editedText);

  if (a.length === 0 && b.length === 0) {
    return [];
  }
  if (a.length === 0) {
    return [{ type: "add", text: b.join(" ") }];
  }
  if (b.length === 0) {
    return [{ type: "remove", text: a.join(" ") }];
  }

  let start = 0;
  const minLen = Math.min(a.length, b.length);
  while (start < minLen && a[start] === b[start]) {
    start += 1;
  }

  let endA = a.length;
  let endB = b.length;
  while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) {
    endA -= 1;
    endB -= 1;
  }

  const prefix: DiffToken[] =
    start > 0 ? [{ type: "equal", text: a.slice(0, start).join(" ") }] : [];
  const suffix: DiffToken[] =
    endA < a.length ? [{ type: "equal", text: a.slice(endA).join(" ") }] : [];

  const midA = a.slice(start, endA);
  const midB = b.slice(start, endB);

  if (midA.length === 0 && midB.length === 0) {
    return prefix;
  }
  if (midA.length === 0) {
    return mergeAdjacent([...prefix, { type: "add", text: midB.join(" ") }, ...suffix]);
  }
  if (midB.length === 0) {
    return mergeAdjacent([...prefix, { type: "remove", text: midA.join(" ") }, ...suffix]);
  }

  const n = midA.length;
  const m = midB.length;

  // Guard against excessive DP memory on very long divergent segments.
  if (n * m > MAX_DP_CELLS) {
    return mergeAdjacent([
      ...prefix,
      { type: "remove", text: midA.join(" ") },
      { type: "add", text: midB.join(" ") },
      ...suffix,
    ]);
  }

  const cols = m + 1;
  const dp = new Int32Array((n + 1) * cols);

  for (let i = n - 1; i >= 0; i -= 1) {
    const rowOffset = i * cols;
    const nextRowOffset = (i + 1) * cols;
    for (let j = m - 1; j >= 0; j -= 1) {
      if (midA[i] === midB[j]) {
        dp[rowOffset + j] = dp[nextRowOffset + j + 1] + 1;
      } else {
        const down = dp[nextRowOffset + j];
        const right = dp[rowOffset + j + 1];
        dp[rowOffset + j] = down >= right ? down : right;
      }
    }
  }

  const middle: DiffToken[] = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (midA[i] === midB[j]) {
      middle.push({ type: "equal", text: midA[i] });
      i += 1;
      j += 1;
    } else if (dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)]) {
      middle.push({ type: "remove", text: midA[i] });
      i += 1;
    } else {
      middle.push({ type: "add", text: midB[j] });
      j += 1;
    }
  }
  while (i < n) {
    middle.push({ type: "remove", text: midA[i] });
    i += 1;
  }
  while (j < m) {
    middle.push({ type: "add", text: midB[j] });
    j += 1;
  }

  return mergeAdjacent([...prefix, ...middle, ...suffix]);
}

export interface EntityDiffWarning {
  kind: "number" | "negation" | "identifier";
  rawTokens: string[];
  polishedTokens: string[];
  summary: string;
}

const NUMBER_TOKEN_RE = /\b\d+(?:[.,:/-]\d+)*(?:%|\b)/g;
const NEGATION_WORD_SET = new Set([
  "not",
  "never",
  "no",
  "none",
  "nothing",
  "neither",
  "nor",
  "without",
  "don't",
  "doesn't",
  "didn't",
  "won't",
  "wouldn't",
  "can't",
  "cannot",
  "couldn't",
  "shouldn't",
  "isn't",
  "aren't",
  "wasn't",
  "weren't",
]);
const IDENTIFIER_TOKEN_RE =
  /\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z0-9]+_[A-Za-z0-9_]+|[A-Z]{2,})\b/g;
const IDENTIFIER_NOISE_SET = new Set([
  "ok",
  "um",
  "uh",
  "ah",
  "er",
  "oh",
  "hm",
  "mm",
  "ha",
  "ii",
]);

function normalizeApostrophes(input: string): string {
  return input.replace(/[\u2018\u2019]/g, "'");
}

function multisetEqual(a: string[], b: string[]): boolean {
  if (a.length !== b.length) return false;
  const sortedA = [...a].sort();
  const sortedB = [...b].sort();
  for (let i = 0; i < sortedA.length; i += 1) {
    if (sortedA[i] !== sortedB[i]) return false;
  }
  return true;
}

function extractNumbers(input: string): string[] {
  const matches = input.match(NUMBER_TOKEN_RE);
  return matches ? matches : [];
}

function extractNegations(input: string): string[] {
  const normalized = normalizeApostrophes(input);
  const words = normalized.match(/[A-Za-z']+/g);
  if (!words) return [];
  const out: string[] = [];
  for (const w of words) {
    const lower = w.toLowerCase();
    if (NEGATION_WORD_SET.has(lower)) {
      out.push(lower);
    }
  }
  return out;
}

function extractIdentifiers(input: string): string[] {
  const matches = input.match(IDENTIFIER_TOKEN_RE);
  if (!matches) return [];
  const out: string[] = [];
  for (const token of matches) {
    if (IDENTIFIER_NOISE_SET.has(token.toLowerCase())) continue;
    out.push(token);
  }
  return out;
}

export function analyzeSemanticEntityChanges(
  rawText: string,
  refinedText: string,
): EntityDiffWarning[] {
  const warnings: EntityDiffWarning[] = [];

  const rawNumbers = extractNumbers(rawText);
  const polishedNumbers = extractNumbers(refinedText);
  if (!multisetEqual(rawNumbers, polishedNumbers)) {
    warnings.push({
      kind: "number",
      rawTokens: rawNumbers,
      polishedTokens: polishedNumbers,
      summary: "Verify number",
    });
  }

  const rawNegations = extractNegations(rawText);
  const polishedNegations = extractNegations(refinedText);
  if (!multisetEqual(rawNegations, polishedNegations)) {
    warnings.push({
      kind: "negation",
      rawTokens: rawNegations,
      polishedTokens: polishedNegations,
      summary: "Verify negation",
    });
  }

  const rawIdentifiers = extractIdentifiers(rawText);
  if (rawIdentifiers.length > 0) {
    const polishedIdentifiers = extractIdentifiers(refinedText);
    const polishedWordCounts = new Map<string, number>();
    const polishedWordMatches = normalizeApostrophes(refinedText).match(
      /[A-Za-z0-9_]+/g,
    );
    if (polishedWordMatches) {
      for (const token of polishedWordMatches) {
        const lower = token.toLowerCase();
        polishedWordCounts.set(lower, (polishedWordCounts.get(lower) ?? 0) + 1);
      }
    }

    const rawCounts = new Map<string, number>();
    const missingRaw: string[] = [];
    for (const token of rawIdentifiers) {
      const lower = token.toLowerCase();
      const seen = (rawCounts.get(lower) ?? 0) + 1;
      rawCounts.set(lower, seen);
      if (seen > (polishedWordCounts.get(lower) ?? 0)) {
        missingRaw.push(token);
      }
    }

    if (missingRaw.length > 0) {
      warnings.push({
        kind: "identifier",
        rawTokens: missingRaw,
        polishedTokens: polishedIdentifiers,
        summary: "Verify term",
      });
    }
  }

  return warnings;
}
