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
