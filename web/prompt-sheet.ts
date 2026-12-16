import { address, type Cells } from "./formula.ts";

export type Token = { id: number; text: string; origin?: string };
export type Candidate = Token & { probability: number; logit: number };
export type PromptSheet = {
  cells: Cells;
  candidateRow: number;
  tokenStartRow: number;
  rows: number;
};

export function buildPromptSheet(
  prompt: string,
  tokens: Token[],
  candidates: Candidate[],
  embedding: string,
  hasTrace: boolean,
  stale: boolean,
  activationName = "embd",
): PromptSheet {
  const cells: Cells = new Map();
  const set = (row: number, col: number, value: string | number) =>
    cells.set(`PROMPT!${address(row, col)}`, String(value));
  set(0, 0, "PROMPT");
  set(1, 0, "Input text");
  set(1, 1, "'" + prompt);
  set(3, 0, "Next token");
  set(3, 1, "=NEXT(B2)");
  set(4, 0, "Calculation");
  set(
    4,
    1,
    stale
      ? "Prompt changed — calculate again"
      : candidates.length
        ? "Result ready"
        : "Calculate to predict the next token",
  );
  set(6, 0, "INPUT TOKENS");
  [
    "Position",
    "Token text",
    "Token ID",
    "Embedding [0]",
    "Runtime [0]",
    "Weight row",
    "Origin",
  ].forEach((v, c) => set(7, c, v));
  const tokenStartRow = 8;
  tokens.forEach((token, i) => {
    const row = tokenStartRow + i,
      ref = row + 1;
    set(row, 0, i);
    set(row, 1, "'" + token.text);
    set(row, 2, token.id);
    if (embedding)
      set(row, 3, `=WEIGHT(${JSON.stringify(embedding)},C${ref},0)`);
    if (hasTrace && !stale)
      set(row, 4, `=ACTIVATION(${JSON.stringify(activationName)},A${ref},0)`);
    else
      set(
        row,
        4,
        stale
          ? "Previous run"
          : candidates.length
            ? "Not retained"
            : "Calculate first",
      );
    set(row, 5, token.id);
    set(row, 6, token.origin ?? "Input token");
  });
  const candidateRow = tokenStartRow + Math.max(tokens.length, 1) + 3;
  set(candidateRow, 0, "NEXT-TOKEN CANDIDATES");
  ["Rank", "Token text", "Token ID", "Probability", "Logit"].forEach((v, c) =>
    set(candidateRow + 1, c, v),
  );
  if (!candidates.length)
    set(candidateRow + 2, 1, "Calculate to fill this range.");
  candidates.forEach((token, i) => {
    const row = candidateRow + 2 + i;
    set(row, 0, i + 1);
    set(row, 1, "'" + token.text);
    set(row, 2, token.id);
    set(row, 3, token.probability);
    set(row, 4, token.logit);
  });
  return {
    cells,
    candidateRow,
    tokenStartRow,
    rows: Math.max(100, candidateRow + candidates.length + 10),
  };
}
