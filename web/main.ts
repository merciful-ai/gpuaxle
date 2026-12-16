import "./style.css";
import { Grid } from "./grid.ts";
import {
  address,
  coordinates,
  evaluate,
  parseCSV,
  stringifyCSV,
  type Cells,
  type Value,
} from "./formula.ts";
import {
  buildPromptSheet,
  type Token,
  type Candidate,
} from "./prompt-sheet.ts";

type Tensor = {
  name: string;
  shape: number[];
  rows: number;
  cols: number;
  type: string;
  bytes: number;
  offset?: number;
  label?: string;
};
type Model = {
  name: string;
  path: string;
  bytes: number;
  architecture: string;
  parameters: number;
  tensors: Tensor[];
  fields: Record<string, unknown>;
  sheet_support?: {
    supported: boolean;
    reason: string | null;
    weight_bytes: number;
    precision?: string;
    executor?: string;
  };
};
type Tile = {
  row: number;
  col: number;
  rows: number;
  cols: number;
  values: (number | string)[][];
  source_bytes: number;
};
type Prediction = {
  tokens: Token[];
  candidates: Candidate[];
  activations: Tensor[];
  elapsed_ms: number;
  vocabulary: number;
  trace_bytes: number;
  trace_errors: string[];
  backend: string;
  precision?: string;
  source?: string;
  graph?: ComputeNode[];
  outputs?: {
    embedding_ref: string;
    norm_ref: string;
    logits_ref: string;
    probabilities_ref: string;
  };
  eog?: boolean;
};
type ComputeNode = {
  ref: string;
  name: string;
  formula: string;
  default_formula?: string;
  layer: number | null;
  shape?: number[];
  sample?: number | null;
  elapsed_ms?: number;
  captured?: boolean;
  status?: string;
};
type LibraryModel = { label: string; path: string; bytes: number };
type View = "worksheet" | "prompt" | "weights" | "compute" | "trace";
type Bridge = { postMessage: (message: unknown) => void };
declare global {
  interface Window {
    webkit?: { messageHandlers?: { gpuaxle?: Bridge } };
    pywebview?: { api: { post_message: (message: unknown) => Promise<void> } };
    gpuaxle?: {
      command: (action: string, path?: string) => void;
      ready: boolean;
      flush: () => Promise<void>;
    };
  }
}
const $ = <T extends HTMLElement = HTMLElement>(selector: string) =>
  document.querySelector<T>(selector)!;
const escape = (s: unknown) =>
  String(s).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ]!,
  );
const bytes = (n: number) =>
  n >= 1e9
    ? `${(n / 1e9).toFixed(2)} GB`
    : n >= 1e6
      ? `${(n / 1e6).toFixed(1)} MB`
      : `${(n / 1024).toFixed(1)} KB`;
const desktop = new URLSearchParams(location.search).get("desktop") === "1";
const desktopReady = desktop
  ? new Promise<void>((resolve) => {
      if (window.pywebview?.api) resolve();
      else
        window.addEventListener("pywebviewready", () => resolve(), {
          once: true,
        });
    })
  : Promise.resolve();
const native: Bridge | undefined =
  window.webkit?.messageHandlers?.gpuaxle ??
  (desktop
    ? {
        postMessage(message) {
          void desktopReady
            .then(() =>
              window.pywebview!.api.post_message({
                ...(message as object),
                token: session,
              }),
            )
            .catch((error: Error) => toast(error.message));
        },
      }
    : undefined);
if (native) document.documentElement.classList.add("native");
let model: Model | null = null,
  prediction: Prediction | null = null,
  active: Tensor | null = null;
let view: View = "prompt",
  session = "",
  busy = false,
  library: LibraryModel[] = [];
let lastPrompt = "",
  previewPrompt = "",
  tokens: Token[] = [],
  tokenRequest = 0;
let graphTemplate: ComputeNode[] = [],
  graphOutputs: Prediction["outputs"],
  graphResult: ComputeNode[] | null = null;
let mode: "spreadsheet" | "reference" = "spreadsheet",
  snapshotVersion = 0,
  generationRunning = false;
let loaderPoll: ReturnType<typeof setInterval> | undefined;
let promptTimer: ReturnType<typeof setTimeout>,
  persistTimer: ReturnType<typeof setTimeout>,
  tileTimer: ReturnType<typeof setTimeout>;
let tiles: Tile[] = [],
  tileController: AbortController | null = null,
  viewVersion = 0;
const nextValues = new Map<string, string>(),
  scalarValues = new Map<string, number>(),
  scalarErrors = new Set<string>(),
  pendingScalars = new Set<string>();
const undo: [string, string][][] = [],
  redo: [string, string][][] = [];
const initial: [string, string][] = [
  ["A1", "Experiment"],
  ["A2", "Prompt"],
  ["B2", "=Prompt!B2"],
  ["A4", "Next token"],
  ["B4", "=NEXT(B2)"],
  ["A6", "Calculation"],
  ["A7", "12"],
  ["B7", "8"],
  ["C7", "=SUM(A7:B7)"],
  ["A9", "Referenced weight"],
  ["PROMPT!B2", "The capital of France is"],
];
let cells: Cells;
try {
  cells = new Map(
    JSON.parse(
      localStorage.getItem("gpuaxle.cells") ??
        localStorage.getItem("gpucel.cells") ??
        "null",
    ) ?? initial,
  );
} catch {
  cells = new Map(initial);
}
function migrateCells() {
  if (!cells.has("PROMPT!B2"))
    cells.set(
      "PROMPT!B2",
      cells.get("B2") && !cells.get("B2")!.startsWith("=")
        ? cells.get("B2")!
        : "The capital of France is",
    );
}
migrateCells();
let promptSheet = buildPromptSheet(promptText(), [], [], "", false, false);
let calculationCells: Cells = new Map([...cells, ...promptSheet.cells]);

$("#app").innerHTML = `
<header class="app-header"><span class="app-symbol">▦</span><strong>gpuaxle</strong><span class="header-separator"></span><span id="document-title">Model workbook</span><span class="header-state" id="document-state">Local document</span><button id="about" title="About this workbook">ⓘ</button></header>
<div class="toolbar"><button id="open-model" title="Open model">▱ <span>Open Model…</span></button><select id="model-library" aria-label="Available local models"><option value="">Local models…</option></select><span class="toolbar-separator"></span><button id="undo" title="Undo">↶</button><button id="redo" title="Redo">↷</button><span class="toolbar-separator"></span><button id="import-csv">Import CSV…</button><button id="export-csv">Export CSV…</button><div class="toolbar-spacer"></div><select id="engine-mode" aria-label="Calculation engine"><option value="spreadsheet">Spreadsheet</option><option value="reference">llama.cpp reference</option></select><label class="layer-control">Layer <input id="trace-layer" aria-label="Trace layer" type="number" min="0" value="0"></label><button id="run" class="calculate" title="Calculate next token">▶ Calculate</button></div>
<div class="app-body"><aside class="sidebar"><div class="sidebar-heading"><span id="tensor-count">—</span></div><div id="model-summary" class="model-summary"><strong>No model open</strong><p>Open a GGUF to begin.</p></div><nav class="sheet-nav" aria-label="Workbook sheets"><button data-view="worksheet">▦ <span>Worksheet</span></button><button data-view="prompt" class="active">▤ <span>Prompt</span><small id="token-count"></small></button><button data-view="weights">▦ <span>Weights</span></button><button data-view="compute">ƒ <span>Compute</span></button><button data-view="trace">⌁ <span>Trace</span><small id="trace-count"></small></button></nav><div class="sidebar-section" id="list-label">WEIGHT TENSORS</div><input id="tensor-search" class="tensor-search" aria-label="Search tensors" placeholder="Filter tensors"><div id="tensor-list" class="tensor-list"></div></aside>
<main class="workspace"><div class="sheet-heading"><strong id="view-title">Prompt</strong><span id="view-detail">Token worksheet</span><span class="sheet-badge" id="view-badge"></span></div><div class="formula-bar"><input id="cell-address" aria-label="Cell address" value="B2" title="Jump to a cell"><span class="fx">ƒx</span><input id="formula" aria-label="Formula bar" placeholder="Value or formula"><button id="pin-weight" hidden>Use in Worksheet</button></div>
<section class="prompt-editor" id="prompt-editor"><label for="prompt"><span class="cell-label">Prompt!B2</span> Input text</label><textarea id="prompt" rows="2" aria-label="Prediction prompt" spellcheck="false"></textarea><div class="prompt-actions"><span id="run-meta"></span><button id="append-token" disabled>Append token</button><label class="generation-control">Generate <input id="generate-count" aria-label="Tokens to generate" type="number" min="1" max="32" value="8"></label><button id="generate" disabled>Generate</button></div></section>
<div class="sheet-note"><span id="sheet-description">Token IDs select rows of the embedding matrix.</span><label class="heatmap-toggle" hidden><input id="heatmap" type="checkbox" checked> Heatmap</label></div>
<div id="prompt-pipeline" class="prompt-pipeline"><button id="show-tokens">Tokens</button><button id="show-embedding">Embedding</button><button id="show-activation">Compute</button><button id="show-candidates">Probabilities</button></div>
<div id="compute-columns" class="compute-columns" hidden><span></span><span>Operation</span><span>Executable formula</span><span>Output shape</span><span>First value</span><span>Time (ms)</span><span>Status</span></div>
<div id="grid-host" class="grid-host"></div><div class="selection-bar"><span id="selection-detail"></span><button id="reveal-token" hidden>Reveal embedding row ↗</button><button id="reveal-hidden" hidden>Input tensor ↗</button><button id="inspect-compute" hidden>Inspect result ↗</button><button id="reset-compute" hidden>Reset formulas</button></div>
<div class="sheet-tabs" role="tablist" aria-label="Workbook sheets"><button role="tab" data-view="worksheet">Worksheet</button><button role="tab" data-view="prompt" class="active">Prompt</button><button role="tab" data-view="weights">Weights</button><button role="tab" data-view="compute">Compute</button><button role="tab" data-view="trace">Trace</button><span id="sheet-dimensions"></span></div><footer class="statusbar"><span id="status">Ready</span><span id="tile-status"></span></footer></main></div>
<dialog id="open-dialog"><form id="model-form"><div class="dialog-title"><h2>Open Model</h2><button type="button" class="close-dialog" aria-label="Close">×</button></div><p>Enter a GGUF path, including an extensionless Ollama model blob. The original file stays read-only.</p><label for="model-path">File path</label><input id="model-path" placeholder="/path/to/model.gguf" required><div id="open-error" role="alert"></div><div class="dialog-buttons"><button type="button" class="close-dialog">Cancel</button><button class="calculate" type="submit">Open</button></div></form></dialog>
<dialog id="about-dialog"><div class="dialog-title"><h2>gpuaxle</h2><button class="close-dialog" aria-label="Close">×</button></div><p>A local model workbook. The Prompt sheet connects token IDs to GGUF embedding rows, then to actual activations and next-token probabilities.</p><p>Weights decode only the visible quantization blocks. Spreadsheet mode executes the formulas in Compute using Metal tensor primitives on Apple silicon or NumPy CPU primitives on Windows and Linux. llama.cpp supplies tokenization and a separately selectable native reference. Trace shows values from the selected executor.</p><p>Prompt!B2 and the token-ID cells are editable. Compute formulas are executable; edited formulas change the forward pass. In the Worksheet, use <code>=Prompt!B2</code>, <code>=NEXT(B2)</code>, <code>=WEIGHT("name",row,col)</code>, and <code>=ACTIVATION("name",row,col)</code>. Tensor coordinates are zero-based. Calculate explicitly to update model outputs.</p><p>Raw text continuation · 512-token context · MIT application license. Model licenses remain separate.</p></dialog><input id="csv-file" type="file" accept=".csv,text/csv" hidden><div id="toast" role="status"></div><div id="loader" class="loader" role="status" aria-live="polite" hidden><div class="loader-panel"><div class="loader-spinner"></div><strong id="loader-title">Loading…</strong><progress id="loader-progress" aria-label="Calculation progress"></progress><span id="loader-detail"></span></div></div>`;

async function api<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json", "X-Gpuaxle-Token": session },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  });
  const result = await response.json();
  if (!response.ok) throw Error(result.error ?? "Request failed.");
  return result;
}
function promptText() {
  return cells.get("PROMPT!B2") ?? "";
}
function toast(message: string) {
  $("#toast").textContent = message;
  $("#toast").classList.add("visible");
  setTimeout(() => $("#toast").classList.remove("visible"), 4500);
}
function status(message: string) {
  $("#status").textContent = message;
}
function beginLoading(title: string) {
  $("#loader").hidden = false;
  $("#loader-title").textContent = title;
  $("#loader-detail").textContent = "";
  $<HTMLProgressElement>("#loader-progress").removeAttribute("value");
  if (loaderPoll) clearInterval(loaderPoll);
  loaderPoll = setInterval(() => {
    if (!session) return;
    void api<{
      busy: boolean;
      stage: string;
      completed: number;
      total: number;
      detail: string;
    }>("/api/progress")
      .then((p) => {
        if (!p.busy) return;
        $("#loader-title").textContent = p.stage;
        $("#loader-detail").textContent = p.detail;
        const progress = $<HTMLProgressElement>("#loader-progress");
        if (p.total > 0) {
          progress.max = p.total;
          progress.value = p.completed;
        } else progress.removeAttribute("value");
      })
      .catch(() => {});
  }, 150);
}
function endLoading() {
  if (loaderPoll) clearInterval(loaderPoll);
  loaderPoll = undefined;
  $("#loader").hidden = true;
}
function invalidateCalculation() {
  prediction = null;
  graphResult = null;
  nextValues.clear();
  snapshotVersion++;
  scalarErrors.clear();
  for (const key of scalarValues.keys())
    if (key.includes("activation")) scalarValues.delete(key);
  $("#trace-count").textContent = "";
}
function persistTokenCells() {
  for (const key of [...cells.keys()])
    if (/^PROMPT!C\d+$/.test(key)) cells.delete(key);
  tokens
    .slice(0, 512)
    .forEach((token, i) => cells.set(`PROMPT!C${i + 9}`, String(token.id)));
  save();
}
function graphEdits() {
  return Object.fromEntries(
    [...cells]
      .filter(([key]) => key.startsWith("COMPUTE!"))
      .map(([key, value]) => [key.slice(8), value]),
  );
}
async function loadPlan() {
  if (
    !model?.sheet_support?.supported ||
    !tokens.length ||
    tokens.length > 512
  ) {
    graphTemplate = [];
    return;
  }
  const path = model.path,
    count = tokens.length;
  const result = await api<{
    cells: ComputeNode[];
    outputs: Prediction["outputs"];
  }>(`/api/plan?tokens=${count}`);
  if (model?.path !== path || tokens.length !== count) return;
  graphTemplate = result.cells;
  graphOutputs = result.outputs;
  if (view === "compute") {
    grid.configure({ rows: Math.max(1, graphTemplate.length) }, false);
    $("#view-detail").textContent =
      `${graphTemplate.length} executable tensor cells`;
    $("#sheet-dimensions").textContent = `${graphTemplate.length} formulas`;
    updateSelection();
  }
}
async function acceptTokenChain(ids: number[]) {
  tokenRequest++;
  invalidateCalculation();
  const result = await api<{ tokens: Token[]; text: string }>("/api/decode", {
    token_ids: ids,
  });
  const previous = tokens;
  tokens = result.tokens.map((token, i) =>
    previous[i]?.id === token.id ? { ...previous[i], ...token } : token,
  );
  cells.set("PROMPT!B2", result.text);
  previewPrompt = result.text;
  persistTokenCells();
  rebuildPrompt();
  await loadPlan();
}
function checkpoint() {
  undo.push([...cells]);
  if (undo.length > 40) undo.shift();
  redo.length = 0;
}
function save() {
  clearTimeout(persistTimer);
  persistTimer = setTimeout(() => {
    try {
      localStorage.setItem("gpuaxle.cells", JSON.stringify([...cells]));
      if (native && session)
        void api("/api/workbook", [...cells]).catch((error) =>
          toast(`Could not save workbook: ${error.message}`),
        );
    } catch {
      toast("Storage is full. Export your worksheet to save it.");
    }
  }, 200);
}
async function flushWorkbook() {
  clearTimeout(persistTimer);
  if (native && session) await api("/api/workbook", [...cells]);
  try {
    localStorage.setItem("gpuaxle.cells", JSON.stringify([...cells]));
  } catch {
    if (!native) throw Error("Local storage is full.");
  }
}
function rebuildPrompt() {
  const valid = previewPrompt === promptText();
  const matching = prediction !== null && lastPrompt === promptText();
  promptSheet = buildPromptSheet(
    promptText(),
    valid ? tokens : [],
    matching ? prediction!.candidates : [],
    model?.tensors.find((t) => t.name === "token_embd.weight")?.name ?? "",
    matching &&
      prediction!.activations.some(
        (t) =>
          t.name ===
          (prediction!.source === "spreadsheet"
            ? prediction!.outputs!.embedding_ref
            : "embd"),
      ),
    !!prediction && !matching,
    prediction?.source === "spreadsheet"
      ? prediction.outputs!.embedding_ref
      : "embd",
  );
  calculationCells = new Map([...cells, ...promptSheet.cells]);
  $("#token-count").textContent = valid ? String(tokens.length) : "";
  if (document.activeElement !== $("#prompt"))
    $<HTMLTextAreaElement>("#prompt").value = promptText();
  $<HTMLButtonElement>("#append-token").disabled = busy || !matching;
  $("#run-meta").textContent = matching
    ? `${prediction!.backend} · ${prediction!.elapsed_ms} ms · ${prediction!.tokens.length} tokens${prediction!.graph ? ` · ${prediction!.graph.length} computation cells` : ""}`
    : prediction
      ? "Prompt changed · Calculate to update results"
      : valid
        ? `${tokens.length} token cells · ${mode === "spreadsheet" ? "Spreadsheet" : "llama.cpp reference"}`
        : "";
  $<HTMLButtonElement>("#generate").disabled =
    busy || generationRunning || !tokens.length;
  if (view === "prompt") {
    $("#sheet-dimensions").textContent =
      `${valid ? tokens.length : 0} token cells`;
    grid.options.rows = promptSheet.rows;
    grid.draw();
    updateSelection();
  }
}
function scalar(
  source: "weight" | "activation",
  name: string,
  row: number,
  col: number,
): number {
  if (
    !Number.isSafeInteger(row) ||
    !Number.isSafeInteger(col) ||
    row < 0 ||
    col < 0
  )
    throw Error("#REF!");
  if (!model) throw Error("#MODEL!");
  if (source === "activation" && (!prediction || lastPrompt !== promptText()))
    throw Error("#RUN!");
  const key = JSON.stringify([source, name, row, col]);
  if (scalarValues.has(key)) return scalarValues.get(key)!;
  if (scalarErrors.has(key))
    throw Error(source === "weight" ? "#WEIGHT!" : "#TRACE!");
  if (!pendingScalars.has(key)) {
    pendingScalars.add(key);
    const version = snapshotVersion,
      modelPath = model.path;
    void api<Tile>(
      `/api/tile?source=${source}&name=${encodeURIComponent(name)}&row=${row}&col=${col}&rows=1&cols=1`,
    )
      .then((tile) => {
        if (
          model?.path === modelPath &&
          (source === "weight" || version === snapshotVersion)
        ) {
          const value = tile.values[0][0];
          if (typeof value !== "number") throw Error(String(value));
          scalarValues.set(key, value);
          grid.draw();
          updateSelection();
        }
      })
      .catch((error: Error) => {
        if (model?.path === modelPath) {
          scalarErrors.add(key);
          status(error.message);
          grid.draw();
        }
      })
      .finally(() => pendingScalars.delete(key));
  }
  throw Error("#LOADING");
}
function cellValue(ref: string): Value {
  try {
    return evaluate(
      ref,
      calculationCells,
      (name, r, c) => scalar("weight", name, r, c),
      new Set(),
      (prompt) => {
        if (!nextValues.has(prompt)) throw Error("#RUN!");
        return nextValues.get(prompt)!;
      },
      (name, args) => {
        if (name !== "ACTIVATION" || args.length !== 3) throw Error("#NAME?");
        return scalar(
          "activation",
          String(args[0]),
          Number(args[1]),
          Number(args[2]),
        );
      },
    );
  } catch (error) {
    return (error as Error).message;
  }
}
function refFor(row: number, col: number) {
  return `${view === "prompt" ? "PROMPT!" : view === "compute" ? "COMPUTE!" : ""}${address(row, col)}`;
}
function currentValue(row: number, col: number): Value {
  if (view === "compute") {
    const node = (graphResult ?? graphTemplate)[row];
    if (!node) return "";
    return (
      [
        node.name,
        cells.get(`COMPUTE!${node.ref}`) ?? node.formula,
        node.shape?.join(" × ") ?? "",
        node.sample ?? "",
        node.elapsed_ms ?? "",
        node.status ?? "Not calculated",
      ][col] ?? ""
    );
  }
  if (view === "worksheet" || view === "prompt")
    return cellValue(refFor(row, col));
  for (const tile of tiles)
    if (
      row >= tile.row &&
      row < tile.row + tile.rows &&
      col >= tile.col &&
      col < tile.col + tile.cols
    )
      return tile.values[row - tile.row][col - tile.col];
  return "·";
}
function canEdit(row: number, col: number) {
  if (busy || generationRunning) return false;
  if (view === "compute")
    return col === 1 && row > 0 && row < graphTemplate.length - 1;
  if (
    view === "prompt" &&
    col === 2 &&
    row >= promptSheet.tokenStartRow &&
    row < promptSheet.tokenStartRow + tokens.length
  )
    return true;
  return view === "worksheet" || (view === "prompt" && row === 1 && col === 1);
}
function setCell(ref: string, value: string, history = true) {
  if (ref.startsWith("COMPUTE!")) {
    if (!value.startsWith("=")) {
      toast("Computation cells require a tensor formula beginning with =.");
      return;
    }
    if (history) checkpoint();
    cells.set(ref, value);
    invalidateCalculation();
    save();
    rebuildPrompt();
    grid.draw();
    updateSelection();
    return;
  }
  if (/^PROMPT!C\d+$/.test(ref)) {
    const index = Number(ref.slice(8)) - 9,
      id = Number(value);
    if (!Number.isSafeInteger(id) || id < 0) {
      toast("Token IDs must be nonnegative integers.");
      return;
    }
    if (history) checkpoint();
    const ids = tokens.map((t) => t.id);
    if (value.trim() === "") ids.splice(index, 1);
    else ids[index] = id;
    void acceptTokenChain(ids)
      .then(() => {
        if (tokens[index]) tokens[index].origin = "Edited token ID";
        rebuildPrompt();
      })
      .catch((error) => toast(error.message));
    return;
  }
  if (value.length > 50000) {
    toast("Cell contents are limited to 50,000 characters.");
    return;
  }
  if (ref === "PROMPT!B2") invalidateCalculation();
  if (history) checkpoint();
  if (value) cells.set(ref, value);
  else cells.delete(ref);
  save();
  rebuildPrompt();
  grid.draw();
  updateSelection();
  if (ref === "PROMPT!B2") {
    invalidateCalculation();
    for (const key of [...cells.keys()])
      if (/^PROMPT!C\d+$/.test(key)) cells.delete(key);
    clearTimeout(promptTimer);
    tokenRequest++;
    previewPrompt = "";
    promptTimer = setTimeout(() => void previewTokens(), 300);
  }
}
function tokenAtSelection() {
  if (view !== "prompt" || previewPrompt !== promptText()) return null;
  return tokens[grid.selectedRow - promptSheet.tokenStartRow] ?? null;
}
function updateSelection() {
  const row = grid.selectedRow,
    col = grid.selectedCol,
    ref = address(row, col),
    value = currentValue(row, col);
  $<HTMLInputElement>("#cell-address").value = ref;
  const input = $<HTMLInputElement>("#formula");
  input.readOnly = !canEdit(row, col);
  if (view === "compute" && document.activeElement !== input) {
    const node = (graphResult ?? graphTemplate)[row];
    input.value = node
      ? (cells.get(`COMPUTE!${node.ref}`) ?? node.formula)
      : "";
  } else if (document.activeElement !== input)
    input.value =
      view === "worksheet" || view === "prompt"
        ? view === "prompt" && row === 1 && col === 1
          ? promptText()
          : (calculationCells.get(refFor(row, col)) ?? "")
        : active
          ? `=${view === "weights" ? "WEIGHT" : "ACTIVATION"}(${JSON.stringify(active.name)},${row},${col})`
          : "";
  const token = tokenAtSelection();
  $("#reveal-token").hidden = !token;
  $("#reveal-hidden").hidden =
    !token || !prediction || lastPrompt !== promptText();
  const node = view === "compute" ? (graphResult ?? graphTemplate)[row] : null;
  $("#inspect-compute").hidden = !node?.captured || !prediction;
  $("#reset-compute").hidden =
    view !== "compute" || !Object.keys(graphEdits()).length;
  $("#selection-detail").textContent = token
    ? `Token ${row - promptSheet.tokenStartRow}: ${JSON.stringify(token.text)} → ID ${token.id} → embedding row ${token.id}`
    : `${view === "prompt" ? "Prompt!" : view === "worksheet" ? "Worksheet!" : ""}${ref}${String(value) !== "" ? `  =  ${String(value)}` : ""}`;
}
async function requestTile(
  row: number,
  col: number,
  rows: number,
  cols: number,
) {
  if ((view !== "weights" && view !== "trace") || !active) return;
  const version = viewVersion;
  if (
    tiles.some(
      (t) =>
        t.row === row &&
        t.col === col &&
        t.rows === Math.min(rows, active!.rows - row) &&
        t.cols === Math.min(cols, active!.cols - col),
    )
  )
    return;
  tileController?.abort();
  tileController = new AbortController();
  try {
    const tile = await api<Tile>(
      `/api/tile?source=${view === "trace" ? "activation" : "weight"}&name=${encodeURIComponent(active.name)}&row=${row}&col=${col}&rows=${rows}&cols=${cols}`,
      undefined,
      tileController.signal,
    );
    if (version !== viewVersion) return;
    tiles.unshift(tile);
    tiles = tiles.slice(0, 8);
    grid.draw();
    updateSelection();
    $("#tile-status").textContent =
      `${tile.rows} × ${tile.cols} cells · ${bytes(tile.source_bytes)} decoded`;
  } catch (error) {
    if ((error as Error).name !== "AbortError")
      status((error as Error).message);
  }
}
const grid = new Grid($("#grid-host"), {
  rows: 100,
  cols: 8,
  readonly: false,
  heatmap: false,
  value: currentValue,
  canEdit,
  raw: (r, c) =>
    view === "compute"
      ? (cells.get(`COMPUTE!B${r + 1}`) ?? graphTemplate[r]?.formula ?? "")
      : view === "prompt" && r === 1 && c === 1
        ? promptText()
        : (calculationCells.get(refFor(r, c)) ?? ""),
  select: () => updateSelection(),
  edit: (r, c, value) => {
    if (canEdit(r, c)) setCell(refFor(r, c), value);
  },
  paste: (r, c, values) => {
    if (view === "prompt") {
      if (r === 1 && c === 1)
        setCell("PROMPT!B2", values.map((row) => row.join("\t")).join("\n"));
      return;
    }
    if (view !== "worksheet") return;
    checkpoint();
    values.forEach((row, rr) =>
      row.forEach((value, cc) => {
        if (r + rr >= 1000 || c + cc >= 26) return;
        const ref = address(r + rr, c + cc);
        if (value) cells.set(ref, value);
        else cells.delete(ref);
      }),
    );
    save();
    rebuildPrompt();
    grid.draw();
    updateSelection();
  },
  viewport: (r, c, rs, cs) => {
    clearTimeout(tileTimer);
    tileTimer = setTimeout(() => void requestTile(r, c, rs, cs), 25);
  },
});
function renderList() {
  const query = $<HTMLInputElement>("#tensor-search").value.toLowerCase(),
    list = (view === "trace" ? prediction?.activations : model?.tensors) ?? [];
  $("#tensor-count").textContent = String(model?.tensors.length ?? "—");
  $("#list-label").textContent = view === "trace" ? "Tensors" : "Parameters";
  $("#tensor-list").innerHTML =
    list
      .filter((t) => t.name.toLowerCase().includes(query))
      .map(
        (t) =>
          `<button class="tensor-item ${active?.name === t.name ? "selected" : ""}" data-name="${escape(t.name)}"><span>▦</span><span><strong>${escape(t.label ? `${t.name} · ${t.label}` : t.name)}</strong><small>${t.shape.join(" × ")} · ${escape(t.type)}</small></span></button>`,
      )
      .join("") ||
    `<div class="empty-list">${view === "trace" ? "Calculate to capture activations." : "Open a model to browse its tensors."}</div>`;
  $("#tensor-list")
    .querySelectorAll<HTMLButtonElement>("[data-name]")
    .forEach(
      (button) =>
        (button.onclick = () =>
          switchView(
            view === "trace" ? "trace" : "weights",
            list.find((t) => t.name === button.dataset.name),
          )),
    );
}
const descriptions: Record<string, string> = {
  embd: "Token embeddings entering the transformer. Rows follow prompt-token positions.",
  attn_norm: "Residual stream normalized before attention.",
  Qcur: "Query vectors: what each token looks for.",
  Kcur: "Key vectors: what each token offers to attention.",
  Vcur: "Value vectors: information combined by attention.",
  attn_out: "Attention output projected into the residual stream.",
  ffn_inp: "Residual stream after attention.",
  ffn_norm: "Normalization before the feed-forward network.",
  ffn_gate: "Feed-forward gate projection.",
  ffn_up: "Feed-forward expansion.",
  ffn_swiglu: "SiLU(gate) × up: the feed-forward activation.",
  ffn_out: "Feed-forward output projected down to model width.",
  l_out: "Residual stream leaving the layer.",
  result_norm:
    "Final normalized hidden state before the vocabulary projection.",
};
function switchView(next: View, tensor?: Tensor) {
  grid.finishEditing();
  view = next;
  viewVersion++;
  tileController?.abort();
  tiles = [];
  active =
    view === "weights"
      ? (tensor ?? model?.tensors[0] ?? null)
      : view === "trace"
        ? (tensor ?? prediction?.activations[0] ?? null)
        : null;
  document
    .querySelectorAll<HTMLButtonElement>("[data-view]")
    .forEach((button) => {
      const selected = button.dataset.view === view;
      button.classList.toggle("active", selected);
      button.setAttribute("aria-selected", String(selected));
    });
  $("#view-title").textContent = {
    worksheet: "Worksheet",
    prompt: "Prompt",
    weights: "Weights",
    compute: "Compute",
    trace: "Trace",
  }[view];
  $("#view-detail").textContent =
    active?.label ??
    active?.name ??
    (view === "compute"
      ? `${graphTemplate.length} executable tensor cells`
      : "");
  $("#view-badge").textContent =
    view === "trace"
      ? prediction?.source === "spreadsheet"
        ? "Spreadsheet values"
        : "llama.cpp capture"
      : (active?.type ?? "");
  $("#sheet-description").textContent =
    view === "compute"
      ? "B cells are executable formulas. C–F show their calculated outputs."
      : view === "trace" && active
        ? prediction?.source === "spreadsheet"
          ? `Compute!${active.name} · ${active.label ?? ""}`
          : (descriptions[active.name.replace(/-\d+$/, "")] ?? "")
        : "";
  $("#pin-weight").hidden = view !== "weights" || !active;
  $(".heatmap-toggle").hidden = view !== "weights" && view !== "trace";
  $("#prompt-editor").hidden = $("#prompt-pipeline").hidden = view !== "prompt";
  $("#compute-columns").hidden = view !== "compute";
  $("#sheet-dimensions").textContent = active
    ? `${active.rows.toLocaleString()} × ${active.cols.toLocaleString()}`
    : view === "prompt"
      ? `${tokens.length} token cells`
      : view === "compute"
        ? `${graphTemplate.length} formulas`
        : "1,000 × 26";
  $("#tile-status").textContent =
    view === "compute"
      ? prediction?.source === "spreadsheet"
        ? "Spreadsheet evaluated"
        : "Not calculated"
      : "";
  grid.configure({
    rows:
      active?.rows ??
      (view === "prompt"
        ? promptSheet.rows
        : view === "compute"
          ? Math.max(1, graphTemplate.length)
          : 1000),
    cols: active?.cols ?? (view === "prompt" ? 8 : view === "compute" ? 6 : 26),
    readonly: view === "weights" || view === "trace",
    heatmap:
      (view === "weights" || view === "trace") &&
      $<HTMLInputElement>("#heatmap").checked,
  });
  if (view === "prompt") grid.select(1, 1);
  if (view === "compute") grid.select(1, 1);
  renderList();
}
async function previewTokens() {
  if (!model || busy) return;
  const request = ++tokenRequest,
    prompt = promptText(),
    path = model.path,
    showLoader = !tokens.length;
  if (showLoader) beginLoading("Loading tokenizer");
  try {
    const result = await api<{ tokens: Token[] }>("/api/tokenize", { prompt });
    if (
      request !== tokenRequest ||
      path !== model?.path ||
      prompt !== promptText()
    )
      return;
    tokens = result.tokens;
    previewPrompt = prompt;
    persistTokenCells();
    rebuildPrompt();
    await loadPlan();
    if (tokens.length > 512)
      status(`${tokens.length} tokens exceed the 512-token context.`);
  } catch (error) {
    if (request === tokenRequest) status((error as Error).message);
  } finally {
    if (showLoader) endLoading();
  }
}
async function prepareTokenCells() {
  const ids: number[] = [];
  for (let i = 9; i <= 520; i++) {
    const value = cells.get(`PROMPT!C${i}`);
    if (value === undefined) break;
    ids.push(Number(value));
  }
  if (ids.length) {
    beginLoading("Loading token cells");
    try {
      await acceptTokenChain(ids);
    } catch {
      await previewTokens();
    } finally {
      endLoading();
    }
  } else await previewTokens();
}
function setModel(next: Model) {
  const sameModel = cells.get("MODEL!A1") === next.path;
  if (!sameModel)
    for (const key of [...cells.keys()])
      if (key.startsWith("COMPUTE!") || /^PROMPT!C\d+$/.test(key))
        cells.delete(key);
  model = next;
  cells.set("MODEL!A1", next.path);
  invalidateCalculation();
  tokens = [];
  lastPrompt = previewPrompt = "";
  tokenRequest++;
  graphTemplate = [];
  graphOutputs = undefined;
  scalarValues.clear();
  scalarErrors.clear();
  pendingScalars.clear();
  $("#model-summary").innerHTML =
    `<strong>${escape(model.name)}</strong><p>${(model.parameters / 1e9).toFixed(2)}B · ${bytes(model.bytes)}</p><small title="${escape(model.path)}">${escape(model.architecture)} · GGUF</small>${model.sheet_support?.supported ? `<small>${bytes(model.sheet_support.weight_bytes)} expanded · ${model.sheet_support.precision ?? ""}</small>` : ""}`;
  $("#document-title").textContent = model.name;
  $<HTMLInputElement>("#trace-layer").max = String(
    Math.max(
      0,
      Number(model.fields[model.architecture + ".block_count"] ?? 1) - 1,
    ),
  );
  $<HTMLInputElement>("#trace-layer").value = "0";
  $<HTMLOptionElement>("#engine-mode option[value=spreadsheet]").disabled =
    !model.sheet_support?.supported;
  $<HTMLOptionElement>("#engine-mode option[value=spreadsheet]").textContent =
    `Spreadsheet · ${model.sheet_support?.executor ?? "array primitives"}`;
  rebuildPrompt();
  switchView("prompt");
  save();
  status(
    model.sheet_support?.supported
      ? `Opened ${model.name}`
      : (model.sheet_support?.reason ?? "Spreadsheet executor unavailable"),
  );
  native?.postMessage({ action: "title", title: model.name });
}
async function openModel(path: string) {
  if (busy || generationRunning) return;
  busy = true;
  beginLoading("Opening GGUF");
  let opened = false;
  try {
    setModel(await api<Model>("/api/open", { path }));
    opened = true;
    $<HTMLDialogElement>("#open-dialog").close();
  } catch (error) {
    $("#open-error").textContent = (error as Error).message;
    toast((error as Error).message);
  } finally {
    busy = false;
    endLoading();
    if (opened) await prepareTokenCells();
  }
}
async function runPrediction(): Promise<Prediction | null> {
  if (busy) return null;
  if (!model) {
    requestOpen();
    return null;
  }
  if (mode === "spreadsheet" && !model.sheet_support?.supported) {
    toast(
      model.sheet_support?.reason ??
        "Spreadsheet executor unavailable. Select llama.cpp reference.",
    );
    return null;
  }
  grid.finishEditing();
  if (previewPrompt !== promptText()) await previewTokens();
  if (!tokens.length || tokens.length > 512) {
    toast("A calculation needs 1–512 token cells.");
    return null;
  }
  invalidateCalculation();
  busy = true;
  $<HTMLButtonElement>("#run").disabled = true;
  $<HTMLTextAreaElement>("#prompt").disabled = true;
  $<HTMLSelectElement>("#engine-mode").disabled = true;
  $("#run").textContent = "Calculating…";
  $<HTMLButtonElement>("#append-token").disabled = true;
  tokenRequest++;
  beginLoading(
    mode === "spreadsheet"
      ? "Preparing spreadsheet calculation"
      : "Loading llama.cpp reference",
  );
  const prompt = promptText(),
    path = model.path;
  try {
    const result = await api<Prediction>("/api/predict", {
      prompt,
      token_ids: tokens.map((token) => token.id),
      mode,
      formulas: mode === "spreadsheet" ? graphEdits() : {},
      layer: Number($<HTMLInputElement>("#trace-layer").value),
    });
    if (model.path !== path) return null;
    prediction = result;
    lastPrompt = previewPrompt = prompt;
    tokens = result.tokens.map((token, i) => ({ ...tokens[i], ...token }));
    snapshotVersion++;
    graphResult = result.graph ?? null;
    if (result.graph) {
      graphTemplate = result.graph.map((node) => ({
        ref: node.ref,
        name: node.name,
        layer: node.layer,
        formula: node.default_formula ?? node.formula,
      }));
      graphOutputs = result.outputs;
      if (view === "compute") {
        grid.configure({ rows: graphTemplate.length }, false);
        $("#view-detail").textContent =
          `${graphTemplate.length} executable tensor cells`;
        $("#sheet-dimensions").textContent = `${graphTemplate.length} formulas`;
      }
    }
    nextValues.clear();
    nextValues.set(prompt, result.candidates[0].text);
    for (const key of scalarValues.keys())
      if (key.includes("activation")) scalarValues.delete(key);
    scalarErrors.clear();
    $("#trace-count").textContent = String(result.activations.length);
    rebuildPrompt();
    if (view === "trace") switchView("trace");
    else {
      grid.draw();
      updateSelection();
    }
    status(
      `${result.backend} · ${result.elapsed_ms} ms${result.graph ? ` · ${result.graph.filter((cell) => cell.status === "Calculated").length} cells evaluated` : ""}`,
    );
    return result;
  } catch (error) {
    toast((error as Error).message);
    status((error as Error).message);
    return null;
  } finally {
    busy = false;
    $<HTMLButtonElement>("#run").disabled = false;
    $<HTMLTextAreaElement>("#prompt").disabled = false;
    $<HTMLSelectElement>("#engine-mode").disabled = false;
    $("#run").textContent = "▶ Calculate";
    endLoading();
    rebuildPrompt();
    updateSelection();
  }
}
async function appendPrediction(result: Prediction) {
  const ids = tokens.map((token) => token.id);
  ids.push(result.candidates[0].id);
  await acceptTokenChain(ids);
  (tokens[tokens.length - 1] as Token).origin =
    `${result.source === "spreadsheet" ? "Spreadsheet" : "llama.cpp"} · ${ids.length - 1}-token prefix`;
  rebuildPrompt();
}
async function generateTokens() {
  if (busy || generationRunning) return;
  const count = Number($<HTMLInputElement>("#generate-count").value);
  if (!Number.isSafeInteger(count) || count < 1 || count > 32) {
    toast("Generate between 1 and 32 tokens.");
    return;
  }
  generationRunning = true;
  rebuildPrompt();
  try {
    for (let i = 0; i < count; i++) {
      if (tokens.length >= 512) break;
      const result = await runPrediction();
      if (!result || result.eog) break;
      await appendPrediction(result);
      status(`Generated ${i + 1} / ${count} tokens · ${result.backend}`);
    }
  } finally {
    generationRunning = false;
    rebuildPrompt();
  }
}
function revealEmbedding(token: Token | null = tokenAtSelection()) {
  const tensor = model?.tensors.find((t) => t.name === "token_embd.weight");
  if (!tensor || !token) return;
  switchView("weights", tensor);
  grid.select(token.id, 0, true);
  status(
    `Embedding lookup: token ID ${token.id} selects row ${token.id} of ${tensor.name}.`,
  );
}
function revealHidden() {
  const row = grid.selectedRow - promptSheet.tokenStartRow,
    tensor = prediction?.activations.find(
      (t) =>
        t.name ===
        (prediction!.source === "spreadsheet"
          ? prediction!.outputs!.embedding_ref
          : "embd"),
    );
  if (!tensor) return;
  switchView("trace", tensor);
  grid.select(Math.max(0, row), 0, true);
}
function requestOpen() {
  if (native) {
    native.postMessage({ action: "openModel" });
    return;
  }
  $<HTMLInputElement>("#model-path").value =
    model?.path ?? ".local/models/SmolLM2-135M-Instruct-Q4_K_M.gguf";
  $("#open-error").textContent = "";
  $<HTMLDialogElement>("#open-dialog").showModal();
}
function importCSV(text: string) {
  const rows = parseCSV(text);
  if (rows.length > 1000 || rows.some((r) => r.length > 26))
    throw Error("CSV must fit within 1,000 rows and 26 columns.");
  checkpoint();
  const prompt = promptText();
  cells.clear();
  cells.set("PROMPT!B2", prompt);
  rows.forEach((row, r) =>
    row.forEach((value, c) => {
      if (value) cells.set(address(r, c), value);
    }),
  );
  save();
  rebuildPrompt();
  switchView("worksheet");
  status("CSV imported into Worksheet.");
}
function exportCSV() {
  let maxRow = 0,
    maxCol = 0;
  for (const ref of cells.keys()) {
    if (ref.includes("!")) continue;
    const [r, c] = coordinates(ref);
    maxRow = Math.max(maxRow, r);
    maxCol = Math.max(maxCol, c);
  }
  const rows = Array.from({ length: maxRow + 1 }, (_, r) =>
      Array.from({ length: maxCol + 1 }, (_, c) =>
        String(cellValue(address(r, c))),
      ),
    ),
    text = stringifyCSV(rows);
  if (native) {
    native.postMessage({ action: "exportCSV", text });
    return;
  }
  const url = URL.createObjectURL(
    new Blob([text], { type: "text/csv;charset=utf-8" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = "gpuaxle-worksheet.csv";
  link.click();
  URL.revokeObjectURL(url);
}
function restoreHistory(from: [string, string][][], to: [string, string][][]) {
  if (!from.length) return;
  to.push([...cells]);
  cells = new Map(from.pop());
  migrateCells();
  save();
  rebuildPrompt();
  grid.draw();
  updateSelection();
  tokenRequest++;
  void previewTokens();
}
function command(action: string, path?: string) {
  switch (action) {
    case "open":
      requestOpen();
      break;
    case "openPath":
      if (path) void openModel(path);
      break;
    case "calculate":
      void runPrediction();
      break;
    case "import":
      if (native) native.postMessage({ action: "importCSV" });
      else $<HTMLInputElement>("#csv-file").click();
      break;
    case "importText":
      try {
        importCSV(path ?? "");
      } catch (error) {
        toast((error as Error).message);
      }
      break;
    case "export":
      exportCSV();
      break;
    case "undo":
      restoreHistory(undo, redo);
      break;
    case "redo":
      restoreHistory(redo, undo);
      break;
    case "about":
      $<HTMLDialogElement>("#about-dialog").showModal();
      break;
    case "worksheet":
    case "prompt":
    case "weights":
    case "compute":
    case "trace":
      switchView(action);
      break;
  }
}
window.gpuaxle = { command, ready: false, flush: flushWorkbook };
document
  .querySelectorAll<HTMLButtonElement>("[data-view]")
  .forEach(
    (button) =>
      (button.onclick = () => switchView(button.dataset.view as View)),
  );
$("#tensor-search").oninput = renderList;
$("#open-model").onclick = requestOpen;
$("#run").onclick = () => void runPrediction();
$("#about").onclick = () => command("about");
$("#undo").onclick = () => command("undo");
$("#redo").onclick = () => command("redo");
$("#import-csv").onclick = () => command("import");
$("#export-csv").onclick = exportCSV;
$("#model-library").onchange = () => {
  const select = $<HTMLSelectElement>("#model-library");
  if (select.value) void openModel(select.value);
  select.value = "";
};
$("#model-form").onsubmit = (event) => {
  event.preventDefault();
  void openModel($<HTMLInputElement>("#model-path").value);
};
document
  .querySelectorAll<HTMLButtonElement>(".close-dialog")
  .forEach(
    (button) => (button.onclick = () => button.closest("dialog")!.close()),
  );
$("#formula").onkeydown = (event) => {
  if (event.key === "Enter" && canEdit(grid.selectedRow, grid.selectedCol)) {
    setCell(
      refFor(grid.selectedRow, grid.selectedCol),
      $<HTMLInputElement>("#formula").value,
    );
    grid.canvas.focus();
  }
};
$("#cell-address").onkeydown = (event) => {
  if (event.key === "Enter") {
    try {
      const [row, col] = coordinates(
        $<HTMLInputElement>("#cell-address").value,
      );
      grid.select(row, col, true);
      grid.canvas.focus();
    } catch {
      toast("Enter a cell address such as B2 or AE45001.");
    }
  }
};
$("#prompt").onfocus = checkpoint;
$("#prompt").oninput = () =>
  setCell("PROMPT!B2", $<HTMLTextAreaElement>("#prompt").value, false);
$("#append-token").onclick = () => {
  if (prediction && lastPrompt === promptText())
    void appendPrediction(prediction);
};
$("#generate").onclick = () => void generateTokens();
$("#engine-mode").onchange = () => {
  mode = $<HTMLSelectElement>("#engine-mode").value as typeof mode;
  invalidateCalculation();
  rebuildPrompt();
  grid.draw();
  updateSelection();
};
$("#inspect-compute").onclick = () => {
  const node = (graphResult ?? graphTemplate)[grid.selectedRow],
    tensor = prediction?.activations.find((t) => t.name === node?.ref);
  if (tensor) switchView("trace", tensor);
};
$("#reset-compute").onclick = () => {
  checkpoint();
  for (const key of [...cells.keys()])
    if (key.startsWith("COMPUTE!")) cells.delete(key);
  invalidateCalculation();
  save();
  rebuildPrompt();
  grid.draw();
  updateSelection();
};
$("#show-tokens").onclick = () => grid.select(7, 0, true);
$("#show-candidates").onclick = () =>
  grid.select(promptSheet.candidateRow, 0, true);
$("#show-embedding").onclick = () => revealEmbedding(tokens[0] ?? null);
$("#show-activation").onclick = () => switchView("compute");
$("#reveal-token").onclick = () => revealEmbedding();
$("#reveal-hidden").onclick = revealHidden;
$("#pin-weight").onclick = () => {
  if (!active) return;
  const source = view === "trace" ? "ACTIVATION" : "WEIGHT";
  setCell(
    "B10",
    `=${source}(${JSON.stringify(active.name)},${grid.selectedRow},${grid.selectedCol})`,
  );
  switchView("worksheet");
  grid.select(9, 1, true);
};
$("#heatmap").onchange = () => {
  grid.options.heatmap = $<HTMLInputElement>("#heatmap").checked;
  grid.draw();
};
$("#csv-file").onchange = async () => {
  const file = $<HTMLInputElement>("#csv-file").files?.[0];
  if (!file) return;
  try {
    if (file.size > 5_000_000) throw Error("CSV import is limited to 5 MB.");
    importCSV(await file.text());
  } catch (error) {
    toast((error as Error).message);
  } finally {
    $<HTMLInputElement>("#csv-file").value = "";
  }
};
document.addEventListener("keydown", (event) => {
  if (!(event.metaKey || event.ctrlKey)) return;
  if (event.key === "Enter") {
    event.preventDefault();
    void runPrediction();
  }
  if (event.key.toLowerCase() === "o") {
    event.preventDefault();
    requestOpen();
  }
});
rebuildPrompt();
switchView("prompt");
void (async () => {
  try {
    session = (await api<{ token: string }>("/api/session")).token;
    if (native) {
      const saved = await api<[string, string][] | null>("/api/workbook");
      if (saved) {
        cells = new Map(saved);
        migrateCells();
        rebuildPrompt();
      }
    }
    const current = await api<Model | null>("/api/model");
    if (current) {
      setModel(current);
      await prepareTokenCells();
    } else status("Choose a local model from Open Model or Local models.");
    try {
      library = await api<LibraryModel[]>("/api/library");
    } catch {
      library = [];
    }
    $("#model-library").innerHTML =
      '<option value="">Local models…</option>' +
      library
        .map(
          (item) =>
            `<option value="${escape(item.path)}">${escape(item.label)} · ${bytes(item.bytes)}</option>`,
        )
        .join("");
    window.gpuaxle!.ready = true;
    native?.postMessage({ action: "ready" });
  } catch (error) {
    status(`Backend unavailable: ${(error as Error).message}`);
  }
})();
