import { address, columnName } from "./formula.ts";

export type GridOptions = {
  rows: number;
  cols: number;
  readonly: boolean;
  heatmap: boolean;
  value: (row: number, col: number) => string | number;
  select: (row: number, col: number) => void;
  edit: (row: number, col: number, value: string) => void;
  paste: (row: number, col: number, values: string[][]) => void;
  raw: (row: number, col: number) => string;
  canEdit?: (row: number, col: number) => boolean;
  viewport: (row: number, col: number, rows: number, cols: number) => void;
};

export class Grid {
  canvas = document.createElement("canvas");
  private vertical = document.createElement("input");
  private horizontal = document.createElement("input");
  private editor = document.createElement("input");
  row = 0;
  col = 0;
  selectedRow = 0;
  selectedCol = 0;
  visibleRows = 1;
  visibleCols = 1;
  private width = 0;
  private height = 0;
  private readonly cellWidth = 112;
  private readonly cellHeight = 30;
  private readonly gutter = 58;
  private readonly header = 32;
  private editing = false;
  options: GridOptions;
  constructor(
    private host: HTMLElement,
    options: GridOptions,
  ) {
    this.options = options;
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute("role", "grid");
    this.canvas.setAttribute(
      "aria-label",
      "Spreadsheet. Use arrow keys to select, Enter to edit, and the formula bar to read or change a cell.",
    );
    this.canvas.className = "grid-canvas";
    this.vertical.type = this.horizontal.type = "range";
    this.vertical.className = "scroll-y";
    this.horizontal.className = "scroll-x";
    this.vertical.setAttribute("aria-label", "Pan to row");
    this.horizontal.setAttribute("aria-label", "Pan to column");
    this.vertical.min = this.horizontal.min = "0";
    this.vertical.step = this.horizontal.step = "1";
    this.editor.className = "cell-editor";
    this.editor.hidden = true;
    this.editor.setAttribute("aria-label", "Edit cell");
    host.append(this.canvas, this.vertical, this.horizontal, this.editor);
    new ResizeObserver(() => this.resize()).observe(host);
    this.vertical.oninput = () =>
      this.pan(Number(this.vertical.value), this.col);
    this.horizontal.oninput = () =>
      this.pan(this.row, Number(this.horizontal.value));
    this.canvas.addEventListener(
      "wheel",
      (event) => {
        event.preventDefault();
        const dy = event.shiftKey
          ? 0
          : Math.sign(event.deltaY) *
            Math.max(1, Math.round(Math.abs(event.deltaY) / 30));
        const dx = event.shiftKey
          ? Math.sign(event.deltaY) * 3
          : Math.sign(event.deltaX) * Math.ceil(Math.abs(event.deltaX) / 70);
        this.pan(this.row + dy, this.col + dx);
      },
      { passive: false },
    );
    this.canvas.onclick = (event) => {
      const rect = this.canvas.getBoundingClientRect();
      const r =
        this.row +
        Math.floor((event.clientY - rect.top - this.header) / this.cellHeight);
      const c =
        this.col +
        Math.floor((event.clientX - rect.left - this.gutter) / this.cellWidth);
      if (
        r >= this.row &&
        c >= this.col &&
        r < this.options.rows &&
        c < this.options.cols
      )
        this.select(r, c);
    };
    this.canvas.ondblclick = () => this.startEdit();
    this.canvas.onkeydown = (event) => {
      const delta: Record<string, [number, number]> = {
        ArrowUp: [-1, 0],
        ArrowDown: [1, 0],
        ArrowLeft: [0, -1],
        ArrowRight: [0, 1],
        Tab: [0, event.shiftKey ? -1 : 1],
      };
      if (delta[event.key]) {
        event.preventDefault();
        const [r, c] = delta[event.key];
        this.select(this.selectedRow + r, this.selectedCol + c, true);
      } else if (event.key === "Enter") {
        event.preventDefault();
        this.startEdit();
      } else if (
        (event.key === "Delete" || event.key === "Backspace") &&
        !this.options.readonly &&
        (this.options.canEdit?.(this.selectedRow, this.selectedCol) ?? true)
      ) {
        event.preventDefault();
        this.options.edit(this.selectedRow, this.selectedCol, "");
      } else if (
        event.key.length === 1 &&
        !event.metaKey &&
        !event.ctrlKey &&
        !event.altKey &&
        !this.options.readonly
      ) {
        event.preventDefault();
        this.startEdit(event.key);
      }
    };
    this.canvas.addEventListener("paste", (event) => {
      if (this.options.readonly) return;
      event.preventDefault();
      const text = event.clipboardData?.getData("text/plain") ?? "";
      if (text.length > 1_000_000) return;
      const values = text
        .replace(/\r/g, "")
        .replace(/\n$/, "")
        .split("\n")
        .slice(0, 1000)
        .map((line) => line.split("\t").slice(0, 26));
      this.options.paste(this.selectedRow, this.selectedCol, values);
    });
    this.canvas.addEventListener("copy", (event) => {
      event.preventDefault();
      event.clipboardData?.setData(
        "text/plain",
        String(this.options.value(this.selectedRow, this.selectedCol)),
      );
    });
    this.editor.onkeydown = (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        this.commitEdit();
        this.select(this.selectedRow + 1, this.selectedCol, true);
        this.canvas.focus();
      }
      if (event.key === "Escape") {
        this.editing = false;
        this.editor.hidden = true;
        this.canvas.focus();
      }
    };
    this.editor.onblur = () => this.commitEdit();
  }
  configure(options: Partial<GridOptions>, reset = true) {
    this.commitEdit();
    this.options = { ...this.options, ...options };
    if (reset) this.row = this.col = this.selectedRow = this.selectedCol = 0;
    this.resize();
    this.options.select(this.selectedRow, this.selectedCol);
  }
  finishEditing() {
    this.commitEdit();
  }
  resize() {
    this.width = Math.max(100, this.host.clientWidth - 18);
    this.height = Math.max(100, this.host.clientHeight - 18);
    const ratio = window.devicePixelRatio || 1;
    this.canvas.width = this.width * ratio;
    this.canvas.height = this.height * ratio;
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
    this.visibleRows = Math.min(
      64,
      Math.ceil((this.height - this.header) / this.cellHeight),
    );
    this.visibleCols = Math.min(
      64,
      Math.ceil((this.width - this.gutter) / this.cellWidth),
    );
    this.pan(this.row, this.col);
  }
  pan(row: number, col: number) {
    this.commitEdit();
    this.row = Math.max(
      0,
      Math.min(Math.max(0, this.options.rows - this.visibleRows), row),
    );
    this.col = Math.max(
      0,
      Math.min(Math.max(0, this.options.cols - this.visibleCols), col),
    );
    this.vertical.max = String(
      Math.max(0, this.options.rows - this.visibleRows),
    );
    this.vertical.value = String(this.row);
    this.horizontal.max = String(
      Math.max(0, this.options.cols - this.visibleCols),
    );
    this.horizontal.value = String(this.col);
    this.draw();
    this.options.viewport(
      this.row,
      this.col,
      this.visibleRows,
      this.visibleCols,
    );
  }
  select(row: number, col: number, reveal = false) {
    this.selectedRow = Math.max(0, Math.min(this.options.rows - 1, row));
    this.selectedCol = Math.max(0, Math.min(this.options.cols - 1, col));
    if (reveal)
      this.pan(
        this.selectedRow < this.row
          ? this.selectedRow
          : this.selectedRow >= this.row + this.visibleRows - 1
            ? this.selectedRow - this.visibleRows + 2
            : this.row,
        this.selectedCol < this.col
          ? this.selectedCol
          : this.selectedCol >= this.col + this.visibleCols - 1
            ? this.selectedCol - this.visibleCols + 2
            : this.col,
      );
    this.options.select(this.selectedRow, this.selectedCol);
    this.draw();
  }
  private startEdit(initial?: string) {
    if (
      this.options.readonly ||
      this.options.canEdit?.(this.selectedRow, this.selectedCol) === false
    )
      return;
    this.editing = true;
    this.editor.style.left = `${this.gutter + (this.selectedCol - this.col) * this.cellWidth}px`;
    this.editor.style.top = `${this.header + (this.selectedRow - this.row) * this.cellHeight}px`;
    this.editor.style.width = `${this.cellWidth}px`;
    this.editor.style.height = `${this.cellHeight}px`;
    this.editor.value =
      initial ?? this.options.raw(this.selectedRow, this.selectedCol);
    this.editor.hidden = false;
    this.editor.focus();
    if (initial === undefined) this.editor.select();
  }
  private commitEdit() {
    if (!this.editing) return;
    this.editing = false;
    this.editor.hidden = true;
    this.options.edit(this.selectedRow, this.selectedCol, this.editor.value);
  }
  draw() {
    const ctx = this.canvas.getContext("2d")!;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, this.width, this.height);
    ctx.textBaseline = "middle";
    ctx.font = '12px "SFMono-Regular", Consolas, monospace';
    for (let r = 0; r < this.visibleRows; r++)
      for (let c = 0; c < this.visibleCols; c++) {
        const rr = this.row + r,
          cc = this.col + c;
        if (rr >= this.options.rows || cc >= this.options.cols) continue;
        const x = this.gutter + c * this.cellWidth,
          y = this.header + r * this.cellHeight;
        const value = this.options.value(rr, cc);
        if (this.options.heatmap && typeof value === "number") {
          const strength = Math.min(0.68, Math.abs(value) * 3);
          ctx.fillStyle =
            value < 0
              ? `rgba(206,133,85,${strength})`
              : `rgba(38,163,190,${strength})`;
          ctx.fillRect(x, y, this.cellWidth, this.cellHeight);
        }
        if (rr === this.selectedRow && cc === this.selectedCol) {
          ctx.fillStyle = "rgba(0,151,184,0.09)";
          ctx.fillRect(x, y, this.cellWidth, this.cellHeight);
        }
        const text =
          typeof value === "number"
            ? this.options.readonly
              ? value.toPrecision(5)
              : String(Math.round(value * 1e8) / 1e8)
            : String(value);
        ctx.save();
        ctx.beginPath();
        ctx.rect(x + 6, y, this.cellWidth - 12, this.cellHeight);
        ctx.clip();
        ctx.fillStyle = text.startsWith("#") ? "#ae563e" : "#28363e";
        ctx.textAlign = typeof value === "number" ? "right" : "left";
        ctx.fillText(
          text,
          typeof value === "number" ? x + this.cellWidth - 10 : x + 10,
          y + this.cellHeight / 2,
        );
        ctx.restore();
      }
    ctx.strokeStyle = "#e5e9ec";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let c = 0; c <= this.visibleCols; c++) {
      const x = this.gutter + c * this.cellWidth + 0.5;
      ctx.moveTo(x, this.header);
      ctx.lineTo(x, this.height);
    }
    for (let r = 0; r <= this.visibleRows; r++) {
      const y = this.header + r * this.cellHeight + 0.5;
      ctx.moveTo(this.gutter, y);
      ctx.lineTo(this.width, y);
    }
    ctx.stroke();
    ctx.fillStyle = "#f0f2f4";
    ctx.fillRect(0, 0, this.width, this.header);
    ctx.fillRect(0, 0, this.gutter, this.height);
    ctx.fillStyle = "#77828b";
    ctx.font = '11px "SFMono-Regular", Consolas, monospace';
    ctx.textAlign = "center";
    for (let c = 0; c < this.visibleCols; c++)
      if (this.col + c < this.options.cols)
        ctx.fillText(
          columnName(this.col + c),
          this.gutter + c * this.cellWidth + this.cellWidth / 2,
          this.header / 2,
        );
    for (let r = 0; r < this.visibleRows; r++)
      if (this.row + r < this.options.rows)
        ctx.fillText(
          String(this.row + r + 1),
          this.gutter / 2,
          this.header + r * this.cellHeight + this.cellHeight / 2,
        );
    ctx.strokeStyle = "#d5dce1";
    ctx.beginPath();
    ctx.moveTo(this.gutter, 0);
    ctx.lineTo(this.gutter, this.height);
    ctx.moveTo(0, this.header);
    ctx.lineTo(this.width, this.header);
    ctx.stroke();
    const x = this.gutter + (this.selectedCol - this.col) * this.cellWidth,
      y = this.header + (this.selectedRow - this.row) * this.cellHeight;
    if (x >= this.gutter && y >= this.header) {
      ctx.strokeStyle = "#009bb9";
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1, y + 1, this.cellWidth - 2, this.cellHeight - 2);
    }
    this.canvas.setAttribute("aria-rowcount", String(this.options.rows));
    this.canvas.setAttribute("aria-colcount", String(this.options.cols));
    this.canvas.setAttribute(
      "aria-description",
      `Selected ${address(this.selectedRow, this.selectedCol)}. ${String(this.options.value(this.selectedRow, this.selectedCol))}`,
    );
  }
}
