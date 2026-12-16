export type Value = string | number;
export type Cells = Map<string, string>;

export function columnName(n: number): string {
  let result = "";
  for (n++; n; n = Math.floor((n - 1) / 26))
    result = String.fromCharCode(65 + ((n - 1) % 26)) + result;
  return result;
}
export function address(row: number, col: number) {
  return `${columnName(col)}${row + 1}`;
}
export function coordinates(ref: string): [number, number] {
  const match = /^([A-Z]+)([1-9]\d*)$/.exec(ref.toUpperCase());
  if (!match) throw Error("#REF!");
  let col = 0;
  for (const char of match[1]) col = col * 26 + char.charCodeAt(0) - 64;
  const row = Number(match[2]) - 1;
  if (!Number.isSafeInteger(row) || !Number.isSafeInteger(col))
    throw Error("#REF!");
  return [row, col - 1];
}

// A small parser: no eval, Function constructor, property access, or scripts.
export function evaluate(
  ref: string,
  cells: Cells,
  weights?: (name: string, row: number, col: number) => number,
  seen = new Set<string>(),
  next?: (prompt: string) => string,
  modelFunction?: (name: string, args: Value[]) => Value,
): Value {
  if (seen.has(ref)) throw Error("#CYCLE!");
  if (seen.size > 128) throw Error("#DEPTH!");
  const raw = cells.get(ref) ?? "";
  if (raw.startsWith("'")) return raw.slice(1);
  if (!raw.startsWith("="))
    return raw !== "" && Number.isFinite(Number(raw)) ? Number(raw) : raw;
  const visited = new Set(seen).add(ref);
  const tokens: string[] = [];
  const pattern =
    /\s*("(?:[^"\\]|\\.)*"|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.[0-9]+|[A-Za-z_][A-Za-z_0-9.]*(?:![A-Za-z]+[1-9]\d*)?|[+*/^(),:\-])/gy;
  const source = raw.slice(1).trim();
  let offset = 0;
  while (offset < source.length) {
    pattern.lastIndex = offset;
    const token = pattern.exec(source);
    if (!token) throw Error("#SYNTAX!");
    tokens.push(token[1]);
    offset = pattern.lastIndex;
  }
  if (tokens.length > 2048) throw Error("#LIMIT!");
  let position = 0;
  const peek = () => tokens[position];
  const take = () => tokens[position++];
  const expect = (text: string) => {
    if (take() !== text) throw Error("#SYNTAX!");
  };
  const numeric = (v: Value): number => {
    const n = Number(v);
    if (!Number.isFinite(n)) throw Error("#VALUE!");
    return n;
  };
  const cell = (name: string) => {
    let target = name.toUpperCase();
    if (!target.includes("!") && ref.includes("!"))
      target = ref.split("!")[0] + "!" + target;
    if (target.startsWith("WORKSHEET!")) target = target.slice(10);
    return evaluate(target, cells, weights, visited, next, modelFunction);
  };
  const primary = (): Value => {
    const token = take();
    if (!token) throw Error("#SYNTAX!");
    if (token === "(") {
      const v = expression();
      expect(")");
      return v;
    }
    if (token.startsWith('"')) return JSON.parse(token);
    if (/^(\d|\.)/.test(token)) return Number(token);
    if (
      /^(?:[A-Za-z_][A-Za-z_0-9]*!)?[A-Za-z]+[1-9]\d*$/.test(token) &&
      peek() !== "("
    )
      return cell(token);
    expect("(");
    const args: Value[] = [];
    if (peek() !== ")") {
      do {
        if (args.length) expect(",");
        if (
          /^[A-Za-z]+[1-9]\d*$/.test(peek() ?? "") &&
          tokens[position + 1] === ":"
        ) {
          const [r1, c1] = coordinates(take());
          take();
          const [r2, c2] = coordinates(take());
          if (r2 < r1 || c2 < c1 || (r2 - r1 + 1) * (c2 - c1 + 1) > 10000)
            throw Error("#RANGE!");
          for (let r = r1; r <= r2; r++)
            for (let c = c1; c <= c2; c++) args.push(cell(address(r, c)));
        } else args.push(expression());
      } while (peek() === ",");
    }
    expect(")");
    switch (token.toUpperCase()) {
      case "SUM":
        return args.reduce<number>((sum, v) => sum + numeric(v), 0);
      case "AVERAGE":
        if (!args.length) throw Error("#DIV/0!");
        return (
          args.reduce<number>((sum, v) => sum + numeric(v), 0) / args.length
        );
      case "MIN":
        if (!args.length) throw Error("#VALUE!");
        return Math.min(...args.map(numeric));
      case "MAX":
        if (!args.length) throw Error("#VALUE!");
        return Math.max(...args.map(numeric));
      case "WEIGHT": {
        if (args.length !== 3 || !weights) throw Error("#MODEL!");
        return weights(String(args[0]), numeric(args[1]), numeric(args[2]));
      }
      case "NEXT":
        if (args.length !== 1 || !next) throw Error("#RUN!");
        return next(String(args[0]));
      case "ACTIVATION":
        if (!modelFunction) throw Error("#RUN!");
        return modelFunction(token.toUpperCase(), args);
      default:
        throw Error("#NAME?");
    }
  };
  const power = (): Value => {
    let v = primary();
    if (peek() === "^") {
      take();
      v = numeric(v) ** numeric(unary());
    }
    return v;
  };
  const unary = (): Value => {
    if (peek() === "-") {
      take();
      return -numeric(unary());
    }
    if (peek() === "+") {
      take();
      return numeric(unary());
    }
    return power();
  };
  const product = (): Value => {
    let v = unary();
    while (peek() === "*" || peek() === "/") {
      const op = take(),
        rhs = numeric(unary());
      if (op === "/" && rhs === 0) throw Error("#DIV/0!");
      v = op === "*" ? numeric(v) * rhs : numeric(v) / rhs;
    }
    return v;
  };
  const expression = (): Value => {
    let v = product();
    while (peek() === "+" || peek() === "-") {
      const op = take(),
        rhs = numeric(product());
      v = op === "+" ? numeric(v) + rhs : numeric(v) - rhs;
    }
    return v;
  };
  const result = expression();
  if (position !== tokens.length) throw Error("#SYNTAX!");
  if (typeof result === "number" && !Number.isFinite(result))
    throw Error("#NUM!");
  return result;
}

export function parseCSV(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [],
    field = "",
    quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '"') {
      if (quoted && text[i + 1] === '"') {
        field += '"';
        i++;
      } else if (quoted || field === "") quoted = !quoted;
      else field += ch;
    } else if (ch === "," && !quoted) {
      row.push(field);
      field = "";
    } else if ((ch === "\n" || ch === "\r") && !quoted) {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else field += ch;
  }
  if (quoted) throw Error("Unclosed quote in CSV.");
  if (field !== "" || row.length) {
    row.push(field);
    rows.push(row);
  }
  return rows;
}
export function stringifyCSV(rows: string[][]): string {
  return rows
    .map((row) =>
      row
        .map((v) => (/[",\n\r]/.test(v) ? `"${v.replaceAll('"', '""')}"` : v))
        .join(","),
    )
    .join("\r\n");
}
