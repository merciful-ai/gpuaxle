import test from "node:test";
import assert from "node:assert/strict";
import {
  evaluate,
  coordinates,
  address,
  parseCSV,
  stringifyCSV,
} from "../web/formula.ts";

test("arithmetic, precedence, right-associative powers, unary minus, scientific numbers", () => {
  for (const [formula, result] of [
    ["=2+3*4", 14],
    ["=-2^2", -4],
    ["=2^3^2", 512],
    ["=2^-2", 0.25],
    ["=(2+3)*4", 20],
    ["=1e-3+0.2", 0.201],
  ] as const)
    assert.equal(evaluate("A1", new Map([["A1", formula]])), result);
});
test("references, ranges, live recalculation, mixed case", () => {
  const cells = new Map([
    ["A1", "3"],
    ["A2", "5"],
    ["B1", "=SUM(a1:A2)*2"],
    ["C1", "=AVERAGE(A1:A2)"],
  ]);
  assert.equal(evaluate("B1", cells), 16);
  assert.equal(evaluate("C1", cells), 4);
  cells.set("A2", "7");
  assert.equal(evaluate("B1", cells), 20);
});
test("cycles, division by zero, invalid functions, unbounded ranges, scripts rejected", () => {
  const cases = [
    ["=A1", "#CYCLE!"],
    ["=1/0", "#DIV/0!"],
    ["=BAD(1)", "#NAME?"],
    ["=SUM(A1:Z999999)", "#RANGE!"],
    ['=globalThis.fetch("https://example.com")', "#NAME?"],
    ["=1;alert(1)", "#SYNTAX!"],
  ];
  for (const [formula, error] of cases)
    assert.throws(() => evaluate("A1", new Map([["A1", formula]])), {
      message: error,
    });
});
test("model references compose with ordinary math and NEXT reads the evaluated prompt", () => {
  const cells = new Map([
    ["A1", '=WEIGHT("blk.0.attn_q.weight",17,33)*2'],
    ["B2", "The capital of France is"],
    ["B4", "=NEXT(B2)"],
  ]);
  assert.equal(
    evaluate("A1", cells, (name, row, col) => {
      assert.equal(name, "blk.0.attn_q.weight");
      assert.equal(row, 17);
      assert.equal(col, 33);
      return 0.25;
    }),
    0.5,
  );
  assert.equal(
    evaluate("B4", cells, undefined, new Set(), (prompt) => {
      assert.equal(prompt, "The capital of France is");
      return " Paris";
    }),
    " Paris",
  );
  assert.throws(() => evaluate("B4", cells), { message: "#RUN!" });
});
test("cell coordinates round trip across column boundaries", () => {
  for (const ref of ["A1", "Z1000", "AA5", "XFD1048576"])
    assert.equal(address(...coordinates(ref)), ref);
});
test("named sheets resolve local references and explicit Worksheet links", () => {
  const cells = new Map([
    ["PROMPT!B2", "The capital of France is"],
    ["PROMPT!B4", "=NEXT(B2)"],
    ["B2", "=Prompt!B2"],
    ["B4", "=Prompt!B4"],
    ["A7", "12"],
    ["PROMPT!C1", "=Worksheet!A7*2"],
  ]);
  assert.equal(evaluate("B2", cells), "The capital of France is");
  assert.equal(
    evaluate("B4", cells, undefined, new Set(), (prompt) =>
      prompt === "The capital of France is" ? " Paris" : "wrong",
    ),
    " Paris",
  );
  assert.equal(evaluate("PROMPT!C1", cells), 24);
  cells.set("PROMPT!B2", "=Worksheet!B2");
  assert.throws(() => evaluate("B2", cells), { message: "#CYCLE!" });
});
test("activation formulas compose with arithmetic", () => {
  assert.equal(
    evaluate(
      "A1",
      new Map([["A1", '=ACTIVATION("embd",3,0)*2']]),
      undefined,
      new Set(),
      undefined,
      (name, args) => {
        assert.equal(name, "ACTIVATION");
        assert.deepEqual(args, ["embd", 3, 0]);
        return 0.25;
      },
    ),
    0.5,
  );
});
test("CSV handles quotes, commas, multiline fields, CRLF and empty fields", () => {
  const rows = [
    ["hello, world", 'a"b', "two\nlines", ""],
    ["", "4", "=SUM(A1:B1)", "x"],
  ];
  assert.deepEqual(parseCSV(stringifyCSV(rows)), rows);
  assert.deepEqual(parseCSV("a,b\r\n1,2\r\n"), [
    ["a", "b"],
    ["1", "2"],
  ]);
  assert.throws(() => parseCSV('"unterminated'));
});
