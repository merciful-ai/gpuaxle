import test from "node:test";
import assert from "node:assert/strict";
import { buildPromptSheet } from "../web/prompt-sheet.ts";
import { evaluate } from "../web/formula.ts";

test("token rows connect IDs to embedding lookups and positions to real activations", () => {
  const sheet = buildPromptSheet(
    "Hi there",
    [
      { id: 42, text: "Hi" },
      { id: 81, text: " there" },
    ],
    [{ id: 9, text: "!", probability: 0.75, logit: 12 }],
    "token_embd.weight",
    true,
    false,
  );
  assert.equal(sheet.cells.get("PROMPT!C9"), "42");
  assert.equal(sheet.cells.get("PROMPT!C10"), "81");
  assert.equal(
    sheet.cells.get("PROMPT!D9"),
    '=WEIGHT("token_embd.weight",C9,0)',
  );
  assert.equal(sheet.cells.get("PROMPT!E10"), '=ACTIVATION("embd",A10,0)');
  assert.equal(
    evaluate("PROMPT!D9", sheet.cells, (name, row, col) => {
      assert.equal(name, "token_embd.weight");
      assert.equal(row, 42);
      assert.equal(col, 0);
      return 0.5;
    }),
    0.5,
  );
  assert.equal(
    evaluate(
      "PROMPT!E10",
      sheet.cells,
      undefined,
      new Set(),
      undefined,
      (_, args) => {
        assert.deepEqual(args, ["embd", 1, 0]);
        return 0.25;
      },
    ),
    0.25,
  );
});
test("stale prompt tables do not attribute old activations to new input", () => {
  const sheet = buildPromptSheet(
    "Different input",
    [{ id: 7, text: "Different" }],
    [],
    "token_embd.weight",
    false,
    true,
  );
  assert.equal(sheet.cells.get("PROMPT!E9"), "Previous run");
  assert.equal(sheet.cells.get("PROMPT!B4"), "=NEXT(B2)");
});
test("token text is literal even when it begins with an equals sign or looks numeric", () => {
  const sheet = buildPromptSheet(
    "=1+2",
    [
      { id: 1, text: "=SUM(A1:A2)" },
      { id: 2, text: "00123" },
    ],
    [],
    "",
    false,
    false,
  );
  assert.equal(evaluate("PROMPT!B2", sheet.cells), "=1+2");
  assert.equal(evaluate("PROMPT!B9", sheet.cells), "=SUM(A1:A2)");
  assert.equal(evaluate("PROMPT!B10", sheet.cells), "00123");
});
