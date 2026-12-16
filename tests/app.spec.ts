import { test, expect, type Page } from "@playwright/test";
async function selectCell(page: Page, ref: string) {
  await page.getByLabel("Cell address", { exact: true }).fill(ref);
  await page.getByLabel("Cell address", { exact: true }).press("Enter");
}

test("Prompt sheet connects tokenizer IDs, embedding rows, GPU activations, and next-token cells", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await expect(page.locator("#model-summary")).toContainText(/smollm2/i);
  await expect(
    page.getByRole("tab", { name: "Prompt", exact: true }),
  ).toHaveAttribute("aria-selected", "true");
  await expect(page.locator("#token-count")).toHaveText(/[1-9]/);
  await selectCell(page, "D9");
  await expect(page.locator("#formula")).toHaveValue(
    '=WEIGHT("token_embd.weight",C9,0)',
  );
  await expect(page.locator("canvas")).not.toHaveAttribute(
    "aria-description",
    /#LOADING/,
  );
  await page.locator("#reveal-token").click();
  await expect(page.locator("#view-detail")).toHaveText("token_embd.weight");
  await expect(page.locator("#tile-status")).toContainText("decoded");
  await expect(page.locator("#formula")).toHaveValue(
    /WEIGHT\("token_embd.weight",504,0\)/,
  );
  await selectCell(page, "AE45001");
  await expect(page.locator("#formula")).toHaveValue(/45000,30/);
  await page.locator("#pin-weight").click();
  await expect(page.locator("#formula")).toHaveValue(/WEIGHT.*45000,30/);
  await selectCell(page, "C7");
  await expect(page.locator("canvas")).toHaveAttribute(
    "aria-description",
    /20/,
  );
  await page.getByLabel("Formula bar", { exact: true }).fill("=SUM(A7:B7)*2");
  await page.getByLabel("Formula bar", { exact: true }).press("Enter");
  await expect(page.locator("canvas")).toHaveAttribute(
    "aria-description",
    /40/,
  );
  await selectCell(page, "A30");
  await page.locator("canvas").press("Enter");
  await page
    .getByLabel("Edit cell", { exact: true })
    .fill("Kept when switching sheets");
  await page.getByRole("tab", { name: "Prompt", exact: true }).click();
  await expect(page.getByLabel("Prediction prompt")).toHaveValue(
    "The capital of France is",
  );
  await page.getByRole("tab", { name: "Worksheet", exact: true }).click();
  await selectCell(page, "A30");
  await expect(page.locator("canvas")).toHaveAttribute(
    "aria-description",
    /Kept when switching sheets/,
  );
  await page.getByRole("tab", { name: "Prompt", exact: true }).click();
  await page.getByRole("button", { name: "▶ Calculate", exact: true }).click();
  await expect(page.locator("#trace-count")).toHaveText(/[1-9]/, {
    timeout: 60000,
  });
  await selectCell(page, "B4");
  await expect(page.locator("canvas")).toHaveAttribute(
    "aria-description",
    /Paris/,
  );
  await selectCell(page, "E9");
  await expect(page.locator("#formula")).toHaveValue('=ACTIVATION("B2",A9,0)');
  await expect(page.locator("canvas")).not.toHaveAttribute(
    "aria-description",
    /#LOADING|#RUN|#TRACE/,
  );
  await page.locator("#reveal-hidden").click();
  await expect(page.locator("#view-detail")).toHaveText(
    "Token embedding lookup",
  );
  await expect(page.locator("#tile-status")).toContainText("decoded");
  await page.getByRole("tab", { name: "Prompt", exact: true }).click();
  await page.locator("#show-candidates").click();
  await expect(page.locator("canvas")).toHaveAttribute(
    "aria-description",
    /NEXT-TOKEN CANDIDATES/,
  );
  await page.screenshot({ path: ".local/screenshots/prompt-sheet.png" });
  await page.locator("#append-token").click();
  await expect(page.getByLabel("Prediction prompt")).toHaveValue(
    "The capital of France is Paris",
  );
  await selectCell(page, "B4");
  await expect(page.locator("canvas")).toHaveAttribute(
    "aria-description",
    /#RUN!/,
  );
  expect(errors).toEqual([]);
});

test("CSV editing, reference errors, local model library, and compact layout", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.locator("#model-summary")).toContainText(/smollm2/i);
  await expect(page.locator("#model-library option")).not.toHaveCount(1);
  await page.locator("#csv-file").setInputFiles({
    name: "sample.csv",
    mimeType: "text/csv",
    buffer: Buffer.from('3,5,=SUM(A1:B1)\r\n"hello, world",,\r\n'),
  });
  await selectCell(page, "C1");
  await expect(page.locator("canvas")).toHaveAttribute("aria-description", /8/);
  await page
    .getByLabel("Formula bar", { exact: true })
    .fill('=WEIGHT("missing",0,0)');
  await page.getByLabel("Formula bar", { exact: true }).press("Enter");
  await expect(page.locator("canvas")).toHaveAttribute(
    "aria-description",
    /#WEIGHT!/,
  );
  await page.getByRole("button", { name: /Open Model/ }).click();
  await page.locator("#model-path").fill("/does/not/exist.gguf");
  await page.locator("#model-form button[type=submit]").click();
  await expect(page.locator("#open-error")).toContainText(
    "Choose a local GGUF",
  );
  await page.locator("#open-dialog .close-dialog").first().click();
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
  await page.screenshot({ path: ".local/screenshots/cyan-mobile.png" });
});

test("edited tensor cells drive prediction and generated IDs preserve the prefix chain", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.locator("#token-count")).toHaveText("5");
  await page.getByRole("tab", { name: "Compute", exact: true }).click();
  await expect(page.locator("canvas")).toHaveAttribute("aria-rowcount", "846");
  await selectCell(page, "B2");
  await expect(page.locator("#formula")).toHaveValue(
    '=GATHER(WEIGHT("token_embd.weight"),B1)',
  );
  await page
    .getByLabel("Formula bar", { exact: true })
    .fill('=SCALE(GATHER(WEIGHT("token_embd.weight"),B1),0)');
  await page.getByLabel("Formula bar", { exact: true }).press("Enter");
  await page.locator("#run").click();
  await expect(page.locator("#loader")).toBeVisible();
  await expect(page.locator("#loader")).toBeHidden({ timeout: 60000 });
  await selectCell(page, "D2");
  await expect(page.locator("canvas")).toHaveAttribute(
    "aria-description",
    "Selected D2. 0",
  );
  await page.locator("#reset-compute").click();
  await selectCell(page, "B2");
  await expect(page.locator("#formula")).toHaveValue(
    '=GATHER(WEIGHT("token_embd.weight"),B1)',
  );
  await page.getByRole("tab", { name: "Prompt", exact: true }).click();
  await page.locator("#generate-count").fill("3");
  await page.locator("#generate").click();
  await expect(page.locator("#token-count")).toHaveText("8", {
    timeout: 60000,
  });
  await expect(page.locator("#loader")).toBeHidden({ timeout: 60000 });
  await selectCell(page, "G14");
  await expect(page.locator("canvas")).toHaveAttribute(
    "aria-description",
    /Spreadsheet · 5-token prefix/,
  );
  await selectCell(page, "G16");
  await expect(page.locator("canvas")).toHaveAttribute(
    "aria-description",
    /Spreadsheet · 7-token prefix/,
  );
  await page.getByRole("tab", { name: "Compute", exact: true }).click();
  await selectCell(page, "B1");
  await expect(page.locator("#formula")).toHaveValue(
    '=TOKENS("Prompt!C9:C16")',
  );
  await page.screenshot({ path: ".local/screenshots/gpuaxle-compute.png" });
});
