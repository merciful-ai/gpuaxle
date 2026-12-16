import { test, expect } from "@playwright/test";

test("desktop bridge waits for native injection and attaches the local session", async ({
  page,
}) => {
  await page.addInitScript(() => {
    const host = window as unknown as {
      messages: Record<string, unknown>[];
      pywebview: unknown;
    };
    host.messages = [];
    setTimeout(() => {
      host.pywebview = {
        api: {
          post_message: async (message: Record<string, unknown>) => {
            host.messages.push(message);
          },
        },
      };
      window.dispatchEvent(new Event("pywebviewready"));
    }, 800);
  });
  await page.goto("/?desktop=1");
  await expect(page.locator("html")).toHaveClass(/native/);
  await page.waitForFunction(() =>
    (window as unknown as { messages: { action: string }[] }).messages.some(
      (m) => m.action === "ready",
    ),
  );
  await page.getByRole("button", { name: "Open Model…", exact: false }).click();
  await page.waitForFunction(() =>
    (window as unknown as { messages: { action: string }[] }).messages.some(
      (m) => m.action === "openModel",
    ),
  );
  const messages = await page.evaluate(
    () =>
      (window as unknown as { messages: Record<string, unknown>[] }).messages,
  );
  expect(
    messages.every(
      (message) =>
        typeof message.token === "string" && message.token.length > 20,
    ),
  ).toBe(true);
  await expect(page.locator("#open-dialog")).not.toBeVisible();
});
