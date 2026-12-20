import { expect, test } from "@playwright/test";
import { expectedBuildId } from "./build-id.mjs";

// Bevy's render error handler logs each of these before it stops rendering:
// a validation or out-of-memory error, and the device lost.
const fatalConsolePattern =
  /Caught rendering error|Caught DeviceLost error|Quitting the application due to \w+ RenderError|panicked at|RuntimeError: unreachable|WebGPU initialization failed/i;
const expectPreparationWorker = process.env.FUNFERN_EXPECT_BROWSER_WORKER !== "0";

test("WebGPU app starts, advances, and resizes its render target", async ({ page }) => {
  const fatalMessages = [];
  const consoleMessages = [];

  page.on("console", (message) => {
    const text = message.text();
    consoleMessages.push(text);
    if (fatalConsolePattern.test(text)) {
      fatalMessages.push(text);
    }
  });
  page.on("pageerror", (error) => fatalMessages.push(error.message));

  await page.goto("/");
  // The bundle served is the one built from this checkout.
  await expect(page.locator("html")).toHaveAttribute("data-funfern-build", expectedBuildId());
  expect(await page.evaluate(() => crossOriginIsolated)).toBe(expectPreparationWorker);
  // The page's shared-memory growth check decides whether the pool starts; it
  // must pass wherever the pool works, or the check alone would switch it off.
  expect(await page.evaluate(() => window.funfernSharedMemoryGrowthVisible)).toBe(
    expectPreparationWorker,
  );
  if (expectPreparationWorker) {
    await expect
      .poll(() =>
        page.evaluate(() =>
          document.documentElement.getAttribute("data-funfern-preparation-worker"),
        ),
      )
      .toBe("active");
    await expect
      .poll(() =>
        page.evaluate(() =>
          document.documentElement.getAttribute("data-funfern-amr-worker"),
        ),
      )
      .toBe("active");
    await expect
      .poll(
        () =>
          page.evaluate(() =>
            document.documentElement.getAttribute("data-funfern-amr-job"),
          ),
        { timeout: 30_000 },
      )
      .toMatch(/^(progress|finished)$/);
    await expect
      .poll(
        () =>
          page.evaluate(() =>
            document.documentElement.getAttribute("data-funfern-gpu-pack"),
          ),
        { timeout: 30_000 },
      )
      .toBe("finished");
  } else {
    expect(
      await page.evaluate(() =>
        document.documentElement.getAttribute("data-funfern-preparation-worker"),
      ),
    ).toBeNull();
    expect(
      await page.evaluate(() =>
        document.documentElement.getAttribute("data-funfern-amr-worker"),
      ),
    ).toBeNull();
    expect(
      await page.evaluate(() =>
        document.documentElement.getAttribute("data-funfern-amr-job"),
      ),
    ).toBeNull();
    expect(
      await page.evaluate(() =>
        document.documentElement.getAttribute("data-funfern-gpu-pack"),
      ),
    ).toBeNull();
  }
  const canvas = page.locator("canvas");
  await expect(canvas).toBeVisible();
  await expect
    .poll(() => consoleMessages.some((message) => message.includes("BrowserWebGpu")))
    .toBe(true);

  const adapterAvailable = await page.evaluate(async () => {
    if (!navigator.gpu) return false;
    return (await navigator.gpu.requestAdapter()) !== null;
  });
  expect(adapterAvailable).toBe(true);

  await expect
    .poll(async () => {
      const size = await canvas.evaluate((element) => ({
        width: element.width,
        height: element.height,
      }));
      return size.width > 0 && size.height > 0;
    })
    .toBe(true);

  const firstFrame = await canvas.screenshot();
  await expect
    .poll(async () => !(await canvas.screenshot()).equals(firstFrame))
    .toBe(true);

  const oldBackingSize = await canvas.evaluate((element) => ({
    width: element.width,
    height: element.height,
  }));
  await page.setViewportSize({ width: 840, height: 620 });
  await expect
    .poll(async () => {
      const size = await canvas.evaluate((element) => ({
        width: element.width,
        height: element.height,
      }));
      return size.width !== oldBackingSize.width || size.height !== oldBackingSize.height;
    })
    .toBe(true);

  // The overlay's stages all ended, and the app has the page.
  const root = page.locator("html");
  await expect(root).toHaveAttribute("data-funfern-startup", "running", { timeout: 60_000 });
  const stages = await page.evaluate(() =>
    Object.entries(window.funfernStartup.state).map(([id, stage]) => [id, stage.status]),
  );
  for (const [id, status] of stages) {
    expect(["done", "skipped"], `the start's ${id} stage`).toContain(status);
  }
  // A bundle that carries a record of the app's pipelines
  // (scripts/record-pipelines.mjs) compiled them ahead of it in Chromium,
  // every compute pipeline the app then made among them.
  if ((await page.locator('meta[name="funfern-pipelines"]').count()) > 0) {
    await expect(root).toHaveAttribute("data-funfern-prewarm", /^done (\d+)\/\1$/);
    expect(await root.getAttribute("data-funfern-pipelines")).toMatch(
      /^compute (\d+)\/\1 made \1 uncovered 0; render (\d+)\/\2 /,
    );
  }

  // Pipeline creation can trail the first rendered frame on slower CI runners.
  await page.waitForTimeout(7_500);
  expect(fatalMessages, fatalMessages.join("\n\n")).toEqual([]);
});
